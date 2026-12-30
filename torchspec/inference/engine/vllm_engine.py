# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""
VLLM Ray actor engine for distributed deployment.

Uses vLLM's ``extract_hidden_states`` speculative decoding method with a
custom ``MooncakeHiddenStatesConnector`` KV Connector to capture intermediate
hidden states and store them directly to Mooncake via RDMA.

This replaces the previous worker-extension approach that monkey-patched
``model.forward``.  The new approach uses only public vLLM APIs
(``speculative_config`` + ``kv_transfer_config``) and is compatible with
MRV2, CUDA graphs, and ``torch.compile``.
"""

import gc
import os
import socket
import threading
from typing import Any

import ray
import torch
from omegaconf import DictConfig, OmegaConf
from transformers import AutoConfig

from torchspec.inference.engine.base import InferenceEngine
from torchspec.ray.ray_actor import RayActor
from torchspec.transfer.mooncake.utils import check_mooncake_master_available
from torchspec.utils.logging import logger, setup_file_logging
from torchspec.utils.misc import get_default_eagle3_aux_layer_ids

_PROTECTION_ENGINE_KEYS = frozenset(
    {
        "model",
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "gpu_memory_utilization",
        "nnodes",
        "node_rank",
        "master_addr",
        "master_port",
        "speculative_config",
        "kv_transfer_config",
    }
)


class VllmEngine(InferenceEngine, RayActor):
    """Ray actor wrapper for vLLM LLM engine with distributed deployment support.

    Uses vLLM's ``extract_hidden_states`` speculative method with a
    ``MooncakeHiddenStatesConnector`` to capture hidden states from selected
    model layers and write them directly to Mooncake.
    """

    _is_deepseek_v41 = False  # init() reads it from the target config.

    def __init__(
        self,
        args,
        rank: int,
        base_gpu_id: int | None = None,
        num_gpus_per_engine: int = 1,
        node_rank: int = 0,
        engine_group: int = 0,
    ):
        self.args = args
        self.rank = rank
        self.base_gpu_id = base_gpu_id
        self.num_gpus_per_engine = num_gpus_per_engine
        self.node_rank = node_rank
        self._engine = None
        self._headless_executor = None
        self._headless_monitor_thread = None
        self._mooncake_config = None
        self._hidden_size = None
        self._context_limit = None
        self._prompt_limit = None
        self.local_gpu_id = None

        setup_file_logging("inference", self.rank, group=engine_group)

    @staticmethod
    def _resolve_parallel_sizes(
        nnodes: int,
        num_gpus_per_node: int,
        pp_size: int,
    ) -> tuple[int, int]:
        world_size = nnodes * num_gpus_per_node
        if world_size % pp_size != 0:
            raise ValueError(f"vLLM world_size={world_size} must be divisible by pp_size={pp_size}")
        return world_size // pp_size, pp_size

    @staticmethod
    def _check_attn_res_stage_boundaries(
        num_layers: int, pp_size: int, capture_ids: list[int]
    ) -> None:
        """Reject captures of the last layer of a non-final pipeline stage.

        An AttnRes capture (Kimi K3) is scored with the next layer's weights,
        which that stage does not hold. vLLM also rejects this, but only after
        loading the weights and only when the AttnRes stream is enabled.
        """
        # Optional package.
        from vllm.distributed.utils import get_pp_indices  # noqa: PLC0415

        # Capture id N is the output of 0-based layer N - 1.
        stage_ends = [get_pp_indices(num_layers, rank, pp_size)[1] for rank in range(pp_size - 1)]
        clashes = [layer_id - 1 for layer_id in capture_ids if layer_id in stage_ends]
        if clashes:
            raise ValueError(
                f"Cannot capture layers {clashes}: each is the last layer of a non-final "
                f"pipeline stage (pp_size={pp_size}, stages end after layers "
                f"{[end - 1 for end in stage_ends]}). Move the stage boundary with "
                "VLLM_PP_LAYER_PARTITION or change aux_hidden_states_layers."
            )

    @staticmethod
    def _check_deepseek_v41_patch() -> None:
        """Reject a vLLM that captures a wrong last hidden state for DeepSeek V4.1.

        Without the patch it saves the mean of the residual streams, which is not
        what the final norm takes. Nothing else shows that the targets are wrong.
        """
        # Optional package.
        from vllm.models.deepseek_v41 import DeepseekV41ForCausalLM  # noqa: PLC0415

        if not getattr(DeepseekV41ForCausalLM, "captures_final_norm_input", False):
            raise RuntimeError(
                "This vLLM captures a wrong last hidden state for DeepSeek V4.1. Use the TorchSpec "
                "vLLM image, or apply patches/vllm/v0.35.0/deepseek_v41_final_hidden_state.patch. "
                "The patch supports NVIDIA GPUs only."
            )

    def init(
        self,
        mooncake_config=None,
        dist_init_addr: str | None = None,
        pre_allocated_port: int | None = None,
    ) -> None:
        if self.base_gpu_id is not None:
            self.local_gpu_id = self.setup_gpu(self.base_gpu_id)
            logger.info(
                f"VllmEngine rank {self.rank}: base_gpu_id={self.base_gpu_id}, "
                f"using local GPU {self.local_gpu_id}"
            )

        self._mooncake_config = mooncake_config

        if mooncake_config is not None:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.connect(("8.8.8.8", 80))
                local_ip = s.getsockname()[0]
                s.close()
            except Exception:
                local_ip = "localhost"
                logger.warning(
                    f"VllmEngine rank {self.rank}: failed to get local IP, using localhost"
                )

            mooncake_config.local_hostname = local_ip
            # Export env vars so worker processes (and the connector) can
            # initialize their own Mooncake stores via MooncakeConfig.from_env().
            mooncake_config.export_env()

            check_mooncake_master_available(
                mooncake_config.master_server_address,
                mooncake_config.metadata_server,
            )

        mem_fraction = getattr(self.args, "vllm_mem_fraction_static", None)
        pp_size = getattr(self.args, "vllm_pp_size", 1)

        if self.args.aux_hidden_states_layers is not None:
            self.aux_hidden_state_layer_ids = list(self.args.aux_hidden_states_layers)
        else:
            self.aux_hidden_state_layer_ids = get_default_eagle3_aux_layer_ids(
                self.args.target_model_path
            )
            if self.rank == 0:
                logger.info(
                    f"Using default aux hidden state layer ids: {self.aux_hidden_state_layer_ids}"
                )

        _outer_cfg = self._load_target_config()
        _cfg = getattr(_outer_cfg, "text_config", _outer_cfg)

        self._is_deepseek_v41 = "DeepseekV41ForCausalLM" in (
            getattr(_outer_cfg, "architectures", None) or ()
        )
        if self._is_deepseek_v41:
            self._check_deepseek_v41_patch()

        # Layer IDs use post-layer semantics: "capture the residual stream
        # after layer N runs".  vllm's capture hook fires at the INPUT of each
        # listed layer (= output of the previous layer), so we shift by +1 to
        # align with sglang's convention.
        # vllm's `_maybe_add_hidden_state` is called with `layer_idx + 1`
        # *after* each layer runs, so valid capture indices are
        # [0, num_hidden_layers]; we keep ids up to num_hidden_layers
        # (the pre-`norm` slot, see final-layer block below).
        num_layers = _cfg.num_hidden_layers
        self._context_limit = getattr(_cfg, "max_position_embeddings", None)
        self.aux_hidden_state_layer_ids = [
            lid + 1 for lid in self.aux_hidden_state_layer_ids if lid < num_layers
        ]
        if self.rank == 0:
            logger.info(
                f"Shifted aux layer ids +1 for vllm (post-layer → pre-next-layer): "
                f"{self.aux_hidden_state_layer_ids}"
            )

        # Append the model's final layer to capture last_hidden_states
        # (pre-norm) for target logit computation.  Index `num_hidden_layers`
        # is vllm's reserved post-last-layer / pre-`norm` slot, so training
        # can apply the model's final norm itself on top of this.
        final_layer_id = num_layers
        if not getattr(self.args, "store_last_hidden_states", True):
            # Never a training layer: the slot is reserved for last_hidden_states.
            self.aux_hidden_state_layer_ids = [
                lid for lid in self.aux_hidden_state_layer_ids if lid != final_layer_id
            ]
        elif final_layer_id not in self.aux_hidden_state_layer_ids:
            self.aux_hidden_state_layer_ids.append(final_layer_id)
            if self.rank == 0:
                logger.info(
                    f"Appended final layer {final_layer_id} for last_hidden_states: "
                    f"{self.aux_hidden_state_layer_ids}"
                )

        nnodes = getattr(self.args, "vllm_nnodes", 1)
        tp_size, pp_size = self._resolve_parallel_sizes(
            nnodes,
            self.num_gpus_per_engine,
            pp_size,
        )

        if getattr(_cfg, "attn_res_block_size", None) is not None:
            self._check_attn_res_stage_boundaries(
                num_layers, pp_size, self.aux_hidden_state_layer_ids
            )

        logger.info(
            f"VllmEngine rank {self.rank}: BEFORE init - "
            f"base_gpu_id={self.base_gpu_id}, num_gpus={self.num_gpus_per_engine}, "
            f"tp_size={tp_size}, pp_size={pp_size}, nnodes={nnodes}, node_rank={self.node_rank}, "
            f"aux_hidden_state_layer_ids={self.aux_hidden_state_layer_ids}"
        )

        self._init_engine(
            tp_size, pp_size, nnodes, mem_fraction, dist_init_addr, pre_allocated_port
        )

        # Only node_rank=0 owns the LLM front end.  Follower nodes run vLLM's
        # headless MultiprocExecutor and therefore do not expose an LLM object.
        self._hidden_size = (
            _cfg.hidden_size
            if nnodes > 1 and self.node_rank > 0
            else self._get_hidden_size_from_engine()
        )

        logger.info(
            f"VllmEngine rank {self.rank}: initialized from {self.args.target_model_path} "
            f"(tp_size={tp_size}, aux_layers={self.aux_hidden_state_layer_ids}, hidden_size={self._hidden_size})"
        )

    def _init_engine(
        self,
        tp_size: int,
        pp_size: int,
        nnodes: int,
        mem_fraction: float | None,
        dist_init_addr: str | None,
        pre_allocated_port: int | None = None,
    ) -> None:
        """Initialize LLM with extract_hidden_states speculative config."""
        # Pin vLLM's mp workers to the correct physical GPUs.  Without this,
        # all engines on a node see every GPU and their workers collide on
        # devices 0..tp_size-1.
        if self.base_gpu_id is not None:
            gpu_ids = [str(self.base_gpu_id + i) for i in range(self.num_gpus_per_engine)]
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
            logger.info(
                f"VllmEngine rank {self.rank}: set CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}"
            )

        engine_kwargs = {
            "model": self.args.target_model_path,
            "tensor_parallel_size": tp_size,
            "pipeline_parallel_size": pp_size,
            "trust_remote_code": getattr(self.args, "trust_remote_code", True),
            "distributed_executor_backend": "mp",
            "disable_custom_all_reduce": True,
            "speculative_config": {
                "method": "extract_hidden_states",
                "num_speculative_tokens": 1,
                "draft_model_config": {
                    "hf_config": {
                        "eagle_aux_hidden_state_layer_ids": list(self.aux_hidden_state_layer_ids)
                    }
                },
            },
            "kv_transfer_config": {
                "kv_connector": "MooncakeHiddenStatesConnector",
                "kv_connector_module_path": (
                    "torchspec.inference.engine.mooncake_hidden_states_connector"
                ),
                "kv_role": "kv_producer",
                "kv_connector_extra_config": {
                    "store_last_hidden_states": getattr(self.args, "store_last_hidden_states", True)
                },
            },
        }

        extra_args = getattr(self.args, "vllm_extra_args", None)
        if extra_args:
            if isinstance(extra_args, DictConfig):
                extra = OmegaConf.to_container(extra_args, resolve=True)
            else:
                extra = dict(extra_args) if not isinstance(extra_args, dict) else extra_args
            blocked = extra.keys() & _PROTECTION_ENGINE_KEYS
            if blocked:
                logger.warning(
                    f"vllm extra_args contains protected keys that will be ignored: "
                    f"{sorted(blocked)}. These are managed internally by TorchSpec."
                )
                extra = {k: v for k, v in extra.items() if k not in _PROTECTION_ENGINE_KEYS}
            engine_kwargs.update(extra)

        inference_batch_size = getattr(self.args, "inference_batch_size", None)
        if inference_batch_size is not None:
            if "max_num_seqs" not in engine_kwargs:
                engine_kwargs["max_num_seqs"] = inference_batch_size
                logger.info(
                    f"VllmEngine rank {self.rank}: defaulting "
                    f"max_num_seqs={inference_batch_size} from inference_batch_size"
                )

        engine_kwargs["enable_prefix_caching"] = False
        if self._is_deepseek_v41:
            # By default the last layers run on the end of each prompt only, and
            # the captures of all other tokens would be empty.
            engine_kwargs["swa_bounded_replay"] = False

        # Prefill-only: no decode graphs needed and piecewise adds launch
        # overhead not worthwhile for variable-length prefills.
        # Cap capture sizes when the user overrides the mode via extra_args.
        comp_cfg = engine_kwargs.get("compilation_config", {})
        if isinstance(comp_cfg, dict):
            if "cudagraph_mode" not in comp_cfg:
                comp_cfg["cudagraph_mode"] = "NONE"
            elif inference_batch_size is not None and "cudagraph_capture_sizes" not in comp_cfg:
                comp_cfg["cudagraph_capture_sizes"] = [
                    2**i
                    for i in range(inference_batch_size.bit_length())
                    if 2**i <= inference_batch_size
                ]
            engine_kwargs["compilation_config"] = comp_cfg

        if "distributed_timeout_seconds" not in engine_kwargs:
            timeout_min = getattr(self.args, "distributed_timeout_minutes", 10)
            engine_kwargs["distributed_timeout_seconds"] = timeout_min * 60

        max_seq_length = getattr(self.args, "max_seq_length", None)
        if max_seq_length:
            engine_kwargs["max_model_len"] = self._max_model_len(max_seq_length)
            self._fit_token_budget(engine_kwargs, max_seq_length)

        if dist_init_addr:
            host, port_str = dist_init_addr.rsplit(":", 1)
            engine_kwargs["master_addr"] = host
            engine_kwargs["master_port"] = int(port_str)
        elif pre_allocated_port is not None:
            engine_kwargs["master_port"] = pre_allocated_port

        if nnodes > 1:
            engine_kwargs["nnodes"] = nnodes
            engine_kwargs["node_rank"] = self.node_rank

        if mem_fraction is not None:
            engine_kwargs["gpu_memory_utilization"] = mem_fraction
        else:
            # vLLM's profiler doesn't account for the connector's runtime
            # allocations (extracting hidden states from KV cache during
            # save_kv_layer).  Auto-compute a utilization that reserves room.
            engine_kwargs["gpu_memory_utilization"] = self._compute_mem_fraction(engine_kwargs)

        if nnodes > 1 and self.node_rank > 0:
            self._init_headless_executor(engine_kwargs)
            logger.info(
                f"VllmEngine rank {self.rank}: initialized headless follower "
                f"(node_rank={self.node_rank}) with layers={self.aux_hidden_state_layer_ids}"
            )
        else:
            # Optional package.
            from vllm import LLM  # noqa: PLC0415

            self._engine = LLM(**engine_kwargs)
            if max_seq_length:
                self._prompt_limit = self._fit_prompt_limit(
                    max_seq_length, engine_kwargs["max_model_len"]
                )
            logger.info(
                f"VllmEngine rank {self.rank}: initialized extract_hidden_states mode "
                f"with layers={self.aux_hidden_state_layer_ids}"
            )

    def _max_model_len(self, max_seq_length: int) -> int:
        """Pad the length so vLLM accepts prompts of ``max_seq_length`` tokens.

        Extraction is prefill only, but vLLM requires ``max_tokens >= 1`` and
        rejects a prompt that fills ``max_model_len``, as truncated datasets
        contain. It also rejects a value above the target's context limit.

        The result is rounded up because, on hybrid models such as Qwen3.8, vLLM
        sizes hidden-state cache blocks by the common divisor of this length and
        the attention block size. An odd length gives one token per memory page.
        """
        limit = getattr(self, "_context_limit", None)
        if isinstance(limit, int) and max_seq_length >= limit:
            if max_seq_length > limit:
                logger.warning(
                    f"max_seq_length={max_seq_length} is above the target's context limit "
                    f"({limit}), so vLLM may refuse to start"
                )
            return max_seq_length
        rounded = (max_seq_length // 1024 + 1) * 1024
        return min(rounded, limit) if isinstance(limit, int) else rounded

    def _fit_token_budget(self, engine_kwargs: dict, max_seq_length: int) -> None:
        """Raise a token budget that fits ``max_seq_length`` but not its padding.

        Without chunked prefill, vLLM refuses to start when the budget is below
        ``max_model_len``. A budget below ``max_seq_length`` keeps that error.
        """
        budget = engine_kwargs.get("max_num_batched_tokens")
        max_model_len = engine_kwargs["max_model_len"]
        if engine_kwargs.get("enable_chunked_prefill") is not False or budget is None:
            return
        if max_seq_length <= budget < max_model_len:
            engine_kwargs["max_num_batched_tokens"] = max_model_len
            logger.info(
                f"VllmEngine rank {self.rank}: raised max_num_batched_tokens from {budget} to "
                f"{max_model_len}, the padded max_model_len, because chunked prefill is off"
            )

    def _fit_prompt_limit(self, max_seq_length: int, max_model_len: int) -> int:
        """Return the longest prompt to send, which vLLM must accept.

        Stock vLLM rejects a prompt that fills ``max_model_len``. With the prefill-only
        patch it does not, because no token is generated.
        """
        if max_seq_length < max_model_len:
            return max_seq_length
        if getattr(self._engine.llm_engine.vllm_config, "is_prefill_only", False):
            return max_model_len
        logger.warning(
            f"max_seq_length={max_seq_length} leaves no room for the token that stock vLLM "
            f"generates; prompts are cut to {max_model_len - 1} tokens"
        )
        return max_model_len - 1

    def _init_headless_executor(self, engine_kwargs: dict) -> None:
        """Start the vLLM MP follower protocol without creating an LLM front end.

        vLLM multi-node multiprocessing has one scheduler/EngineCore on
        ``node_rank=0``.  Other nodes must create only a headless
        ``MultiprocExecutor``; constructing ``LLM`` on every node creates a
        second EngineCore on each follower and makes it issue control-plane
        collective RPCs without the leader message queue.
        """
        # Optional package.
        from vllm import EngineArgs  # noqa: PLC0415
        from vllm.config import CompilationConfig  # noqa: PLC0415
        from vllm.config.kv_transfer import KVTransferConfig  # noqa: PLC0415
        from vllm.usage.usage_lib import UsageContext  # noqa: PLC0415
        from vllm.v1.executor.multiproc_executor import MultiprocExecutor  # noqa: PLC0415

        headless_kwargs = dict(engine_kwargs)

        kv_transfer_config = headless_kwargs.get("kv_transfer_config")
        if isinstance(kv_transfer_config, dict):
            headless_kwargs["kv_transfer_config"] = KVTransferConfig(**kv_transfer_config)

        compilation_config = headless_kwargs.get("compilation_config")
        if isinstance(compilation_config, dict):
            headless_kwargs["compilation_config"] = CompilationConfig(**compilation_config)

        engine_args = EngineArgs(**headless_kwargs)
        vllm_config = engine_args.create_engine_config(
            usage_context=UsageContext.LLM_CLASS,
            headless=True,
        )
        self._headless_executor = MultiprocExecutor(
            vllm_config,
            monitor_workers=False,
        )
        self._headless_monitor_thread = threading.Thread(
            target=self._headless_executor.start_worker_monitor,
            kwargs={"inline": True},
            name=f"vllm-headless-monitor-rank-{self.rank}",
            daemon=True,
        )
        self._headless_monitor_thread.start()

    _VLLM_DEFAULT_GPU_MEMORY_UTILIZATION = 0.9
    _HEADLESS_MONITOR_JOIN_TIMEOUT_S = 30.0

    def _compute_mem_fraction(self, engine_kwargs: dict) -> float:
        """Auto-compute gpu_memory_utilization with connector overhead reserved.

        Starts from vLLM's default (0.9) and subtracts the estimated peak
        memory of the MooncakeHiddenStatesConnector's ``save_kv_layer``,
        which creates temporary GPU tensors that vLLM's profiler doesn't
        account for.
        """
        base = self._VLLM_DEFAULT_GPU_MEMORY_UTILIZATION
        max_len = engine_kwargs.get("max_model_len")
        if max_len is None:
            return base

        hf_cfg = self._load_target_config()
        hf_cfg = getattr(hf_cfg, "text_config", hf_cfg)
        hidden_size = hf_cfg.hidden_size
        num_aux_layers = len(self.aux_hidden_state_layer_ids)

        # Peak per-request: _extract_from_kv_cache materialises
        # (seq_len, num_aux_layers * hidden_size) in bf16.
        connector_bytes = max_len * num_aux_layers * hidden_size * 2
        # 2x safety for PyTorch allocator fragmentation + small extras
        reserved_bytes = int(connector_bytes * 2)

        total_gpu_bytes = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        overhead_frac = reserved_bytes / total_gpu_bytes
        adjusted = base - overhead_frac
        adjusted = max(adjusted, 0.4)

        logger.info(
            f"VllmEngine rank {self.rank}: auto gpu_memory_utilization={adjusted:.3f} "
            f"(reserving {reserved_bytes / (1 << 30):.1f} GiB for connector: "
            f"{max_len} tokens × {num_aux_layers} layers × {hidden_size} hidden × bf16 × 2x safety)"
        )
        return adjusted

    def _run_vllm(self, prompts: list, sampling_params, data_ids: list[str]) -> list:
        """Run a batch and return one output per prompt, ``None`` where vLLM rejects it.

        ``max_model_len`` is padded, so vLLM alone would accept prompts longer than
        ``max_seq_length``. They are cut at the end, as the dataset does when it
        tokenizes, to the length from ``_fit_prompt_limit``. vLLM rejects a prompt
        whose cut would split or remove an image or video.

        Prompts are added one at a time because ``LLM.generate`` drops the whole call
        for one bad prompt, when earlier ones may already have written to Mooncake.
        """
        # Optional package.
        from vllm.exceptions import VLLMValidationError  # noqa: PLC0415

        options: dict[str, Any] = {"use_tqdm": False}
        prompt_limit = getattr(self, "_prompt_limit", None)
        if prompt_limit:
            options["tokenization_kwargs"] = {
                "truncate_prompt_tokens": prompt_limit,
                "truncation_side": "right",
            }

        outputs: list = [None] * len(prompts)
        accepted: list[int] = []
        request_ids: list[str] = []

        def finish_accepted() -> None:
            finished = self._engine.wait_for_completion(use_tqdm=False)
            for i, output in zip(accepted, finished, strict=True):
                outputs[i] = output
            accepted.clear()
            request_ids.clear()

        try:
            for i, prompt in enumerate(prompts):
                try:
                    request_ids += self._engine.enqueue([prompt], sampling_params, **options)
                except VLLMValidationError as exc:
                    logger.error(
                        f"VllmEngine rank {self.rank}: dropping data_id={data_ids[i]}, "
                        f"rejected by vLLM: {exc}"
                    )
                    if "multi_modal_data" in prompt:
                        # vLLM 0.35 has already marked the media as sent to its engine core, so a
                        # later prompt with the same image would fail. A reset needs an idle engine.
                        finish_accepted()
                        self._engine.reset_mm_cache()
                else:
                    accepted.append(i)
            finish_accepted()
        except Exception:
            # Otherwise the next batch would get the outputs of these requests as well.
            self._engine.llm_engine.abort_request(request_ids, internal=True)
            raise
        return outputs

    def generate(
        self,
        data_id: str | list[str],
        input_ids_ref: ray.ObjectRef | list[torch.Tensor] | None = None,
        packed_loss_mask_list: list[str | None] | None = None,
        formatted_prompts: list[str] | None = None,
        return_last_hidden_states: bool = False,
        return_logits: bool = True,
        multimodal_inputs: list[dict] | None = None,
    ) -> list[dict | None]:
        """Generate hidden states for training data.

        Hidden states are captured by vLLM's ``extract_hidden_states``
        speculative method and stored to Mooncake by the
        ``MooncakeHiddenStatesConnector``.  Metadata comes back in
        ``output.kv_transfer_params``.

        Returns one entry per input, in order. A sample without hidden states is
        ``None``, because the inference manager matches results by position.
        """
        if self._engine is None:
            raise RuntimeError("VllmEngine not initialized. Call init() first.")

        if (input_ids_ref is None) == (formatted_prompts is None):
            raise ValueError("Exactly one of input_ids_ref or formatted_prompts must be set")

        use_prompts = formatted_prompts is not None
        input_ids_list: list[torch.Tensor] | None = None

        if use_prompts:
            batch_size = len(formatted_prompts)
        else:
            if isinstance(input_ids_ref, ray.ObjectRef):
                input_ids_list = ray.get(input_ids_ref)
            else:
                input_ids_list = input_ids_ref
            if input_ids_list is None:
                raise ValueError("input_ids_ref resolved to None")
            batch_size = len(input_ids_list)

        prompts = self._build_prompts(
            formatted_prompts=formatted_prompts if use_prompts else None,
            input_ids_list=input_ids_list,
            multimodal_inputs=multimodal_inputs,
            batch_size=batch_size,
        )

        if isinstance(data_id, str):
            data_ids = [f"{data_id}_{i}" for i in range(batch_size)]
        elif len(data_id) == batch_size:
            data_ids = data_id
        else:
            raise ValueError(
                f"data_id length {len(data_id)} does not match batch size {batch_size}"
            )

        # Optional package.
        from vllm import SamplingParams  # noqa: PLC0415

        sampling_params = SamplingParams(max_tokens=1, temperature=0)

        # Build packed_loss_mask_map for result assembly
        packed_loss_mask_map: dict[str, str | None] = {}
        if packed_loss_mask_list is not None:
            for i, did in enumerate(data_ids):
                if i < len(packed_loss_mask_list):
                    packed_loss_mask_map[did] = packed_loss_mask_list[i]

        outputs = self._run_vllm(prompts, sampling_params, data_ids)

        results: list[dict | None] = []
        for i, output in enumerate(outputs):
            if output is None:
                results.append(None)
                continue
            seq_len = len(output.prompt_token_ids)
            did = data_ids[i]

            kv_params = getattr(output, "kv_transfer_params", None)
            if kv_params is None:
                logger.error(
                    f"VllmEngine rank {self.rank}: No kv_transfer_params for data_id={did}. "
                    f"The MooncakeHiddenStatesConnector may not have stored this request."
                )
                results.append(None)
                continue

            mooncake_key = kv_params.get("mooncake_key", did)
            tensor_shapes = kv_params.get("tensor_shapes", {})
            tensor_dtypes = kv_params.get("tensor_dtypes", {})

            result: dict[str, Any] = {
                "mooncake_key": mooncake_key,
                "tensor_shapes": tensor_shapes,
                "tensor_dtypes": tensor_dtypes,
                "data_id": did,
                "seq_len": seq_len,
            }
            pp_layer_manifest = kv_params.get("pp_layer_manifest")
            if pp_layer_manifest is not None:
                result["metadata"] = {
                    "vllm_pp_complete": True,
                    "vllm_pp_layer_manifest": pp_layer_manifest,
                }

            packed_loss_mask = packed_loss_mask_map.get(did)
            if packed_loss_mask is not None:
                result["packed_loss_mask"] = packed_loss_mask

            input_ids_from_kv = kv_params.get("input_ids_list")
            if input_ids_from_kv is not None:
                result["input_ids_list"] = input_ids_from_kv
            else:
                result["input_ids_list"] = list(output.prompt_token_ids)

            results.append(result)

        logger.debug(
            f"VllmEngine rank {self.rank}: generated "
            f"{sum(result is not None for result in results)} mooncake results "
            f"for data_ids={data_ids}"
        )
        return results

    def _normalize_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.dim() == 2 and input_ids.shape[0] == 1:
            return input_ids.squeeze(0)
        if input_ids.dim() == 1:
            return input_ids
        raise ValueError(f"Unexpected input_ids shape: {input_ids.shape}")

    @staticmethod
    def _resolve_media(items: list, fetch_fn) -> list:
        """Resolve URL strings to loaded objects via *fetch_fn*, drop None entries."""
        resolved = []
        for item in items:
            if item is None:
                continue
            if isinstance(item, str):
                resolved.append(fetch_fn(item))
            else:
                resolved.append(item)
        return resolved

    @staticmethod
    def _to_vllm_multi_modal_data(mm_input: dict | None) -> dict | None:
        """Convert TorchSpec multimodal payload to vLLM ``multi_modal_data``.

        TorchSpec shape:  ``{"images": [...], "videos": [...]}``
        vLLM shape:       ``{"image": <PIL.Image|list>, "video": ...}``

        URL strings are resolved to PIL Images / video objects via
        ``vllm.multimodal.utils.fetch_image`` / ``fetch_video`` so that
        ``LLM.generate()`` receives the data types it expects.
        None entries (from incomplete media blocks) are filtered out.
        """
        if not mm_input:
            return None
        mm_data: dict = {}
        images = mm_input.get("images")
        if images:
            # Optional package.
            from vllm.multimodal.utils import fetch_image  # noqa: PLC0415

            loaded = VllmEngine._resolve_media(images, fetch_image)
            if loaded:
                mm_data["image"] = loaded[0] if len(loaded) == 1 else loaded
        videos = mm_input.get("videos")
        if videos:
            try:
                # Optional package.
                from vllm.multimodal.utils import fetch_video  # noqa: PLC0415

                loaded = VllmEngine._resolve_media(videos, fetch_video)
            except ImportError:
                loaded = [v for v in videos if v is not None]
            if loaded:
                mm_data["video"] = loaded[0] if len(loaded) == 1 else loaded
        return mm_data or None

    def _build_prompts(
        self,
        formatted_prompts: list[str] | None,
        input_ids_list: list[torch.Tensor] | None,
        multimodal_inputs: list[dict | None] | None,
        batch_size: int,
    ) -> list:
        """Assemble per-request vLLM prompt dicts, attaching multimodal data when present."""
        if multimodal_inputs is not None and len(multimodal_inputs) != batch_size:
            raise ValueError(
                f"multimodal_inputs length {len(multimodal_inputs)} "
                f"does not match batch size {batch_size}"
            )

        prompts: list = []
        for i in range(batch_size):
            if formatted_prompts is not None:
                prompt_dict: dict = {"prompt": formatted_prompts[i]}
            else:
                prompt_dict = {
                    "prompt_token_ids": self._normalize_input_ids(input_ids_list[i]).tolist()
                }

            if multimodal_inputs is not None:
                mm_data = self._to_vllm_multi_modal_data(multimodal_inputs[i])
                if mm_data is not None:
                    prompt_dict["multi_modal_data"] = mm_data

            prompts.append(prompt_dict)
        return prompts

    def health_check(self, timeout: float = 5.0) -> bool:
        # A follower node owns a headless executor instead of an LLM front end,
        # so it is live without ``_engine``.
        return self._engine is not None or self._headless_executor is not None

    def shutdown(self) -> None:
        self._shutdown_headless_executor()

        if self._engine is not None:
            try:
                llm_engine = getattr(self._engine, "llm_engine", None)
                engine_core = getattr(llm_engine, "engine_core", None)

                if engine_core is not None and hasattr(engine_core, "shutdown"):
                    engine_core.shutdown()
                elif llm_engine is not None and hasattr(llm_engine, "shutdown"):
                    llm_engine.shutdown()
                elif hasattr(self._engine, "close"):
                    self._engine.close()
            except Exception as e:
                logger.warning(f"VllmEngine rank {self.rank}: Error during engine shutdown: {e}")
            finally:
                self._engine = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        logger.info(f"VllmEngine rank {self.rank}: shutdown complete")

    def _shutdown_headless_executor(self) -> None:
        """Tear down a follower node's executor and its worker processes.

        Followers never build an ``LLM``, so without this their
        ``MultiprocExecutor``, its monitor thread and every child worker
        process outlive the actor and keep holding GPU memory.
        """
        if self._headless_executor is None:
            return

        try:
            self._headless_executor.shutdown()
        except Exception as e:
            logger.warning(
                f"VllmEngine rank {self.rank}: Error during headless executor shutdown: {e}"
            )
        finally:
            self._headless_executor = None

        monitor_thread = getattr(self, "_headless_monitor_thread", None)
        if monitor_thread is not None:
            monitor_thread.join(timeout=self._HEADLESS_MONITOR_JOIN_TIMEOUT_S)
            if monitor_thread.is_alive():
                logger.warning(
                    f"VllmEngine rank {self.rank}: headless monitor thread did not exit "
                    f"within {self._HEADLESS_MONITOR_JOIN_TIMEOUT_S}s"
                )
            self._headless_monitor_thread = None

    def get_status(self) -> dict:
        return {
            "rank": self.rank,
            "initialized": self._engine is not None,
            "base_gpu_id": self.base_gpu_id,
            "hidden_size": self._hidden_size,
        }

    def _load_target_config(self):
        """The target's config, from vLLM if this Transformers version does not know the model."""
        path = self.args.target_model_path
        trust_remote_code = getattr(self.args, "trust_remote_code", True)
        try:
            return AutoConfig.from_pretrained(path, trust_remote_code=trust_remote_code)
        except ValueError:
            # Optional package.
            from vllm.transformers_utils.config import get_config  # noqa: PLC0415

            return get_config(path, trust_remote_code=trust_remote_code)

    def _get_hidden_size_from_engine(self) -> int:
        config = self._load_target_config()
        hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is None:
            text_config = getattr(config, "text_config", None)
            if text_config is not None:
                hidden_size = getattr(text_config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError(
                f"Could not determine hidden_size from model config: {self.args.target_model_path}"
            )
        return hidden_size
