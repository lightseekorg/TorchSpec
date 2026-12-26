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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Ray actor wrapper for TokenSpeed offline hidden-state materialization."""

from __future__ import annotations

from typing import Any

import ray
import torch
from omegaconf import DictConfig, OmegaConf
from transformers import AutoConfig

from torchspec.inference.engine.base import InferenceEngine
from torchspec.ray.ray_actor import RayActor
from torchspec.transfer.mooncake.eagle_store import HIDDEN_STATES_STORAGE_DTYPE
from torchspec.transfer.mooncake.utils import check_mooncake_master_available
from torchspec.utils.logging import logger, setup_file_logging

_PROTECTED_ENGINE_KEYS = frozenset(
    {
        "model",
        "attn_tp_size",
        "base_gpu_id",
        "nprocs_per_node",
        "nnodes",
        "gpu_memory_utilization",
        "enable_spec_training_mooncake",
        "eagle3_layers_to_capture",
        "enable_prefix_caching",
        "disable_kvstore",
        "enforce_eager",
        "disable_overlap_schedule",
        "disable_prefill_graph",
        "skip_server_warmup",
        "chunked_prefill_size",
        "max_model_len",
        "max_prefill_tokens",
    }
)


class TokenSpeedEngine(InferenceEngine, RayActor):
    """Use TokenSpeed eager prefill to publish TorchSpec Mooncake records."""

    def __init__(
        self,
        args,
        rank: int,
        base_gpu_id: int | None = None,
        num_gpus_per_engine: int = 1,
        node_rank: int = 0,
        engine_group: int = 0,
    ) -> None:
        self.args = args
        self.rank = rank
        self.base_gpu_id = base_gpu_id
        self.num_gpus_per_engine = num_gpus_per_engine
        self.node_rank = node_rank
        self.local_gpu_id = None
        self._engine = None
        self._mooncake_config = None
        self._hidden_size = None
        self.aux_hidden_state_layer_ids: list[int] = []
        setup_file_logging("inference", self.rank, group=engine_group)

    def init(
        self,
        mooncake_config=None,
        dist_init_addr: str | None = None,
        pre_allocated_port: int | None = None,
    ) -> None:
        del dist_init_addr, pre_allocated_port
        if self.node_rank != 0 or getattr(self.args, "tokenspeed_nnodes", 1) != 1:
            raise NotImplementedError("The initial TokenSpeed integration supports one node only")
        if not getattr(self.args, "store_last_hidden_states", True):
            raise NotImplementedError(
                "TokenSpeed currently requires inference.store_last_hidden_states=true"
            )
        if getattr(self.args, "train_with_decode", False):
            raise NotImplementedError(
                "TokenSpeed currently supports offline prefill, not train_with_decode"
            )

        if self.base_gpu_id is not None:
            self.local_gpu_id = self.setup_gpu(self.base_gpu_id)
        else:
            self.local_gpu_id = self.setup_gpu()

        self._mooncake_config = mooncake_config
        if mooncake_config is None:
            raise ValueError("TokenSpeed hidden-state capture requires Mooncake")
        mooncake_config.local_hostname = self.get_node_ip()
        mooncake_config.export_env()

        check_mooncake_master_available(
            mooncake_config.master_server_address,
            mooncake_config.metadata_server,
        )

        model_config = AutoConfig.from_pretrained(
            self.args.target_model_path,
            trust_remote_code=getattr(self.args, "trust_remote_code", True),
            cache_dir=getattr(self.args, "model_download_dir", None),
        )
        model_config = getattr(model_config, "text_config", model_config)
        self._hidden_size = int(model_config.hidden_size)
        if self.args.aux_hidden_states_layers is not None:
            self.aux_hidden_state_layer_ids = list(self.args.aux_hidden_states_layers)
        else:
            num_layers = int(model_config.num_hidden_layers)
            self.aux_hidden_state_layer_ids = [
                1,
                num_layers // 2 - 1,
                num_layers - 4,
            ]

        tp_size = self.num_gpus_per_engine
        configured_tp = getattr(self.args, "tokenspeed_tp_size", tp_size)
        if configured_tp != tp_size:
            raise ValueError(
                f"tokenspeed.tp_size ({configured_tp}) must equal "
                f"inference_num_gpus_per_engine ({tp_size})"
            )

        extra_args = getattr(self.args, "tokenspeed_extra_args", None)
        if isinstance(extra_args, DictConfig):
            extra = OmegaConf.to_container(extra_args, resolve=True)
        else:
            extra = dict(extra_args or {})
        blocked = extra.keys() & _PROTECTED_ENGINE_KEYS
        if blocked:
            logger.warning(
                "TokenSpeed extra_args contains managed keys that will be ignored: %s",
                sorted(blocked),
            )
            extra = {key: value for key, value in extra.items() if key not in blocked}

        max_seq_length = int(getattr(self.args, "max_seq_length", 8192))
        engine_kwargs = {
            "log_level": "warning",
            **extra,
            "model": self.args.target_model_path,
            "attn_tp_size": tp_size,
            "base_gpu_id": self.local_gpu_id,
            "nprocs_per_node": tp_size,
            "nnodes": 1,
            "gpu_memory_utilization": getattr(self.args, "tokenspeed_mem_fraction_static", 0.8),
            "enable_spec_training_mooncake": True,
            "eagle3_layers_to_capture": ",".join(
                str(layer_id) for layer_id in self.aux_hidden_state_layer_ids
            ),
            "max_model_len": max_seq_length,
            "max_prefill_tokens": max_seq_length,
            "trust_remote_code": getattr(self.args, "trust_remote_code", True),
            "download_dir": getattr(self.args, "model_download_dir", None),
        }

        # Optional package.
        from tokenspeed.runtime.entrypoints.engine import Engine  # noqa: PLC0415

        self._engine = Engine(**engine_kwargs)
        logger.info(
            "TokenSpeedEngine rank %d initialized: model=%s tp=%d aux_layers=%s",
            self.rank,
            self.args.target_model_path,
            tp_size,
            self.aux_hidden_state_layer_ids,
        )

    def generate(
        self,
        data_id: str | list[str],
        input_ids_ref: ray.ObjectRef | list[torch.Tensor] | None = None,
        packed_loss_mask_list: list[str] | None = None,
        formatted_prompts: list[str] | None = None,
        return_last_hidden_states: bool = False,
        return_logits: bool = True,
        multimodal_inputs: list[dict] | None = None,
    ) -> list[dict[str, Any]]:
        del data_id, packed_loss_mask_list, return_last_hidden_states, return_logits
        if self._engine is None:
            raise RuntimeError("TokenSpeedEngine is not initialized")
        if any(bool(item) for item in (multimodal_inputs or [])):
            raise NotImplementedError(
                "The initial TokenSpeed integration does not support multimodal inputs"
            )
        if (input_ids_ref is None) == (formatted_prompts is None):
            raise ValueError("Exactly one of input_ids_ref or formatted_prompts must be set")

        input_ids_list: list[list[int]] | None = None
        if formatted_prompts is not None:
            request_kwargs = {"prompt": formatted_prompts}
            expected_lengths = None
        else:
            resolved = (
                ray.get(input_ids_ref)
                if isinstance(input_ids_ref, ray.ObjectRef)
                else input_ids_ref
            )
            input_ids_list = []
            for ids in resolved:
                if ids.dim() == 2 and ids.shape[0] == 1:
                    ids = ids.squeeze(0)
                if ids.dim() != 1:
                    raise ValueError(f"Unexpected input_ids shape: {ids.shape}")
                input_ids_list.append(ids.tolist())
            request_kwargs = {"input_ids": input_ids_list}
            expected_lengths = [len(ids) for ids in input_ids_list]

        results = self._engine.generate(
            **request_kwargs,
            sampling_params={"max_new_tokens": 0, "temperature": 0},
            return_hidden_states=True,
        )
        if isinstance(results, dict):
            results = [results]

        outputs = []
        for index, result in enumerate(results):
            keys = result.get("meta_info", {}).get("spec_training_mooncake_store_keys", [])
            if len(keys) != 1:
                raise RuntimeError(
                    f"TokenSpeed did not return exactly one Mooncake key for result {index}: {keys}"
                )
            seq_len = result["meta_info"].get("prompt_tokens")
            if seq_len is None and expected_lengths is not None:
                seq_len = expected_lengths[index]
            if seq_len is None:
                raise RuntimeError("TokenSpeed did not report prompt_tokens")
            outputs.append(
                {
                    "mooncake_key": keys[0],
                    "tensor_shapes": {
                        "hidden_states": (
                            seq_len,
                            len(self.aux_hidden_state_layer_ids) * self._hidden_size,
                        ),
                        "input_ids": (seq_len,),
                        "last_hidden_states": (seq_len, self._hidden_size),
                    },
                    "tensor_dtypes": {
                        "hidden_states": HIDDEN_STATES_STORAGE_DTYPE,
                        "input_ids": torch.long,
                        "last_hidden_states": HIDDEN_STATES_STORAGE_DTYPE,
                    },
                }
            )
        return outputs

    def health_check(self, timeout: float = 5.0) -> bool:
        del timeout
        return self._engine is not None

    def shutdown(self) -> None:
        if self._engine is not None:
            self._engine.shutdown()
            self._engine = None
        logger.info("TokenSpeedEngine rank %d shutdown complete", self.rank)

    def get_status(self) -> dict:
        return {
            "rank": self.rank,
            "initialized": self._engine is not None,
            "base_gpu_id": self.base_gpu_id,
            "hidden_size": self._hidden_size,
        }
