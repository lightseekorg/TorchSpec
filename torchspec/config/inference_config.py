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

"""Inference configuration classes.

SGLangConfig exposes only the fields that TorchSpec actually references.
Power users can pass arbitrary extra kwargs to sgl.Engine via ``extra_args``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from omegaconf import DictConfig

from torchspec.config.mooncake_config import MooncakeConfig


@dataclass
class SGLangConfig:
    """Essential SGLang engine configuration.

    Only fields that TorchSpec explicitly uses are listed here.
    Any additional sgl.Engine kwargs can be supplied via ``extra_args``
    and will be forwarded as-is.
    """

    # Parallelism
    tp_size: int = 8
    pp_size: int = 1
    nnodes: int = 1

    # Memory
    mem_fraction_static: float = 0.8

    # Observability (read by TorchSpec's wandb integration)
    enable_metrics: bool = False

    # Multimodal
    enable_multimodal: bool = False

    # Networking (port is auto-selected by SglEngine via get_free_port)
    dist_init_addr: Optional[str] = None
    dist_timeout: int = 60
    init_timeout: int = 300

    # Passthrough: forwarded as-is to sgl.Engine.
    # Use this for any sgl.Engine kwarg that TorchSpec doesn't need to
    # inspect (e.g. quantization, context_length, attention_backend,
    # log_level, ...).
    extra_args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VllmConfig:
    """Essential vLLM engine configuration.

    Only fields that TorchSpec explicitly uses are listed here.
    Any additional vLLM engine kwargs can be supplied via ``extra_args``
    and will be forwarded as-is.

    Uses vLLM's ``extract_hidden_states`` speculative method with a
    ``MooncakeHiddenStatesConnector`` KV Connector for hidden states
    retrieval (requires vLLM >= 0.35.0).
    """

    # Parallelism
    tp_size: int = 8
    pp_size: int = 1
    nnodes: int = 1

    # Memory (None = auto-compute from connector overhead; see VllmEngine)
    mem_fraction_static: Optional[float] = None

    # Observability
    enable_metrics: bool = False

    # Multimodal
    enable_multimodal: bool = False

    # Networking (port is auto-selected by VllmEngine)
    dist_init_addr: Optional[str] = None
    dist_timeout: int = 60
    init_timeout: int = 300

    # Passthrough: forwarded as-is to vLLM LLM.
    # Use this for any vLLM kwarg that TorchSpec doesn't need to
    # inspect (e.g. quantization, max_model_len, trust_remote_code, ...).
    extra_args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrtllmConfig:
    """Essential TensorRT-LLM engine configuration.

    Wraps TRT-LLM's PyTorch-backend ``LLM`` in ``SaveHiddenStates`` mode; the
    TorchSpec patch redirects captured hidden states to Mooncake. Only fields
    TorchSpec explicitly uses are listed; any other ``LLM`` kwarg can be passed
    via ``extra_args``.

    Single-node tensor parallelism only (nnodes must be 1); multi-node TP is
    not yet wired up.
    """

    # Parallelism (TP degree is derived from inference_num_gpus_per_engine).
    tp_size: int = 8
    pp_size: int = 1
    nnodes: int = 1

    # KV-cache memory fraction (TRT-LLM's KvCacheConfig.free_gpu_memory_fraction).
    mem_fraction_static: Optional[float] = 0.8

    init_timeout: int = 600

    # Passthrough: forwarded as-is to the TRT-LLM LLM constructor
    # (e.g. attn_backend, max_num_tokens, dtype, ...).
    extra_args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenSpeedConfig:
    """TokenSpeed offline hidden-state inference configuration.

    The first integration targets single-node eager prefill. Tensor parallelism
    is derived from ``inference_num_gpus_per_engine``.
    """

    tp_size: int = 1
    nnodes: int = 1
    mem_fraction_static: float = 0.8
    init_timeout: int = 600
    extra_args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OfflineTrainingConfig:
    """Configuration for training from materialized target outputs."""

    data_path: Optional[str] = None
    # Replay workers per node that holds data: the node that starts training, or every node with
    # a shard. With two, one can read from disk while the other copies into Mooncake.
    num_engines: int = 2
    # Format torchspec.offline.generate writes: "segment" or "pt". Training detects it.
    storage_backend: str = "segment"
    # Checksum tensor data when capturing to "segment" and verify it on every load. Off by
    # default because it slows down both.
    checksum: bool = False
    # A capture to "segment" stops, and can resume, before it leaves less than this many GiB
    # free on the disk, or before its segment files grow past the limit.
    disk_reserve_gb: float = 10.0
    disk_limit_gb: Optional[float] = None
    # Make torchspec.offline.generate write one shard to the local disk of every node that runs
    # inference, instead of everything to the driver's node.
    shard_across_nodes: bool = False
    # Store the shards on these nodes instead; they need no GPU. Set at most one of the two. A
    # selector stands for every node with these Ray labels.
    storage_node_ips: Optional[list[str]] = None
    storage_node_selectors: Optional[list[dict[str, str]]] = None
    # Absolute directories, the same on every storage node, that each hold one shard of a
    # sharded capture, for example one per local disk. The index stays at the output path.
    # Setting it makes the capture sharded; without shard_across_nodes the driver's node
    # stores the shards. Unset, each storage node has one shard at the output path.
    shard_dirs: Optional[list[str]] = None


@dataclass
class InferenceConfig:
    aux_hidden_states_layers: Optional[list] = None
    inference_batch_size: int = 1
    inference_buffer_threshold: int = 32
    inference_engine_type: str = "hf"
    inference_fetch_batch: int = 1
    inference_num_gpus: Optional[int] = None
    inference_num_gpus_per_engine: int = 1
    inference_num_gpus_per_node: int = 8
    inference_node_ips: Optional[list[str]] = None
    inference_node_selectors: Optional[list[dict[str, str]]] = None
    last_hidden_states_prenorm: Optional[bool] = None
    max_sample_pool_size: int = 0
    store_last_hidden_states: bool = True
    offline: OfflineTrainingConfig = field(default_factory=OfflineTrainingConfig)
    sglang: SGLangConfig = field(default_factory=SGLangConfig)
    vllm: VllmConfig = field(default_factory=VllmConfig)
    trtllm: TrtllmConfig = field(default_factory=TrtllmConfig)
    tokenspeed: TokenSpeedConfig = field(default_factory=TokenSpeedConfig)

    def resolve_last_hidden_states_prenorm(self) -> bool:
        """Whether last_hidden_states from the engine are pre-norm.

        vLLM's extract_hidden_states connector can only capture raw layer
        outputs (pre-norm), while sglang and hf provide post-norm outputs.
        """
        if self.last_hidden_states_prenorm is not None:
            return self.last_hidden_states_prenorm
        return self.inference_engine_type == "vllm"


@dataclass
class HFInferenceConfig:
    """Configuration for HFRunner."""

    model_path: str
    max_seq_length: int = 8192
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = False
    aux_hidden_states_layers: Optional[list[int]] = None
    mooncake_config: Optional[MooncakeConfig] = None


def _validate_inference_batch_config(config: DictConfig) -> None:
    if config.inference.inference_batch_size <= 0:
        raise ValueError(
            f"inference_batch_size must be > 0 (got {config.inference.inference_batch_size}); "
            f"0 causes inference-pool starvation (silent dispatch spin) and vLLM rejects "
            f"max_num_seqs=0 late after init"
        )
