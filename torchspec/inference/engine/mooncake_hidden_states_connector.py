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

"""KV Connector that writes hidden states directly to Mooncake.

vLLM discovers this connector via ``kv_connector_module_path`` in the
``kv_transfer_config`` dict -- no registration in vLLM's factory needed.

Architecture note: vLLM creates separate connector instances for the scheduler
process and each worker process.  Scheduler-side methods (``build_connector_meta``,
``request_finished``) run on one instance; worker-side methods (``save_kv_layer``,
``wait_for_save``) run on another.  They do NOT share state.  Metadata returned
by ``request_finished`` must therefore be pre-computed on the scheduler side.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import torch
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput

from torchspec.config.mooncake_config import MooncakeConfig
from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore

try:
    # Detect the API, not the version: nightly version numbers do not say which
    # cache group type they use.
    from vllm.v1.kv_cache_interface import KVCacheGroup  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "MooncakeHiddenStatesConnector requires vLLM >= 0.35.0. The installed vLLM "
        "has no KVCacheGroup and captures hidden states in an unsupported way."
    ) from exc

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = logging.getLogger(__name__)

HIDDEN_STATES_DTYPE_STR = "bfloat16"


def _sanitize_mooncake_key(key: str) -> str:
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", key)
    if sanitized and sanitized[0].isdigit():
        sanitized = "k" + sanitized
    return sanitized


def _extract_from_kv_cache(
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Gather tokens from the hidden-state cache view, whatever its physical layout.

    ``kv_cache`` has shape ``(num_blocks, num_heads, block_size, head_size)``.
    This matches latest vLLM's standardized hidden-state connector layout.
    """
    block_size = kv_cache.shape[2]
    return kv_cache[
        slot_mapping // block_size,
        :,
        slot_mapping % block_size,
    ][:num_tokens]


def _copy_without_waiting(ids: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Copy CPU IDs to ``device`` without waiting for the work queued there.

    A blocking copy would wait for every forward step already queued on the GPU.
    PyTorch keeps the pinned memory until the copy has finished.
    """
    if device.type == "cuda":
        ids = ids.pin_memory()
    return ids.to(device, non_blocking=True)


def _slot_mapping_from_block_ids(
    block_ids: list[int],
    page_size: int,
    num_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute a complete slot mapping from finished-request block IDs."""
    ids = _copy_without_waiting(torch.tensor(block_ids, dtype=torch.int64), device)
    offsets = torch.arange(page_size, dtype=torch.int64, device=device)
    return (ids.unsqueeze(1) * page_size + offsets).flatten()[:num_tokens]


def _cache_registration_nbytes(cache: torch.Tensor) -> int:
    """Return the bytes from ``data_ptr()`` through the last element.

    vLLM may pad cache pages, so this can exceed the size of the elements alone.
    """
    if not cache.numel():
        raise ValueError("Cannot register an empty hidden-state cache")
    last = sum((size - 1) * stride for size, stride in zip(cache.shape, cache.stride()))
    return (last + 1) * cache.element_size()


def _cache_layer_fragments(
    kv_cache: torch.Tensor,
    block_ids: list[int],
    layer_position: int,
    num_tokens: int,
) -> tuple[list[int], list[int]]:
    """Return registered-cache source slices for one logical layer tensor.

    The cache view is always ``(blocks, layers, block_size, hidden)``. In the
    LBHNC layout, tokens for one layer are contiguous inside each block, so
    Mooncake's multi-buffer put can concatenate those block slices into the
    exact ``(num_tokens, hidden)`` object consumed by training. Other layouts
    are rejected.
    """
    if kv_cache.dim() != 4:
        raise ValueError(f"Expected a 4D hidden-state cache, got shape={tuple(kv_cache.shape)}")
    num_blocks, num_layers, block_size, hidden_size = kv_cache.shape
    if not 0 <= layer_position < num_layers:
        raise ValueError(
            f"Layer position {layer_position} is outside hidden-state cache shape "
            f"{tuple(kv_cache.shape)}"
        )
    if num_tokens <= 0:
        raise ValueError(f"Expected a positive token count, got {num_tokens}")
    if len(block_ids) * block_size < num_tokens:
        raise ValueError(
            f"Hidden-state cache has {len(block_ids) * block_size} slots for {num_tokens} tokens"
        )
    if kv_cache.stride(3) != 1 or kv_cache.stride(2) != hidden_size:
        raise ValueError(
            "Hidden-state cache tokens are not contiguous within each block: "
            f"shape={tuple(kv_cache.shape)}, stride={kv_cache.stride()}"
        )

    element_size = kv_cache.element_size()
    base_ptr = kv_cache.data_ptr()
    ptrs: list[int] = []
    sizes: list[int] = []
    remaining = num_tokens
    for block_id in block_ids:
        if not 0 <= block_id < num_blocks:
            raise ValueError(f"Hidden-state block id {block_id} is outside [0, {num_blocks})")
        if remaining == 0:
            break
        tokens_in_block = min(block_size, remaining)
        element_offset = block_id * kv_cache.stride(0) + layer_position * kv_cache.stride(1)
        ptrs.append(base_ptr + element_offset * element_size)
        sizes.append(tokens_in_block * hidden_size * element_size)
        remaining -= tokens_in_block

    if remaining:
        raise ValueError(f"Hidden-state cache is missing {remaining} token slots")
    return ptrs, sizes


# vLLM request statuses whose hidden-state cache may be incomplete.
_UNPUBLISHABLE_STATUSES = frozenset({"FINISHED_ABORTED", "FINISHED_ERROR", "FINISHED_IGNORED"})


@dataclass
class _PendingSave:
    req_id: str
    token_ids: torch.Tensor
    block_ids: list[int]
    # Release the request's blocks without publishing anything.
    release_only: bool = False


@dataclass
class MooncakeConnectorMetadata(KVConnectorMetadata):
    pending_saves: list[_PendingSave] = field(default_factory=list)


class MooncakeHiddenStatesConnector(KVConnectorBase_V1, SupportsHMA):
    """KV Connector that stores extracted hidden states directly to Mooncake.

    Must be used with vLLM's ``extract_hidden_states`` speculative method.
    Mooncake connection parameters are read from environment variables
    (exported by TorchSpec's VllmEngine before creating the LLM instance).
    """

    @property
    def prefer_cross_layer_blocks(self) -> bool:
        return False

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: Optional["KVCacheConfig"] = None,
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        self._cache_layer_group_id: int = self._find_cache_layer_group_id(kv_cache_config)
        self._block_size = self._get_cache_block_size(
            vllm_config,
            kv_cache_config,
            self._cache_layer_group_id,
        )
        self.cache_layers: list[str] = []

        assert self._vllm_config.speculative_config is not None, (
            "MooncakeHiddenStatesConnector requires 'extract_hidden_states' speculative method"
        )
        spec_config = self._vllm_config.speculative_config.draft_model_config.hf_config
        self._layer_ids = list(getattr(spec_config, "eagle_aux_hidden_state_layer_ids", []))
        self.num_hidden_states = len(self._layer_ids)
        self._hidden_size = vllm_config.model_config.get_hidden_size()

        # With store_last_hidden_states, the last aux layer is the model's
        # final layer (appended by VllmEngine).  Training hidden states use
        # the remaining layers.
        self._store_last_hidden_states = bool(
            vllm_config.kv_transfer_config.get_from_extra_config("store_last_hidden_states", True)
        )
        self._num_training_layers = max(
            self.num_hidden_states - int(self._store_last_hidden_states), 1
        )

        # Scheduler-side state: track requests and pre-computed metadata
        self._request_token_ids: dict[str, list[int]] = {}
        self._req_metadata: dict[str, dict[str, Any]] = {}
        self._pending_saves: dict[str, _PendingSave] = {}

        self._mooncake_store = None
        self._mooncake_setup_done = False
        self._tp_rank: int | None = None
        self._pp_rank: int | None = None
        self._pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self._num_target_layers = vllm_config.model_config.get_total_num_hidden_layers()
        self._kv_cache: torch.Tensor | None = None
        self._cache_gpu_direct_registered = False
        self._check_layer_layout()
        self._check_mooncake_env()

    def _check_layer_layout(self) -> None:
        if not self._layer_ids:
            raise ValueError(
                "MooncakeHiddenStatesConnector requires a non-empty "
                "eagle_aux_hidden_state_layer_ids on the draft model config"
            )
        if any(a >= b for a, b in zip(self._layer_ids, self._layer_ids[1:])):
            raise ValueError(
                "eagle_aux_hidden_state_layer_ids must be strictly ascending, "
                f"got {self._layer_ids}"
            )
        if not self._store_last_hidden_states:
            if self._layer_ids[-1] >= self._num_target_layers:
                raise ValueError(
                    "Without store_last_hidden_states, every aux layer id must be below the "
                    f"target model's {self._num_target_layers} layers, got {self._layer_ids}"
                )
        elif self._layer_ids[-1] != self._num_target_layers:
            raise ValueError(
                "Final aux layer id must be the target model's post-last-layer "
                f"slot: got eagle_aux_hidden_state_layer_ids={self._layer_ids} "
                f"with vLLM num_hidden_layers={self._num_target_layers}. The "
                "HF config VllmEngine read and vLLM's own layer count disagree."
            )

    @staticmethod
    def _find_cache_layer_group_id(kv_cache_config) -> int:
        """Find the isolated ``HiddenStateCacheSpec`` group.

        Latest vLLM places the hidden-state cache in group zero on the
        scheduler side and exposes the concrete group specs on workers.
        """
        if kv_cache_config is None:
            return 0

        # Optional package.
        from vllm.v1.kv_cache_interface import HiddenStateCacheSpec  # noqa: PLC0415

        groups = kv_cache_config.kv_cache_groups
        group_ids = [
            gid
            for gid, group in enumerate(groups)
            # A stage without the cache layer still lists the group's specs here.
            if any(isinstance(spec, HiddenStateCacheSpec) for spec in group.distinct_specs)
        ]
        if len(group_ids) == 1:
            return group_ids[0]
        if not group_ids and len(groups) == 1:
            return 0
        raise ValueError(
            "Could not uniquely identify the hidden-state KV cache group "
            f"among {len(groups)} groups: {group_ids}"
        )

    @staticmethod
    def _get_cache_block_size(vllm_config, kv_cache_config, group_id: int) -> int:
        if kv_cache_config is None:
            return vllm_config.cache_config.block_size
        return kv_cache_config.kv_cache_groups[group_id].block_size

    def _get_tp_rank(self) -> int:
        if self._tp_rank is None:
            try:
                # Optional package.
                from vllm.distributed import get_tensor_model_parallel_rank  # noqa: PLC0415

                self._tp_rank = get_tensor_model_parallel_rank()
            except Exception:
                self._tp_rank = 0
        return self._tp_rank

    def _get_pp_rank(self) -> int:
        if self._pp_rank is None:
            try:
                # Optional package.
                from vllm.distributed import get_pp_group  # noqa: PLC0415

                self._pp_rank = get_pp_group().rank_in_group
            except Exception:
                self._pp_rank = 0
        return self._pp_rank

    def _local_layer_positions(self) -> list[int]:
        """Return the captured layers this stage publishes.

        vLLM relays every captured layer to the last pipeline stage, which holds
        the only hidden-state cache.
        """
        if self._get_pp_rank() != self._pp_size - 1:
            return []
        return list(range(self.num_hidden_states))

    @staticmethod
    def _check_mooncake_env() -> None:
        if not os.environ.get("MOONCAKE_MASTER_SERVER") and not os.environ.get(
            "MOONCAKE_MASTER_HOST"
        ):
            raise RuntimeError(
                "MooncakeHiddenStatesConnector requires MOONCAKE_MASTER_SERVER or "
                "MOONCAKE_MASTER_HOST to be set; without a store no hidden states "
                "are published and training would silently receive nothing."
            )

    def _ensure_mooncake_store(self) -> bool:
        if self._mooncake_setup_done:
            return self._mooncake_store is not None

        if self._get_tp_rank() != 0:
            self._mooncake_setup_done = True
            return False

        config = MooncakeConfig.from_env()
        store = EagleMooncakeStore(config)

        device: torch.device | None = None
        if torch.cuda.is_initialized():
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        store.setup(device=device)

        self._mooncake_store = store
        self._mooncake_setup_done = True
        logger.info(
            "MooncakeHiddenStatesConnector: store initialized "
            f"(master={config.master_server_address})"
        )
        return True

    # ==============================
    # Worker-side methods
    # ==============================
    def start_load_kv(self, *args, **kwargs: Any) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def wait_for_save(self):
        if self._mooncake_store is not None:
            # Do not serialize the engine step behind the RDMA write.  Readers
            # wait for the published keys before moving bytes; here we only
            # surface failures from puts that have already completed.
            self._mooncake_store.check_async_errors()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        # Optional package.
        from vllm.model_executor.models.extract_hidden_states import (  # noqa: PLC0415
            CacheOnlyAttentionLayer,
        )

        layers = get_layers_from_vllm_config(
            self._vllm_config, CacheOnlyAttentionLayer, list(kv_caches.keys())
        )
        self.cache_layers = list(layers.keys())
        if self._get_pp_rank() != self._pp_size - 1:
            if self.cache_layers:
                raise RuntimeError(
                    "Only the last pipeline stage may hold the hidden-state cache; "
                    "this vLLM build captures per stage. Use vLLM 0.35.0 or later."
                )
            return
        assert len(self.cache_layers) == 1, (
            f"Expected 1 CacheOnlyAttentionLayer, got {len(self.cache_layers)}"
        )
        self._kv_cache = kv_caches[self.cache_layers[0]]
        if self._block_size != self._kv_cache.shape[2]:
            raise ValueError(
                "Hidden-state block-size mismatch: "
                f"derived {self._block_size}, cache view has {self._kv_cache.shape[2]}"
            )
        self._register_hidden_state_cache_for_gpu_direct()

    def _register_hidden_state_cache_for_gpu_direct(self) -> None:
        """Try to make the vLLM hidden-state cache a Mooncake RDMA source.

        Registration is an optional fast path. Unsupported layouts, older
        Mooncake clients, CUDA-VMM registration failures, and non-RDMA configs
        retain the existing registered staging-buffer path.
        """
        assert self._kv_cache is not None
        self._cache_gpu_direct_registered = False
        if not self._kv_cache.is_cuda or self._kv_cache.dtype != torch.bfloat16:
            logger.info(
                "Direct hidden-cache publication requires a CUDA BF16 cache; got %s/%s",
                self._kv_cache.device,
                self._kv_cache.dtype,
            )
            return
        if not self._ensure_mooncake_store():
            return
        if not self._mooncake_store.config.enable_gpu_direct:
            return
        if self._mooncake_store.config.protocol.lower() != "rdma":
            logger.warning("GPU Direct hidden-cache publication requires Mooncake RDMA")
            return
        if not self._mooncake_store.supports_multi_buffer_put:
            logger.warning(
                "Mooncake lacks batch_put_from_multi_buffers; using the registered staging buffer"
            )
            return

        try:
            # Validate the layout before paying the RDMA registration cost.
            _cache_layer_fragments(self._kv_cache, [0], 0, 1)
            cache_nbytes = _cache_registration_nbytes(self._kv_cache)
            self._cache_gpu_direct_registered = self._mooncake_store.register_external_buffer(
                self._kv_cache.data_ptr(), cache_nbytes
            )
        except Exception:
            logger.warning(
                "Failed to register the hidden-state cache for direct Mooncake puts; "
                "using the registered staging buffer",
                exc_info=True,
            )
            return

        if getattr(self, "_cache_gpu_direct_registered", False):
            logger.info(
                "Registered %.1f GiB vLLM hidden-state cache for direct paged Mooncake puts",
                cache_nbytes / (1024**3),
            )
        else:
            logger.warning(
                "Mooncake rejected hidden-state cache registration; "
                "using the registered staging buffer"
            )

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        # Latest vLLM extracts completed hidden-state caches from get_finished.
        # Per-layer metadata is not guaranteed to contain a complete request.
        pass

    def _pending_save_tensors(
        self,
        pending: _PendingSave,
        local_positions: list[int],
        ids_on_gpu: bool = False,
    ) -> list[tuple[str, torch.Tensor]]:
        assert self._kv_cache is not None

        num_tokens = pending.token_ids.shape[0]
        slot_mapping = _slot_mapping_from_block_ids(
            pending.block_ids,
            self._block_size,
            num_tokens,
            device=self._kv_cache.device,
        )
        if slot_mapping.shape[0] < num_tokens:
            raise RuntimeError(
                f"Completed request {pending.req_id} has only "
                f"{slot_mapping.shape[0]} hidden-state slots for {num_tokens} tokens"
            )

        hidden_states_3d = _extract_from_kv_cache(
            self._kv_cache,
            slot_mapping,
            num_tokens,
        )
        if hidden_states_3d.dtype != torch.bfloat16:
            hidden_states_3d = hidden_states_3d.to(torch.bfloat16)
        input_ids = pending.token_ids
        if ids_on_gpu:
            input_ids = _copy_without_waiting(input_ids, hidden_states_3d.device)
        mooncake_key = _sanitize_mooncake_key(pending.req_id)

        tensors: list[tuple[str, torch.Tensor]] = []
        for position in local_positions:
            layer_key = f"{mooncake_key}_layer{self._layer_ids[position]}"
            tensors.extend(
                [
                    (f"{layer_key}_hs", hidden_states_3d[:, position, :]),
                    (f"{layer_key}_ids", input_ids),
                ]
            )
        return tensors

    def _publish_pending_saves(self, pending_saves: list[_PendingSave]) -> None:
        local_positions = self._local_layer_positions()
        if not local_positions:
            return
        if not self._ensure_mooncake_store():
            return
        assert self._kv_cache is not None
        if getattr(self, "_cache_gpu_direct_registered", False):
            self._publish_pending_saves_from_registered_cache(pending_saves, local_positions)
            return
        capacity = int(self._mooncake_store.config.host_buffer_size)
        # Host staging takes the token IDs from the CPU. The GPU send buffer needs
        # them on the GPU once, or every layer would make its own blocking copy.
        ids_on_gpu = self._mooncake_store.stages_on_gpu
        keys: list[str] = []
        tensors: list[torch.Tensor] = []
        used_bytes = 0

        def submit() -> None:
            nonlocal keys, tensors, used_bytes
            if keys:
                self._mooncake_store.put_raw_tensors(keys, tensors)
            keys = []
            tensors = []
            used_bytes = 0

        for pending in pending_saves:
            for key, tensor in self._pending_save_tensors(pending, local_positions, ids_on_gpu):
                tensor_bytes = tensor.numel() * tensor.element_size()
                if tensor_bytes > capacity:
                    raise RuntimeError(
                        f"Mooncake tensor {key} needs {tensor_bytes} bytes, "
                        f"host buffer has {capacity}"
                    )
                if keys and used_bytes + tensor_bytes > capacity:
                    submit()
                keys.append(key)
                tensors.append(tensor)
                used_bytes += tensor_bytes
        submit()

    def _publish_pending_saves_from_registered_cache(
        self,
        pending_saves: list[_PendingSave],
        local_positions: list[int],
    ) -> None:
        """Publish layer objects straight from registered cache pages."""
        assert self._kv_cache is not None
        hidden_keys: list[str] = []
        hidden_ptrs: list[list[int]] = []
        hidden_sizes: list[list[int]] = []
        id_keys: list[str] = []
        id_tensors: list[torch.Tensor] = []

        for pending in pending_saves:
            num_tokens = pending.token_ids.shape[0]
            input_ids = pending.token_ids.to(self._kv_cache.device)
            mooncake_key = _sanitize_mooncake_key(pending.req_id)
            for position in local_positions:
                layer_key = f"{mooncake_key}_layer{self._layer_ids[position]}"
                ptrs, sizes = _cache_layer_fragments(
                    self._kv_cache,
                    pending.block_ids,
                    position,
                    num_tokens,
                )
                hidden_keys.append(f"{layer_key}_hs")
                hidden_ptrs.append(ptrs)
                hidden_sizes.append(sizes)
                id_keys.append(f"{layer_key}_ids")
                id_tensors.append(input_ids)

        if hidden_keys:
            # Mooncake's NIC read is outside CUDA stream ordering. Ensure every
            # cache-write kernel submitted before get_finished is visible
            # before RDMA reads the registered pages. The put itself is
            # synchronous, so its return is also the cache-block reuse fence.
            if self._kv_cache.is_cuda:
                cache_ready = torch.cuda.Event()
                cache_ready.record(torch.cuda.current_stream(self._kv_cache.device))
                cache_ready.synchronize()
            self._mooncake_store.put_from_registered_multi_buffers(
                hidden_keys,
                hidden_ptrs,
                hidden_sizes,
            )

        # Token IDs originate on the scheduler CPU and are tiny relative to
        # hidden states. Keep the existing registered staging path for them;
        # when the GPU send buffer is available this is a small HtoD copy, not
        # a hidden-state DtoH copy.
        capacity = int(self._mooncake_store.config.host_buffer_size)
        keys: list[str] = []
        tensors: list[torch.Tensor] = []
        used_bytes = 0
        for key, tensor in zip(id_keys, id_tensors):
            tensor_bytes = tensor.numel() * tensor.element_size()
            if tensor_bytes > capacity:
                raise RuntimeError(
                    f"Mooncake tensor {key} needs {tensor_bytes} bytes, buffer has {capacity}"
                )
            if keys and used_bytes + tensor_bytes > capacity:
                self._mooncake_store.put_raw_tensors(keys, tensors)
                keys = []
                tensors = []
                used_bytes = 0
            keys.append(key)
            tensors.append(tensor)
            used_bytes += tensor_bytes
        if keys:
            self._mooncake_store.put_raw_tensors(keys, tensors)

    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        del finished_req_ids
        pending_saves: list[_PendingSave] = []
        if self.has_connector_metadata():
            metadata = self._get_connector_metadata()
            if isinstance(metadata, MooncakeConnectorMetadata):
                pending_saves = metadata.pending_saves

        if not pending_saves:
            return None, None

        publishable = [pending for pending in pending_saves if not pending.release_only]
        if publishable:
            self._publish_pending_saves(publishable)
        if self._mooncake_store is not None:
            # Direct cache puts complete synchronously before block reuse. The
            # fallback path gathers independent tensors and records their DtoH
            # copies before cache release. Surface any completed staging failure
            # without draining active puts; readers wait for every key.
            self._mooncake_store.check_async_errors()

        # Every worker reports, including stages that publish nothing: vLLM
        # frees the blocks only after all of them have.
        return {pending.req_id for pending in pending_saves}, None

    # ==============================
    # Scheduler-side methods
    # ==============================
    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        return 0, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        assert num_external_tokens == 0, "This connector is store-only"

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = MooncakeConnectorMetadata()
        meta.pending_saves = list(self._pending_saves.values())
        self._pending_saves.clear()

        for new_req in scheduler_output.scheduled_new_reqs:
            # vLLM passes an array type that its response encoder rejects.
            token_ids = list(new_req.prompt_token_ids or [])
            self._request_token_ids[new_req.req_id] = token_ids

            seq_len = len(token_ids)
            training_hidden_size = self._num_training_layers * self._hidden_size
            mooncake_key = _sanitize_mooncake_key(new_req.req_id)
            self._req_metadata[new_req.req_id] = {
                "mooncake_key": mooncake_key,
                "tensor_shapes": {
                    "hidden_states": (seq_len, training_hidden_size),
                    "input_ids": (seq_len,),
                },
                "tensor_dtypes": {
                    "hidden_states": HIDDEN_STATES_DTYPE_STR,
                    "input_ids": "int64",
                },
                "num_layers": self.num_hidden_states,
                "input_ids_list": token_ids,
            }
            if self._store_last_hidden_states:
                metadata = self._req_metadata[new_req.req_id]
                metadata["tensor_shapes"]["last_hidden_states"] = (seq_len, self._hidden_size)
                metadata["tensor_dtypes"]["last_hidden_states"] = HIDDEN_STATES_DTYPE_STR
            # Keep one object per captured layer for every topology. This maps
            # directly to paged cache fragments and avoids rebuilding the old
            # token-major packed object for TP-only engines. The metadata key is
            # retained for compatibility with existing readers.
            self._req_metadata[new_req.req_id]["pp_layer_manifest"] = [
                {
                    "layer_id": layer_id,
                    "mooncake_key": f"{mooncake_key}_layer{layer_id}",
                    "role": (
                        "last_hidden_states"
                        if layer_id == self._num_target_layers
                        else "hidden_states"
                    ),
                }
                for layer_id in self._layer_ids
            ]

        return meta

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        req_id = request.request_id
        token_ids = self._request_token_ids.pop(
            req_id,
            list(request.prompt_token_ids or []),
        )
        mooncake_meta = self._req_metadata.pop(req_id, None)
        if str(getattr(request, "status", "")) in _UNPUBLISHABLE_STATUSES:
            # Prefill may have stopped partway. Every worker must still report
            # the request finished before vLLM can reuse its blocks.
            self._pending_saves[req_id] = _PendingSave(
                req_id=req_id,
                token_ids=torch.empty(0, dtype=torch.long),
                block_ids=[],
                release_only=True,
            )
            return True, None
        self._pending_saves[req_id] = _PendingSave(
            req_id=req_id,
            token_ids=torch.tensor(token_ids, dtype=torch.long),
            block_ids=list(block_ids),
        )
        # Delay freeing the hidden-state cache blocks until get_finished has
        # completed every local Mooncake PUT.
        return True, mooncake_meta

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        cache_group_ids = block_ids[self._cache_layer_group_id] if block_ids else []
        return self.request_finished(request, cache_group_ids)

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        # H indexes captured layers and N indexes tokens. Direct publication needs
        # each layer's tokens to be contiguous within a block. This is only a
        # preference in vLLM, so registration still checks the actual strides.
        return "LBHNC"
