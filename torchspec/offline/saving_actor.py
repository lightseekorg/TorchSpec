"""Queue consumer that saves inference outputs instead of training on them."""

from __future__ import annotations

import dataclasses
import functools

import ray
import torch

from torchspec.offline.dataset import OfflineDataset
from torchspec.offline.disk_budget import DiskFullError
from torchspec.ray.ray_actor import RayActor
from torchspec.training.data_fetcher import (
    TrainSample,
    load_vllm_layer_fragments,
    remove_vllm_layer_fragments,
)
from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore


def _name_full_node(method):
    """Say which node is full, because the savers of a sharded capture all use the same path."""

    @functools.wraps(method)
    def call(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except DiskFullError as exc:
            if self.node is None:
                raise
            raise DiskFullError(f"Node {self.node}: {exc}") from exc

    return call


@ray.remote(num_cpus=1, num_gpus=0)
class OfflineSavingActor:
    """Consume the normal training queues and persist their tensors."""

    node = None  # Address of the node, if it is one of several that save a capture.

    def __init__(
        self,
        output_dir,
        mooncake_config,
        dataset_metadata,
        input_digests=None,
        disk=None,
        node=None,
    ) -> None:
        self.node = node
        # Only for save_from_queue; callers of save pass the digest of each sample.
        self.input_digests = input_digests
        self.dataset = OfflineDataset(output_dir, disk=disk)
        self.dataset.open_writer()
        try:
            # The driver released the lock for this actor, so another capture may have come between.
            if self.dataset.metadata != dataset_metadata:
                raise RuntimeError(f"Another process replaced the offline dataset {output_dir}")
            self.store = self._connect(mooncake_config)
        except BaseException:
            self.dataset.close()
            raise
        self.queues = {}

    @staticmethod
    def _connect(mooncake_config) -> EagleMooncakeStore:
        config = dataclasses.replace(
            mooncake_config,
            local_hostname=RayActor.get_node_ip(),
            global_segment_size=0,
            async_put_pool_size=0,
            enable_gpu_direct=False,
        )
        store = EagleMooncakeStore(config)
        store.setup(device=torch.device("cpu"))
        return store

    def set_queues(self, train_queue, eval_queue) -> None:
        self.queues = {"train": train_queue, "eval": eval_queue}

    def save_from_queue(self, split: str, count: int = 1) -> int:
        """Save exactly ``count`` items and return the number newly written."""
        saved = 0
        for _ in range(count):
            sample = self.queues[split].get()
            digest = self.input_digests[split].get(str(sample.data_id))
            saved += self.save(split, sample, digest)
        return saved

    @_name_full_node
    def save(self, split: str, sample: TrainSample, input_digest: str | None) -> bool:
        """Save one sample and return whether it was newly written."""
        if not sample.data_id:
            raise ValueError("Offline saving requires TrainSample.data_id")
        dtypes = {
            key: getattr(torch, value.replace("torch.", "")) if isinstance(value, str) else value
            for key, value in (sample.tensor_dtypes or {}).items()
        }
        metadata = dict(sample.metadata or {})
        manifest = metadata.get("vllm_pp_layer_manifest")
        if manifest is not None:
            # Replay writes one packed object, so a saved manifest would send
            # the trainer to fragments that no longer exist.
            for name in ("vllm_pp_layer_manifest", "vllm_pp_complete"):
                metadata.pop(name, None)
            try:
                return self.dataset.append(
                    split,
                    data_id=sample.data_id,
                    tensors=load_vllm_layer_fragments(
                        self.store, sample, manifest, dtypes, torch.device("cpu")
                    ),
                    packed_loss_mask=sample.packed_loss_mask,
                    metadata=metadata,
                    input_digest=input_digest,
                )
            finally:
                remove_vllm_layer_fragments(self.store, manifest)
        output = self.store.get(
            key=sample.mooncake_key,
            shapes=sample.tensor_shapes,
            dtypes=dtypes,
            device=torch.device("cpu"),
        )
        try:
            return self.dataset.append(
                split,
                data_id=sample.data_id,
                tensors=output.to_tensor_dict(),
                packed_loss_mask=sample.packed_loss_mask,
                metadata=metadata,
                input_digest=input_digest,
            )
        finally:
            self.store.remove_eagle3_tensors(
                sample.mooncake_key,
                has_last_hidden_states="last_hidden_states" in sample.tensor_shapes,
                has_target="target" in sample.tensor_shapes,
            )

    def counts(self) -> dict[str, int]:
        return {split: self.dataset.count(split) for split in ("train", "eval")}

    @_name_full_node
    def flush(self) -> None:
        self.dataset.flush()

    def close(self) -> None:
        try:
            self.dataset.close()
        finally:
            self.store.close()
