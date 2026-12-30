"""Queue consumer that saves inference outputs instead of training on them."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import ray
import torch

from torchspec.offline.dataset import OfflineDataset, tensors_to_save
from torchspec.offline.disk_budget import DiskFullError, NoRoomError
from torchspec.offline.segment_format import record_extent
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
    """Consume the normal training queues and persist their tensors.

    ``dataset_metadata`` is what the driver found in the dataset. Without it, the actor starts
    beside old data that an overwrite has yet to delete, and :meth:`open` comes later. ``layout``
    is then the segment layout of the new dataset, or None for ``pt`` storage.
    """

    node = None  # Address of the node, if it is one of several that save a capture.

    def __init__(
        self,
        output_dir,
        mooncake_config,
        dataset_metadata,
        input_digests=None,
        disk=None,
        node=None,
        layout=None,
    ) -> None:
        self.layout = layout
        self.node = node
        self.output_dir = output_dir
        self.disk = disk
        # Only for the methods that read a queue; callers of the others pass the digest.
        self.input_digests = input_digests
        self.dataset: OfflineDataset | None = None
        self.received: dict[str, Any] | None = None
        self.queues = {}
        # Why :meth:`save_if_room` refuses new samples, and the ids it held then.
        self.no_room: str | None = None
        self.held: set[str] = set()
        if dataset_metadata is not None:
            self.open(dataset_metadata)
        try:
            self.store = self._connect(mooncake_config)
        except BaseException:
            self._close_dataset()
            raise

    def open(self, dataset_metadata: dict[str, Any]) -> None:
        """Take the writer lock of the dataset that the driver created."""
        self.dataset = OfflineDataset(self.output_dir, disk=self.disk)
        self.dataset.open_writer()
        # The driver released the lock for this actor, so another capture may have come between.
        if self.dataset.metadata != dataset_metadata:
            self._close_dataset()
            raise RuntimeError(f"Another process replaced the offline dataset {self.output_dir}")

    def _close_dataset(self) -> None:
        if self.dataset is not None:
            self.dataset.close()

    def sees(self, name: str) -> bool:
        """Whether this process finds a file that the driver just created in the output path."""
        return (Path(self.output_dir).expanduser() / name).exists()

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
        return sum(self.save(split, *self._next_sample(split)) for _ in range(count))

    def _next_sample(self, split: str) -> tuple[TrainSample, str | None]:
        sample = self.queues[split].get()
        return sample, self.input_digests[split].get(str(sample.data_id))

    @_name_full_node
    def save(self, split: str, sample: TrainSample, input_digest: str | None) -> bool:
        """Save one sample and return whether it was newly written."""
        with self._fetch(split, sample, input_digest) as record:
            return self.dataset.append(**record)

    @_name_full_node
    def save_if_room(self, split: str, sample: TrainSample, input_digest: str | None) -> bool | str:
        """Like :meth:`save`, but if the disk limits leave no room, say why instead.

        The sample then stays in Mooncake for another saver. So do all later new samples,
        because one that still fits beside the last file could share its id with a refused one.
        """
        # Not per split: a sample whose id is in the other split must still reach append to fail.
        if self.no_room is not None and str(sample.data_id) not in self.held:
            return self.no_room
        try:
            with self._fetch(split, sample, input_digest, keep_on=NoRoomError) as record:
                return self.dataset.append(**record)
        except NoRoomError as exc:
            self.no_room = f"Node {self.node}: {exc}" if self.node is not None else str(exc)
            self.held = self.dataset.ids("train") | self.dataset.ids("eval")
            return self.no_room

    def receive(self, split: str, sample: TrainSample, input_digest: str | None) -> int:
        """Keep one sample in memory for :meth:`save_received`; return the space it takes in a segment.

        An overwrite deletes the old samples between the two calls.
        """
        with self._fetch(split, sample, input_digest) as record:
            tensors = tensors_to_save(str(sample.data_id), record["tensors"])
            # Mooncake reuses the buffer behind them after the sample is removed there.
            tensors = {name: tensor.clone() for name, tensor in tensors.items()}
            self.received = {**record, "tensors": tensors}
        if self.layout is None:
            return 0  # Nothing limits what pt storage writes.
        return record_extent(
            data_id=str(sample.data_id),
            split=split,
            tensors=tensors,
            packed_loss_mask=sample.packed_loss_mask,
            metadata=record["metadata"],
            alignment=self.layout["alignment"],
        )

    def receive_from_queue(self, split: str) -> int:
        """Like :meth:`receive`, for the next item in the queue."""
        return self.receive(split, *self._next_sample(split))

    @_name_full_node
    def save_received(self) -> bool:
        record, self.received = self.received, None
        return self.dataset.append(**record)

    @contextlib.contextmanager
    def _fetch(
        self,
        split: str,
        sample: TrainSample,
        input_digest: str | None,
        keep_on: type[BaseException] | tuple[()] = (),
    ) -> Iterator[dict[str, Any]]:
        """Read a sample from Mooncake as arguments for ``append``, and delete it there after.

        It stays in Mooncake if ``keep_on`` is raised.
        """
        if not sample.data_id:
            raise ValueError("Offline saving requires TrainSample.data_id")
        dtypes = {
            key: getattr(torch, value.replace("torch.", "")) if isinstance(value, str) else value
            for key, value in (sample.tensor_dtypes or {}).items()
        }
        metadata = dict(sample.metadata or {})
        record = {
            "split": split,
            "data_id": sample.data_id,
            "packed_loss_mask": sample.packed_loss_mask,
            "metadata": metadata,
            "input_digest": input_digest,
        }
        manifest = metadata.get("vllm_pp_layer_manifest")
        keep = False
        if manifest is not None:
            # Replay writes one packed object, so a saved manifest would send
            # the trainer to fragments that no longer exist.
            for name in ("vllm_pp_layer_manifest", "vllm_pp_complete"):
                metadata.pop(name, None)
            try:
                record["tensors"] = load_vllm_layer_fragments(
                    self.store, sample, manifest, dtypes, torch.device("cpu")
                )
                yield record
            except keep_on:
                keep = True
                raise
            finally:
                if not keep:
                    remove_vllm_layer_fragments(self.store, manifest)
            return
        output = self.store.get(
            key=sample.mooncake_key,
            shapes=sample.tensor_shapes,
            dtypes=dtypes,
            device=torch.device("cpu"),
        )
        try:
            record["tensors"] = output.to_tensor_dict()
            yield record
        except keep_on:
            keep = True
            raise
        finally:
            if not keep:
                self.store.remove_eagle3_tensors(
                    sample.mooncake_key,
                    has_last_hidden_states="last_hidden_states" in sample.tensor_shapes,
                    has_target="target" in sample.tensor_shapes,
                )

    def counts(self) -> dict[str, int]:
        if self.dataset is None:  # Nothing can be saved before the old data is deleted.
            return {"train": 0, "eval": 0}
        return {split: self.dataset.count(split) for split in ("train", "eval")}

    @_name_full_node
    def flush(self) -> None:
        self.dataset.flush()

    def close(self) -> None:
        try:
            self._close_dataset()
        finally:
            self.store.close()
