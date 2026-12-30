"""Inference-engine adapter that replays materialized target tensors from disk."""

from __future__ import annotations

import dataclasses
import uuid
from typing import Any

import ray
import torch

from torchspec.inference.engine.base import InferenceEngine
from torchspec.offline.dataset import OfflineDataset, configure_offline_args
from torchspec.offline.shards import check_local_shard
from torchspec.ray.ray_actor import RayActor
from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore
from torchspec.transfer.mooncake.utils import check_mooncake_master_available
from torchspec.utils.logging import logger, setup_file_logging


class OfflineReplayEngine(InferenceEngine, RayActor):
    """Serve recorded target-model outputs through the normal Mooncake contract.

    The async inference manager treats this actor like any other inference
    engine. Instead of running a target model, ``generate`` looks records up by
    data ID, writes their tensors to Mooncake, and returns the same metadata as
    a live engine.
    """

    def __init__(self, args, rank: int, engine_group: int = 0, **_kwargs) -> None:
        self.args = args
        self.rank = rank
        self._mooncake_config = None
        self._mooncake_store: EagleMooncakeStore | None = None
        self._dataset: OfflineDataset | None = None
        self._data_path: str | None = None
        self._rows_by_id: dict[str, dict[str, Any]] = {}
        setup_file_logging("offline_replay", rank, group=engine_group)

    def init(self, mooncake_config=None, shard: dict[str, Any] | None = None) -> None:
        """Open the dataset. ``shard`` is the entry in the shard index that must be on this node."""
        if mooncake_config is None:
            raise ValueError("OfflineReplayEngine requires a Mooncake configuration")

        mooncake_config = dataclasses.replace(
            mooncake_config,
            local_hostname=self.get_node_ip(),
            enable_gpu_direct=False,
        )
        check_mooncake_master_available(
            mooncake_config.master_server_address,
            mooncake_config.metadata_server,
        )
        self._mooncake_config = mooncake_config
        # A shard with a directory of its own is not at the capture's path.
        self._data_path = (shard or {}).get("path", self.args.offline_data_path)
        self._dataset = OfflineDataset(
            self._data_path, checksum=getattr(self.args, "offline_checksum", False)
        )
        if shard is not None:
            check_local_shard(self._dataset, shard)
        configure_offline_args(self._dataset, self.args)
        rows = self._dataset.rows("train") + self._dataset.rows("eval")
        self._rows_by_id = {str(row["data_id"]): row for row in rows}
        if len(self._rows_by_id) != len(rows):
            raise ValueError("Offline dataset contains duplicate data IDs across splits")

        self._mooncake_store = EagleMooncakeStore(mooncake_config)
        self._mooncake_store.setup(device=torch.device("cpu"))
        logger.info(
            "OfflineReplayEngine rank %d initialized with %d records from %s",
            self.rank,
            len(rows),
            self._data_path,
        )

    def _replay_one(self, data_id: str) -> dict[str, Any]:
        if self._dataset is None or self._mooncake_store is None:
            raise RuntimeError("OfflineReplayEngine not initialized. Call init() first.")
        row = self._rows_by_id.get(str(data_id))
        if row is None:
            raise KeyError(f"Offline dataset has no record for data_id={data_id!r}")
        key = str(uuid.uuid4())
        size = self._dataset.direct_read_size(row)
        if size is not None and size <= self._mooncake_config.host_buffer_size:
            record, store_meta = self._mooncake_store.put_from_reader(
                key, size, lambda buffer: self._dataset.read_into(row, buffer)
            )
        else:
            record = self._dataset.load(row)
            store_meta = self._mooncake_store.put(
                key=key,
                hidden_states=record["hidden_states"],
                input_ids=record["input_ids"],
                last_hidden_states=record.get("last_hidden_states"),
                target=record.get("target"),
            )

        metadata = dict(record.get("metadata") or {})
        return {
            "mooncake_key": key,
            "tensor_shapes": store_meta["shapes"],
            "tensor_dtypes": store_meta["dtypes"],
            "packed_loss_mask": record.get("packed_loss_mask"),
            "metadata": metadata,
        }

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
        del (
            input_ids_ref,
            packed_loss_mask_list,
            formatted_prompts,
            return_last_hidden_states,
            return_logits,
            multimodal_inputs,
        )
        data_ids = data_id if isinstance(data_id, list) else [data_id]
        outputs = [self._replay_one(str(item)) for item in data_ids]
        self._mooncake_store.flush()
        return outputs

    def health_check(self, timeout: float = 5.0) -> bool:
        del timeout
        return self._dataset is not None and self._mooncake_store is not None

    def shutdown(self) -> None:
        if self._mooncake_store is not None:
            self._mooncake_store.close()
            self._mooncake_store = None
        self._dataset = None
        self._rows_by_id.clear()
        logger.info("OfflineReplayEngine rank %d shutdown complete", self.rank)

    def get_status(self) -> dict:
        return {
            "rank": self.rank,
            "initialized": self._dataset is not None,
            "records": len(self._rows_by_id),
            "data_path": self._data_path or getattr(self.args, "offline_data_path", None),
        }
