"""The ``vocab_mapping.pt`` of a capture for a draft model with a reduced vocabulary."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import torch

from torchspec.offline.dataset import OfflineDataset
from torchspec.offline.shards import SHARD_PLAN_FILE, ShardIndex

VOCAB_MAPPING_FILE = "vocab_mapping.pt"


def save_vocab_mapping(
    root: str | os.PathLike[str], d2t: torch.Tensor, t2d: torch.Tensor, capture_id: str | None
) -> None:
    """Replace the mapping in ``root``. ``capture_id`` is None for a dataset without an id."""
    path = Path(root).expanduser() / VOCAB_MAPPING_FILE
    temporary = path.with_suffix(".pt.tmp")
    # In the same file as the mapping, so the two are always replaced together. Saved to a path,
    # torch writes it itself and a full disk raises a RuntimeError; Python's writes raise ENOSPC.
    data = io.BytesIO()
    torch.save({"d2t": d2t.cpu(), "t2d": t2d.cpu(), "capture_id": capture_id}, data)
    try:
        with open(temporary, "wb") as stream:
            stream.write(data.getbuffer())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)  # Gone after the replace; a partial one is not left.


def load_vocab_mapping(dataset: OfflineDataset | ShardIndex) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``d2t`` and ``t2d`` of an opened capture, unless they belong to another one.

    With the wrong mapping, training would run without an error and learn the wrong tokens.
    """
    path = dataset.root / VOCAB_MAPPING_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"Offline replay requires the vocabulary mapping produced during materialization: {path}"
        )
    mapping = torch.load(path, map_location="cpu", weights_only=True)
    named = mapping.get("capture_id")
    # None in a mapping from before it named its capture, so there is nothing to compare.
    if named is not None and not _belongs(dataset, named):
        raise ValueError(
            f"{path} belongs to another capture than the samples there. Restore the file of this "
            "capture. If you do not have it, run this capture again with the same settings and "
            "without --overwrite: that writes the file again and keeps the samples."
        )
    return mapping["d2t"], mapping["t2d"]


def _belongs(dataset: OfflineDataset | ShardIndex, capture_id: str) -> bool:
    if not isinstance(dataset, ShardIndex):
        # A dataset without an id is from before mappings named their capture.
        return dataset.metadata.get("id") == capture_id
    try:
        plan = json.loads((dataset.root / SHARD_PLAN_FILE).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):  # Other checks report a damaged file.
        return True  # Nothing else names a sharded capture.
    if not isinstance(plan, dict):
        return True  # Damaged as well.
    # An index that was copied here can be newer than the plan.
    return (plan.get("revision"), plan.get("capture_id")) == (dataset.revision, capture_id)
