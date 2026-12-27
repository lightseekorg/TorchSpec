"""The ``vocab_mapping.pt`` of a capture for a draft model with a reduced vocabulary."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

from torchspec.offline.shards import SHARD_INDEX_FILE, SHARD_PLAN_FILE

VOCAB_MAPPING_FILE = "vocab_mapping.pt"


def save_vocab_mapping(
    root: str | os.PathLike[str], d2t: torch.Tensor, t2d: torch.Tensor, capture_id: str | None
) -> None:
    """Replace the mapping in ``root``. ``capture_id`` is None for a dataset without an id."""
    path = Path(root).expanduser() / VOCAB_MAPPING_FILE
    temporary = path.with_suffix(".pt.tmp")
    # In the same file as the mapping, so the two are always replaced together.
    torch.save({"d2t": d2t.cpu(), "t2d": t2d.cpu(), "capture_id": capture_id}, temporary)
    os.replace(temporary, path)


def load_vocab_mapping(root: str | os.PathLike[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``d2t`` and ``t2d``, unless they belong to another capture than the samples.

    With the wrong mapping, training would run without an error and learn the wrong tokens.
    """
    path = Path(root).expanduser() / VOCAB_MAPPING_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"Offline replay requires the vocabulary mapping produced during materialization: {path}"
        )
    mapping = torch.load(path, map_location="cpu", weights_only=True)
    named = mapping.get("capture_id")
    # None in a mapping from before it named its capture, so there is nothing to compare.
    if named is not None and not _belongs(path.parent, named):
        raise ValueError(
            f"{path} belongs to another capture than the samples there. Restore the file of this "
            "capture. If you do not have it, run this capture again with the same settings and "
            "without --overwrite: that writes the file again and keeps the samples."
        )
    return mapping["d2t"], mapping["t2d"]


def _belongs(root: Path, capture_id: str) -> bool:
    index = _read_json(root / SHARD_INDEX_FILE)
    if index is None:
        # A dataset without an id is from before mappings named their capture.
        dataset = _read_json(root / "dataset.json") or {}
        return dataset.get("id") == capture_id
    plan = _read_json(root / SHARD_PLAN_FILE)
    if plan is None:
        return True  # Nothing else names a sharded capture.
    # An index that was copied here can be newer than the plan.
    return plan.get("revision") == index.get("revision") and plan.get("capture_id") == capture_id


def _read_json(path: Path) -> dict[str, Any] | None:
    """Return None also for a damaged file, which other checks report."""
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    return content if isinstance(content, dict) else None
