"""The ``vocab_mapping.pt`` of a capture for a draft model with a reduced vocabulary."""

from __future__ import annotations

import json
import os
from pathlib import Path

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
    named = mapping.get("capture_id")  # None in a mapping from before captures had a name in it.
    is_sharded = (path.parent / SHARD_INDEX_FILE).exists()
    capture_id = _read_capture_id(path.parent, is_sharded)
    # Without a plan, nothing names a sharded capture. A single dataset without an id is from
    # before its mapping could name a capture, so a mapping that does is not its own.
    is_unknown = is_sharded and capture_id is None
    if named is not None and named != capture_id and not is_unknown:
        raise ValueError(
            f"{path} belongs to another capture than the samples there. Restore the file of this "
            "capture. If you do not have it, run this capture again with the same settings and "
            "without --overwrite: that writes the file again and keeps the samples."
        )
    return mapping["d2t"], mapping["t2d"]


def _read_capture_id(root: Path, is_sharded: bool) -> str | None:
    name, key = (SHARD_PLAN_FILE, "capture_id") if is_sharded else ("dataset.json", "id")
    try:
        content = json.loads((root / name).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):  # Other checks report a damaged file.
        return None
    return content.get(key) if isinstance(content, dict) else None
