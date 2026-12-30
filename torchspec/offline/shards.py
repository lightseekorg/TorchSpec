"""Files that split one capture over the local disks of several nodes.

Every shard is in one directory of one node: a complete offline dataset plus ``shard.json``,
which names the shard. That is the capture's path unless the shard has a ``path`` of its own,
the same directory on every node, for example to put shards on several local disks. The node
that starts training has ``shards.json``, which lists every shard and every sample, and may hold
no samples itself::

    shard.json   {"version": 1, "shard_id": "shard-00", "digest": "<sha256>"}
    shards.json  {"version": 1 or 2, "revision": "...", "last_hidden_states_prenorm": bool,
                  "capture": {...},
                  "shards": [{"shard_id": "shard-00", "train": n, "eval": n, "digest": "...",
                              "max_sample_size": n, "checksum": "crc32" or "none",
                              "path": "/disk1/capture"}],
                  "rows": [{"split": "train", "data_id": "...", "seq_len": n,
                            "shard_id": "shard-00"}]}

Version 2 is for an index in which a shard has a ``path``, so older code refuses it instead of
looking for that shard in the wrong place. ``revision`` is new for every run that changes the
capture. ``max_sample_size`` is the stored size of the shard's largest sample in bytes. Rows are
in dataset order, before any shuffling. They also have ``input_digest`` when the dataset records
it.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torchspec.offline.dataset import OfflineDataset

SHARD_VERSION = 1
# shards.json: 1 if every shard is at the capture's path, else 2.
SHARD_INDEX_VERSIONS = (1, 2)
SHARD_FILE = "shard.json"
SHARD_INDEX_FILE = "shards.json"
# On every node from the start of a sharded capture, so an unfinished one can be told apart. It
# lists all shards, and has the revision that shards.json must have:
# {"revision": "...", "shards": [[shard_id, node_address], ...], ...}. A shard that is not at the
# capture's path is listed as [shard_id, node_address, directory].
SHARD_PLAN_FILE = "shard_plan.json"
_SPLITS = ("train", "eval")
# The part of dataset.json that all shards of a capture share.
_SETTINGS = ("last_hidden_states_prenorm", "capture")


@dataclass(frozen=True)
class ShardIndex:
    """Every sample of a sharded capture. Holds no tensors.

    ``metadata``, ``rows`` and ``max_sample_size`` match :class:`OfflineDataset`, so training
    can use either one the same way.
    """

    root: Path
    revision: str
    metadata: dict[str, Any]
    shards: list[dict[str, Any]]
    entries: list[dict[str, Any]]

    def rows(self, split: str) -> list[dict[str, Any]]:
        return [row for row in self.entries if row["split"] == split]

    def shards_with_samples(self) -> list[dict[str, Any]]:
        """The shards that replay needs; a node that captured nothing has an empty one."""
        return [shard for shard in self.shards if shard["train"] or shard["eval"]]

    def max_sample_size(self) -> int:
        """See :meth:`OfflineDataset.max_sample_size`; this is the largest over all shards."""
        return max(shard["max_sample_size"] for shard in self.shards)


def shard_digest(metadata: dict[str, Any], rows: Iterable[dict[str, Any]]) -> str:
    """Identify a shard by its samples and capture settings, whatever order the rows are in.

    It does not cover tensor bytes.
    """
    keys = sorted(
        (row["split"], str(row["data_id"]), int(row["seq_len"]), row.get("input_digest") or "")
        for row in rows
    )
    settings = {name: metadata.get(name) for name in _SETTINGS}
    return hashlib.sha256(json.dumps([settings, keys], sort_keys=True).encode()).hexdigest()


def write_shard(dataset: OfflineDataset, shard_id: str) -> dict[str, Any]:
    """Name a finished local dataset as one shard; return what :func:`write_shard_index` needs."""
    rows = [
        {
            name: row[name]
            for name in ("split", "data_id", "seq_len", "input_digest")
            if row.get(name) is not None
        }
        for split in _SPLITS
        for row in dataset.rows(split)
    ]
    digest = shard_digest(dataset.metadata, rows)
    _write_json(
        dataset.root / SHARD_FILE,
        {"version": SHARD_VERSION, "shard_id": shard_id, "digest": digest},
    )
    return {
        "shard_id": shard_id,
        "digest": digest,
        "max_sample_size": dataset.max_sample_size(),
        "checksum": dataset.metadata.get("segment", {}).get("checksum", "none"),
        "metadata": {name: dataset.metadata.get(name) for name in _SETTINGS},
        "rows": rows,
    }


def write_shard_index(
    root: str | os.PathLike[str],
    shards: list[dict[str, Any]],
    order: Iterable[str],
    *,
    revision: str,
) -> ShardIndex:
    """Write ``shards.json`` from the results of :func:`write_shard`.

    ``order`` lists data ids in dataset order. Saved samples it leaves out go last.
    ``revision`` must be the one in the plans of the shards.
    """
    if not shards:
        raise ValueError("A sharded capture needs at least one shard")
    settings = shards[0]["metadata"]
    for shard in shards:
        if shard["metadata"] != settings:
            raise ValueError(
                f"{shard['shard_id']} was captured with other settings than "
                f"{shards[0]['shard_id']}: {shard['metadata']} and {settings}"
            )
    position = {str(data_id): index for index, data_id in enumerate(order)}
    rows = [{**row, "shard_id": shard["shard_id"]} for shard in shards for row in shard["rows"]]
    unsaved = position.keys() - {row["data_id"] for row in rows}
    if unsaved:
        raise ValueError(f"No shard holds {len(unsaved)} samples, for example {min(unsaved)!r}")
    rows.sort(key=lambda row: position.get(row["data_id"], len(position)))
    payload = {
        "version": 2 if any("path" in shard for shard in shards) else 1,
        "revision": revision,
        **settings,
        "shards": [
            {
                "shard_id": shard["shard_id"],
                **{split: sum(r["split"] == split for r in shard["rows"]) for split in _SPLITS},
                "digest": shard["digest"],
                "max_sample_size": shard["max_sample_size"],
                "checksum": shard["checksum"],
                **({"path": shard["path"]} if "path" in shard else {}),
            }
            for shard in shards
        ],
        "rows": rows,
    }
    path = Path(root).expanduser().resolve() / SHARD_INDEX_FILE
    index = _parse_index(path, payload)  # An index that training would refuse is never written.
    path.parent.mkdir(parents=True, exist_ok=True)  # This node may hold no samples.
    _write_json(path, payload)
    return index


def load_shard_index(root: str | os.PathLike[str]) -> ShardIndex | None:
    """Read and validate ``shards.json``, or return None when the capture has none."""
    path = Path(root).expanduser().resolve() / SHARD_INDEX_FILE
    payload = _read_json(path)
    return None if payload is None else _parse_index(path, payload)


def open_training_dataset(
    root: str | os.PathLike[str], *, checksum: bool = False
) -> OfflineDataset | ShardIndex:
    """Open what training replays: the index of a sharded capture, or a single dataset."""
    index, shard = load_shard_index(root), read_shard(root)
    if index is not None:
        if shard is None and (index.root / "dataset.json").exists():
            raise ValueError(
                f"{root} has the {SHARD_INDEX_FILE} of a sharded capture, and also the samples of "
                f"another capture. Remove {SHARD_INDEX_FILE} to train on those samples. To train "
                "on the sharded capture, move them to another directory, and restore the "
                "vocab_mapping.pt of the sharded capture if the draft has a reduced vocabulary, "
                "because the other capture replaced it."
            )
        unchecked = [s["shard_id"] for s in index.shards_with_samples() if s["checksum"] == "none"]
        if checksum and unchecked:
            raise ValueError(
                f"{', '.join(unchecked)} of {root} was captured without checksums. Unset "
                "inference.offline.checksum, or capture again with it set and "
                "inference.offline.storage_backend=segment, using --overwrite or a new directory."
            )
        return index
    if shard is not None:
        raise ValueError(
            f"{root} holds only {shard['shard_id']} of a sharded capture, and has no "
            f"{SHARD_INDEX_FILE}. Start training on the node that has {SHARD_INDEX_FILE}."
        )
    if (Path(root).expanduser() / SHARD_PLAN_FILE).exists():
        raise ValueError(
            f"{root} holds part of a sharded capture that is not finished. Run the capture again "
            "to complete it."
        )
    return OfflineDataset(root, checksum=checksum)


def read_shard(root: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Read this node's ``shard.json``, or return None when it holds no shard."""
    path = Path(root).expanduser().resolve() / SHARD_FILE
    shard = _read_json(path)
    if shard is not None and shard.get("version") != SHARD_VERSION:
        raise ValueError(f"Unsupported shard version {shard.get('version')!r}: {path}")
    return shard


def inspect_shard(
    root: str | os.PathLike[str], empty_shards: dict[str, str] | None = None
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Return this node's ``shard.json`` and ``shard_plan.json``, each None if it is missing.

    The last value is what is wrong on this node, or None. ``empty_shards`` maps ids to digests:
    this checks the samples of only those shards, because replay workers check the others.
    """
    try:
        shard = read_shard(root)
        plan = _read_json(Path(root).expanduser().resolve() / SHARD_PLAN_FILE)
    except ValueError as exc:  # Not OSError: the path may be unrelated to training on this node.
        return None, None, f"{SHARD_FILE} or {SHARD_PLAN_FILE} is damaged: {exc}"
    problem = None
    if shard is not None and (empty_shards or {}).get(shard["shard_id"]) == shard["digest"]:
        try:
            if _samples_changed(OfflineDataset(root), shard):
                problem = f"samples were added to {shard['shard_id']} after the capture finished"
        except Exception as exc:  # Raised, it would look like a node that cannot answer.
            problem = f"{shard['shard_id']} cannot be read: {exc}"
    return shard, plan, problem


def inspect_shards(
    roots: list[str], empty_shards: dict[str, str] | None = None
) -> dict[str, tuple[dict[str, Any] | None, dict[str, Any] | None, str | None, str | None]]:
    """What :func:`inspect_shard` finds in each of ``roots`` on this node.

    The last value says why this node cannot read a root, or is None. One root that it cannot
    read, such as a directory of another node, does not hide the shards in the others.
    """
    found = {}
    for root in roots:
        try:
            found[root] = (*inspect_shard(root, empty_shards), None)
        except OSError as exc:
            found[root] = (None, None, None, str(exc))
    return found


def check_local_shard(dataset: OfflineDataset, expected: dict[str, Any]) -> None:
    """Refuse a local dataset that is not the shard ``expected`` from the index."""
    shard = read_shard(dataset.root)
    if shard is None:
        raise ValueError(f"{dataset.root} has no {SHARD_FILE}")
    if (shard["shard_id"], shard["digest"]) != (expected["shard_id"], expected["digest"]):
        raise ValueError(
            f"{dataset.root} holds {shard['shard_id']} of another capture than the one in "
            f"{SHARD_INDEX_FILE}, which expects {expected['shard_id']} here"
        )
    if _samples_changed(dataset, shard):
        raise ValueError(f"The samples in {dataset.root} changed after {SHARD_FILE} was written")


def _samples_changed(dataset: OfflineDataset, shard: dict[str, Any]) -> bool:
    rows = dataset.rows("train") + dataset.rows("eval")
    return shard_digest(dataset.metadata, rows) != shard["digest"]


def _parse_index(path: Path, payload: dict[str, Any]) -> ShardIndex:
    version = payload.get("version")
    if version not in SHARD_INDEX_VERSIONS:
        raise ValueError(f"Unsupported shard index version {version!r}: {path}")
    for shard in payload["shards"]:
        if "path" not in shard:
            continue
        if version < 2 or not isinstance(shard["path"], str):
            raise ValueError(f"Invalid path of {shard['shard_id']} in {path}")
        if not Path(shard["path"]).expanduser().is_absolute():
            raise ValueError(f"{shard['shard_id']} has a relative path in {path}")
    metadata = {name: payload[name] for name in _SETTINGS}
    by_shard: dict[str, list[dict[str, Any]]] = {s["shard_id"]: [] for s in payload["shards"]}
    if len(by_shard) != len(payload["shards"]):
        raise ValueError(f"Duplicate shard_id in {path}")
    seen = set()
    for row in payload["rows"]:
        if row["split"] not in _SPLITS:
            raise ValueError(f"Invalid split {row['split']!r} in {path}")
        if row["data_id"] in seen:
            raise ValueError(f"Duplicate data_id {row['data_id']!r} in {path}")
        if row["shard_id"] not in by_shard:
            raise ValueError(f"{row['data_id']!r} is in unknown shard {row['shard_id']!r}: {path}")
        seen.add(row["data_id"])
        by_shard[row["shard_id"]].append(row)
    for shard in payload["shards"]:
        rows = by_shard[shard["shard_id"]]
        counts = {split: sum(row["split"] == split for row in rows) for split in _SPLITS}
        if counts != {split: shard[split] for split in _SPLITS}:
            raise ValueError(f"Sample counts of {shard['shard_id']} do not match its rows: {path}")
        if shard["digest"] != shard_digest(metadata, rows):
            raise ValueError(f"Digest of {shard['shard_id']} does not match its rows: {path}")
    return ShardIndex(
        path.parent, payload["revision"], metadata, payload["shards"], payload["rows"]
    )


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(value, dict):  # A null would look like a missing file.
        raise ValueError(f"{path} does not hold a JSON object")
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Replace ``path`` in one step, so a reader never sees half a file."""
    # Not mkstemp, whose files only this user can read.
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
