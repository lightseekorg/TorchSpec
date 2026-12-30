"""Write one capture across the local disks of several Ray nodes.

A shard is a normal offline dataset in one directory of one node, its home. Every storage node
gets one shard in each of the capture's shard directories, which are the same on all nodes: the
output path unless ``inference.offline.shard_dirs`` names others, such as one per local disk.
:mod:`torchspec.offline.shards` defines the files that a complete capture ends with. While a
capture is running or stopped, ``shard_plan.json`` names all of its shards, so a resumed capture
notices when one is gone. It is in every home and at the output path on the driver's node, which
gets the index and may have no shard. It stays after the capture is published.

A shard directory belongs to one capture: its plan names the capture's output path. A capture
only looks for its shards at the output path and in the shard directories it lists, so a resume
lists every directory that already holds one of its shards, and may add others. A directory of
another capture is refused, and so is one with other files: an overwrite deletes everything in
the directories of the capture.
"""

from __future__ import annotations

import errno
import json
import os
import re
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from torchspec.offline.dataset import (
    OfflineDataset,
    create_new_dataset,
    new_segment_layout,
    recorded_engine,
)
from torchspec.offline.disk_budget import DiskFullError
from torchspec.offline.saving_actor import OfflineSavingActor
from torchspec.offline.segment_store import (
    JOURNAL_FILE,
    SEGMENTS_DIR,
    OldDataset,
    not_locked_by_others,
    segment_layout,
)
from torchspec.offline.shards import (
    SHARD_FILE,
    SHARD_INDEX_FILE,
    SHARD_PLAN_FILE,
    SHARD_VERSION,
    read_shard,
    shard_digest,
    write_shard,
    write_shard_index,
)
from torchspec.ray.ray_actor import try_on_nodes
from torchspec.utils.env import get_torchspec_env_vars
from torchspec.utils.logging import logger
from torchspec.utils.misc import get_current_node_ip
from torchspec.utils.types import ENGINE_NODES

# A node id and a directory on that node.
Home = tuple[str, str]


def _root(output_dir: str) -> Path:
    return Path(output_dir).expanduser().resolve()


# The functions below run on the node that holds the shard.


def _is_shard(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and value.get("version") == SHARD_VERSION
        and isinstance(value.get("shard_id"), str)
        and isinstance(value.get("digest"), str)
    )


def _is_shard_entry(value: Any) -> bool:
    """Whether this names a shard as plans do.

    That is a shard id, the address of its node and its directory. The directory is left out
    when it is the output path, as in plans from before shards could be elsewhere.
    """
    return (
        isinstance(value, list)
        and len(value) in (2, 3)
        and all(isinstance(text, str) for text in value)
    )


def _is_plan(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("capture_id"), str)
        and isinstance(value.get("revision"), str)
        and isinstance(value.get("shard_id", 0), str | None)  # A driver may have no shard.
        and isinstance(value.get("shards"), list)
        and all(_is_shard_entry(entry) for entry in value["shards"])
        # The output path of the capture. Plans from before shard directories have none: their
        # shards were all at the output path, the directory of the plan, so they name only an
        # id and an address. Any other plan without it is damaged.
        and (
            isinstance(value["output"], str) and value["output"] != ""
            if "output" in value
            else all(len(entry) == 2 for entry in value["shards"])
        )
    )


def _read_shard_files(root: Path) -> dict[str, Any]:
    """Read what the two files say about the shard on this node.

    A resume needs both to be right, so ``damage`` says anything that is wrong with them. An
    overwrite only wants to know which shards exist, so ``shard_id`` and ``listed`` are filled as
    far as possible, also from damaged files. ``identified`` is False if ``shard_id`` is unknown.
    """
    files, damage = {}, []
    for name, is_valid in ((SHARD_FILE, _is_shard), (SHARD_PLAN_FILE, _is_plan)):
        try:
            files[name] = json.loads((root / name).read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except ValueError as exc:
            files[name] = None
            damage.append(f"{name} is damaged: {exc}")
            continue
        if not is_valid(files[name]):
            damage.append(f"{name} is damaged or of another version")
    shard, plan = (
        value if isinstance(value, dict) else {}
        for value in (files.get(SHARD_FILE), files.get(SHARD_PLAN_FILE))
    )
    if len(files) == 2 and not damage and shard["shard_id"] != plan["shard_id"]:
        damage.append(f"{SHARD_FILE} and {SHARD_PLAN_FILE} name different shards")
    # The plan first: it is written before the shard and stays with it. A damaged file only counts
    # if neither is intact.
    intact = [value for value, ok in ((plan, _is_plan(plan)), (shard, _is_shard(shard))) if ok]
    ids = [value["shard_id"] for value in intact or (plan, shard) if "shard_id" in value]
    ids = [shard_id for shard_id in ids if isinstance(shard_id, str | None)]
    listed = plan.get("shards")
    owner = plan.get("output")
    return {
        "plan": plan if _is_plan(plan) else None,
        "owner": owner if isinstance(owner, str) and owner else None,  # "" names no capture.
        "damage": "; ".join(damage),
        "holds_shard": bool(files),
        "identified": bool(ids),
        "shard_id": next(filter(None, ids), None),
        "listed": [e for e in listed if _is_shard_entry(e)] if isinstance(listed, list) else [],
    }


def _inspect_all(directories: list[str], output_dir: str) -> dict[str, dict[str, Any]]:
    """What :func:`_inspect` finds in each of ``directories`` on this node.

    ``is_ours`` says whether the plan there names ``output_dir``, with ``~`` expanded on this
    node. Links are not followed: one can point elsewhere later. A directory that this node
    cannot read has only ``error``, so it does not hide the others.
    """
    found = {}
    for directory in directories:
        try:
            state = _inspect(directory)
            # Plans from before shard directories are at their capture's output path.
            owner = Path(state["owner"] or directory).expanduser()
            state["is_ours"] = owner == Path(output_dir).expanduser()
            found[directory] = state
        except (OSError, RuntimeError) as exc:  # RuntimeError: a link loop, or an unknown ~user.
            found[directory] = {"error": str(exc), "address": get_current_node_ip()}
    return found


def _is_leftover(path: Path) -> bool:
    """Whether ``path`` is all that a cleared dataset, or a stopped check, can leave behind."""
    if path.is_symlink() or not path.is_file():
        return False  # A stopped run leaves only files of its own.
    if path.name == JOURNAL_FILE:
        return path.stat().st_size == 0  # An overwrite keeps the journal.
    return bool(_PROBE_NAME.fullmatch(path.name)) or path.name == f"{SHARD_PLAN_FILE}.tmp"


# The probes of _check_local_paths: a token, and the node and number of the home.
_PROBE_NAME = re.compile(r"\.probe-[0-9a-f]{32}\..+")


def _inspect(output_dir: str) -> dict[str, Any]:
    root = _root(output_dir)
    journal = root / JOURNAL_FILE
    return {
        **_read_shard_files(root),
        "address": get_current_node_ip(),
        "has_dataset": (root / "dataset.json").exists(),
        "has_index": (root / SHARD_INDEX_FILE).exists(),
        # An overwrite leaves an empty journal behind.
        "has_samples": (root / "manifest.jsonl").exists()
        or (journal.exists() and journal.stat().st_size > 0),
        "is_empty": not root.is_dir() or all(_is_leftover(path) for path in root.iterdir()),
    }


def _open_shard(
    output_dir: str, options: dict[str, Any], is_new: bool, is_locked: bool
) -> dict[str, Any]:
    """Create the dataset of a new shard, or check that an existing one fits this capture.

    ``is_locked`` says that this capture has the writer lock already, for an overwrite.
    """
    if is_new:
        create_new_dataset(output_dir, options, is_locked=is_locked)
        dataset = OfflineDataset(output_dir)
    else:
        dataset = OfflineDataset(output_dir, create=True, **options)
    try:
        rows = [row for split in ("train", "eval") for row in dataset.rows(split)]
        saved = [(row["split"], row["data_id"], row["seq_len"]) for row in rows]
        published = read_shard(dataset.root)
        return {
            "metadata": dataset.metadata,
            "saved": saved,
            "changed": published is not None
            and published["digest"] != shard_digest(dataset.metadata, rows),
        }
    finally:
        dataset.close()


def _check_shard_inputs(
    output_dir: str, digests: dict[str, dict], allow_changed: bool, max_seq_length: int | None
) -> int:
    return OfflineDataset(output_dir).check_inputs(
        digests, allow_changed=allow_changed, max_seq_length=max_seq_length
    )


# Room for the plan and dataset files that every home gets, also one without new samples.
PROBE_BYTES = 1 << 20


def _write_probe(output_dir: str, token: str, shard_id: str, size: int) -> str | None:
    """Write a probe file of ``size`` bytes; say why the disk can not hold it, or return None."""
    root = _root(output_dir)
    path = root / f".{token}.{shard_id}"
    try:
        root.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            chunk = 1 << 20  # Not all at once: the index can be large.
            for start in range(0, size, chunk):
                stream.write(bytes(min(chunk, size - start)))
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as exc:
        if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
            raise
        path.unlink(missing_ok=True)
        return f"{exc.strerror}, so the disk can not hold the small files of the capture either."
    return None


def _resolved(directories: list[str]) -> list[str]:
    return [str(_root(directory)) for directory in directories]


def _count_probes(output_dir: str, token: str) -> int:
    return len(list(_root(output_dir).glob(f".{token}.*")))


def _remove_probe(output_dir: str, token: str, shard_id: str) -> None:
    (_root(output_dir) / f".{token}.{shard_id}").unlink(missing_ok=True)


def _disk_problem(
    output_dir: str, options: dict[str, Any], overwrite: bool, new_bytes: int
) -> str | None:
    """Say why this node has no room for new samples, or return None.

    ``new_bytes`` is the size of the next sample if that is known.
    """
    if options["storage"] != "segment":
        return None  # As for a capture on one node, only segment storage has limits.
    root, disk = _root(output_dir), options["disk"]
    segment_bytes = segment_layout(checksum=options["checksum"])["segment_bytes"]
    new_bytes = max(new_bytes, segment_bytes)
    try:
        if overwrite and root.exists():
            disk.check_overwrite(root, new_bytes)
        else:
            directory = root / SEGMENTS_DIR
            while not directory.exists():  # A new shard has no directory yet.
                directory = directory.parent
            disk.check(directory, new_bytes)
    except DiskFullError as exc:
        return str(exc)
    return None


def _withdraw(output_dir: str) -> None:
    root = _root(output_dir)
    (root / SHARD_INDEX_FILE).unlink(missing_ok=True)
    (root / SHARD_PLAN_FILE).unlink(missing_ok=True)


def _write_plan(output_dir: str, plan: dict[str, Any], is_locked: bool) -> None:
    """Record the shards of a capture that is not complete, which also unpublishes it."""
    root = _root(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    with not_locked_by_others(root, is_locked=is_locked):
        # Written first, so a disk that can not hold it keeps the published files.
        temporary = root / f"{SHARD_PLAN_FILE}.tmp"
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(plan, stream)
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        (root / SHARD_INDEX_FILE).unlink(missing_ok=True)
        (root / SHARD_FILE).unlink(missing_ok=True)
        os.replace(temporary, root / SHARD_PLAN_FILE)


def _plan_revision(output_dir: str) -> str | None:
    plan = _read_shard_files(_root(output_dir))["plan"]
    return plan and plan["revision"]


def _publish_shard(output_dir: str, shard_id: str) -> dict[str, Any]:
    # Opened again, so only what is really on the disk is published.
    with _no_room_for(SHARD_FILE, output_dir):
        return write_shard(OfflineDataset(output_dir), shard_id)


class NotPublishedError(DiskFullError):
    """Every sample is saved, but a file that publishes the capture does not fit."""


@contextmanager
def _no_room_for(name: str, output_dir: str) -> Iterator[None]:
    """Report a full disk while writing ``name`` after every sample is saved."""
    try:
        yield
    except OSError as exc:
        if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
            raise
        raise NotPublishedError(
            f"Node {get_current_node_ip()} has no room for {name} in {output_dir}: {exc.strerror}."
        ) from exc


@ray.remote
class _ShardLock:
    """Keeps the old data on one node locked, so that nothing is deleted before all nodes are."""

    def __init__(self, output_dir: str) -> None:
        self.root = _root(output_dir)
        self.old: OldDataset | None = None

    def acquire(self) -> str | None:
        """Take the lock, or say why that is not possible."""
        try:
            self.old = OldDataset(self.root)  # The capture checks the disks of storage nodes.
        except RuntimeError as exc:
            return str(exc)
        return None

    def check(self) -> str | None:
        """Say why the data must not be deleted, or return None."""
        try:
            self.old.check()
        except RuntimeError as exc:
            return str(exc)
        return None

    def clear(self) -> None:
        # The plan last: it says which capture the directory belongs to, also if this stops.
        self.old.clear(last=(SHARD_PLAN_FILE,))

    def check_empty(self) -> str | None:
        """Say why the new shard must not be created, or return None."""
        try:
            self.old.check_empty()
        except RuntimeError as exc:
            return str(exc)
        return None

    def release(self) -> None:
        if self.old is not None:
            self.old.close()


def _on_node(node_id: str) -> dict[str, Any]:
    # No CPU request: a head node often offers none, and the call would then wait forever.
    strategy = NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
    return {"num_cpus": 0, "scheduling_strategy": strategy}


def _run_on_homes(function: Callable, calls: dict[Home, tuple]) -> dict[Home, Any]:
    """Run ``function`` once for every home in ``calls``, on its node, with its arguments."""
    refs = [
        ray.remote(function).options(**_on_node(home[0])).remote(*arguments)
        for home, arguments in calls.items()
    ]
    return dict(zip(calls, ray.get(refs), strict=True))


def _refuse_nested(
    directories: list[str], resolved: list[str] | None = None, node: str | None = None
) -> None:
    """Refuse a directory of the capture inside another: deleting one would delete the other.

    ``resolved`` are the directories as ``node`` resolves them, through its links. The output
    path may be one of the shard directories.
    """
    paths = [Path(path) for path in resolved or [str(Path(d).expanduser()) for d in directories]]
    for path, directory in zip(paths, directories, strict=True):
        for other, name in zip(paths, directories, strict=True):
            if other != path and path.is_relative_to(other):
                where = f" on node {node}" if node else ""
                raise ValueError(
                    f"{directory} is inside {name}{where}. The output path and every shard "
                    "directory need a place of their own."
                )


class MissingShardError(ValueError):
    """A node that holds part of the capture is gone, or has not joined yet."""


class ShardedCapture:
    """The shards of one capture, seen from the driver.

    New samples go to ``storage_nodes``, one shard in each of ``shard_dirs`` on every one of
    them. They may be left out to look at a capture that needs none. ``options`` are the
    :class:`OfflineDataset` settings of this run. Nothing is written before :meth:`begin`, so a
    refused resume leaves every node as it was.

    With ``overwrite``, :meth:`begin` only locks the old data, and :meth:`replace_old` deletes it
    once the first new sample is there. :meth:`close` releases the locks.
    """

    def __init__(
        self,
        output_dir: str,
        *,
        storage_nodes: Iterable[str] = (),
        shard_dirs: Iterable[str] | None = None,
        overwrite: bool = False,
        **options: Any,
    ) -> None:
        # As written, but without a trailing "/": homes and plans compare directories as strings.
        output_dir = str(Path(output_dir))
        self.shard_dirs = list(dict.fromkeys(str(Path(d)) for d in shard_dirs or [output_dir]))
        for kind, directory in [("output path", output_dir)] + [
            ("shard directory", directory) for directory in self.shard_dirs
        ]:
            if not Path(directory).expanduser().is_absolute():
                raise ValueError(
                    f"A sharded capture needs an absolute {kind}, not {directory!r}: every node "
                    "would resolve a relative one against another directory"
                )
        _refuse_nested([output_dir, *self.shard_dirs])
        self.output_dir = self.root = output_dir
        self.overwrite = overwrite  # Whether old data is still to be deleted.
        self.deleting = self.cleared = False
        self.locks: dict[Home, Any] = {}  # home -> its _ShardLock, until an overwrite is done
        self.options = options
        self.driver = ray.get_runtime_context().get_node_id()
        self.home = (self.driver, output_dir)  # Where the index goes.
        self.addresses = {
            node["NodeID"]: node["NodeManagerAddress"] for node in ray.nodes() if node["Alive"]
        }
        self.storage_nodes = sorted(
            set(storage_nodes), key=lambda node: (node != self.driver, self.addresses[node])
        )
        self.storage_homes = self._in_order(
            (node, directory) for node in self.storage_nodes for directory in self.shard_dirs
        )
        self.capture_id = uuid.uuid4().hex
        self.shard_ids: dict[Home, str] = {}  # home -> shard id
        self.revision = uuid.uuid4().hex  # A new one for every run that changes the capture.
        self.plans_complete = False  # Whether every plan on disk is from the same finished update.
        self.metadata: dict[Home, dict[str, Any]] = {}  # home -> its dataset.json
        # data id -> home, for every sample that is saved or on its way to a saver.
        self.owners: dict[str, Home] = {}
        self.saved: dict[str, set[str]] = {"train": set(), "eval": set()}
        # Tokens stand in for bytes: with one model and one set of layers they are proportional.
        self.tokens: Counter[Home] = Counter()
        # Storage home -> why it had no room for new samples when the disks were last checked.
        self.no_room: dict[Home, str] = {}

        found = self._own(self._inspect([output_dir, *self.shard_dirs]))
        self.plans = {home: state["plan"] for home, state in found.items() if state["plan"]}
        # Also homes whose plan is damaged, or was already deleted by an interrupted overwrite.
        self.holders = [home for home, state in found.items() if state["holds_shard"]]
        # An overwrite deletes their samples first, so they need no room before that. A home with
        # only a plan and an index frees a few KiB, which a full disk may not let anyone use.
        self.old_data = {
            home for home, state in found.items() if state["has_dataset"] or state["has_samples"]
        }
        # A stopped update can leave some homes with an older plan, so use all of them.
        planned = {
            entry[0]: self._entry_home(entry)
            for state in found.values()
            for entry in state["listed"]
        }
        present = {state["shard_id"] for state in found.values()}
        listed = {output_dir, *self.shard_dirs}
        # Shards in directories that this run does not list, by name: links are not followed.
        unlisted = {shard: home for shard, home in sorted(planned.items()) if home[1] not in listed}
        kept = self._still_there(unlisted)
        if kept or self.unsure:
            texts = []
            if kept:
                advice = (
                    # Only an overwrite gives up the old samples, so only then may a directory go.
                    " To stop using one, delete it on those nodes first." if overwrite else ""
                )
                texts.append(
                    f"The capture at {output_dir} also has {self._name_shards(kept)}. List every "
                    "directory that holds its shards in inference.offline.shard_dirs, as the run "
                    f"that made them named it ({', '.join(dict.fromkeys(d for _a, d in kept.values()))}"
                    f"), and any new ones, also with --overwrite.{advice}"
                )
            if self.unsure:
                # Perhaps another capture's: nothing here may say to delete it.
                texts.append(
                    f"Its plans also name {self._name_shards(self.unsure)}, but that directory "
                    "cannot be read or holds a damaged shard_plan.json, so nothing shows whose "
                    "shard it holds. Check it, restore the file, or list the directory."
                )
            raise ValueError(" ".join(texts))
        # A shard whose directory this run looked into and found without it was deleted.
        gone = {
            shard: home
            for shard, home in sorted(planned.items())
            if shard not in present
            and not (overwrite and shard in unlisted and shard not in self.unseen)
        }
        if overwrite:
            # If neither file of a home names its shard, only its place can tell which one it is.
            cleared = {
                (self.addresses[node], directory)
                for node, directory in self.holders
                if not found[node, directory]["identified"]
            }
            gone = {shard: home for shard, home in gone.items() if home not in cleared}
            if gone:
                damaged = [
                    text
                    for address in dict.fromkeys(address for address, _directory in gone.values())
                    for text in self.passed_over.get(address, [])
                ]
                logger.warning(
                    "Cannot delete %s. Delete %s there yourself, before that node takes part "
                    "again. %s",
                    self._name_shards(gone),
                    ", ".join(sorted({directory for _address, directory in gone.values()})),
                    " ".join(damaged),
                )
            return
        # Damaged files are named below. Without any, the index is all that is left.
        for home in self._in_order(home for home, state in found.items() if state["has_index"]):
            if not found[home]["holds_shard"]:
                raise ValueError(
                    f"{home[1]} on node {self.addresses[home[0]]} holds {SHARD_INDEX_FILE} but "
                    f"no {SHARD_PLAN_FILE}, so nothing says where all shards of the capture are. "
                    "Restore the file, capture to a new path, or start over with --overwrite."
                )
        self._find_shards(found, len(planned), gone)
        self._open([home for home in self.shard_ids if found[home]["has_dataset"]])

    def _inspect(
        self, directories: list[str], nodes: list[str] | None = None
    ) -> dict[Home, dict[str, Any]]:
        """Look into ``directories`` on every node, or on ``nodes``.

        Any node can hold a shard of an earlier run. One that has nothing to do with this
        capture may be unable to answer, or to read one of them.
        """
        found: dict[Home, dict[str, Any]] = {}
        directories = list(dict.fromkeys(directories))
        answers, errors = try_on_nodes(
            _inspect_all, nodes or self.addresses, directories, self.output_dir
        )
        if nodes is None:
            self.reachable: list[str] = list(answers)
        # A node that does not answer fails if it takes part; one directory, if the node uses it.
        problems = [(node, ", ".join(directories), error, True) for node, error in errors.items()]
        used = {self.home, *self.storage_homes}
        for node, states in answers.items():
            for directory, state in states.items():
                self.addresses[node] = state["address"]
                if "error" in state:
                    problems.append((node, directory, state["error"], (node, directory) in used))
                else:
                    found[node, directory] = state
        for node, where, error, is_used in problems:
            if is_used and (node == self.driver or node in self.storage_nodes):
                raise RuntimeError(
                    f"Node {self.addresses[node]} cannot take part in the capture: {error}"
                )
            logger.warning(
                "Could not look for a shard in %s on node %s: %s",
                where,
                self.addresses[node],
                error,
            )
        return found

    def _own(self, found: dict[Home, dict[str, Any]]) -> dict[Home, dict[str, Any]]:
        """Keep the homes that belong to this capture; refuse one it needs that does not.

        A home belongs to the capture whose output path its plan names. A storage home that
        holds no capture must be empty, because an overwrite deletes everything in it.
        """
        used = {self.home, *self.storage_homes}
        own = {}
        # Damaged files on nodes that this run does not use: they may be a shard that is gone.
        self.passed_over: dict[str, list[str]] = {}
        for home in self._in_order(found):
            state, (node, directory) = found[home], home
            where = f"{directory} on node {self.addresses[node]}"
            # Plans from before shard directories are at their capture's output path.
            owner = state["owner"] or directory
            if state["owner"] is None and directory != self.output_dir and state["damage"]:
                if home in used:
                    raise ValueError(
                        # It may hold the only copy of its samples, so nothing says to delete it.
                        f"{where} holds a shard that cannot be used: {state['damage']}. Restore "
                        "the file to keep its samples, or list another shard directory."
                    )
                self.passed_over.setdefault(self.addresses[node], []).append(
                    f"{where} holds damaged files: {state['damage']}."
                )
                continue
            if state["holds_shard"] and not state["is_ours"]:
                if home in used:
                    moved = (
                        # Through a link, both paths may be one directory: deleting loses it.
                        " This path may be a link to that one: give the path that its plans "
                        "name. If that capture was moved here, move it back to resume it."
                        if directory == self.output_dir
                        else ""
                    )
                    raise ValueError(
                        f"{where} holds a shard of the capture at {owner}. A directory holds "
                        "the shards of one capture only, also with --overwrite: list other "
                        f"shard directories, or capture to that path.{moved}"
                    )
                continue  # A node that this capture does not use.
            if home in used and directory != self.output_dir:
                if not state["holds_shard"] and not state["is_empty"]:
                    raise ValueError(
                        f"{where} is not empty and holds no shard of this capture. A shard "
                        "directory must be empty or hold this capture's shards, because "
                        "--overwrite deletes everything in it."
                    )
            own[home] = state
        return own

    def _still_there(self, unlisted: dict[str, tuple[str, str]]) -> dict[str, tuple[str, str]]:
        """The shards of ``unlisted`` that their directories still hold, on nodes that answer.

        A directory that its node cannot read counts as one that still holds its shard: nothing
        shows that it does not, or where it is. Records in ``self.unseen`` the shards whose node
        did not answer at all, so it does not take part in this run either.
        """
        nodes = {self.addresses[node]: node for node in self.reachable}
        wanted = {
            shard: (nodes[address], directory)
            for shard, (address, directory) in unlisted.items()
            if address in nodes
        }
        self.unseen = set(unlisted) - set(wanted)
        self.unsure: dict[str, tuple[str, str]] = {}  # Directories that show nothing either way.
        if not wanted:
            return {}
        # One call for all of them; only nodes that answered before are asked.
        found = self._inspect(
            [directory for _node, directory in wanted.values()],
            nodes=list(dict.fromkeys(node for node, _directory in wanted.values())),
        )
        kept = {}
        for shard, home in wanted.items():
            state = found.get(home)
            if state is not None and state["holds_shard"] and state["plan"] and state["is_ours"]:
                kept[shard] = unlisted[shard]
            # Only an intact plan of another capture shows that a directory is not ours.
            elif state is None or (state["holds_shard"] and not state["plan"]):
                self.unsure[shard] = unlisted[shard]
        return kept

    def _entry_home(self, entry: list[str]) -> tuple[str, str]:
        """The node address and the directory of a shard that a plan lists."""
        return entry[1], str(Path(entry[2])) if len(entry) == 3 else self.output_dir

    def _where(self, home: Home) -> str:
        """``home`` as messages name it: the node, and the directory unless it is the output path."""
        return self._place(self.addresses[home[0]], home[1])

    def _place(self, address: str, directory: str) -> str:
        return address if directory == self.output_dir else f"{address} ({directory})"

    def _name_shards(self, homes: dict[str, tuple[str, str]]) -> str:
        """Name shards from a map of their ids to their node addresses and directories."""
        return ", ".join(
            f"{shard} on node {self._place(address, directory)}"
            for shard, (address, directory) in homes.items()
        )

    def _in_order(self, homes: Iterable[Home]) -> list[Home]:
        """The driver's node first and then by address; on a node, in the order of shard_dirs."""
        position = {directory: index for index, directory in enumerate(self.shard_dirs)}
        return sorted(
            set(homes),
            key=lambda home: (
                home[0] != self.driver,
                self.addresses[home[0]],
                position.get(home[1], len(position)),
                home[1],
            ),
        )

    def _find_shards(self, found: dict[Home, dict[str, Any]], planned: int, gone: dict) -> None:
        for home in self.holders:
            if found[home]["damage"] or home not in self.plans:
                damage = found[home]["damage"] or f"{SHARD_FILE} is there without {SHARD_PLAN_FILE}"
                raise ValueError(
                    f"{home[1]} on node {self.addresses[home[0]]} holds a shard that cannot "
                    f"be used: {damage}. Restore the file, capture to a new path, or start over "
                    "with --overwrite."
                )
        for home in self._in_order({self.home, *self.storage_homes, *self.plans}):
            state = found[home]
            if state["has_samples"] and not state["has_dataset"]:
                raise ValueError(
                    f"{home[1]} on node {state['address']} holds samples but no "
                    "dataset.json, so nothing says how they were captured. Restore that file, "
                    "capture to a new path, or start over with --overwrite."
                )
            if state["has_dataset"] and home not in self.plans:
                raise ValueError(
                    f"{home[1]} on node {state['address']} holds a dataset that is not "
                    "part of a sharded capture. Capture to a new path, or replace it with "
                    "--overwrite."
                )
        if not self.plans:
            return
        if len({plan["capture_id"] for plan in self.plans.values()}) > 1:
            shards = ", ".join(self._where(home) for home in self.plans)
            raise ValueError(
                f"{self.output_dir} holds shards of different captures on nodes {shards}. Delete "
                "the ones that do not belong, or replace all of them with --overwrite."
            )
        self.capture_id = next(iter(self.plans.values()))["capture_id"]
        for home in self._in_order(self.plans):
            shard_id = self.plans[home]["shard_id"]
            if shard_id is None:
                continue  # The driver's node of an earlier run.
            if shard_id in self.shard_ids.values():
                raise self._shared_path_error()
            self.shard_ids[home] = shard_id
        if gone:
            damaged = [
                text
                for address in dict.fromkeys(address for address, _directory in gone.values())
                for text in self.passed_over.get(address, [])
            ]
            raise MissingShardError(
                f"The capture at {self.output_dir} cannot resume without "
                f"{self._name_shards(gone)}. Bring back the node with its data, capture to a new "
                f"path, or start over with --overwrite. {' '.join(damaged)}".rstrip()
            )
        revisions = {plan["revision"] for plan in self.plans.values()}
        self.plans_complete = (
            self.plans.keys() == {self.home, *self.shard_ids}
            and len(revisions) == 1
            and all(len(plan["shards"]) == planned for plan in self.plans.values())
        )

    def _shared_path_error(self) -> ValueError:
        paths = ", ".join(dict.fromkeys([self.output_dir, *self.shard_dirs]))
        advice = (
            # Only this node stores, with shard_dirs alone or one listed node.
            "List directories on this node's own disks."
            if self.storage_nodes == [self.driver]
            else "For shared storage, unset inference.offline.shard_across_nodes and the storage "
            "nodes."
        )
        return ValueError(
            f"Several nodes see the same files at {paths}, or two shard directories are the "
            "same. A sharded capture needs a path on each node's own disk, and a directory of "
            f"its own for each shard. {advice}"
        )

    def _open(self, homes: list[Home], *, is_new: bool = False) -> None:
        calls = {home: (home[1], self.options, is_new, bool(self.locks)) for home in homes}
        for home, shard in _run_on_homes(_open_shard, calls).items():
            self.metadata[home] = shard["metadata"]
            if shard["changed"]:
                # Not refused, because a new capture.target_model_path also changes the digest.
                logger.warning(
                    "The settings or the list of samples in %s on node %s changed after the "
                    "capture was published. A lost sample is captured again only if this run's "
                    "data has it.",
                    home[1],
                    self.addresses[home[0]],
                )
            for split, data_id, seq_len in shard["saved"]:
                if data_id in self.owners:
                    raise ValueError(
                        f"Sample {data_id!r} is saved on nodes "
                        f"{self._where(self.owners[data_id])} and {self._where(home)}"
                    )
                self.owners[data_id] = home
                self.saved[split].add(data_id)
                self.tokens[home] += seq_len

    def engines(self) -> set[str | None]:
        return {recorded_engine(metadata) for metadata in self.metadata.values()}

    def check_inputs(
        self,
        digests: dict[str, dict],
        *,
        allow_changed: bool = False,
        max_seq_length: int | None = None,
    ) -> int:
        # Each shard gets only the digests of its own samples; the whole dataset can be large.
        parts: dict[Home, dict[str, dict]] = {
            home: {split: {} for split in self.saved} for home in self.metadata
        }
        for split, saved in self.saved.items():
            for data_id in saved & digests[split].keys():
                parts[self.owners[data_id]][split][data_id] = digests[split][data_id]
        calls = {
            home: (home[1], part, allow_changed, max_seq_length) for home, part in parts.items()
        }
        return sum(_run_on_homes(_check_shard_inputs, calls).values())

    def ids(self, split: str) -> set[str]:
        return set(self.saved[split])

    def holds_all(self, digests: dict[str, dict]) -> bool:
        return all(digests[split].keys() <= self.saved[split] for split in digests)

    def check_disk(self, new_bytes: int = 0, *, each: bool = True) -> None:
        """Find the storage homes without room for new samples.

        Raise ``DiskFullError`` that names them if there is one and ``each`` is true, as an
        overwrite needs, or if no storage home has room. Otherwise the savers skip them.
        """
        calls = {
            home: (home[1], self.options, self.overwrite, new_bytes) for home in self.storage_homes
        }
        problems = _run_on_homes(_disk_problem, calls)
        self.no_room = {
            home: f"Node {self._where(home)}: {text}" for home, text in problems.items() if text
        }
        if self.no_room and (each or len(self.no_room) == len(self.storage_homes)):
            raise DiskFullError(" ".join(self.no_room.values()))
        for home, text in self.no_room.items():
            logger.warning("%s It gets no new samples.", text)

    def begin(self, digests: dict[str, dict]) -> None:
        """Give every storage home a shard and withdraw the index, unless every sample is saved.

        An overwrite only locks the old data here.
        """
        if (
            self.shard_ids
            and self.holds_all(digests)
            and self.plans_complete
            and self.metadata.keys() == self.shard_ids.keys()
        ):
            self.revision = next(iter(self.plans.values()))["revision"]
            return
        members = self._in_order({self.home, *self.shard_ids, *self.storage_homes})
        dropped = [home for home in self.holders if home not in members]
        homes = [*members, *dropped]
        self._check_local_paths(homes, {home: self._room_needed(home) for home in homes})
        if self.overwrite:
            # All homes, also those that get no shard this time.
            self._lock_old([*members, *dropped])
            return
        if dropped:
            _run_on_homes(_withdraw, {home: (home[1],) for home in dropped})
        self._create_shards()

    def _create_shards(self) -> None:
        existing = list(self.shard_ids)
        new_homes = [home for home in self.storage_homes if home not in existing]
        for number, home in enumerate(new_homes, start=len(existing)):
            # The number is only for people. After a crash, a node that is away can hold a shard
            # that no other plan names, so numbers alone could give two shards the same id.
            self.shard_ids[home] = f"shard-{number:02d}-{uuid.uuid4().hex[:8]}"
        members = self._in_order({self.home, *self.shard_ids})
        new = [home for home in self.shard_ids if home not in self.metadata]
        if self.metadata:
            # All shards of a capture record the same settings, so a new one copies the first.
            first = next(iter(self.metadata.values()))
            self.options["capture"] = first.get("capture")
            self.options["checksum"] = first.get("segment", {}).get("checksum", "none") != "none"
        # A home's plan comes before its dataset, and only names other new shards once all of them
        # exist. A crash between any two steps then leaves a capture that can resume, but not
        # without the shards it had before. A new capture has none, so its first shard is written
        # alone and the others name it. Otherwise two of them could be completed separately.
        lead = [] if existing else new[:1]
        self._write_plans(lead, lead)
        self._write_plans([home for home in new if home not in lead], existing or lead)
        self._open(new, is_new=True)
        self._write_plans(members, list(self.shard_ids))
        logger.info(
            "Capturing to %s on %d nodes: %s. The index goes to %s",
            self.output_dir,
            len({node for node, _directory in self.shard_ids}),
            {shard: self._where(home) for home, shard in self.shard_ids.items()},
            self.addresses[self.driver],
        )

    def _lock_old(self, homes: list[Home]) -> None:
        """Lock the old data in ``homes``, unless another capture writes to one of them."""
        self.locks = {
            home: _ShardLock.options(**_on_node(home[0])).remote(home[1]) for home in homes
        }
        try:
            self._ask_locks("acquire")
        except BaseException:
            self.close()
            raise

    def _ask_locks(self, method: str) -> None:
        problems = ray.get([getattr(lock, method).remote() for lock in self.locks.values()])
        for home, problem in zip(self.locks, problems, strict=True):
            if problem:
                raise RuntimeError(f"Node {self._where(home)}: {problem}")

    def replace_old(self, new_bytes: int) -> None:
        """Delete the old data in all homes and create the new shards.

        ``new_bytes`` is the size of the first new sample. Nothing is deleted before every node
        has answered that it still can. Otherwise an overwrite that one node refuses, or that
        lost a node while the engines started, would already have deleted the shards on the
        others. All stay locked until :meth:`close`.
        """
        # On every node, although only one gets this sample: the others get similar ones.
        self.check_disk(new_bytes)
        self._ask_locks("check")
        self.deleting = True
        ray.get([lock.clear.remote() for lock in self.locks.values()])
        self.cleared = True
        # On all nodes before the first plan, which would replace the one of another capture.
        self._ask_locks("check_empty")
        # What follows is the same as for a new capture.
        self.overwrite, self.holders = False, []
        self._create_shards()

    def close(self) -> None:
        """Release the locks of an overwrite."""
        # Not ray.get: a node lost by now must not hide the first error. Its lock is gone too.
        released = [lock.release.remote() for lock in self.locks.values()]
        self.locks = {}
        if released:
            ray.wait(released, num_returns=len(released))

    def check_unchanged(self) -> None:
        """Raise an error if another capture has written its plan since :meth:`begin`."""
        homes = self._in_order({self.home, *self.shard_ids})
        revisions = _run_on_homes(_plan_revision, {home: (home[1],) for home in homes})
        for home, revision in revisions.items():
            if revision != self.revision:
                raise RuntimeError(
                    f"Another capture changed {home[1]} on node {self.addresses[home[0]]} "
                    "after this one started. Check that no other one is running, then run this "
                    "one again."
                )

    def _room_needed(self, home: Home) -> int:
        """The bytes that ``home`` needs before any old data is deleted.

        Not the size of the index: if the driver's node has no room for it at the end, every
        sample is saved, and the same command publishes them without inference.
        """
        if self.overwrite and home in self.old_data:
            return 0  # Its old samples go first.
        if home not in self.shard_ids and home not in self.storage_homes and home != self.home:
            return 0  # It only loses its plan and index.
        return PROBE_BYTES

    def _check_local_paths(self, homes: list[Home], room: dict[Home, int]) -> None:
        """Refuse homes that share their files: with another node, or with another home.

        Each home must also take a file of ``room[home]`` bytes, before anything changes.
        """
        # Links can put one directory inside another, and they can differ between nodes.
        listed = [self.output_dir, *self.shard_dirs]
        directories = {
            node: list(dict.fromkeys([*listed, *(d for n, d in homes if n == node)]))
            for node in dict.fromkeys([self.driver, *(node for node, _directory in homes)])
        }
        calls = {(node, ""): (paths,) for node, paths in directories.items()}
        for (node, _), resolved in _run_on_homes(_resolved, calls).items():
            _refuse_nested(directories[node], resolved, self.addresses.get(node, node))
        token = f"probe-{uuid.uuid4().hex}"
        # Every home writes one probe, so it must see only its own.
        calls = {home: (home[1], token, f"{home[0]}.{i}") for i, home in enumerate(homes)}
        try:
            # Before anything changes: a home without room for its plan or index stops the capture.
            failed = _run_on_homes(
                _write_probe, {home: (*arguments, room[home]) for home, arguments in calls.items()}
            )
            full = [f"Node {self._where(home)}: {text}" for home, text in failed.items() if text]
            if full:
                raise DiskFullError(" ".join(full))
            seen = _run_on_homes(_count_probes, {home: (home[1], token) for home in homes})
            also_seen = {}
            for directory in dict.fromkeys(directory for _node, directory in homes):
                users = {node for node, other in homes if other == directory}
                others = [node for node in self.reachable if node not in users]
                found, _errors = try_on_nodes(_count_probes, others, directory, token)
                also_seen.update({(node, directory): count for node, count in found.items()})
        finally:
            _run_on_homes(_remove_probe, calls)
        if any(probes != 1 for probes in seen.values()) or any(also_seen.values()):
            raise self._shared_path_error()

    def _write_plans(self, homes: list[Home], listed: list[Home]) -> None:
        """Write the plan of each home in ``homes``. It names that home and the ``listed`` ones."""
        calls = {}
        for home in homes:
            shards = [
                self._plan_entry(shard, other)
                for other, shard in self.shard_ids.items()
                if other == home or other in listed
            ]
            plan = {
                "capture_id": self.capture_id,
                "output": self.output_dir,
                "revision": self.revision,
                "shard_id": self.shard_ids.get(home),
                "shards": shards,
            }
            calls[home] = (home[1], plan, bool(self.locks))
        _run_on_homes(_write_plan, calls)

    def _plan_entry(self, shard: str, home: Home) -> tuple[str, ...]:
        """How a plan names a shard; without the directory if it is the output path."""
        if home[1] == self.output_dir:
            return shard, self.addresses[home[0]]
        return shard, self.addresses[home[0]], home[1]

    def publish(self, digests: dict[str, dict]) -> dict[str, int]:
        """Check that every sample is saved once, then write the index on the driver's node."""
        self.check_unchanged()  # Again, because pt storage has no lock against other captures.
        calls = {home: (home[1], shard) for home, shard in self.shard_ids.items()}
        published = _run_on_homes(_publish_shard, calls)
        for home, shard in published.items():
            if home[1] != self.output_dir:
                shard["path"] = home[1]  # Training finds the others at its own path.
        shards = sorted(published.values(), key=lambda shard: shard["shard_id"])
        order = [data_id for split in ("train", "eval") for data_id in digests[split]]
        with _no_room_for(SHARD_INDEX_FILE, self.output_dir):
            index = write_shard_index(self.output_dir, shards, order, revision=self.revision)
        return {split: len(index.rows(split)) for split in ("train", "eval")}


@dataclass
class _Save:
    """A sample on its way to the saver of ``home``. ``sample`` is None for the first one of an
    overwrite, which that saver already holds in memory."""

    home: Home
    split: str
    data_id: str
    seq_len: int
    sample: Any = None
    digest: str | None = None
    engine_nodes: list[str] = field(default_factory=list)


class ShardSavers:
    """One saving actor per storage home, and the choice of which one saves a sample.

    A sample goes to a home on a node of its engine, if there is one, and among those to the one
    that holds the fewest tokens. A home whose saver already has its share of the pending samples,
    an equal part for every home of the capture, is passed over while another one has not, so a
    slower disk gets fewer samples instead of holding up the others.

    A saver whose disk limits leave no room says so and keeps the sample in Mooncake. Its home then
    gets no new samples, and the sample goes to another home, on another node if need be. The
    capture stops only when no home has room.

    At most ``max_pending`` samples wait for all savers together. A limit per saver would leave
    the others idle whenever one engine delivers a batch.

    In an overwrite, the savers start beside the old data. :meth:`receive_first` and
    :meth:`save_first` then handle the first sample, and the old data is deleted between them.
    """

    def __init__(
        self, capture: ShardedCapture, mooncake_config, digests, queues, *, max_pending: int
    ) -> None:
        self.capture = capture
        self.queues = queues
        self.max_pending = max_pending
        self.pending: dict[Any, _Save] = {}  # Ray reference of a save -> what it saves
        self.backlog: Counter[Home] = Counter()  # samples on their way to the saver of each home
        self.full: dict[Home, str] = dict(capture.no_room)  # home -> why it gets no new samples
        # Kept here and sent with each sample, because the whole dataset can be large.
        self.digests = digests
        runtime_env = {"env_vars": get_torchspec_env_vars()}
        self.savers = {
            home: OfflineSavingActor.options(**_on_node(home[0]), runtime_env=runtime_env).remote(
                home[1],
                mooncake_config,
                capture.metadata.get(home),  # None before an overwrite deletes the old data.
                disk=capture.options["disk"],
                node=capture._where(home),
                layout=new_segment_layout(capture.options),
            )
            for home in capture.storage_homes
        }
        self.first: _Save | None = None  # the first sample of an overwrite
        try:
            if capture.overwrite:
                ray.get([saver.counts.remote() for saver in self.savers.values()])
            else:
                self._check_started()
        except BaseException:
            self.close()
            raise

    def _check_started(self) -> None:
        """Wait until every saver runs, and holds its writer lock if the storage has one.

        Nothing was locked while the engines started, so this also checks that no other run
        saved samples since then.
        """
        expected = Counter(self.capture.owners.values())
        saved = ray.get([saver.counts.remote() for saver in self.savers.values()])
        for home, counts in zip(self.savers, saved, strict=True):
            if sum(counts.values()) != expected[home]:
                raise RuntimeError(
                    f"The shard on node {self.capture._where(home)} changed while the engines "
                    "started. If no other capture is writing to it, run this one again."
                )
        self.capture.check_unchanged()

    def _choose(self, data_id: str, engine_nodes: list[str]) -> Home:
        # Samples can share an id. The saver of the first one drops the others.
        if data_id in self.capture.owners:
            return self.capture.owners[data_id]
        homes = [home for home in self.capture.storage_homes if home not in self.full]
        if not homes:
            raise DiskFullError(" ".join(self.full.values()))
        # In the order of the engine's nodes, which breaks ties.
        near = [
            home
            for address in engine_nodes
            for home in homes
            if self.capture.addresses[home[0]] == address
        ]
        candidates = near or homes
        # The pending samples of all homes share max_pending, so a share counts them all.
        share = max(1, self.max_pending // len(homes))

        def load(home: Home) -> tuple[int, int]:
            busy = self.backlog[home] >= share
            return (self.backlog[home] if busy else 0), self.capture.tokens[home]

        return min(candidates, key=load)

    def wait_for_slot(self) -> None:
        """Wait until fewer than ``max_pending`` samples are not saved yet.

        A save that failed is reported here, also below the limit.
        """
        if self.pending:
            done, _ = ray.wait(list(self.pending), num_returns=len(self.pending), timeout=0)
            self._settle(done)
        while len(self.pending) >= self.max_pending:
            done, _ = ray.wait(list(self.pending))
            self._settle(done)

    def _settle(self, done: list) -> None:
        """Take finished saves off the list; send each sample that found no room elsewhere."""
        saves = [self.pending.pop(ref) for ref in done]
        for save in saves:
            self.backlog[save.home] -= 1
        for save, result in zip(saves, ray.get(done), strict=True):
            if isinstance(result, str):
                self._refused(save, result)

    def _refused(self, save: _Save, reason: str) -> None:
        if save.home not in self.full:
            self.full[save.home] = reason
            logger.warning("%s It gets no new samples.", reason)
        if self.capture.owners.get(save.data_id) == save.home:
            del self.capture.owners[save.data_id]
            self.capture.tokens[save.home] -= save.seq_len
        self._send(save.split, save.sample, save.digest, save.engine_nodes)

    def save_from_queue(self, split: str) -> None:
        """Hand the next sample to its saver. Call ``wait_for_slot`` before dispatching it."""
        self._send(split, *self._next_sample(split))

    def _send(self, split: str, sample, digest: str | None, engine_nodes: list[str]) -> None:
        data_id = str(sample.data_id)
        home = self._choose(data_id, engine_nodes)
        seq_len = sample.tensor_shapes["input_ids"][-1]
        save = _Save(home, split, data_id, seq_len, sample, digest, engine_nodes)
        self._assign(save)
        self.pending[self.savers[home].save_if_room.remote(split, sample, digest)] = save

    def receive_first(self, split: str) -> int:
        """Load the next sample into the memory of its saver; return the space it needs."""
        sample, digest, engine_nodes = self._next_sample(split)
        data_id = str(sample.data_id)
        home = self._choose(data_id, engine_nodes)
        self.first = _Save(home, split, data_id, sample.tensor_shapes["input_ids"][-1])
        return ray.get(self.savers[home].receive.remote(split, sample, digest))

    def save_first(self) -> None:
        """Let all savers open the new shards, and save the sample from :meth:`receive_first`."""
        ray.get([s.open.remote(self.capture.metadata[home]) for home, s in self.savers.items()])
        self._check_started()
        self._assign(self.first)
        # Every home had room for it right before the delete, so it is saved, not refused.
        self.pending[self.savers[self.first.home].save_received.remote()] = self.first

    def _next_sample(self, split: str) -> tuple[Any, str | None, list[str]]:
        """Take a sample from the queue; return it, its digest and the nodes of its engine."""
        sample = self.queues[split].get()
        sample.metadata = dict(sample.metadata or {})
        engine_nodes = sample.metadata.pop(ENGINE_NODES, None) or []
        return sample, self.digests[split].get(str(sample.data_id)), engine_nodes

    def _assign(self, save: _Save) -> None:
        self.backlog[save.home] += 1
        if save.data_id not in self.capture.owners:
            self.capture.owners[save.data_id] = save.home
            self.capture.tokens[save.home] += save.seq_len

    def flush(self) -> None:
        while self.pending:
            done, _ = ray.wait(list(self.pending), num_returns=len(self.pending))
            self._settle(done)
        ray.get([saver.flush.remote() for saver in self.savers.values()])

    def close(self) -> None:
        for home, saver in self.savers.items():
            try:
                ray.get(saver.close.remote())
            except Exception as exc:
                logger.warning(
                    "Failed to close the saver on node %s: %s", self.capture._where(home), exc
                )
