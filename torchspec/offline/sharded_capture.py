"""Write one capture across the local disks of several Ray nodes.

Every storage node gets one shard: a normal offline dataset at the same path on its own disk.
:mod:`torchspec.offline.shards` defines the files that a complete capture ends with. While a
capture is running or stopped, ``shard_plan.json`` names all of its shards, so a resumed capture
notices when one is gone. It is on every node with a shard and on the driver's node, which gets
the index and may have no shard.
"""

from __future__ import annotations

import json
import os
import uuid
from collections import Counter
from collections.abc import Callable, Iterable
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
    """Whether this is a pair of a shard id and the address of its node, as plans list them."""
    return (
        isinstance(value, list) and len(value) == 2 and all(isinstance(text, str) for text in value)
    )


def _is_plan(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("capture_id"), str)
        and isinstance(value.get("revision"), str)
        and isinstance(value.get("shard_id", 0), str | None)  # A driver may have no shard.
        and isinstance(value.get("shards"), list)
        and all(_is_shard_entry(entry) for entry in value["shards"])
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
    return {
        "plan": plan if _is_plan(plan) else None,
        "damage": "; ".join(damage),
        "holds_shard": bool(files),
        "identified": bool(ids),
        "shard_id": next(filter(None, ids), None),
        "listed": [e for e in listed if _is_shard_entry(e)] if isinstance(listed, list) else [],
    }


def _inspect(output_dir: str) -> dict[str, Any]:
    root = _root(output_dir)
    journal = root / "journal.log"
    return {
        **_read_shard_files(root),
        "address": get_current_node_ip(),
        "has_dataset": (root / "dataset.json").exists(),
        # An overwrite leaves an empty journal behind.
        "has_samples": (root / "manifest.jsonl").exists()
        or (journal.exists() and journal.stat().st_size > 0),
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


def _write_probe(output_dir: str, token: str, shard_id: str) -> None:
    root = _root(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / f".{token}.{shard_id}").touch()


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
        (root / SHARD_INDEX_FILE).unlink(missing_ok=True)
        (root / SHARD_FILE).unlink(missing_ok=True)
        temporary = root / f"{SHARD_PLAN_FILE}.tmp"
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(plan, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, root / SHARD_PLAN_FILE)


def _plan_revision(output_dir: str) -> str | None:
    plan = _read_shard_files(_root(output_dir))["plan"]
    return plan and plan["revision"]


def _publish_shard(output_dir: str, shard_id: str) -> dict[str, Any]:
    # Opened again, so only what is really on the disk is published.
    return write_shard(OfflineDataset(output_dir), shard_id)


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
        self.old.clear()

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


def _run_on_nodes(function: Callable, calls: dict[str, tuple]) -> dict[str, Any]:
    """Run ``function`` once on every node in ``calls``, which maps node ids to arguments."""
    refs = [
        ray.remote(function).options(**_on_node(node)).remote(*arguments)
        for node, arguments in calls.items()
    ]
    return dict(zip(calls, ray.get(refs), strict=True))


def _name_shards(homes: dict[str, str]) -> str:
    return ", ".join(f"{shard} on node {address}" for shard, address in homes.items())


class MissingShardError(ValueError):
    """A node that holds part of the capture is gone, or has not joined yet."""


class ShardedCapture:
    """The shards of one capture, seen from the driver.

    New samples go to ``storage_nodes``. They may be left out to look at a capture that needs
    none. ``options`` are the :class:`OfflineDataset` settings of this run. Nothing is written
    before :meth:`begin`, so a refused resume leaves every node as it was.

    With ``overwrite``, :meth:`begin` only locks the old data, and :meth:`replace_old` deletes it
    once the first new sample is there. :meth:`close` releases the locks.
    """

    def __init__(
        self,
        output_dir: str,
        *,
        storage_nodes: Iterable[str] = (),
        overwrite: bool = False,
        **options: Any,
    ) -> None:
        if not Path(output_dir).expanduser().is_absolute():
            raise ValueError(
                f"A sharded capture needs an absolute output path, not {output_dir!r}: every node "
                "would resolve a relative one against another directory"
            )
        self.output_dir = self.root = output_dir
        self.overwrite = overwrite  # Whether old data is still to be deleted.
        self.deleting = self.cleared = False
        self.locks: dict[str, Any] = {}  # node id -> its _ShardLock, until an overwrite is done
        self.options = options
        self.driver = ray.get_runtime_context().get_node_id()
        self.addresses = {
            node["NodeID"]: node["NodeManagerAddress"] for node in ray.nodes() if node["Alive"]
        }
        self.storage_nodes = self._in_order(storage_nodes)
        self.capture_id = uuid.uuid4().hex
        self.shard_ids: dict[str, str] = {}  # node id -> shard id
        self.revision = uuid.uuid4().hex  # A new one for every run that changes the capture.
        self.plans_complete = False  # Whether every plan on disk is from the same finished update.
        self.metadata: dict[str, dict[str, Any]] = {}  # node id -> its dataset.json
        # data id -> node, for every sample that is saved or on its way to a saver.
        self.owners: dict[str, str] = {}
        self.saved: dict[str, set[str]] = {"train": set(), "eval": set()}
        # Tokens stand in for bytes: with one model and one set of layers they are proportional.
        self.tokens = dict.fromkeys(self.addresses, 0)

        # Any node can hold a shard of an earlier run. One that has nothing to do with this
        # capture may be unable to answer.
        found, errors = try_on_nodes(_inspect, self.addresses, output_dir)
        for node, error in errors.items():
            if node == self.driver or node in self.storage_nodes:
                raise RuntimeError(
                    f"Node {self.addresses[node]} cannot take part in the capture: {error}"
                )
            logger.warning(
                "Could not look for a shard of %s on node %s: %s",
                output_dir,
                self.addresses[node],
                error,
            )
        self.reachable = list(found)
        self.addresses.update({node: state["address"] for node, state in found.items()})
        self.plans = {node: state["plan"] for node, state in found.items() if state["plan"]}
        # Also nodes whose plan is damaged, or was already deleted by an interrupted overwrite.
        self.holders = [node for node, state in found.items() if state["holds_shard"]]
        # A stopped update can leave some nodes with an older plan, so use all of them.
        planned = {shard: home for state in found.values() for shard, home in state["listed"]}
        present = {state["shard_id"] for state in found.values()}
        gone = {shard: home for shard, home in sorted(planned.items()) if shard not in present}
        if overwrite:
            # If neither file of a node names its shard, only the address can tell which one it is.
            cleared = {
                self.addresses[node] for node in self.holders if not found[node]["identified"]
            }
            gone = {shard: home for shard, home in gone.items() if home not in cleared}
            if gone:
                logger.warning(
                    "Cannot delete %s. Delete %s there before that node joins again.",
                    _name_shards(gone),
                    output_dir,
                )
            return
        self._find_shards(found, len(planned), gone)
        self._open([node for node in self.shard_ids if found[node]["has_dataset"]])

    def _in_order(self, nodes: Iterable[str]) -> list[str]:
        """The driver's node first and then by address."""
        return sorted(set(nodes), key=lambda node: (node != self.driver, self.addresses[node]))

    def _find_shards(self, found: dict[str, dict[str, Any]], planned: int, gone: dict) -> None:
        for node in self.holders:
            if found[node]["damage"] or node not in self.plans:
                damage = found[node]["damage"] or f"{SHARD_FILE} is there without {SHARD_PLAN_FILE}"
                raise ValueError(
                    f"{self.output_dir} on node {self.addresses[node]} holds a shard that cannot "
                    f"be used: {damage}. Restore the file, capture to a new path, or start over "
                    "with --overwrite."
                )
        for node in self._in_order({self.driver, *self.storage_nodes, *self.plans}):
            state = found[node]
            if state["has_samples"] and not state["has_dataset"]:
                raise ValueError(
                    f"{self.output_dir} on node {state['address']} holds samples but no "
                    "dataset.json, so nothing says how they were captured. Restore that file, "
                    "capture to a new path, or start over with --overwrite."
                )
            if state["has_dataset"] and node not in self.plans:
                raise ValueError(
                    f"{self.output_dir} on node {state['address']} holds a dataset that is not "
                    "part of a sharded capture. Capture to a new path, or replace it with "
                    "--overwrite."
                )
        if not self.plans:
            return
        if len({plan["capture_id"] for plan in self.plans.values()}) > 1:
            shards = ", ".join(self.addresses[node] for node in self.plans)
            raise ValueError(
                f"{self.output_dir} holds shards of different captures on nodes {shards}. Delete "
                "the ones that do not belong, or replace all of them with --overwrite."
            )
        self.capture_id = next(iter(self.plans.values()))["capture_id"]
        for node in self._in_order(self.plans):
            shard_id = self.plans[node]["shard_id"]
            if shard_id is None:
                continue  # The driver's node of an earlier run.
            if shard_id in self.shard_ids.values():
                raise self._shared_path_error()
            self.shard_ids[node] = shard_id
        if gone:
            raise MissingShardError(
                f"The capture at {self.output_dir} cannot resume without {_name_shards(gone)}. Bring "
                "back the node with its data, capture to a new path, or start over with "
                "--overwrite."
            )
        revisions = {plan["revision"] for plan in self.plans.values()}
        self.plans_complete = (
            self.plans.keys() == {self.driver, *self.shard_ids}
            and len(revisions) == 1
            and all(len(plan["shards"]) == planned for plan in self.plans.values())
        )

    def _shared_path_error(self) -> ValueError:
        return ValueError(
            f"Several nodes see the same files at {self.output_dir}. A sharded capture needs a "
            "path on each node's own disk. For shared storage, unset "
            "inference.offline.shard_across_nodes."
        )

    def _open(self, nodes: list[str], *, is_new: bool = False) -> None:
        arguments = (self.output_dir, self.options, is_new, bool(self.locks))
        for node, shard in _run_on_nodes(_open_shard, dict.fromkeys(nodes, arguments)).items():
            self.metadata[node] = shard["metadata"]
            if shard["changed"]:
                # Not refused, because a new capture.target_model_path also changes the digest.
                logger.warning(
                    "The settings or the list of samples in %s on node %s changed after the "
                    "capture was published. A lost sample is captured again only if this run's "
                    "data has it.",
                    self.output_dir,
                    self.addresses[node],
                )
            for split, data_id, seq_len in shard["saved"]:
                if data_id in self.owners:
                    raise ValueError(
                        f"Sample {data_id!r} is saved on nodes "
                        f"{self.addresses[self.owners[data_id]]} and {self.addresses[node]}"
                    )
                self.owners[data_id] = node
                self.saved[split].add(data_id)
                self.tokens[node] += seq_len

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
        parts: dict[str, dict[str, dict]] = {
            node: {split: {} for split in self.saved} for node in self.metadata
        }
        for split, saved in self.saved.items():
            for data_id in saved & digests[split].keys():
                parts[self.owners[data_id]][split][data_id] = digests[split][data_id]
        calls = {
            node: (self.output_dir, part, allow_changed, max_seq_length)
            for node, part in parts.items()
        }
        return sum(_run_on_nodes(_check_shard_inputs, calls).values())

    def ids(self, split: str) -> set[str]:
        return set(self.saved[split])

    def holds_all(self, digests: dict[str, dict]) -> bool:
        return all(digests[split].keys() <= self.saved[split] for split in digests)

    def check_disk(self, new_bytes: int = 0) -> None:
        """Raise ``DiskFullError`` that names every storage node without room for new samples."""
        arguments = (self.output_dir, self.options, self.overwrite, new_bytes)
        problems = _run_on_nodes(_disk_problem, dict.fromkeys(self.storage_nodes, arguments))
        full = [f"Node {self.addresses[node]}: {text}" for node, text in problems.items() if text]
        if full:
            raise DiskFullError(" ".join(full))

    def begin(self, digests: dict[str, dict]) -> None:
        """Give every storage node a shard and withdraw the index, unless every sample is saved.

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
        members = self._in_order({self.driver, *self.shard_ids, *self.storage_nodes})
        dropped = [node for node in self.holders if node not in members]
        self._check_local_paths([*members, *dropped])
        if self.overwrite:
            # All nodes, also those that get no shard this time.
            self._lock_old([*members, *dropped])
            return
        if dropped:
            _run_on_nodes(_withdraw, dict.fromkeys(dropped, (self.output_dir,)))
        self._create_shards()

    def _create_shards(self) -> None:
        existing = list(self.shard_ids)
        new_nodes = [node for node in self.storage_nodes if node not in existing]
        for number, node in enumerate(new_nodes, start=len(existing)):
            # The number is only for people. After a crash, a node that is away can hold a shard
            # that no other plan names, so numbers alone could give two shards the same id.
            self.shard_ids[node] = f"shard-{number:02d}-{uuid.uuid4().hex[:8]}"
        members = self._in_order({self.driver, *self.shard_ids})
        new = [node for node in self.shard_ids if node not in self.metadata]
        if self.metadata:
            # All shards of a capture record the same settings, so a new one copies the first.
            first = next(iter(self.metadata.values()))
            self.options["capture"] = first.get("capture")
            self.options["checksum"] = first.get("segment", {}).get("checksum", "none") != "none"
        # A node's plan comes before its dataset, and only names other new shards once all of them
        # exist. A crash between any two steps then leaves a capture that can resume, but not
        # without the shards it had before. A new capture has none, so its first shard is written
        # alone and the others name it. Otherwise two of them could be completed separately.
        lead = [] if existing else new[:1]
        self._write_plans(lead, lead)
        self._write_plans([node for node in new if node not in lead], existing or lead)
        self._open(new, is_new=True)
        self._write_plans(members, list(self.shard_ids))
        logger.info(
            "Capturing to %s on %d nodes: %s. The index goes to %s",
            self.output_dir,
            len(self.shard_ids),
            {shard: self.addresses[node] for node, shard in self.shard_ids.items()},
            self.addresses[self.driver],
        )

    def _lock_old(self, nodes: list[str]) -> None:
        """Lock the old data on ``nodes``, unless another capture writes to one of them."""
        self.locks = {
            node: _ShardLock.options(**_on_node(node)).remote(self.output_dir) for node in nodes
        }
        try:
            self._ask_locks("acquire")
        except BaseException:
            self.close()
            raise

    def _ask_locks(self, method: str) -> None:
        problems = ray.get([getattr(lock, method).remote() for lock in self.locks.values()])
        for node, problem in zip(self.locks, problems, strict=True):
            if problem:
                raise RuntimeError(f"Node {self.addresses[node]}: {problem}")

    def replace_old(self, new_bytes: int) -> None:
        """Delete the old data on all nodes and create the new shards.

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
        nodes = self._in_order({self.driver, *self.shard_ids})
        revisions = _run_on_nodes(_plan_revision, dict.fromkeys(nodes, (self.output_dir,)))
        for node, revision in revisions.items():
            if revision != self.revision:
                raise RuntimeError(
                    f"Another capture changed {self.output_dir} on node {self.addresses[node]} "
                    "after this one started. Check that no other one is running, then run this "
                    "one again."
                )

    def _check_local_paths(self, nodes: list[str]) -> None:
        token = f"probe-{uuid.uuid4().hex}"
        calls = {node: (self.output_dir, token, node) for node in nodes}
        try:
            _run_on_nodes(_write_probe, calls)
            seen = _run_on_nodes(_count_probes, dict.fromkeys(nodes, (self.output_dir, token)))
            others = [node for node in self.reachable if node not in seen]
            also_seen, _errors = try_on_nodes(_count_probes, others, self.output_dir, token)
        finally:
            _run_on_nodes(_remove_probe, calls)
        if any(probes != 1 for probes in seen.values()) or any(also_seen.values()):
            raise self._shared_path_error()

    def _write_plans(self, nodes: list[str], listed: list[str]) -> None:
        """Write the plan of each node in ``nodes``. It names that node and the ``listed`` ones."""
        calls = {}
        for node in nodes:
            shards = [
                (shard, self.addresses[other])
                for other, shard in self.shard_ids.items()
                if other == node or other in listed
            ]
            plan = {
                "capture_id": self.capture_id,
                "revision": self.revision,
                "shard_id": self.shard_ids.get(node),
                "shards": shards,
            }
            calls[node] = (self.output_dir, plan, bool(self.locks))
        _run_on_nodes(_write_plan, calls)

    def publish(self, digests: dict[str, dict]) -> dict[str, int]:
        """Check that every sample is saved once, then write the index on the driver's node."""
        self.check_unchanged()  # Again, because pt storage has no lock against other captures.
        calls = {node: (self.output_dir, shard) for node, shard in self.shard_ids.items()}
        shards = sorted(
            _run_on_nodes(_publish_shard, calls).values(), key=lambda shard: shard["shard_id"]
        )
        order = [data_id for split in ("train", "eval") for data_id in digests[split]]
        index = write_shard_index(self.output_dir, shards, order, revision=self.revision)
        return {split: len(index.rows(split)) for split in ("train", "eval")}


class ShardSavers:
    """One saving actor per storage node, and the choice of which one saves a sample.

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
        self.nodes = {capture.addresses[node]: node for node in capture.storage_nodes}
        self.max_pending = max_pending
        self.pending: list = []
        # Kept here and sent with each sample, because the whole dataset can be large.
        self.digests = digests
        runtime_env = {"env_vars": get_torchspec_env_vars()}
        self.savers = {
            node: OfflineSavingActor.options(**_on_node(node), runtime_env=runtime_env).remote(
                capture.output_dir,
                mooncake_config,
                capture.metadata.get(node),  # None before an overwrite deletes the old data.
                disk=capture.options["disk"],
                node=capture.addresses[node],
                layout=new_segment_layout(capture.options),
            )
            for node in capture.storage_nodes
        }
        self.first: tuple[str, str, int] | None = None  # node, data id and length of a sample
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
        for node, counts in zip(self.savers, saved, strict=True):
            if sum(counts.values()) != expected[node]:
                raise RuntimeError(
                    f"The shard on node {self.capture.addresses[node]} changed while the engines "
                    "started. If no other capture is writing to it, run this one again."
                )
        self.capture.check_unchanged()

    def _choose(self, data_id: str, engine_nodes: list[str]) -> str:
        # Samples can share an id. The saver of the first one drops the others.
        if data_id in self.capture.owners:
            return self.capture.owners[data_id]
        nodes = [self.nodes[address] for address in engine_nodes if address in self.nodes]
        return min(nodes or self.capture.storage_nodes, key=self.capture.tokens.__getitem__)

    def wait_for_slot(self) -> None:
        """Wait until fewer than ``max_pending`` samples are not saved yet.

        A save that failed is reported here, also below the limit.
        """
        if self.pending:
            done, self.pending = ray.wait(self.pending, num_returns=len(self.pending), timeout=0)
            ray.get(done)
        while len(self.pending) >= self.max_pending:
            done, self.pending = ray.wait(self.pending)
            ray.get(done)

    def save_from_queue(self, split: str) -> None:
        """Hand the next sample to its saver. Call ``wait_for_slot`` before dispatching it."""
        node, sample, digest = self._next_sample(split)
        self._assign(node, str(sample.data_id), sample.tensor_shapes["input_ids"][-1])
        self.pending.append(self.savers[node].save.remote(split, sample, digest))

    def receive_first(self, split: str) -> int:
        """Load the next sample into the memory of its saver; return the space it needs."""
        node, sample, digest = self._next_sample(split)
        self.first = node, str(sample.data_id), sample.tensor_shapes["input_ids"][-1]
        return ray.get(self.savers[node].receive.remote(split, sample, digest))

    def save_first(self) -> None:
        """Let all savers open the new shards, and save the sample from :meth:`receive_first`."""
        ray.get([s.open.remote(self.capture.metadata[node]) for node, s in self.savers.items()])
        self._check_started()
        self._assign(*self.first)
        self.pending.append(self.savers[self.first[0]].save_received.remote())

    def _next_sample(self, split: str) -> tuple[str, Any, str | None]:
        """Take a sample from the queue; return its node, the sample and its digest."""
        sample = self.queues[split].get()
        sample.metadata = dict(sample.metadata or {})
        engine_nodes = sample.metadata.pop(ENGINE_NODES, None) or []
        data_id = str(sample.data_id)
        return self._choose(data_id, engine_nodes), sample, self.digests[split].get(data_id)

    def _assign(self, node: str, data_id: str, seq_len: int) -> None:
        if data_id not in self.capture.owners:
            self.capture.owners[data_id] = node
            self.capture.tokens[node] += seq_len

    def flush(self) -> None:
        ray.get(self.pending)
        ray.get([saver.flush.remote() for saver in self.savers.values()])

    def close(self) -> None:
        for node, saver in self.savers.items():
            try:
                ray.get(saver.close.remote())
            except Exception as exc:
                logger.warning(
                    "Failed to close the saver on node %s: %s", self.capture.addresses[node], exc
                )
