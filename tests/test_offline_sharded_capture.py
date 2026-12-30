"""Tests for a capture that writes one shard to the local disk of every node."""

import asyncio
import errno
import io
import json
import os
import re
import shutil
from argparse import Namespace
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from omegaconf import OmegaConf

# Skips where Mooncake cannot be imported. CI runs this file with -p tests.mooncake_cpu_stubs.
pytest.importorskip("mooncake.store", exc_type=ImportError)

from torchspec.config.train_config import Config, _validate_offline_config
from torchspec.controller import inference_manager, training_controller
from torchspec.inference import factory
from torchspec.offline import dataset as offline_dataset
from torchspec.offline import (
    generate,
    saving_actor,
    segment_store,
    sharded_capture,
    vocab_mapping,
)
from torchspec.offline.dataset import OfflineDataset, create_new_dataset
from torchspec.offline.disk_budget import DiskFullError, NoRoomError
from torchspec.offline.shards import (
    SHARD_FILE,
    SHARD_INDEX_FILE,
    check_local_shard,
    load_shard_index,
    open_training_dataset,
    read_shard,
)
from torchspec.offline.vocab_mapping import load_vocab_mapping
from torchspec.utils.types import ENGINE_NODES, InferenceInput, InferenceOutput

STORAGES = pytest.mark.parametrize("storage", ["pt", "segment"])
OUTPUT = "~/capture"  # Every fake node has its own home directory, and so its own disk.


def _sample(data_id, seq_len=4, fill=1):
    return {
        "data_id": data_id,
        "input_ids": torch.full((seq_len,), fill),
        "packed_loss_mask": f"1,{seq_len - 1}",
    }


def _local_class(actor):
    # Another test module may have replaced ray.remote before the class was imported.
    metadata = getattr(actor, "__ray_metadata__", None)
    return metadata.modified_class if metadata else actor


_ShardLock = _local_class(sharded_capture._ShardLock)  # Before the tests replace it.


class _Ref:
    """A result as Ray hands it out: every call gets a reference of its own."""

    def __init__(self, value):
        self.value = value


def _get(value):
    if isinstance(value, list):
        return [_get(item) for item in value]
    return value.value if isinstance(value, _Ref) else value


class _Remote:
    """Runs the methods of a local object as Ray would run an actor's on ``node``."""

    def __init__(self, cluster, node, target):
        self._cluster, self._node, self._target = cluster, node, target

    def __getattr__(self, name):
        method = getattr(self._target, name)

        def remote(*args, **kwargs):
            with self._cluster.on(self._node):
                return method(*args, **kwargs)

        return SimpleNamespace(remote=remote)


class _Cluster:
    """Ray nodes and engines that live in this process. ``nodes`` maps node ids to addresses."""

    def __init__(self, root, nodes):
        self.root, self.nodes, self.driver = root, nodes, next(iter(nodes))
        self.engines = list(nodes)  # The node of each GPU, one per engine by default.
        self.labels = {}  # node -> its Ray labels
        self.dead = set()  # Nodes that Ray still lists.
        self.unusable = set()  # Alive nodes where nothing of TorchSpec runs.
        self.train = [_sample(f"t{i}", 4 + i) for i in range(6)]
        self.eval = [_sample("e0"), _sample("e1")]
        self.inferred = []
        self.draft_vocab_size = 10
        self.lost = None  # A sample that its saver never writes.
        self.stop_after = None  # Fail once this many samples are saved.
        self.saves = 0
        self.has_gpus = True
        self.during_placement = self.during_engine_start = lambda: None
        self.broken_saver = None
        self.saver_digests = []
        # Nodes, or (node, directory in its home) pairs, with less free space than the reserve.
        self.full = set()
        self.removed = []  # Keys of the samples that savers removed from Mooncake.
        self.joining = {}  # Nodes that join while the placement group waits for GPUs.
        self.disks = {}  # Overrides the disk of a node.
        self.produces = True  # Whether the engines return any sample.
        self.saver_node = self.driver  # Where Ray starts the only saver of a normal capture.
        self.tensor_names = {"input_ids", "hidden_states"}

    @contextmanager
    def on(self, node):
        with (
            patch.dict(os.environ, HOME=str(self.disk(node))),
            patch.object(sharded_capture, "get_current_node_ip", lambda: self.nodes[node]),
        ):
            yield

    def disk(self, node):
        return self.root / self.disks.get(node, node)

    def capture_dir(self, node):
        return self.disk(node) / "capture"

    def files(self):
        return {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

    def holders(self):
        """Nodes that hold a shard, which can be empty."""
        return {n for n in self.nodes if (self.capture_dir(n) / "shard.json").exists()}

    def ids(self, node):
        dataset = OfflineDataset(self.capture_dir(node))
        return dataset.ids("train") | dataset.ids("eval")

    def _free_disk_bytes(self, path):
        assert path.exists()
        places = [self.disk(f) if isinstance(f, str) else self.disk(f[0]) / f[1] for f in self.full]
        full = any(path.is_relative_to(place.resolve()) for place in places)
        return 5 << 30 if full else 1 << 40

    def _run_on_nodes(self, function, calls):
        assert not self.unusable & calls.keys()
        results = {}
        for node, args in calls.items():
            with self.on(node):
                results[node] = function(*args)
        return results

    def _run_on_homes(self, function, calls):
        assert not self.unusable & {node for node, _directory in calls}
        results = {}
        for home, args in calls.items():
            with self.on(home[0]):
                results[home] = function(*args)
        return results

    def _try_on_nodes(self, function, nodes, *args):
        usable = [node for node in nodes if node not in self.unusable]
        results = self._run_on_nodes(function, dict.fromkeys(usable, args))
        return results, {node: "no Mooncake" for node in nodes if node in self.unusable}

    def _lock(self, node, *args):
        with self.on(node):
            return _Remote(self, node, _ShardLock(*args))

    def _saver(self, node, /, *args, env=None, **kwargs):
        self.saver_env = env
        if node == self.broken_saver:
            # As in Ray, a failed constructor only shows up at the first call.
            error = MagicMock(side_effect=RuntimeError("no Mooncake here"))
            failed = SimpleNamespace(remote=error)
            return SimpleNamespace(set_queues=failed, counts=failed, close=failed)
        with self.on(node):
            actor = _local_class(saving_actor.OfflineSavingActor)(*args, **kwargs)
        self.saver_digests.append(actor.input_digests)
        save = actor.save_if_room

        def counted_save(split, sample, input_digest):
            if self.saves == self.stop_after:
                raise RuntimeError("capture stopped")
            self.saves += 1
            if sample.data_id == self.lost:
                return _Ref(False)
            assert ENGINE_NODES not in sample.metadata
            return _Ref(save(split, sample, input_digest))

        actor.save_if_room = counted_save
        return _Remote(self, node, actor)

    def _manager(self, args, controller, engine_nodes=None, **_kwargs):
        self.pool_size = args.max_sample_pool_size

        def run():
            samples = {f"eval_{s['data_id']}": s for s in self.eval}
            samples.update({s["data_id"]: s for s in self.train})
            entries = controller.get_prompts.remote(100)
            self.inferred = [entry.data_id for entry in entries]
            for index, entry in enumerate(entries if self.produces else []):
                seq_len = samples[entry.data_id]["input_ids"].numel()
                metadata = {"source": "test"}
                if engine_nodes:
                    metadata[ENGINE_NODES] = engine_nodes[index % len(engine_nodes)]
                output = InferenceOutput(
                    data_id=entry.data_id,
                    mooncake_key=entry.data_id,
                    tensor_shapes={"input_ids": (1, seq_len), "hidden_states": (1, seq_len, 6)},
                    metadata=metadata,
                )
                controller.push_inference_results.remote([output])

        status = {"prompt_buffer_size": 0, "pending_tasks": 0}
        target = SimpleNamespace(run=run, get_status=lambda: status)
        return _Remote(self, self.driver, target)

    def capture(self, *, storage="pt", sharded=True, args=None, output=OUTPUT, **kwargs):
        values = {
            "target_model_path": "org/model",
            "inference_engine_type": "sgl",
            "last_hidden_states_prenorm": False,
            "aux_hidden_states_layers": [1, 2, 3],
            "offline_storage_backend": storage,
            "offline_checksum": False,
            "offline_disk_limit_gb": None,
            "offline_disk_reserve_gb": 10.0,
            "offline_shard_across_nodes": sharded,
            "train_data_path": "train",
            "eval_data_path": "eval",
            "inference_num_gpus_per_node": 1,
        }
        self.saves, self.inferred = 0, []
        controller_class = training_controller.AsyncTrainingController
        engines = [
            _Remote(self, n, SimpleNamespace(get_node_ip=lambda n=n: self.nodes[n]))
            for n in self.engines[:: (args or {}).get("sglang_nnodes", 1)]
        ]

        def create_controller(*controller_args):
            with patch.object(training_controller, "Queue", Queue):
                local = _local_class(controller_class)(*controller_args)
            return _Remote(self, self.driver, local)

        def create_placement_groups(*_args, **_kwargs):
            if not self.has_gpus:
                raise RuntimeError("Timed out waiting for GPUs")
            self.nodes.update(self.joining)
            self.during_placement()
            gpus = list(range(len(self.engines)))
            return {"inference": (None, gpus, gpus)}

        def create_inference_engines(*_args):
            self.during_engine_start()
            return engines

        buffers = []

        def reuse_buffers(key, *_args, **_kwargs):
            """Mooncake can use the memory of a sample again after the sample is removed."""
            self.removed.append(key)
            for tensor in buffers:
                tensor.fill_(-1)

        def get_tensors(key, shapes, **_kwargs):
            names = shapes.keys() & self.tensor_names
            tensors = {name: torch.zeros(shapes[name]) for name in names}
            buffers.extend(tensors.values())
            return MagicMock(to_tensor_dict=lambda: tensors)

        ray = MagicMock(get=_get, put=lambda value: value)
        # A save only counts as finished once the capture waits for it.
        ray.wait = lambda refs, timeout=None, **_: (
            ([], refs) if timeout == 0 else (refs[:1], refs[1:])
        )
        ray.nodes = lambda: [
            {"NodeID": node, "NodeManagerAddress": address, "Alive": node not in self.dead}
            | {"Labels": self.labels.get(node, {})}
            for node, address in self.nodes.items()
        ]
        ray.get_runtime_context.return_value.get_node_id.return_value = self.driver
        saver_class = MagicMock()
        saver_class.options.side_effect = lambda node, runtime_env: SimpleNamespace(
            remote=lambda *a, **options: self._saver(node, *a, env=runtime_env, **options)
        )
        lock_class = MagicMock()
        lock_class.options.side_effect = lambda node: SimpleNamespace(
            remote=lambda *a: self._lock(node, *a)
        )
        saver_class.remote.side_effect = lambda *a, **options: self._saver(
            self.saver_node, *a, **options
        )
        draft = Namespace(vocab_size=10, draft_vocab_size=self.draft_vocab_size)
        patches = {
            "ray": ray,
            "OfflineSavingActor": saver_class,
            "AsyncTrainingController": MagicMock(),
            "AsyncInferenceManager": MagicMock(),
            "NodeAffinitySchedulingStrategy": MagicMock(),
            "_get_draft_model_config": lambda _args: draft,
            "_validate_and_configure_dflash": MagicMock(),
            "_ensure_ray_initialized": MagicMock(),
            "create_placement_groups": create_placement_groups,
            "placement_group_table": lambda _group: {
                "bundles_to_node_id": dict(enumerate(self.engines))
            },
            "launch_mooncake_master": MagicMock(),
            "build_mooncake_config": MagicMock(),
            "create_inference_engines": create_inference_engines,
            "_safe_training_cleanup": MagicMock(),
        }
        self.cleanup = patches["_safe_training_cleanup"]
        patches["AsyncTrainingController"].options.return_value.remote = create_controller
        patches["AsyncInferenceManager"].remote = self._manager
        with (
            self.on(self.driver),
            patch.multiple(generate, **patches),
            patch.multiple(
                sharded_capture,
                ray=ray,
                OfflineSavingActor=saver_class,
                _ShardLock=lock_class,
                _on_node=lambda node: {"node": node},
                _run_on_homes=self._run_on_homes,
                try_on_nodes=self._try_on_nodes,
            ),
            patch.object(_local_class(saving_actor.OfflineSavingActor), "_connect") as connect,
            patch(
                "torchspec.controller.training_controller.load_conversation_dataset",
                lambda a: list(self.train if a.train_data_path == "train" else self.eval),
            ),
            patch("torchspec.offline.dataset.get_target_num_hidden_layers", lambda _args: 8),
            patch("torchspec.offline.disk_budget.free_disk_bytes", self._free_disk_bytes),
        ):
            connect.return_value.get.side_effect = get_tensors
            connect.return_value.remove_eagle3_tensors.side_effect = reuse_buffers
            return generate.materialize(Namespace(**{**values, **(args or {})}), output, **kwargs)


@pytest.fixture
def cluster(tmp_path):
    # The driver has neither the lowest address nor the lowest node id.
    return _Cluster(tmp_path, {"n2": "10.0.0.2", "n3": "10.0.0.3", "n1": "10.0.0.1"})


ALL_IDS = {"t0", "t1", "t2", "t3", "t4", "t5", "eval_e0", "eval_e1"}


@STORAGES
def test_every_sample_is_saved_on_the_node_that_produced_it(cluster, storage):
    cluster.engines = ["n1", "n1", "n3"]  # Uneven, so balancing the nodes would not match.
    assert cluster.capture(storage=storage) == {"train": 6, "eval": 2}

    index = load_shard_index(cluster.capture_dir("n2"))
    # The driver runs no engine, so it only gets the index.
    assert cluster.holders() == {"n1", "n3"}
    for node, shard in zip(("n1", "n3"), index.shards, strict=True):
        assert shard["shard_id"].startswith({"n1": "shard-00-", "n3": "shard-01-"}[node])
        check_local_shard(OfflineDataset(cluster.capture_dir(node)), shard)
        assert not (cluster.capture_dir(node) / "shards.json").exists()
    saved = Counter(data_id for node in ("n1", "n3") for data_id in cluster.ids(node))
    assert saved == Counter(ALL_IDS)
    for position, data_id in enumerate(cluster.inferred):
        assert data_id in cluster.ids(cluster.engines[position % 3])
    # Rows are in dataset order, although training data is shuffled for the capture.
    assert [row["data_id"] for row in index.rows("train")] == [f"t{i}" for i in range(6)]
    assert [row["data_id"] for row in index.rows("eval")] == ["eval_e0", "eval_e1"]
    assert all(row["input_digest"] for row in index.entries)
    record = OfflineDataset(cluster.capture_dir("n1")).load(min(cluster.ids("n1")))
    assert record["metadata"] == {"source": "test"}


def test_an_engine_that_spans_nodes_fills_its_own_nodes_evenly(cluster):
    cluster.nodes["n4"] = "10.0.0.4"
    cluster.train, cluster.eval = [_sample(f"t{i}", 10) for i in range(16)], []
    cluster.engines = ["n1", "n2", "n3", "n4"]  # Two engines on two nodes each.
    cluster.capture(args={"sglang_nnodes": 2})
    assert [len(cluster.ids(node)) for node in cluster.engines] == [4, 4, 4, 4]
    first = {cluster.inferred[i] for i in range(0, 16, 2)}
    assert cluster.ids("n1") | cluster.ids("n2") == first


def test_samples_that_share_an_id_are_saved_once(cluster):
    cluster.train = [_sample("same"), _sample("same", fill=2), _sample("other")]
    assert cluster.capture() == {"train": 2, "eval": 2}
    assert sum("same" in cluster.ids(node) for node in cluster.nodes) == 1


@STORAGES
def test_a_stopped_capture_has_no_index_and_resumes_across_nodes(cluster, storage):
    cluster.stop_after = 5
    with pytest.raises(RuntimeError, match="capture stopped"):
        cluster.capture(storage=storage)
    saved = {node: cluster.ids(node) for node in cluster.nodes}
    assert sum(map(len, saved.values())) == 5
    assert not list(cluster.root.rglob("shard.json")) + list(cluster.root.rglob("shards.json"))

    # The driver is another node now, and one node came back with another address.
    cluster.stop_after, cluster.driver, cluster.nodes["n3"] = None, "n1", "10.0.0.9"
    assert cluster.capture(storage=storage) == {"train": 6, "eval": 2}
    assert set(cluster.inferred) == ALL_IDS - set().union(*saved.values())
    assert len(cluster.inferred) == 3
    assert all(saved[node] <= cluster.ids(node) for node in cluster.nodes)
    index = load_shard_index(cluster.capture_dir("n1"))
    assert {row["data_id"] for row in index.entries} == ALL_IDS
    assert read_shard(cluster.capture_dir("n2"))["shard_id"].startswith("shard-00-")


def test_a_capture_stopped_before_publishing_needs_no_inference(cluster):
    with patch.object(sharded_capture, "write_shard_index", side_effect=OSError("stopped")):
        with pytest.raises(OSError, match="stopped"):
            cluster.capture()
    assert load_shard_index(cluster.capture_dir("n2")) is None
    cluster.has_gpus = False
    assert cluster.capture() == {"train": 6, "eval": 2}
    assert cluster.inferred == []
    assert len(load_shard_index(cluster.capture_dir("n2")).entries) == 8


def test_a_capture_that_lost_a_sample_gets_no_index(cluster):
    cluster.lost = "t3"
    with pytest.raises(ValueError, match="No shard holds 1 samples, for example 't3'"):
        cluster.capture()
    assert not list(cluster.root.rglob("shards.json"))
    cluster.lost = None
    assert cluster.capture() == {"train": 6, "eval": 2}
    assert cluster.inferred == ["t3"]


def test_samples_another_run_saves_during_the_wait_for_gpus_are_kept(cluster):
    cluster.stop_after = 3
    with pytest.raises(RuntimeError, match="capture stopped"):
        cluster.capture()
    cluster.stop_after = None
    other = _Cluster(cluster.root, cluster.nodes)
    cluster.during_placement = other.capture
    assert cluster.capture() == {"train": 6, "eval": 2}
    assert len(other.inferred) == 5 and cluster.inferred == []
    assert len(load_shard_index(cluster.capture_dir("n2")).entries) == 8


def test_input_saved_by_another_run_during_the_wait_for_gpus_is_checked(cluster):
    other = _Cluster(cluster.root, cluster.nodes)
    other.train[0]["input_ids"] += 1
    cluster.during_placement = other.capture
    with pytest.raises(ValueError, match="have different input in this run"):
        cluster.capture()


@STORAGES
def test_a_shard_that_changes_while_the_engines_start_stops_the_capture(cluster, storage):
    other = _Cluster(cluster.root, cluster.nodes)
    cluster.during_engine_start = lambda: other.capture(storage=storage)
    with pytest.raises(RuntimeError, match="changed while the engines started"):
        cluster.capture(storage=storage)
    assert cluster.inferred == []
    cluster.during_engine_start = lambda: None
    assert cluster.capture(storage=storage) == {"train": 6, "eval": 2}
    assert cluster.inferred == []


def _add_data(cluster):
    cluster.train = [*cluster.train, _sample("t6")]


@pytest.mark.parametrize("overwrite", [True, False])
@pytest.mark.parametrize("busy", ["n1", "n2", "n3"])
def test_a_run_beside_another_capture_changes_nothing(cluster, busy, overwrite):
    cluster.capture(storage="segment")
    _add_data(cluster)
    files = cluster.files()
    writer = OfflineDataset(cluster.capture_dir(busy))
    writer.open_writer()
    try:
        where = f"Node {cluster.nodes[busy]}: " if overwrite else ""
        with pytest.raises(RuntimeError, match=f"^{where}Another process is writing"):
            cluster.capture(storage="segment", overwrite=overwrite)
        assert cluster.files() == files
    finally:
        writer.close()
    assert cluster.capture(storage="segment", overwrite=overwrite) == {"train": 7, "eval": 2}


def test_an_overwrite_keeps_every_node_locked_until_the_last_is_cleared(cluster):
    cluster.capture(storage="segment")
    files = cluster.files()
    clear, locked = segment_store.clear_dataset, []

    def lost(root, fd, *last):
        # A cleared shard cannot be opened, so only look at the journal that carries the lock.
        for node in cluster.nodes:
            with pytest.raises(RuntimeError, match="Another process is writing"):
                segment_store.lock_dataset(cluster.capture_dir(node).resolve())
        locked.append(root)
        if len(locked) == 3:
            raise OSError("node lost")
        clear(root, fd, *last)

    with patch.object(segment_store, "clear_dataset", lost):
        with pytest.raises(OSError, match="node lost"):
            cluster.capture(storage="segment", overwrite=True)
    assert len(locked) == 3 and cluster.files() != files
    with pytest.raises(ValueError):
        cluster.capture(storage="segment")  # Only part of the old capture is left.
    # The locks are free again, and another overwrite finishes the job.
    assert cluster.capture(storage="segment", overwrite=True) == {"train": 6, "eval": 2}


def test_an_overwrite_also_locks_a_shard_without_a_journal(cluster):
    """Another capture has created the shard, but its saver has not started to write."""
    cluster.capture(storage="segment")
    (cluster.capture_dir("n1") / "journal.log").unlink()
    clear, writer = segment_store.clear_dataset, OfflineDataset(cluster.capture_dir("n1"))

    def clear_as_the_saver_starts(root, fd, *last):
        with pytest.raises(RuntimeError, match="Another process is writing"):
            writer.open_writer()
        clear(root, fd, *last)

    with patch.object(segment_store, "clear_dataset", clear_as_the_saver_starts):
        assert cluster.capture(storage="segment", overwrite=True) == {"train": 6, "eval": 2}


def test_a_node_lost_before_all_are_locked_deletes_nothing(cluster):
    cluster.capture(storage="segment")
    files = cluster.files()
    lock, calls = segment_store.lock_dataset, []

    def lost(root):
        calls.append(root)
        if len(calls) == 2:
            raise OSError("node lost")
        return lock(root)

    with patch.object(segment_store, "lock_dataset", lost):
        with pytest.raises(OSError, match="node lost"):
            cluster.capture(storage="segment", overwrite=True)
    assert cluster.files() == files
    assert cluster.capture(storage="segment", overwrite=True) == {"train": 6, "eval": 2}


@STORAGES
def test_a_run_that_another_one_took_over_stops_before_inference(cluster, storage):
    def other_run_stops_while_its_engines_start():
        cluster.during_engine_start = MagicMock(side_effect=RuntimeError("stopped"))
        with pytest.raises(RuntimeError, match="stopped"):
            cluster.capture(storage=storage)

    cluster.during_engine_start = other_run_stops_while_its_engines_start
    with pytest.raises(RuntimeError, match="Another capture changed .* on node 10.0.0.2 after"):
        cluster.capture(storage=storage)
    assert cluster.inferred == []
    cluster.during_engine_start = lambda: None
    assert cluster.capture(storage=storage) == {"train": 6, "eval": 2}


def test_a_run_that_another_one_took_over_is_not_published(cluster):
    flush = sharded_capture.ShardSavers.flush

    def flush_beside_another_run(savers):
        flush(savers)
        path = cluster.capture_dir("n1") / "shard_plan.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"revision": "other"}))

    with patch.object(sharded_capture.ShardSavers, "flush", flush_beside_another_run):
        with pytest.raises(RuntimeError, match="Another capture changed .* on node 10.0.0.1 after"):
            cluster.capture()
    assert not (cluster.capture_dir("n2") / "shards.json").exists()


def test_a_resume_continues_on_the_node_that_has_stored_the_least(cluster):
    # With room for every sample among the pending ones, no saver is too busy to get one.
    args = {"offline_storage_node_ips": ["10.0.0.1", "10.0.0.3"], "max_sample_pool_size": 40}
    cluster.train, cluster.eval = [_sample("t0", 100)], []
    cluster.capture(args=args)
    (first,) = [node for node in ("n1", "n3") if cluster.ids(node)]
    cluster.train += [_sample(f"t{i}", 10) for i in range(1, 5)]
    cluster.capture(args=args)
    assert cluster.ids(first) == {"t0"}


def test_savers_get_the_environment_of_the_command(cluster, monkeypatch):
    monkeypatch.setenv("MC_LOG_LEVEL", "INFO")
    cluster.capture()
    assert cluster.saver_env["env_vars"]["MC_LOG_LEVEL"] == "INFO"


def test_a_saver_that_cannot_start_stops_the_capture_before_inference(cluster):
    cluster.broken_saver = "n3"
    with pytest.raises(RuntimeError, match="no Mooncake here"):
        cluster.capture()
    assert cluster.inferred == []


@pytest.mark.parametrize("sharded", [True, False])
def test_the_engines_are_shut_down_if_a_saver_cannot_start(cluster, sharded):
    cluster.broken_saver = "n2"
    controller = _local_class(training_controller.AsyncTrainingController)
    with patch.object(controller, "shutdown") as shutdown:
        with pytest.raises(RuntimeError, match="no Mooncake here"):
            cluster.capture(sharded=sharded)
    _args, manager, manager_future, engines = cluster.cleanup.call_args.args
    assert (manager, manager_future, len(engines)) == (None, None, 3)
    shutdown.assert_called_once()


def test_a_sample_leaves_the_pool_only_if_it_fits_the_pending_limit(cluster):
    created, pending = [], []

    def create(*args, **kwargs):
        created.append(savers(*args, **kwargs))
        return created[-1]

    def record(dispatch):
        def dispatch_and_record(self):
            dispatched = dispatch(self)
            if dispatched:
                pending.append(len(created[0].pending))
            return dispatched

        return dispatch_and_record

    savers = sharded_capture.ShardSavers
    controller = _local_class(training_controller.AsyncTrainingController)
    with (
        patch.object(generate, "ShardSavers", side_effect=create),
        patch.multiple(
            controller,
            try_dispatch_batch=record(controller.try_dispatch_batch),
            try_dispatch_eval_batch=record(controller.try_dispatch_eval_batch),
        ),
    ):
        cluster.capture(args={"max_sample_pool_size": 4})
    assert len(pending) == 8
    assert max(pending) + 1 == created[0].max_pending == 2


def test_a_failed_save_is_reported_before_the_limit_is_reached():
    def get(refs):
        if refs == ["failed"]:
            raise OSError("disk full")
        return refs

    def wait(refs, num_returns=1, timeout=None):
        assert (num_returns, timeout) == (2, 0)  # Waiting longer would hold up the inference.
        return ["failed"], ["running"]

    savers = object.__new__(sharded_capture.ShardSavers)
    saves = {
        ref: sharded_capture._Save(("a", "/data"), "train", ref, 4) for ref in ("running", "failed")
    }
    savers.max_pending, savers.pending, savers.backlog = 32, saves, Counter({("a", "/data"): 2})
    with patch.object(sharded_capture, "ray", MagicMock(get=get, wait=wait)):
        with pytest.raises(OSError, match="disk full"):
            savers.wait_for_slot()
    assert list(savers.pending) == ["running"]


def test_a_busy_saver_does_not_hold_up_the_others():
    submitted, waits = [], []

    def start_saver(node):
        def save(_split, sample, _input_digest):
            submitted.append((node, sample.data_id))
            return sample.data_id

        counts = SimpleNamespace(remote=lambda: {"train": 0, "eval": 0})
        return SimpleNamespace(counts=counts, save_if_room=SimpleNamespace(remote=save))

    def wait(refs, timeout=None, **_kwargs):
        if timeout == 0:
            return [], refs
        waits.append(len(submitted))
        return refs[-1:], refs[:-1]  # The newest finishes first; the first saver is stuck.

    ray = MagicMock(get=lambda value: value, wait=wait)
    actor = MagicMock()
    actor.options.side_effect = lambda node, runtime_env: SimpleNamespace(
        remote=lambda *_, **_options: start_saver(node)
    )
    homes = [("a", "/data"), ("b", "/data")]
    capture = SimpleNamespace(
        storage_homes=homes,
        addresses={"a": "a", "b": "b"},
        owners={},
        metadata=dict.fromkeys(homes, {}),
        options={"disk": None, "storage": "pt"},
        tokens=dict.fromkeys(homes, 0),
        no_room={},
        output_dir="/data",
        overwrite=False,
        check_unchanged=lambda: None,
        _where=lambda home: home[0],
    )
    queue = Queue()
    for index, node in enumerate("aaabbb"):
        shapes = {"input_ids": (1, 4)}
        metadata = {ENGINE_NODES: [node]}
        queue.put(SimpleNamespace(data_id=index, metadata=metadata, tensor_shapes=shapes))
    with patch.multiple(
        sharded_capture, ray=ray, OfflineSavingActor=actor, _on_node=lambda node: {"node": node}
    ):
        savers = sharded_capture.ShardSavers(
            capture, None, {"train": {}}, {"train": queue}, max_pending=4
        )
        for _ in range(6):
            savers.wait_for_slot()
            savers.save_from_queue("train")
    assert submitted == [("a", 0), ("a", 1), ("a", 2), ("b", 3), ("b", 4), ("b", 5)]
    assert waits == [4, 5]


@pytest.mark.parametrize(("configured", "limits"), [(0, (16, 16)), (10, (5, 5)), (1, (1, 1))])
def test_waiting_samples_share_the_configured_pool_limit(cluster, configured, limits):
    savers = sharded_capture.ShardSavers
    args = {"max_sample_pool_size": configured, "inference_batch_size": 8}
    with patch.object(generate, "ShardSavers", side_effect=savers) as create:
        cluster.capture(args=args)
    assert (cluster.pool_size, create.call_args.kwargs["max_pending"]) == limits


def test_a_node_that_returns_during_the_wait_for_gpus_can_resume(cluster):
    cluster.capture()
    cluster.train.append(_sample("new"))
    cluster.joining = {"n3": cluster.nodes.pop("n3")}
    assert cluster.capture() == {"train": 7, "eval": 2}


def test_a_missing_node_is_named_even_if_the_wait_for_gpus_times_out(cluster):
    cluster.capture()
    cluster.nodes.pop("n3")
    cluster.has_gpus = False
    with patch.object(generate, "logger") as logger:
        with pytest.raises(RuntimeError, match="Timed out waiting for GPUs"):
            cluster.capture()
    assert re.search(r"shard-02-\w+ on node 10\.0\.0\.3", str(logger.warning.call_args.args[1]))


def test_a_missing_node_is_refused_by_name(cluster):
    cluster.capture()
    cluster.train.append(_sample("new"))
    del cluster.nodes["n3"]
    cluster.engines.remove("n3")
    files = cluster.files()
    with pytest.raises(ValueError, match=r"without shard-02-\w+ on node 10\.0\.0\.3\."):
        cluster.capture()
    assert cluster.files() == files

    # A node that lost its disk is as bad as one that is gone.
    cluster.nodes["n3"], cluster.disks["n3"] = "10.0.0.3", "empty"
    with pytest.raises(ValueError, match=r"without shard-02-\w+ on node 10\.0\.0\.3\."):
        cluster.capture()
    assert cluster.files() == files
    assert cluster.capture(overwrite=True) == {"train": 7, "eval": 2}


def test_more_data_and_another_node_extend_a_capture(cluster):
    cluster.capture()
    cluster.train.append(_sample("new"))
    cluster.nodes["n0"] = "10.0.0.0"
    cluster.engines = ["n0"]
    cluster.stop_after = 0
    with pytest.raises(RuntimeError, match="capture stopped"):
        cluster.capture()
    assert not list(cluster.root.rglob("shards.json"))  # The old index no longer fits.

    cluster.stop_after = None
    assert cluster.capture() == {"train": 7, "eval": 2}
    assert cluster.inferred == ["new"]
    assert cluster.ids("n0") == {"new"}
    assert read_shard(cluster.capture_dir("n0"))["shard_id"].startswith("shard-03-")
    assert load_shard_index(cluster.capture_dir("n2")).rows("train")[-1]["data_id"] == "new"


def test_a_resume_with_other_input_or_settings_is_refused_before_writing(cluster):
    cluster.capture()
    files = cluster.files()
    (changed,) = [i for i, s in enumerate(cluster.train) if s["data_id"] in cluster.ids("n3")][:1]
    cluster.train[changed]["input_ids"] += 1
    cluster.train.append(_sample("new"))
    with pytest.raises(ValueError, match="have different input in this run"):
        cluster.capture()
    with pytest.raises(ValueError, match="target_model_path was 'org/model'"):
        cluster.capture(args={"target_model_path": "org/other"})
    cluster.draft_vocab_size = 5
    with pytest.raises(ValueError, match="does not work with a reduced draft vocabulary"):
        cluster.capture(allow_changed_input=True)
    assert cluster.files() == files
    cluster.draft_vocab_size = 10
    assert cluster.capture(allow_changed_input=True) == {"train": 7, "eval": 2}


@pytest.mark.parametrize(
    ("before", "now"),
    [("vllm", "vllm"), ("vllm", "sgl"), ("sgl", "vllm"), ("sgl", "sgl"), (None, "sgl")],
)
def test_a_resume_notices_samples_above_the_length_limit(cluster, before, now):
    """vLLM used to save them. The longest sample has 9 tokens."""
    options = {"args": {"inference_engine_type": before or "sgl", "max_seq_length": 9}}
    cluster.capture(**options)
    if before is None:  # As before datasets recorded how they were captured.
        for path in cluster.root.rglob("dataset.json"):
            metadata = json.loads(path.read_text())
            del metadata["capture"]
            path.write_text(json.dumps(metadata))
    cluster.train.append(_sample("new", seq_len=3))
    files = cluster.files()
    options["args"] = {"inference_engine_type": now, "max_seq_length": 8}
    if (before, now) != ("sgl", "sgl"):
        with pytest.raises(ValueError, match="1 samples .* longer than max_seq_length"):
            cluster.capture(**options)
        assert cluster.files() == files
        options["allow_changed_input"] = True
    assert cluster.capture(**options) == {"train": 7, "eval": 2}
    assert cluster.inferred == ["new"]


def test_a_resume_notices_an_overlong_sample_that_left_the_data(cluster):
    """Training still reads it. A shard gets only the digests of samples in this run's data."""
    options = {"args": {"inference_engine_type": "vllm", "max_seq_length": 9}}
    cluster.capture(**options)
    cluster.train.pop()  # t5, the only sample with 9 tokens.
    options["args"]["max_seq_length"] = 8
    with pytest.raises(ValueError, match="1 samples .* for example 't5'"):
        cluster.capture(**options)


def test_nodes_that_share_the_output_path_are_refused(cluster):
    cluster.disks = {"n3": "shared", "n1": "shared"}
    with pytest.raises(ValueError, match="Several nodes see the same files"):
        cluster.capture()
    assert cluster.files() == {}


def test_sharded_and_single_captures_do_not_mix(cluster):
    cluster.capture()
    files = cluster.files()
    with pytest.raises(ValueError, match="holds part of a sharded capture"):
        cluster.capture(sharded=False)
    assert cluster.files() == files

    assert cluster.capture(sharded=False, overwrite=True) == {"train": 6, "eval": 2}
    with pytest.raises(ValueError, match="10.0.0.2 holds a dataset that is not part"):
        cluster.capture()


@pytest.mark.parametrize("left", ["shard_plan.json", "shards.json", "shard.json"])
def test_a_single_capture_is_refused_beside_any_file_of_a_sharded_one(cluster, left):
    cluster.capture()
    for path in cluster.capture_dir("n2").iterdir():
        if path.is_file() and path.name != left:
            path.unlink()
    files = cluster.files()
    with pytest.raises(ValueError, match="holds part of a sharded capture"):
        cluster.capture(sharded=False)
    assert cluster.files() == files


@STORAGES
def test_a_saver_gets_only_the_digests_of_its_samples(cluster, storage):
    cluster.capture(storage=storage)
    assert cluster.saver_digests == [None] * 3
    rows = [
        row
        for node in cluster.holders()
        for split in ("train", "eval")
        for row in OfflineDataset(cluster.capture_dir(node)).rows(split)
    ]
    assert len(rows) == len(ALL_IDS) and all(row.get("input_digest") for row in rows)


def test_shards_of_different_captures_are_refused(cluster):
    cluster.capture()
    away = cluster.nodes.pop("n3")
    cluster.engines.remove("n3")
    cluster.capture(overwrite=True)
    cluster.nodes["n3"] = away
    with pytest.raises(ValueError, match="shards of different captures"):
        cluster.capture()


@STORAGES
def test_the_default_still_writes_one_dataset_on_the_driver(cluster, storage):
    assert cluster.capture(storage=storage, sharded=False) == {"train": 6, "eval": 2}
    assert cluster.ids("n2") == ALL_IDS
    assert [path.name for path in cluster.root.iterdir()] == ["n2"]
    names = {path.name for path in cluster.capture_dir("n2").iterdir()}
    expected = {"pt": {"manifest.jsonl", "samples"}, "segment": {"journal.log", "segments"}}
    assert names == {"dataset.json"} | expected[storage]


def test_the_inference_manager_names_the_node_of_each_engine():
    async def outputs(**kwargs):
        return [{"mooncake_key": data_id} for data_id in kwargs["data_id"]]

    engines = [MagicMock(), MagicMock()]
    for engine in engines:
        engine.generate.remote = outputs
    manager_class = _local_class(inference_manager.AsyncInferenceManager)

    async def nodes(**kwargs):
        manager = manager_class(Namespace(), MagicMock(), engines, **kwargs)
        found = []
        for data_id in ("a", "b", "c"):
            ((entry, output),) = await manager._dispatch_batch([InferenceInput(data_id, "text")])
            result = manager._parse_engine_output(entry, output)
            found.append(result.metadata.get(ENGINE_NODES))
        return found

    with patch.object(inference_manager.ray, "put", lambda value: value):
        assert asyncio.run(nodes(engine_nodes=["x", "y"])) == ["x", "y", "x"]
        assert asyncio.run(nodes()) == [None] * 3


def test_a_batch_for_several_engines_names_the_node_of_each_sample():
    async def outputs(**kwargs):
        return [{"mooncake_key": data_id} for data_id in kwargs["data_id"]]

    async def fail(**_kwargs):
        raise RuntimeError("engine failed")

    engines = [MagicMock(), MagicMock(), MagicMock()]
    for engine, generate_batch in zip(engines, (outputs, fail, outputs), strict=True):
        engine.generate.remote = generate_batch
    entries = [
        InferenceInput(data_id, "text", metadata={"offline_shard": shard})
        for data_id, shard in (("a", "s0"), ("b", "s1"), ("c", "s2"), ("d", "s0"))
    ]
    args = Namespace(offline_engine_shards=["s0", "s1", "s2"])

    async def nodes():
        manager = _local_class(inference_manager.AsyncInferenceManager)(
            args, MagicMock(), engines, engine_nodes=[["x"], ["y"], ["z"]]
        )
        return [
            output and output.metadata[ENGINE_NODES]
            for pair in await manager._dispatch_batch(entries)
            for output in [manager._parse_engine_output(*pair)]
        ]

    with patch.object(inference_manager.ray, "put", lambda value: value):
        assert asyncio.run(nodes()) == [["x"], None, ["z"], ["x"]]


@STORAGES
def test_training_opens_only_a_finished_capture_on_the_node_with_the_index(cluster, storage):
    cluster.stop_after = 5
    with pytest.raises(RuntimeError, match="capture stopped"):
        cluster.capture(storage=storage)
    for node in cluster.nodes:
        with pytest.raises(ValueError, match="not finished"):
            open_training_dataset(cluster.capture_dir(node))
    cluster.stop_after = None
    cluster.capture(storage=storage)
    index = open_training_dataset(cluster.capture_dir("n2"))
    assert [row["data_id"] for row in index.rows("train")] == [f"t{i}" for i in range(6)]
    for node in ("n1", "n3"):
        with pytest.raises(ValueError, match="Start training on the node that has shards.json"):
            open_training_dataset(cluster.capture_dir(node))


@pytest.mark.parametrize("step", ["_write_plan", "_open_shard"])
@pytest.mark.parametrize("finished", range(3))
@pytest.mark.parametrize("overwrite", [False, True])
def test_a_crash_while_shards_are_created_can_resume(cluster, step, finished, overwrite):
    if overwrite:
        cluster.capture()
    function, calls = getattr(sharded_capture, step), []

    def crash(*args):
        if len(calls) == finished:
            raise OSError("crash")
        calls.append(args)
        return function(*args)

    with patch.object(sharded_capture, step, crash), pytest.raises(OSError, match="crash"):
        cluster.capture(overwrite=overwrite)
    assert cluster.capture() == {"train": 6, "eval": 2}
    assert set(cluster.inferred) == ALL_IDS


def test_nodes_that_join_during_the_wait_for_gpus_are_part_of_an_overwrite(cluster):
    cluster.capture()
    cluster.joining = {"n3": cluster.nodes.pop("n3"), "n9": "10.0.0.9"}
    cluster.engines = ["n9"]
    # n3 comes back with its old shard, which the overwrite has to replace too.
    assert cluster.capture(overwrite=True) == {"train": 6, "eval": 2}
    assert cluster.ids("n9") == ALL_IDS
    assert cluster.holders() == {"n9"}
    left = {path.name: data for path, data in cluster.files().items() if "n3" in path.parts}
    assert left == {"journal.log": b""}  # It carried the lock.


def test_nodes_that_return_during_the_wait_for_gpus_have_their_input_checked(cluster):
    cluster.capture()
    cluster.nodes["n0"], cluster.driver = "10.0.0.0", "n0"
    write_plan, calls = sharded_capture._write_plan, []

    def crash(output_dir, plan, is_locked):
        if calls:
            raise OSError("crash")
        calls.append(plan)
        write_plan(output_dir, plan, is_locked)

    with patch.object(sharded_capture, "_write_plan", crash), pytest.raises(OSError):
        cluster.capture()
    cluster.joining = {node: cluster.nodes.pop(node) for node in ("n1", "n2", "n3")}
    cluster.train[0]["input_ids"] += 1
    files = cluster.files()
    with pytest.raises(ValueError, match="have different input in this run"):
        cluster.capture()
    assert cluster.files() == files


def test_a_new_driver_shard_is_named_in_every_plan_after_a_crash(cluster):
    cluster.capture()
    cluster.nodes["n0"], cluster.driver = "10.0.0.0", "n0"
    cluster.engines.append("n0")
    cluster.train.append(_sample("t6"))
    write_plan, calls = sharded_capture._write_plan, []

    def crash(output_dir, plan, is_locked):
        if len(calls) == 1:
            raise OSError("crash")
        calls.append(plan)
        write_plan(output_dir, plan, is_locked)

    with patch.object(sharded_capture, "_write_plan", crash), pytest.raises(OSError):
        cluster.capture()
    assert cluster.capture() == {"train": 7, "eval": 2}
    assert [path.parent.parent.name for path in cluster.root.rglob("shards.json")] == ["n0"]
    del cluster.nodes["n0"]
    cluster.driver, cluster.engines = "n2", ["n2"]
    with pytest.raises(ValueError, match="without shard-03"):
        cluster.capture()


def test_a_node_added_before_a_crash_cannot_continue_without_the_old_shards(cluster):
    cluster.capture()
    cluster.nodes["n9"] = "10.0.0.9"
    cluster.engines.append("n9")
    cluster.train.append(_sample("t6"))
    open_shard = sharded_capture._open_shard

    def crash(*args):
        if os.environ["HOME"].endswith("n9"):
            raise OSError("crash")
        return open_shard(*args)

    with patch.object(sharded_capture, "_open_shard", crash):
        with pytest.raises(OSError, match="crash"):
            cluster.capture()
    cluster.nodes, cluster.driver, cluster.engines = {"n9": "10.0.0.9"}, "n9", ["n9"]
    with pytest.raises(ValueError, match="cannot resume without shard-00"):
        cluster.capture()
    assert cluster.inferred == []


def test_a_published_shard_that_lost_a_sample_is_reported(cluster):
    cluster.capture()
    lost = cluster.train.pop(0)["data_id"]
    node = next(node for node in cluster.nodes if lost in cluster.ids(node))
    manifest = cluster.capture_dir(node) / "manifest.jsonl"
    rows = manifest.read_text().splitlines(keepends=True)

    def warnings():
        with patch.object(sharded_capture.logger, "warning") as warning:
            cluster.capture()
        messages = [call.args[0] % call.args[1:] for call in warning.call_args_list]
        return [message for message in messages if "after the capture was published" in message]

    assert warnings() == []
    manifest.write_text("".join(row for row in rows if f'"{lost}"' not in row))
    (message,) = warnings()
    assert f"on node {cluster.nodes[node]} changed" in message


def test_a_relative_output_path_is_refused(cluster):
    with pytest.raises(ValueError, match="needs an absolute output path"):
        cluster.capture(output="capture")


@STORAGES
def test_samples_without_their_dataset_description_are_refused(cluster, storage):
    cluster.capture(storage=storage)
    (cluster.capture_dir("n3") / "dataset.json").unlink()
    files = cluster.files()
    with pytest.raises(ValueError, match="10.0.0.3 holds samples but no dataset.json"):
        cluster.capture(storage=storage)
    assert cluster.files() == files


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"offline_checksum": True}, "checksum requires"),
        ({"aux_hidden_states_layers": [1, 2]}, "the draft model takes 3"),
    ],
)
def test_an_invalid_overwrite_deletes_nothing(cluster, args, message):
    cluster.capture()
    files = cluster.files()
    with pytest.raises(ValueError, match=message):
        cluster.capture(args=args, overwrite=True)
    assert cluster.files() == files


def _add_storage(cluster, count=2):
    """Nodes that run no engine; the last ones added have the label pool=storage."""
    names = [f"s{i}" for i in range(count)]
    cluster.nodes.update({name: f"10.0.1.{i}" for i, name in enumerate(names)})
    cluster.labels.update({name: {"pool": "storage", "name": name} for name in names})
    return names


IPS, LABELS = (
    {"offline_storage_node_ips": ["10.0.1.1", "10.0.1.0"]},
    {"offline_storage_node_selectors": [{"pool": "storage"}]},
)


@STORAGES
@pytest.mark.parametrize("listed", [IPS, LABELS])
def test_listed_nodes_store_everything_wherever_the_engines_run(cluster, storage, listed):
    names = _add_storage(cluster)
    assert cluster.capture(storage=storage, args=listed) == {"train": 6, "eval": 2}
    assert cluster.holders() == set(names)
    assert cluster.ids("s0") | cluster.ids("s1") == ALL_IDS
    index = open_training_dataset(cluster.capture_dir("n2"))  # The driver has no shard.
    assert [row["data_id"] for row in index.rows("train")] == [f"t{i}" for i in range(6)]


def test_many_listed_nodes_share_the_samples_of_a_few_engines_evenly(cluster):
    names = _add_storage(cluster, 12)
    cluster.engines = ["n1", "n2", "n3", "n1"]
    cluster.train, cluster.eval = [_sample(f"t{i}", 10) for i in range(48)], []
    cluster.capture(args=LABELS)
    assert [len(cluster.ids(name)) for name in names] == [4] * 12


@STORAGES
def test_a_storage_node_without_samples_does_not_affect_training(cluster, storage):
    names = _add_storage(cluster, 3)
    cluster.train, cluster.eval = [_sample("short", 4), _sample("long", 40)], []
    cluster.capture(storage=storage, args=LABELS)
    index = open_training_dataset(cluster.capture_dir("n2"))
    assert (len(index.shards), len(index.shards_with_samples())) == (3, 2)
    sizes = [OfflineDataset(cluster.capture_dir(name)).max_sample_size() for name in names]
    assert index.max_sample_size() == max(sizes) > 0 == min(sizes)


def test_a_listed_node_that_runs_the_engine_gets_no_more_than_the_others(cluster):
    cluster.engines = ["n1"]
    cluster.train, cluster.eval = [_sample(f"t{i}", 10) for i in range(8)], []
    cluster.capture(args={"offline_storage_node_ips": ["10.0.0.1", "10.0.0.3"]})
    assert cluster.holders() == {"n1", "n3"}
    assert [len(cluster.ids(node)) for node in ("n1", "n3")] == [4, 4]


def test_an_unlisted_node_that_sees_the_shard_is_reported(cluster):
    cluster.disks = {"n1": "n3"}
    with pytest.raises(ValueError, match="Several nodes see the same files"):
        cluster.capture(args={"offline_storage_node_ips": ["10.0.0.3"]})
    assert cluster.files() == {}


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_node_that_the_capture_does_not_need_can_be_unusable(cluster, overwrite):
    names = _add_storage(cluster)
    cluster.capture()
    cluster.unusable = set(names)
    cluster.train.append(_sample("t6"))
    assert cluster.capture(overwrite=overwrite) == {"train": 7, "eval": 2}
    assert not cluster.holders() & set(names)
    with pytest.raises(RuntimeError, match="10.0.1.0 cannot take part in the capture"):
        cluster.capture(args=LABELS, overwrite=True)
    assert len(load_shard_index(cluster.capture_dir("n2")).entries) == 9


@STORAGES
def test_a_resume_with_another_list_keeps_the_old_shards(cluster, storage):
    _add_storage(cluster, 3)
    lists = [{"offline_storage_node_ips": [f"10.0.1.{i}"]} for i in range(3)]
    cluster.stop_after = 5
    with pytest.raises(RuntimeError, match="capture stopped"):
        cluster.capture(storage=storage, args=lists[0])
    old, cluster.stop_after = cluster.ids("s0"), None
    assert cluster.capture(storage=storage, args=lists[1]) == {"train": 6, "eval": 2}
    assert (cluster.ids("s0"), cluster.ids("s1")) == (old, ALL_IDS - old)
    # Without anything to capture, a newly listed node gets no shard.
    assert cluster.capture(storage=storage, args=lists[2]) == {"train": 6, "eval": 2}
    assert cluster.holders() == {"s0", "s1"}
    assert len(load_shard_index(cluster.capture_dir("n2")).shards) == 2
    del cluster.nodes["s0"]
    with pytest.raises(ValueError, match=r"cannot resume without shard-00-\w+ on node 10\.0\.1\.0"):
        cluster.capture(storage=storage, args=lists[1])


@STORAGES
def test_an_overwrite_with_another_list_deletes_the_old_shards(cluster, storage):
    _add_storage(cluster)
    cluster.capture(storage=storage)
    cluster.capture(storage=storage, args=LABELS, overwrite=True)
    assert cluster.holders() == {"s0", "s1"}
    for node in ("n1", "n3"):
        # The empty journal carries the writer lock.
        left = [path.name for path in cluster.files() if path.is_relative_to(cluster.disk(node))]
        assert left in ([], ["journal.log"])
    assert cluster.capture(storage=storage, args=LABELS) == {"train": 6, "eval": 2}
    assert cluster.inferred == []


@pytest.mark.parametrize("damaged", ["shard_plan.json", "shard.json"])
@pytest.mark.parametrize(
    "content",
    [
        '{"shard',
        '{"version": 1}',
        "[]",
        '{"version": 1, "digest": "", "capture_id": "", "revision": "", "shard_id": ["a"], "shards": []}',
        '{"capture_id": "", "revision": "", "shard_id": null, "shards": [[["a"], "b"]]}',
    ],
)
@pytest.mark.parametrize("node", ["n1", "n2", "s0"])
def test_a_damaged_shard_is_refused_until_an_overwrite_replaces_it(cluster, damaged, content, node):
    """``n1`` is an old storage node, ``n2`` the driver and ``s0`` a current storage node."""
    _add_storage(cluster)
    cluster.capture()
    cluster.capture(args=LABELS, overwrite=node == "s0")
    (cluster.capture_dir(node) / damaged).write_text(content)
    files = cluster.files()
    with pytest.raises(ValueError, match=f"{cluster.nodes[node]} holds a shard that cannot be"):
        cluster.capture(args=LABELS)
    assert cluster.files() == files

    with patch.object(sharded_capture.logger, "warning") as warning:
        assert cluster.capture(args=LABELS, overwrite=True) == {"train": 6, "eval": 2}
    assert not warning.called
    assert cluster.holders() == {"s0", "s1"}
    assert _locate(cluster, "n2") == ["s0", "s1"]


def test_a_plan_with_a_wrong_entry_is_refused_until_an_overwrite(cluster):
    cluster.capture()
    path = cluster.capture_dir("n2") / "shard_plan.json"
    plan = json.loads(path.read_text())
    plan["shards"].append([["a"], "10.0.0.9"])
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="10.0.0.2 holds .* shard_plan.json is damaged"):
        cluster.capture()
    assert cluster.capture(overwrite=True) == {"train": 6, "eval": 2}


def test_a_shard_file_from_another_node_does_not_stand_in_for_that_node(cluster):
    cluster.capture()
    away = cluster.capture_dir("n3") / "shard.json"
    (cluster.capture_dir("n1") / "shard.json").write_text(away.read_text())
    del cluster.nodes["n3"]
    cluster.engines.remove("n3")
    files = cluster.files()
    with pytest.raises(ValueError, match="10.0.0.1 holds .* name different shards"):
        cluster.capture()
    assert cluster.files() == files
    assert cluster.capture(overwrite=True) == {"train": 6, "eval": 2}


def _overwrite_warnings(cluster):
    with patch.object(sharded_capture.logger, "warning") as warning:
        cluster.capture(overwrite=True)
    return [call.args[0] % call.args[1:] for call in warning.call_args_list]


@pytest.mark.parametrize("damaged", ["shard.json", "shard_plan.json"])
def test_an_overwrite_names_absent_shards_even_if_its_own_is_damaged(cluster, damaged):
    cluster.capture()
    cluster.nodes, cluster.driver, cluster.engines = {"n3": "10.0.0.3"}, "n3", ["n3"]
    path = cluster.capture_dir("n3") / damaged
    if damaged == "shard.json":
        path.write_text('{"shard')
    else:  # The list of shards is still good.
        plan = json.loads(path.read_text())
        del plan["revision"]
        path.write_text(json.dumps(plan))
    (warning,) = _overwrite_warnings(cluster)
    assert re.search(r"shard-00-\w+ on node 10\.0\.0\.2, shard-01-\w+ on node 10\.0\.0\.1", warning)
    assert "shard-02" not in warning


def test_an_overwrite_clears_a_node_with_two_damaged_files(cluster):
    cluster.capture()
    for name in ("shard.json", "shard_plan.json"):
        (cluster.capture_dir("n1") / name).write_text('{"shard_id": ["a"]}')
    assert _overwrite_warnings(cluster) == []
    assert cluster.holders() == {"n1", "n2", "n3"}


def test_an_overwrite_trusts_an_intact_shard_file_over_a_damaged_plan(cluster):
    cluster.capture()
    away = json.loads((cluster.capture_dir("n3") / "shard_plan.json").read_text())
    del away["revision"]
    cluster.nodes, cluster.driver, cluster.engines = {"n1": "10.0.0.1"}, "n1", ["n1"]
    (cluster.capture_dir("n1") / "shard_plan.json").write_text(json.dumps(away))
    (warning,) = _overwrite_warnings(cluster)
    assert "on node 10.0.0.3" in warning and "10.0.0.1" not in warning


def test_an_overwrite_names_an_absent_shard_whose_address_was_reused(cluster):
    cluster.capture()
    cluster.nodes["n1"] = cluster.nodes.pop("n3")
    cluster.engines.remove("n3")
    (warning,) = _overwrite_warnings(cluster)
    assert re.search(r"Cannot delete shard-02-\w+ on node 10\.0\.0\.3\. ", warning)


def test_an_overwrite_finishes_what_an_interrupted_one_left(cluster):
    _add_storage(cluster)
    cluster.capture()
    # The delete on n1 stopped after the plan, and the others are done.
    for node in ("n1", "n2", "n3"):
        names = ["shard_plan.json"] if node == "n1" else os.listdir(cluster.capture_dir(node))
        for name in names:
            path = cluster.capture_dir(node) / name
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    files = cluster.files()
    with pytest.raises(ValueError, match="shard.json is there without shard_plan.json"):
        cluster.capture(args=LABELS)
    assert cluster.files() == files
    assert cluster.capture(args=LABELS, overwrite=True) == {"train": 6, "eval": 2}
    assert not (cluster.capture_dir("n1") / "shard.json").exists()
    assert _locate(cluster, "n2") == ["s0", "s1"]


def test_an_overwrite_is_refused_if_old_nodes_share_a_directory(cluster):
    _add_storage(cluster)
    cluster.capture(args={"offline_storage_node_ips": ["10.0.0.3"]})
    cluster.disks["n1"] = "n3"
    files = cluster.files()
    with pytest.raises(ValueError, match="Several nodes see the same files"):
        cluster.capture(args=LABELS, overwrite=True)
    assert cluster.files() == files


def test_a_shard_that_was_away_after_a_crash_keeps_its_own_id(cluster):
    _add_storage(cluster)
    cluster.capture(args={"offline_storage_node_ips": ["10.0.0.3"]})
    cluster.train.append(_sample("t6"))
    open_shard = sharded_capture._open_shard

    def crash(*args):
        if os.environ["HOME"].endswith("s0"):
            raise OSError("crash")
        return open_shard(*args)

    with patch.object(sharded_capture, "_open_shard", crash), pytest.raises(OSError):
        cluster.capture(args={"offline_storage_node_ips": ["10.0.1.0"]})
    away = cluster.nodes.pop("s0")
    other = {"offline_storage_node_ips": ["10.0.1.1"]}
    assert cluster.capture(args=other) == {"train": 7, "eval": 2}
    assert cluster.ids("s1") == {"t6"}

    cluster.nodes["s0"] = away
    assert cluster.capture(args=other) == {"train": 7, "eval": 2}
    index = load_shard_index(cluster.capture_dir("n2"))
    assert len({shard["shard_id"] for shard in index.shards}) == 3
    del cluster.nodes["s1"]  # The empty shard on s0 must not pass for this one.
    with pytest.raises(ValueError, match=r"cannot resume without shard-01-\w+ on node 10\.0\.1\.1"):
        cluster.capture()


def test_parts_of_a_new_capture_cannot_be_completed_separately(cluster):
    write_plan = sharded_capture._write_plan

    def crash(output_dir, plan, is_locked):
        if len(plan["shards"]) == 3:  # Every shard has its first plan by now.
            raise OSError("crash")
        write_plan(output_dir, plan, is_locked)

    with patch.object(sharded_capture, "_write_plan", crash), pytest.raises(OSError):
        cluster.capture()
    nodes = cluster.nodes
    completed = []
    for node in nodes:
        cluster.nodes, cluster.driver, cluster.engines = {node: nodes[node]}, node, [node]
        try:
            cluster.capture()
            completed.append(node)
        except ValueError as error:
            assert "cannot resume without shard-00" in str(error)
    assert len(completed) == 1

    cluster.nodes, cluster.driver, cluster.engines = nodes, "n2", list(nodes)
    assert cluster.capture() == {"train": 6, "eval": 2}


def test_each_shard_checks_only_the_input_of_its_own_samples(cluster):
    cluster.capture()
    cluster.train.append(_sample("t6"))
    check, sent = sharded_capture._check_shard_inputs, []

    def record(output_dir, digests, *options):
        sent.append({data_id for ids in digests.values() for data_id in ids})
        return check(output_dir, digests, *options)

    with patch.object(sharded_capture, "_check_shard_inputs", record):
        assert cluster.capture() == {"train": 7, "eval": 2}
    assert len(sent) == 3
    assert sum(map(len, sent)) == len(ALL_IDS) and set.union(*sent) == ALL_IDS


def test_every_plan_gets_a_new_revision_when_the_capture_changes(cluster):
    def revisions():
        return {
            json.loads(p.read_text())["revision"] for p in cluster.root.rglob("shard_plan.json")
        }

    cluster.capture()
    first = revisions()
    cluster.capture()  # Only publishes again.
    assert revisions() == first and len(first) == 1
    cluster.train.append(_sample("t6"))
    cluster.capture()
    assert len(revisions()) == 1 and revisions().isdisjoint(first)


def test_the_command_expands_the_home_directory_once(monkeypatch):
    monkeypatch.setenv("HOME", "/home-of-the-driver")
    cli = Namespace(output="~/capture", overwrite=False, allow_changed_input=False)
    with (
        patch.object(generate, "_parse_args", return_value=(cli, Namespace())),
        patch.object(generate, "materialize") as materialize,
    ):
        generate.main()
    assert materialize.call_args.args[1] == "/home-of-the-driver/capture"


def test_an_overwrite_names_the_old_shards_it_cannot_reach(cluster):
    cluster.capture()
    del cluster.nodes["n3"]
    cluster.engines = ["n1"]
    with patch.object(sharded_capture.logger, "warning") as warning:
        cluster.capture(overwrite=True)
    messages = [call.args[0] % call.args[1:] for call in warning.call_args_list]
    assert any(
        re.search(r"Cannot delete shard-02-\w+ on node 10\.0\.0\.3", text) for text in messages
    )


def test_another_driver_without_a_shard_takes_over_the_index(cluster):
    cluster.capture(args={"offline_storage_node_ips": ["10.0.0.3"]})
    cluster.driver = "n1"
    assert cluster.capture() == {"train": 6, "eval": 2}
    assert load_shard_index(cluster.capture_dir("n1")) is not None
    assert not list(cluster.capture_dir("n2").glob("shard*"))


def test_a_resume_without_room_for_the_vocab_mapping_says_how_many_samples_are_saved(cluster):
    """The old index is withdrawn by then, so the report says how to finish the capture."""
    cluster.draft_vocab_size = 5
    cluster.capture()
    cluster.train.append(_sample("t6"))

    with (
        _no_room_for_the_vocab_mapping(),
        pytest.raises(
            DiskFullError,
            match=r"8 of 9 samples are saved .*vocab_mapping\.pt: .*without --overwrite",
        ),
    ):
        cluster.capture()
    assert not [path for path in cluster.files() if path.name.endswith(".tmp")]  # None partial.
    assert cluster.capture() == {"train": 7, "eval": 2}


@contextmanager
def _no_room_for_the_vocab_mapping():
    """A full disk under the file that save_vocab_mapping writes, after part of it is written."""

    class Full(io.FileIO):
        def write(self, data):
            super().write(bytes(data[:10]))
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    def opened(path, mode="r", *args, **kwargs):
        return (
            io.BufferedWriter(Full(path, mode))
            if "w" in mode
            else open(path, mode, *args, **kwargs)
        )

    with patch.object(vocab_mapping, "open", opened, create=True):
        yield


def test_a_driver_without_a_shard_gets_the_vocab_mapping(cluster):
    cluster.draft_vocab_size = 5
    mapping = (torch.zeros(5), torch.zeros(10))
    controller = _local_class(training_controller.AsyncTrainingController)
    with patch.object(controller, "compute_vocab_mapping", return_value=mapping):
        cluster.capture(args={"offline_storage_node_ips": ["10.0.0.3"]})
    assert (cluster.disk("n2") / "capture" / "vocab_mapping.pt").exists()


def _locate(cluster, driver):
    nodes = [
        {"NodeID": node, "NodeManagerAddress": address, "Alive": True}
        for node, address in cluster.nodes.items()
    ]
    with (
        cluster.on(driver),
        patch.object(factory.ray, "nodes", return_value=nodes),
        patch.object(factory, "try_on_nodes", cluster._try_on_nodes),
    ):
        return factory._locate_shards(OUTPUT, load_shard_index(OUTPUT))


def test_training_refuses_the_index_from_before_the_capture_grew(cluster):
    _add_storage(cluster)

    cluster.capture(args={"offline_storage_node_ips": ["10.0.0.3"]})
    assert _locate(cluster, "n2") == ["n3"]
    # The driver, which holds only the index, is away while another one adds a sample.
    away, cluster.driver = cluster.nodes.pop("n2"), "n1"
    cluster.engines.remove("n2")
    cluster.train.append(_sample("t6"))
    cluster.capture(args={"offline_storage_node_ips": ["10.0.1.0"]})
    assert _locate(cluster, "n1") == ["n3", "s0"]

    cluster.nodes["n2"] = away
    del cluster.nodes["s0"]
    with pytest.raises(ValueError, match=r"out of date.*shard-01-\w+ on node 10\.0\.1\.0"):
        _locate(cluster, "n2")


def test_training_refuses_the_index_from_before_an_empty_shard_was_filled(cluster):
    _add_storage(cluster)
    cluster.engines.remove("n2")
    cluster.train, cluster.eval = [_sample("t0")], []  # One sample, so s0 gets none.
    args = {"offline_storage_node_ips": ["10.0.0.3", "10.0.1.0"]}
    cluster.capture(args=args)
    assert cluster.ids("s0") == set()
    empty = cluster.nodes.pop("s0")
    assert _locate(cluster, "n2") == ["n3"]  # An empty shard may be away.
    cluster.nodes["s0"] = empty

    away, cluster.driver = cluster.nodes.pop("n2"), "n1"
    cluster.train.append(_sample("t6"))
    cluster.capture(args={"offline_storage_node_ips": ["10.0.1.0"]})
    assert cluster.ids("s0") == {"t6"}
    cluster.capture()  # Publishing again keeps the revision of the plans.
    assert _locate(cluster, "n1") == ["n3", "s0"]

    cluster.nodes["n2"] = away
    del cluster.nodes["s0"]
    with pytest.raises(ValueError, match="out of date.*another revision on node 10.0.0.3"):
        _locate(cluster, "n2")


def test_training_refuses_an_unfinished_capture_on_a_driver_without_a_shard(cluster):
    cluster.stop_after = 5
    with pytest.raises(RuntimeError, match="capture stopped"):
        cluster.capture(args={"offline_storage_node_ips": ["10.0.0.3"]})
    with pytest.raises(ValueError, match="not finished"):
        open_training_dataset(cluster.capture_dir("n2"))


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"offline_storage_node_ips": ["10.0.0.3", "10.9.9.9"]}, "matches storage node 10.9.9.9"),
        ({"offline_storage_node_ips": ["10.0.0.3", "10.0.0.3"]}, "listed more than once"),
        ({"offline_storage_node_ips": ["10.0.1.9"]}, "matches storage node 10.0.1.9"),
        ({"offline_storage_node_ips": ["10.0.1.0"]}, "Several alive Ray nodes"),
        ({"offline_storage_node_selectors": [{"pool": "none"}]}, "No alive Ray node matches"),
        (
            {"offline_storage_node_selectors": [{"pool": "storage"}, {"name": "s1"}]},
            "10.0.1.1 matches two storage node selectors",
        ),
        ({**IPS, **LABELS}, "not both"),
        ({**IPS, "offline_shard_across_nodes": False}, "require inference.offline.shard_across"),
    ],
)
@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("complete", [False, True])
def test_a_wrong_list_is_refused_before_anything_changes(
    cluster, args, message, overwrite, complete
):
    _add_storage(cluster)
    cluster.nodes.update(twin="10.0.1.0", dead="10.0.1.9")
    cluster.dead = {"dead"}
    cluster.capture()
    if not complete:
        cluster.train.append(_sample("t6"))
    files = cluster.files()
    with pytest.raises(ValueError, match=message):
        cluster.capture(args=args, overwrite=overwrite)
    assert cluster.files() == files


@pytest.mark.parametrize("names", [["n3"], ["n3", "s0"]])
def test_an_overwrite_with_a_full_storage_node_deletes_nothing(cluster, names):
    _add_storage(cluster)
    cluster.capture(storage="segment")
    cluster.disk("s0").mkdir()
    cluster.full, files = set(names), cluster.files()
    addresses = [cluster.nodes[name] for name in names]
    with pytest.raises(DiskFullError) as error:
        cluster.capture(
            storage="segment",
            args={"offline_storage_node_ips": ["10.0.0.1", *addresses]},
            overwrite=True,
        )
    assert cluster.files() == files
    assert all(f"Node {address}: " in str(error.value) for address in addresses)
    assert "Node 10.0.0.1: " not in str(error.value)
    # The space of the old files counts too, as on one node.
    assert "Node 10.0.0.3: Not overwriting" in str(error.value)


def test_the_samples_of_a_node_whose_disk_fills_up_go_to_the_other_storage_nodes(cluster):
    _add_storage(cluster)
    cluster.engines = ["n1"]
    listed = {"offline_storage_node_ips": ["10.0.0.3", "10.0.1.0"]}

    def fill():
        cluster.full = {"s0"}

    cluster.during_engine_start = fill  # After the check at the start.
    with patch.object(sharded_capture.logger, "warning") as warning:
        assert cluster.capture(storage="segment", args=listed) == {"train": 6, "eval": 2}
    assert cluster.ids("n3") == ALL_IDS and cluster.ids("s0") == set()
    assert any("Node 10.0.1.0: There are 5.0 GiB free" in str(c) for c in warning.call_args_list)
    # The saver of the full node left each sample in Mooncake for the other one.
    assert sorted(cluster.removed) == sorted(ALL_IDS)
    assert len(load_shard_index(cluster.capture_dir(cluster.driver)).rows("train")) == 6


def test_a_capture_starts_beside_a_full_storage_node(cluster):
    _add_storage(cluster)
    listed = {"offline_storage_node_ips": ["10.0.0.3", "10.0.1.0"]}
    cluster.full = {"s0"}
    assert cluster.capture(storage="segment", args=listed) == {"train": 6, "eval": 2}
    assert cluster.ids("n3") == ALL_IDS and cluster.ids("s0") == set()


def test_a_resume_changes_nothing_if_a_storage_node_can_not_take_a_small_file(cluster):
    """A full node still gets the plans and indexes of the capture, so it must hold them."""
    _add_storage(cluster)
    listed = {"offline_storage_node_ips": ["10.0.0.3", "10.0.1.0"]}
    cluster.capture(storage="segment", args=listed)
    cluster.train.append(_sample("t6"))
    cluster.full, before = {"s0"}, cluster.files()
    # Nothing new fits on that disk.
    with _refuse_writes_under(cluster.disk("s0").resolve()), pytest.raises(DiskFullError) as error:
        cluster.capture(storage="segment", args=listed)
    assert re.search(r"The disk is full: 8 of 9 .* 10\.0\.1\.0.*No space left", str(error.value))
    assert cluster.files() == before  # The capture is still published, as it was.
    assert load_shard_index(cluster.capture_dir(cluster.driver)).shards


def _refuse_writes_under(disk):
    real = Path.open

    def open_(path, mode="r", *args, **kwargs):
        if set(mode) & set("wax+") and path.resolve().is_relative_to(disk):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return real(path, mode, *args, **kwargs)

    return patch.object(Path, "open", open_)


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_an_overwrite_on_a_full_node_does_not_count_the_old_samples_as_saved(cluster, storage):
    _add_storage(cluster)
    listed = {"offline_storage_node_ips": ["10.0.0.3", "10.0.1.0"]}
    cluster.capture(storage=storage, args=listed)
    before = cluster.files()  # The disk reports room, but refuses writes: the probe finds it.
    with _refuse_writes_under(cluster.disk("s0").resolve()), pytest.raises(DiskFullError) as error:
        cluster.capture(storage=storage, args=listed, overwrite=True)
    assert "samples are saved" not in str(error.value)
    assert "without --overwrite" not in str(error.value)
    assert "No space left" in str(error.value)
    assert cluster.files() == before  # Nothing of the old data is deleted.


def test_a_new_shard_directory_on_a_full_disk_stops_the_capture(tmp_path):
    disk = tmp_path / "full"
    disk.mkdir()
    real = Path.mkdir

    def mkdir(path, *args, **kwargs):
        if path.is_relative_to(disk):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return real(path, *args, **kwargs)

    with patch.object(Path, "mkdir", mkdir):
        message = sharded_capture._write_probe(str(disk / "capture"), "probe", "shard-00", 1)
    assert "No space left" in message
    assert not (disk / "capture").exists()


def _record_probes(monkeypatch, refuse=lambda root, size: False):
    """Record the size of every probe by its directory; ``refuse`` says which ones do not fit."""
    sizes, probe = {}, sharded_capture._write_probe

    def write_probe(output_dir, token, shard_id, size):
        root = sharded_capture._root(output_dir)
        sizes[root] = size
        if refuse(root, size):
            return "No space left on device for the test"
        return probe(output_dir, token, shard_id, size)

    monkeypatch.setattr(sharded_capture, "_write_probe", write_probe)
    return sizes


def test_a_capture_whose_index_does_not_fit_publishes_on_the_next_run(cluster, monkeypatch):
    write = sharded_capture.write_shard_index

    def no_room(*args, **kwargs):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(sharded_capture, "write_shard_index", no_room)
    message = r"all 8 samples are saved .*not published\. .*no room for shards\.json .*without --overwrite"
    with pytest.raises(DiskFullError, match=message):
        cluster.capture()
    # A run that only publishes says the same if the disk is still full.
    with pytest.raises(DiskFullError, match=message):
        cluster.capture()
    assert not cluster.inferred
    monkeypatch.setattr(sharded_capture, "write_shard_index", write)
    assert cluster.capture() == {"train": 6, "eval": 2}
    assert not cluster.inferred


@pytest.mark.parametrize("old", ["not sharded", "samples", "empty shard"])
def test_an_overwrite_needs_room_where_it_deletes_old_data(cluster, monkeypatch, old):
    """What a delete frees need not be usable, so an overwrite stops before deleting anything."""
    if old == "not sharded":
        cluster.capture(sharded=False)
    else:
        cluster.capture()
    if old == "empty shard":  # Only dataset.json and its plan: say one made beside a full node.
        for path in cluster.capture_dir(cluster.driver).iterdir():
            if path.name not in ("dataset.json", "shard_plan.json"):
                shutil.rmtree(path) if path.is_dir() else path.unlink()
    driver = cluster.capture_dir(cluster.driver).resolve()
    before = cluster.files()
    _record_probes(monkeypatch, lambda root, size: root == driver and size > 0)
    message = (
        "No space left on device for the test.* nothing is deleted yet: free space there first"
    )
    with pytest.raises(DiskFullError, match=message):
        cluster.capture(overwrite=True)
    assert cluster.files() == before


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_an_overwrite_needs_room_where_it_deletes_only_a_plan_and_an_index(
    cluster, monkeypatch, storage
):
    """A few KiB freed need not let the capture write there: it stops before deleting anything."""
    listed = {"offline_storage_node_ips": ["10.0.0.3"]}  # The driver stores no samples.
    cluster.capture(storage=storage, args=listed)
    driver = cluster.capture_dir(cluster.driver).resolve()
    before = cluster.files()
    _record_probes(monkeypatch, lambda root, size: root == driver and size > 0)
    with pytest.raises(DiskFullError, match="No space left on device for the test"):
        cluster.capture(storage=storage, args=listed, overwrite=True)
    assert cluster.files() == before


def test_an_overwrite_without_room_for_the_vocab_mapping_says_the_old_data_is_deleted(cluster):
    cluster.draft_vocab_size = 5
    cluster.capture()
    with (
        _no_room_for_the_vocab_mapping(),
        pytest.raises(
            DiskFullError,
            match=r"No room for vocab_mapping\.pt .*old data is deleted.* without --overwrite",
        ),
    ):
        cluster.capture(overwrite=True)
    assert cluster.capture() == {"train": 6, "eval": 2}  # As the error says.


def test_a_rerun_of_a_complete_capture_without_room_for_the_vocab_mapping_saves_it_next_time(
    cluster,
):
    cluster.draft_vocab_size = 5
    cluster.capture()
    cluster.inferred.clear()
    with (
        _no_room_for_the_vocab_mapping(),
        pytest.raises(
            DiskFullError, match=r"all 8 samples are saved .*without --overwrite\.$"
        ) as error,
    ):
        cluster.capture()
    assert "To capture the rest" not in str(error.value)
    assert cluster.capture() == {"train": 6, "eval": 2}
    assert not cluster.inferred


def test_a_shard_whose_shard_json_does_not_fit_publishes_on_the_next_run(cluster, monkeypatch):
    """On a node other than the driver: the report comes back through Ray."""
    write, other = sharded_capture.write_shard, cluster.disk("n3").resolve()

    def no_room(dataset, shard_id):
        if dataset.root.resolve().is_relative_to(other):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return write(dataset, shard_id)

    monkeypatch.setattr(sharded_capture, "write_shard", no_room)
    message = r"all 8 samples are saved .*not published\. .*10\.0\.0\.3 has no room for shard\.json"
    with pytest.raises(DiskFullError, match=message):
        cluster.capture()
    monkeypatch.setattr(sharded_capture, "write_shard", write)
    cluster.inferred.clear()
    assert cluster.capture() == {"train": 6, "eval": 2}
    assert not cluster.inferred


def test_a_new_plan_that_does_not_fit_keeps_the_published_files(tmp_path, monkeypatch):
    for name in (SHARD_INDEX_FILE, SHARD_FILE):  # A published shard, with the capture's index.
        (tmp_path / name).write_text("{}")
    monkeypatch.setattr(
        sharded_capture.os,
        "fsync",
        lambda _fd: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")),
    )
    with pytest.raises(OSError, match="full"):
        sharded_capture._write_plan(str(tmp_path), {"shards": []}, is_locked=False)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        [SHARD_INDEX_FILE, SHARD_FILE]
    )


def test_a_capture_stops_when_every_storage_node_is_full(cluster):
    _add_storage(cluster)
    cluster.engines = ["n1"]
    listed = {"offline_storage_node_ips": ["10.0.0.3", "10.0.1.0"]}
    cluster.train += [_sample(f"t{i}", 4) for i in range(6, 40)]

    save = OfflineDataset.append

    def append(self, *args, **kwargs):
        if cluster.saves > 10:  # As the disk budget refuses the next segment file of each node.
            raise NoRoomError("There are 5.0 GiB free.")
        return save(self, *args, **kwargs)

    with patch.object(OfflineDataset, "append", append), pytest.raises(DiskFullError) as error:
        cluster.capture(storage="segment", args=listed)
    saved = cluster.ids("n3") | cluster.ids("s0")
    assert 0 < len(saved) < 42 and f"{len(saved)} of 42 samples are saved" in str(error.value)
    assert "Node 10.0.0.3: There are 5.0 GiB free" in str(error.value)
    assert "Node 10.0.1.0: There are 5.0 GiB free" in str(error.value)
    assert cluster.cleanup.called

    # With every node still full, the next run stops before inference.
    cluster.full = {"n3", "s0"}
    with pytest.raises(DiskFullError, match="Node 10.0.0.3: .*Node 10.0.1.0: "):
        cluster.capture(storage="segment", args=listed)
    assert cluster.inferred == []
    # Once there is room, the same command captures the rest.
    cluster.full = set()
    assert cluster.capture(storage="segment", args=listed) == {"train": 40, "eval": 2}
    assert (cluster.ids("n3") | cluster.ids("s0")) == ALL_IDS | {f"t{i}" for i in range(6, 40)}


def test_samples_that_share_an_id_are_saved_once_when_a_disk_fills_up(cluster):
    """Both go to the full node; the second refusal must not free the id for a third node."""
    cluster.engines = ["n1"]
    ips = ["10.0.0.1", "10.0.0.2", "10.0.0.3"]
    listed = {"offline_storage_node_ips": ips, "max_sample_pool_size": 40}
    cluster.train = [_sample("other", fill=3), _sample("same"), _sample("same", fill=2)]
    cluster.eval = []
    cluster.during_engine_start = lambda: cluster.full.add("n1")
    assert cluster.capture(storage="segment", args=listed) == {"train": 2, "eval": 0}
    assert cluster.ids("n1") == set()
    assert sum("same" in cluster.ids(node) for node in cluster.nodes) == 1


def test_a_second_refusal_of_an_id_keeps_the_home_that_took_the_first():
    """Two samples with one id were both sent to a full home; the first went elsewhere since."""
    full, taken = ("n1", "~/capture"), ("n2", "~/capture")
    savers = object.__new__(sharded_capture.ShardSavers)
    savers.full = {full: "No room."}
    savers.capture = SimpleNamespace(owners={"same": taken}, tokens=Counter({taken: 4, full: 0}))
    sent = []
    savers._send = lambda *args: sent.append(args)
    save = sharded_capture._Save(full, "train", "same", 4, "sample", "digest", ["10.0.0.1"])
    savers._refused(save, "No room.")
    assert savers.capture.owners == {"same": taken}  # The resend goes there, which drops it.
    assert savers.capture.tokens == Counter({taken: 4, full: 0})
    assert sent == [("train", "sample", "digest", ["10.0.0.1"])]


def test_a_saver_that_refused_a_sample_takes_no_new_ones(cluster):
    """Also not one that would still fit: it could share its id with the refused one."""
    cluster.engines = ["n1"]
    listed = {"offline_storage_node_ips": ["10.0.0.1", "10.0.0.3"], "max_sample_pool_size": 40}
    cluster.train = [_sample(f"t{i}", 4) for i in range(6)]
    cluster.eval = []
    refused = []
    save = OfflineDataset.append

    def append(self, *args, **kwargs):
        if not refused:  # Only the first sample is too large for its node.
            refused.append(os.environ["HOME"])
            raise NoRoomError("The next file needs up to 2.0 GiB.")
        return save(self, *args, **kwargs)

    with patch.object(OfflineDataset, "append", append):
        assert cluster.capture(storage="segment", args=listed) == {"train": 6, "eval": 0}
    (full,) = [node for node in ("n1", "n3") if refused[0].endswith(node)]
    (other,) = {"n1", "n3"} - {full}
    # The node that refused holds fewer tokens, so it would get the next samples otherwise.
    assert cluster.ids(full) == set()
    assert cluster.ids(other) == {f"t{i}" for i in range(6)}


def test_a_full_shard_directory_sends_its_samples_to_the_other_one(cluster):
    args = {"offline_shard_dirs": SHARD_DIRS}
    cluster.during_engine_start = lambda: cluster.full.update((n, "disk0") for n in cluster.nodes)
    assert cluster.capture(storage="segment", args=args) == {"train": 6, "eval": 2}
    for node in cluster.nodes:
        assert _ids_in(_shard_dir(cluster, node, 0)) == set()
    saved = Counter(i for node in cluster.nodes for i in _ids_in(_shard_dir(cluster, node, 1)))
    assert saved == Counter(ALL_IDS)
    # Each sample stays on the node of its engine.
    assert all(_ids_in(_shard_dir(cluster, node, 1)) for node in cluster.nodes)


def _route(homes, engine_nodes, max_pending):
    """Where each sample goes while the savers of every node's first disk never finish."""
    submitted = []

    def start_saver(home):
        def save(_split, sample, _input_digest):
            submitted.append((home, sample.data_id))
            return (home, sample.data_id)

        counts = SimpleNamespace(remote=lambda: {"train": 0, "eval": 0})
        return SimpleNamespace(counts=counts, save_if_room=SimpleNamespace(remote=save))

    def wait(refs, timeout=None, **_kwargs):
        done = [ref for ref in refs if ref[0][1] != "disk0"]
        if not done and timeout is None:
            raise AssertionError(f"every pending sample waits for a slow disk: {refs}")
        return done, [ref for ref in refs if ref not in done]

    actor = MagicMock()
    actor.options.side_effect = lambda node, runtime_env: SimpleNamespace(
        remote=lambda directory, *_, **_options: start_saver((node, directory))
    )
    capture = SimpleNamespace(
        storage_homes=homes,
        addresses={node: node for node, _directory in homes},
        owners={},
        metadata=dict.fromkeys(homes, {}),
        options={"disk": None, "storage": "pt"},
        # The first disks hold less, so balancing what is stored alone would choose them each time.
        tokens=Counter({home: 100 for home in homes if home[1] != "disk0"}),
        no_room={},
        overwrite=False,
        check_unchanged=lambda: None,
        _where=lambda home: home[0],
    )
    queue = Queue()
    for index, node in enumerate(engine_nodes):
        metadata = {ENGINE_NODES: [node]}
        queue.put(
            SimpleNamespace(data_id=index, metadata=metadata, tensor_shapes={"input_ids": (1, 4)})
        )
    ray = MagicMock(get=lambda value: value, wait=wait)
    with patch.multiple(
        sharded_capture, ray=ray, OfflineSavingActor=actor, _on_node=lambda node: {"node": node}
    ):
        savers = sharded_capture.ShardSavers(
            capture, None, {"train": {}}, {"train": queue}, max_pending=max_pending
        )
        for _ in engine_nodes:
            savers.wait_for_slot()
            savers.save_from_queue("train")
    return submitted


def test_a_saver_with_its_share_of_the_pending_samples_is_passed_over():
    submitted = _route([("a", "disk0"), ("a", "disk1")], ["a"] * 8, max_pending=4)
    stuck = [data_id for home, data_id in submitted if home[1] == "disk0"]
    assert stuck == [0, 1]  # Its share of four pending samples on two disks.
    assert [data_id for home, data_id in submitted if home[1] == "disk1"] == [2, 3, 4, 5, 6, 7]


def test_the_share_of_a_saver_counts_the_disks_of_every_node():
    """The pending samples of all nodes share one limit, so slow disks must not take all of it."""
    homes = [(node, disk) for node in ("a", "b") for disk in ("disk0", "disk1")]
    submitted = _route(homes, ["a", "b"] * 8, max_pending=8)
    stuck = Counter(home for home, _data_id in submitted if home[1] == "disk0")
    assert stuck == {("a", "disk0"): 2, ("b", "disk0"): 2}  # Each a quarter of the eight.
    # Every sample stays on its engine's node.
    assert all(home[0] == "ab"[data_id % 2] for home, data_id in submitted)
    assert len(submitted) == 16


@pytest.mark.parametrize("step", ["append", "flush"])
def test_a_node_too_full_for_one_large_sample_is_named(cluster, step):
    """The next normal file would still fit, so checking the disks again finds nothing."""
    function = getattr(OfflineDataset, step)

    def full(self, *args, **kwargs):
        if os.environ["HOME"].endswith("n3"):
            raise DiskFullError("The next file needs up to 2.0 GiB.")
        return function(self, *args, **kwargs)

    with patch.object(OfflineDataset, step, full), pytest.raises(DiskFullError) as error:
        cluster.capture(storage="segment")
    assert "Node 10.0.0.3: The next file needs up to 2.0 GiB." in str(error.value)
    assert "of 8 samples are saved" in str(error.value)


def test_the_disk_limit_applies_to_each_node(cluster):
    limit = {"offline_disk_limit_gb": 1.5}  # Room for one segment file of 1 GiB per node.
    assert cluster.capture(storage="segment", args=limit) == {"train": 6, "eval": 2}
    assert len(cluster.holders()) == 3
    with pytest.raises(DiskFullError, match="0 of 8 samples are saved.*disk_limit_gb allows 0.5"):
        cluster.capture(
            storage="segment", args={"offline_disk_limit_gb": 0.5}, output="~/other/capture"
        )


def test_a_complete_capture_needs_no_disk_space(cluster):
    cluster.capture(storage="segment")
    cluster.full = set(cluster.nodes)
    assert cluster.capture(storage="segment") == {"train": 6, "eval": 2}


SHARDED = pytest.mark.parametrize("sharded", [True, False])


def _old_capture(cluster, storage, sharded, draft_vocab_size=5):
    """Save samples that no later run has, and a vocabulary mapping; return all files."""
    mapping = (torch.zeros(5), torch.zeros(10))
    train = cluster.train
    cluster.train = [_sample(f"old{i}") for i in range(9)]
    cluster.draft_vocab_size = draft_vocab_size
    controller = _local_class(training_controller.AsyncTrainingController)
    with patch.object(controller, "compute_vocab_mapping", return_value=mapping):
        cluster.capture(storage=storage, sharded=sharded)
    cluster.train = train
    return cluster.files()


def _overwrite(cluster, storage, sharded, **kwargs):
    """Run an overwrite; return its result and the text of its error messages."""
    mapping = (torch.ones(5), torch.ones(10))
    controller = _local_class(training_controller.AsyncTrainingController)
    with (
        patch.object(controller, "compute_vocab_mapping", return_value=mapping),
        patch.object(generate, "logger") as logger,
    ):
        try:
            result = cluster.capture(storage=storage, sharded=sharded, overwrite=True, **kwargs)
        except Exception as error:
            result = error
    return result, " ".join(c.args[0] % c.args[1:] for c in logger.error.call_args_list)


def _all_ids(cluster):
    nodes = [n for n in cluster.nodes if (cluster.capture_dir(n) / "dataset.json").exists()]
    return Counter(data_id for node in nodes for data_id in cluster.ids(node))


@STORAGES
@SHARDED
@pytest.mark.parametrize(
    ("broken", "message"),
    [
        ("placement", "Timed out waiting for GPUs"),
        ("engines", "engine failed"),
        ("saver", "no Mooncake here"),
        ("samples", "Inference drained early"),
        ("transfer", "missing tensors"),
        ("mapping", "no input_ids"),
    ],
)
def test_an_overwrite_that_cannot_start_changes_nothing(cluster, storage, sharded, broken, message):
    files = _old_capture(cluster, storage, sharded)
    patches = nullcontext()
    if broken == "placement":
        cluster.has_gpus = False
    elif broken == "engines":
        cluster.during_engine_start = MagicMock(side_effect=RuntimeError(message))
    elif broken == "saver":
        cluster.broken_saver = "n2"
    elif broken == "samples":
        cluster.produces = False
    elif broken == "transfer":
        cluster.tensor_names = {"input_ids"}
    else:
        patches = patch.object(generate, "_compute_vocab_mapping", side_effect=ValueError(message))
    with patches:
        error, logged = _overwrite(cluster, storage, sharded)
    assert re.search(message, str(error))
    assert "deleted nothing" in logged and "with --overwrite" in logged
    assert cluster.files() == files  # Also no lock file that was not there before.

    # The locks are free, so the same command works once the cause is gone.
    cluster.has_gpus = cluster.produces = True
    cluster.during_engine_start, cluster.broken_saver = lambda: None, None
    cluster.tensor_names = {"input_ids", "hidden_states"}
    assert _overwrite(cluster, storage, sharded) == ({"train": 6, "eval": 2}, "")
    assert _all_ids(cluster) == Counter(ALL_IDS)
    mapping = torch.load(cluster.capture_dir("n2") / "vocab_mapping.pt")
    assert mapping["d2t"].tolist() == [1] * 5


@STORAGES
@SHARDED
def test_an_overwrite_deletes_only_once_the_first_sample_is_in_memory(cluster, storage, sharded):
    files = _old_capture(cluster, storage, sharded)
    actor = _local_class(saving_actor.OfflineSavingActor)
    receive, clear, events = actor.receive, segment_store.clear_dataset, []

    def record_receive(self, *args):
        now = cluster.files()
        assert {path: now.get(path) for path in files} == files
        size = receive(self, *args)
        events.append("received")
        assert self.received["tensors"]["hidden_states"].numel()
        return size

    def record_clear(root, fd, *last):
        events.append("cleared")
        clear(root, fd, *last)
        assert not (root / "vocab_mapping.pt").exists()

    with (
        patch.object(actor, "receive", record_receive),
        patch.object(segment_store, "clear_dataset", record_clear),
    ):
        assert _overwrite(cluster, storage, sharded) == ({"train": 6, "eval": 2}, "")
    assert events == ["received"] + ["cleared"] * (3 if sharded else 1)
    assert _all_ids(cluster) == Counter(ALL_IDS)


@STORAGES
@SHARDED
def test_old_data_is_locked_on_every_node_while_the_engines_start(cluster, storage, sharded):
    """Also on a node that gets no new shard."""
    _old_capture(cluster, storage, sharded)
    cluster.engines = ["n1"]  # n2 only gets the index, and n3 nothing.
    held = []

    def look():
        for node in cluster.nodes if sharded else ["n2"]:
            with pytest.raises(RuntimeError, match="Another process is writing"):
                segment_store.lock_dataset(cluster.capture_dir(node).resolve())
            held.append(node)

    cluster.during_engine_start = look
    assert _overwrite(cluster, storage, sharded)[0] == {"train": 6, "eval": 2}
    assert len(held) == (3 if sharded else 1)
    assert _all_ids(cluster) == Counter(ALL_IDS)
    if sharded:
        assert cluster.holders() == {"n1"}


@STORAGES
@SHARDED
def test_a_crash_after_the_delete_leaves_a_capture_that_can_resume(cluster, storage, sharded):
    _old_capture(cluster, storage, sharded)
    actor = _local_class(saving_actor.OfflineSavingActor)
    with patch.object(actor, "save_received", side_effect=OSError("crash")):
        error, logged = _overwrite(cluster, storage, sharded)
    assert (str(error), logged) == ("crash", "")
    assert _all_ids(cluster) == Counter()
    # Without --overwrite, which would delete the new samples again.
    cluster.draft_vocab_size = 10
    assert cluster.capture(storage=storage, sharded=sharded) == {"train": 6, "eval": 2}
    assert set(cluster.inferred) == ALL_IDS and _all_ids(cluster) == Counter(ALL_IDS)


@STORAGES
@SHARDED
@pytest.mark.parametrize("wrote", ["dataset.json", "shard_plan.json"])
def test_an_overwrite_leaves_a_capture_alone_that_starts_during_the_delete(
    cluster, storage, sharded, wrote
):
    """``shard_plan.json`` alone is what a sharded capture has on a driver without a shard."""
    _old_capture(cluster, storage, sharded)
    rival = cluster.capture_dir("n3" if sharded else cluster.driver)
    clear, lock = segment_store.clear_dataset, segment_store.lock_dataset

    def clear_while_another_starts(root, fd, *last):
        clear(root, fd, *last)
        if root == rival.resolve():
            (root / wrote).write_text("rival")

    with patch.object(segment_store, "clear_dataset", clear_while_another_starts):
        error, logged = _overwrite(cluster, storage, sharded)
    assert "Another capture has just started" in str(error)
    # Another overwrite would delete the capture that started.
    assert "is deleted" in logged and "again without --overwrite" in logged
    assert [path.name for path in rival.iterdir() if path.name != "journal.log"] == [wrote]
    assert (rival / wrote).read_text() == "rival"
    os.close(lock(rival))


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_a_new_dataset_is_not_created_over_another_one(tmp_path, storage):
    options = {"last_hidden_states_prenorm": False, "storage": storage, "checksum": False}
    metadata = create_new_dataset(tmp_path, options | {"capture": None})
    assert OfflineDataset(tmp_path).metadata == metadata
    with pytest.raises(RuntimeError, match="Another capture has just started"):
        create_new_dataset(tmp_path, options | {"capture": None})
    assert OfflineDataset(tmp_path).metadata == metadata


@pytest.mark.parametrize("other", ["pt", "segment"])
@SHARDED
def test_an_overwrite_goes_on_if_its_lock_stops_another_capture(cluster, sharded, other):
    """The other one is refused before it leaves a file that would stop the overwrite as well."""
    _old_capture(cluster, "segment", sharded)
    clear, refused = segment_store.clear_dataset, []

    def clear_while_another_tries(root, fd, *last):
        clear(root, fd, *last)
        options = {"storage": other, "last_hidden_states_prenorm": False}
        with pytest.raises(RuntimeError, match="Another process is writing"):
            OfflineDataset(root, create=True, **options)
        refused.append(root)

    with patch.object(segment_store, "clear_dataset", clear_while_another_tries):
        assert _overwrite(cluster, "segment", sharded) == ({"train": 6, "eval": 2}, "")
    assert len(refused) == (3 if sharded else 1)


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_a_new_node_that_another_capture_has_locked_leaves_the_others_alone(cluster, storage):
    cluster.driver, cluster.engines = "n2", ["n2", "n3"]
    cluster.capture(storage=storage)
    files = {node: _files_of(cluster, node) for node in ("n2", "n3")}
    cluster.engines = ["n1", "n2", "n3"]
    cluster.train.append(_sample("new"))
    cluster.capture_dir("n1").mkdir(parents=True)
    fd = segment_store.lock_dataset(cluster.capture_dir("n1"))
    try:
        with pytest.raises(RuntimeError, match="Another process is writing"):
            cluster.capture(storage=storage)
    finally:
        os.close(fd)
    assert {node: _files_of(cluster, node) for node in ("n2", "n3")} == files
    # A plan there would stop the other capture, or make its dataset look like a shard.
    assert [path.name for path in _files_of(cluster, "n1")] == ["journal.log"]
    assert cluster.capture(storage=storage) == {"train": 7, "eval": 2}


def test_a_failed_capture_does_not_remove_the_dataset_of_another_one(tmp_path):
    """Without a journal there is no lock, so an overwrite can replace the file during the sync."""
    options = {"storage": "pt", "checksum": False, "capture": {}}
    options["last_hidden_states_prenorm"] = False
    path, sync, other = tmp_path / "dataset.json", MagicMock(), []

    def replaced_and_full(fd):
        path.unlink()
        sync.side_effect = None
        other.append(create_new_dataset(tmp_path, options))
        raise OSError("disk full")

    sync.side_effect = replaced_and_full
    full = SimpleNamespace(**{**vars(os), "fsync": sync})
    with patch.object(offline_dataset, "os", full):
        with pytest.raises(OSError, match="disk full"):
            create_new_dataset(tmp_path, options)
    assert [OfflineDataset(tmp_path).metadata] == other


def _files_of(cluster, node):
    root = cluster.capture_dir(node)
    return {path: data for path, data in cluster.files().items() if path.is_relative_to(root)}


@STORAGES
@SHARDED
def test_a_full_disk_right_after_the_delete_leaves_a_directory_that_can_resume(
    cluster, storage, sharded
):
    _old_capture(cluster, storage, sharded)
    # In this module, the first sync after the delete is the one of the new dataset.json.
    full = SimpleNamespace(**{**vars(os), "fsync": MagicMock(side_effect=OSError("disk full"))})
    with patch.object(offline_dataset, "os", full):
        error, logged = _overwrite(cluster, storage, sharded)
    assert "disk full" in str(error) and "again without --overwrite" in logged
    assert not [path for path in cluster.files() if path.name == "dataset.json"]
    cluster.draft_vocab_size = 10
    assert cluster.capture(storage=storage, sharded=sharded) == {"train": 6, "eval": 2}


@STORAGES
@SHARDED
def test_an_overwrite_keeps_its_locks_until_the_new_capture_is_there(cluster, storage, sharded):
    """In a gap, another overwrite could start, and get the vocabulary mapping of this one."""
    _old_capture(cluster, storage, sharded)
    save, saved = generate._save_vocab_mapping, []

    def save_while_locked(dataset, mapping):
        save(dataset, mapping)
        for node in cluster.nodes if sharded else [cluster.driver]:
            root = cluster.capture_dir(node)
            assert (root / "dataset.json").exists()
            with pytest.raises(RuntimeError, match="Another process is writing"):
                segment_store.lock_dataset(root)
        saved.append(mapping)

    with patch.object(generate, "_save_vocab_mapping", save_while_locked):
        assert _overwrite(cluster, storage, sharded) == ({"train": 6, "eval": 2}, "")
    assert len(saved) == 1


SAVER = _local_class(saving_actor.OfflineSavingActor)
# Every step of an overwrite that can fail, in order: what does it, which call of it fails, what is
# left of the old data, and whether only a capture across nodes has the step. A start of the engines
# or the savers that fails is in test_an_overwrite_that_cannot_start_changes_nothing.
OVERWRITE_STEPS = {
    "lock": (segment_store.OldDataset, "__init__", 0, "all", False),
    "last lock": (segment_store.OldDataset, "__init__", 2, "all", True),
    "sample": (SAVER, "receive", 0, "all", False),
    "check": (segment_store.OldDataset, "check", 0, "all", False),
    "last check": (segment_store.OldDataset, "check", 2, "all", True),
    "delete": (segment_store, "clear_dataset", 0, "part", False),
    "last delete": (segment_store, "clear_dataset", 2, "part", True),
    "look for others": (segment_store.OldDataset, "check_empty", 0, "none", False),
    "first plan": (sharded_capture, "_write_plan", 0, "none", True),
    "second plan": (sharded_capture, "_write_plan", 1, "none", True),
    "last plan": (sharded_capture, "_write_plan", 5, "none", True),
    "dataset": (offline_dataset, "_write_metadata", 0, "none", False),
    "last dataset": (offline_dataset, "_write_metadata", 2, "none", True),
    "mapping": (generate, "_save_vocab_mapping", 0, "none", False),
    "open": (SAVER, "open", 0, "none", False),
    "last open": (SAVER, "open", 2, "none", True),
    "save": (SAVER, "save_received", 0, "none", False),
}


@pytest.mark.parametrize(
    ("step", "sharded"),
    [(step, sharded) for step in OVERWRITE_STEPS for sharded in {True, OVERWRITE_STEPS[step][4]}],
)
@STORAGES
def test_the_advice_works_wherever_an_overwrite_stops(cluster, storage, sharded, step):
    owner, name, passed, left, _only_sharded = OVERWRITE_STEPS[step]
    files = _old_capture(cluster, storage, sharded)
    function, calls = getattr(owner, name), []

    def fail(*args, **kwargs):
        calls.append(None)
        if len(calls) == passed + 1:
            raise RuntimeError("stop here")
        return function(*args, **kwargs)

    with patch.object(owner, name, fail):
        error, logged = _overwrite(cluster, storage, sharded)
    assert "stop here" in str(error)

    if left == "all":
        assert cluster.files() == files
    if left == "none":
        assert not _all_ids(cluster)
    # An error before the first lock, or after the last one is released, needs no more advice.
    silent = (step == "lock" and not sharded) or step in ("open", "last open", "save")
    assert bool(logged) == (not silent)
    if logged:
        says, flag = {
            "all": ("deleted nothing", "again with --overwrite"),
            "part": ("may be gone", "again with --overwrite"),
            "none": ("is deleted", "again without --overwrite"),
        }[left]
        assert says in logged and flag in logged

    cluster.draft_vocab_size = 5
    controller = _local_class(training_controller.AsyncTrainingController)
    mapping = (torch.ones(5), torch.ones(10))
    with patch.object(controller, "compute_vocab_mapping", return_value=mapping):
        counts = cluster.capture(storage=storage, sharded=sharded, overwrite=left != "none")
    assert counts == {"train": 6, "eval": 2} and _all_ids(cluster) == Counter(ALL_IDS)
    dataset = open_training_dataset(cluster.capture_dir(cluster.driver))
    assert torch.equal(load_vocab_mapping(dataset)[0], mapping[0])


def test_the_advice_also_fits_a_node_that_is_lost_after_the_delete(cluster):
    """The next run cannot continue without its shard, and may then ask for --overwrite."""
    cluster.engines, cluster.driver = ["n2", "n3"], "n1"
    _old_capture(cluster, "segment", True)
    with patch.object(offline_dataset, "_write_metadata", side_effect=OSError("node lost")):
        _error, logged = _overwrite(cluster, "segment", True)
    assert "again without --overwrite, unless that run asks for it" in logged
    cluster.draft_vocab_size = 10
    cluster.engines = ["n3"]
    del cluster.nodes["n2"]
    with pytest.raises(sharded_capture.MissingShardError, match="start over with --overwrite"):
        cluster.capture(storage="segment")
    assert cluster.capture(storage="segment", overwrite=True) == {"train": 6, "eval": 2}


@STORAGES
@SHARDED
def test_a_crash_during_the_delete_asks_for_another_overwrite(cluster, storage, sharded):
    _old_capture(cluster, storage, sharded)
    clear, cleared = segment_store.clear_dataset, []

    def crash(root, fd, *last):
        if len(cleared) == (1 if sharded else 0):
            raise OSError("crash")
        cleared.append(root)
        clear(root, fd, *last)

    with patch.object(segment_store, "clear_dataset", crash):
        error, logged = _overwrite(cluster, storage, sharded)
    assert str(error) == "crash"
    assert "may be gone" in logged and "again with --overwrite" in logged
    assert _overwrite(cluster, storage, sharded) == ({"train": 6, "eval": 2}, "")
    assert _all_ids(cluster) == Counter(ALL_IDS)


@pytest.mark.parametrize("changed", ["n1", "n2", "n3"])
@pytest.mark.parametrize("lost", [False, True])
def test_a_node_that_must_not_be_cleared_any_more_stops_the_delete_on_all(cluster, changed, lost):
    """``pt`` storage has no writer lock, so another capture can add samples meanwhile."""
    _old_capture(cluster, "pt", True)
    cluster.engines = ["n1"]
    files = {}

    def add():
        tensors = {"input_ids": torch.ones(1, 2), "hidden_states": torch.ones(1, 2, 6)}
        if not lost:
            other = OfflineDataset(cluster.capture_dir(changed))
            other.append("train", data_id="x", tensors=tensors, packed_loss_mask=None)
        files.update({p: d for p, d in cluster.files().items() if p.name != "journal.log"})

    def check(self):
        if lost and os.environ["HOME"].endswith(changed):
            raise OSError("node lost")
        return check_lock(self)

    check_lock, cluster.during_engine_start = _ShardLock.check, add
    with patch.object(_ShardLock, "check", check):
        error, logged = _overwrite(cluster, "pt", True)
    if lost:
        assert str(error) == "node lost"
    else:
        assert str(error).startswith(f"Node {cluster.nodes[changed]}: Another process changed")
    assert "deleted nothing" in logged
    assert {p: d for p, d in cluster.files().items() if p.name != "journal.log"} == files


def test_an_overwrite_on_one_node_notices_samples_that_another_capture_added(cluster):
    _old_capture(cluster, "pt", False)
    tensors = {"input_ids": torch.ones(1, 2), "hidden_states": torch.ones(1, 2, 6)}
    cluster.during_engine_start = lambda: OfflineDataset(cluster.capture_dir("n2")).append(
        "train", data_id="x", tensors=tensors, packed_loss_mask=None
    )
    error, logged = _overwrite(cluster, "pt", False)
    assert "Another process changed" in str(error) and "deleted nothing" in logged
    assert "x" in cluster.ids("n2") and "old0" in cluster.ids("n2")


@SHARDED
def test_a_disk_that_fills_up_while_the_engines_start_keeps_the_old_data(cluster, sharded):
    files = _old_capture(cluster, "segment", sharded)

    def fill():
        cluster.full = {"n2"}

    cluster.during_engine_start = fill
    error, logged = _overwrite(cluster, "segment", sharded)
    assert isinstance(error, DiskFullError) and "Not overwriting" in str(error)
    # The old samples are not from this run, and the same command is the right one.
    assert "are saved" not in str(error) and "without --overwrite" not in str(error)
    assert "deleted nothing" in logged
    assert cluster.files() == files


@SHARDED
def test_a_first_sample_that_cannot_fit_keeps_the_old_data(cluster, sharded):
    files = _old_capture(cluster, "segment", sharded)
    actor = _local_class(saving_actor.OfflineSavingActor)
    limit = {"offline_disk_limit_gb": 1.5}
    with patch.object(actor, "receive", return_value=2 << 30):
        error, _logged = _overwrite(cluster, "segment", sharded, args=limit)
    assert isinstance(error, DiskFullError) and "needs up to 2.0 GiB" in str(error)
    assert cluster.files() == files


@pytest.mark.parametrize("small", ["n1", "n3"])
def test_every_node_needs_room_for_a_sample_like_the_first(cluster, small):
    """The first one goes to n3, but the others will get samples of about its size."""
    files = _old_capture(cluster, "segment", True)
    cluster.engines = ["n3", "n1", "n2"]
    disk = cluster.disk(small).resolve()
    # Room for a normal segment above the reserve of 10 GiB, but not for this sample.
    cluster._free_disk_bytes = lambda path: 23 << 29 if path.is_relative_to(disk) else 1 << 40
    with patch.object(
        _local_class(saving_actor.OfflineSavingActor), "receive", return_value=2 << 30
    ):
        error, _logged = _overwrite(cluster, "segment", True)
    assert isinstance(error, DiskFullError) and cluster.nodes[small] in str(error)
    assert cluster.files() == files


@SHARDED
def test_a_disk_that_fills_up_after_the_delete_counts_only_new_samples(cluster, sharded):
    _old_capture(cluster, "segment", sharded)
    actor = _local_class(saving_actor.OfflineSavingActor)
    save_received = actor.save_received

    def fill(self):
        cluster.full = set(cluster.nodes)
        return save_received(self)

    with patch.object(actor, "save_received", fill):
        error, logged = _overwrite(cluster, "segment", sharded)
    assert isinstance(error, DiskFullError) and logged == ""
    assert "0 of 8 samples are saved" in str(error) and "without --overwrite" in str(error)


def test_a_saver_that_does_not_see_the_old_data_deletes_nothing(cluster):
    files = _old_capture(cluster, "segment", False)
    cluster.saver_node = "n3"
    error, logged = _overwrite(cluster, "segment", False)
    assert "a node that does not see" in str(error) and "deleted nothing" in logged
    assert cluster.files() == files


@pytest.mark.parametrize("sharded", [False, True])
@STORAGES
def test_an_overwrite_keeps_its_own_copy_of_the_first_sample(cluster, storage, sharded):
    _old_capture(cluster, storage, sharded)
    _overwrite(cluster, storage, sharded)
    for node in cluster.nodes:
        if (cluster.capture_dir(node) / "dataset.json").exists():
            dataset = OfflineDataset(cluster.capture_dir(node))
            for data_id in dataset.ids("train") | dataset.ids("eval"):
                assert not dataset.load(data_id)["hidden_states"].any(), data_id


def test_an_overwrite_saves_samples_that_share_the_first_id_once(cluster):
    _old_capture(cluster, "pt", True)
    cluster.train, cluster.eval = [_sample("same", fill=i) for i in range(4)], []
    assert _overwrite(cluster, "pt", True) == ({"train": 1, "eval": 0}, "")
    assert _all_ids(cluster) == Counter(["same"])


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_training_only_accepts_the_vocab_mapping_of_the_capture(cluster, storage, sharded):
    """The one of the capture before an overwrite is refused, and a rerun writes the file again."""
    cluster.draft_vocab_size = 5
    options = {"storage": storage, "sharded": sharded}
    controller = _local_class(training_controller.AsyncTrainingController)
    path = cluster.capture_dir(cluster.driver) / "vocab_mapping.pt"
    with patch.object(
        controller, "compute_vocab_mapping", return_value=(torch.zeros(5), torch.zeros(10))
    ):
        cluster.capture(**options)
        load_vocab_mapping(open_training_dataset(path.parent))
        old = path.read_bytes()
        cluster.capture(overwrite=True, **options)
        load_vocab_mapping(open_training_dataset(path.parent))
        path.write_bytes(old)
        with pytest.raises(ValueError, match="another capture"):
            load_vocab_mapping(open_training_dataset(path.parent))
        cluster.capture(**options)
        load_vocab_mapping(open_training_dataset(path.parent))


SHARD_DIRS = ["~/disk0/capture", "~/disk1/capture"]  # One per local disk of every node.


def _shard_dir(cluster, node, number):
    return cluster.disk(node) / f"disk{number}" / "capture"


def _homes_with_shards(cluster):
    return {
        (node, number)
        for node in cluster.nodes
        for number in range(len(SHARD_DIRS))
        if (_shard_dir(cluster, node, number) / "shard.json").exists()
    }


def _ids_in(directory):
    dataset = OfflineDataset(directory)
    return dataset.ids("train") | dataset.ids("eval")


@STORAGES
def test_every_node_gets_a_shard_in_each_shard_directory(cluster, storage):
    args = {"offline_shard_dirs": SHARD_DIRS}
    assert cluster.capture(storage=storage, args=args) == {"train": 6, "eval": 2}
    homes = {(node, number) for node in cluster.nodes for number in range(2)}
    assert _homes_with_shards(cluster) == homes
    saved = Counter(
        data_id for node, number in homes for data_id in _ids_in(_shard_dir(cluster, node, number))
    )
    assert saved == Counter(ALL_IDS)
    # Each node's samples go to both of its disks.
    assert all(_ids_in(_shard_dir(cluster, node, number)) for node, number in homes)
    # The output path on the driver holds only the index.
    output = cluster.capture_dir(cluster.driver)
    assert not (output / "dataset.json").exists()
    assert json.loads((output / "shards.json").read_text())["version"] == 2
    index = load_shard_index(output)
    assert sorted(shard["path"] for shard in index.shards) == sorted(SHARD_DIRS * 3)
    plan = json.loads((_shard_dir(cluster, "n1", 1) / "shard_plan.json").read_text())
    assert sorted(entry[2] for entry in plan["shards"]) == sorted(SHARD_DIRS * 3)
    # Training finds every shard in its own directory.
    located = _locate(cluster, cluster.driver)
    by_shard = {shard["shard_id"]: shard for shard in index.shards_with_samples()}
    for node, shard in zip(located, by_shard.values(), strict=True):
        number = SHARD_DIRS.index(shard["path"])
        assert read_shard(_shard_dir(cluster, node, number))["shard_id"] == shard["shard_id"]


def test_without_shard_directories_the_files_are_as_before(cluster):
    cluster.capture()
    output = cluster.capture_dir(cluster.driver)
    index = json.loads((output / "shards.json").read_text())
    assert index["version"] == 1
    assert all("path" not in shard for shard in index["shards"])
    plan = json.loads((output / "shard_plan.json").read_text())
    assert all(len(entry) == 2 for entry in plan["shards"])


def test_shard_directories_alone_put_every_shard_on_the_driver_node(cluster):
    args = {"offline_shard_dirs": SHARD_DIRS}
    assert cluster.capture(sharded=False, args=args) == {"train": 6, "eval": 2}
    assert _homes_with_shards(cluster) == {(cluster.driver, 0), (cluster.driver, 1)}
    first, second = (_ids_in(_shard_dir(cluster, cluster.driver, n)) for n in range(2))
    assert first and second and not first & second
    assert first | second == ALL_IDS


def test_a_capture_in_shard_directories_resumes(cluster):
    args = {"offline_shard_dirs": SHARD_DIRS}
    cluster.stop_after = 3
    with pytest.raises(RuntimeError, match="capture stopped"):
        cluster.capture(args=args)
    assert not list(cluster.root.rglob("shards.json"))
    cluster.stop_after = None
    assert cluster.capture(args=args) == {"train": 6, "eval": 2}
    assert len(cluster.inferred) == 5


def test_a_resume_lists_every_directory_of_its_shards_and_may_add_others(cluster):
    cluster.capture(args={"offline_shard_dirs": SHARD_DIRS[:1]})
    cluster.train.append(_sample("t6"))
    before = cluster.files()
    message = r"also has shard-00-\w+ on node 10\.0\.0\.2 \(~/disk0/capture\), .*List every"
    with pytest.raises(ValueError, match=message):
        cluster.capture(args={"offline_shard_dirs": SHARD_DIRS[1:]})
    assert cluster.files() == before
    # In another order, and with a new directory.
    args = {"offline_shard_dirs": SHARD_DIRS[::-1]}
    assert cluster.capture(args=args) == {"train": 7, "eval": 2}
    assert cluster.inferred == ["t6"]
    assert len(load_shard_index(cluster.capture_dir(cluster.driver)).shards) == 6


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_capture_does_not_take_the_shard_directories_of_another(cluster, overwrite):
    """Without an owner, the second capture took over the first, or with --overwrite deleted it."""
    args = {"offline_shard_dirs": SHARD_DIRS}
    cluster.capture(storage="segment", args=args)
    before = cluster.files()
    with pytest.raises(
        ValueError,
        match=r"~/disk0/capture on node 10\.0\.0\.2 holds a shard of the capture at ~/capture\.",
    ):
        cluster.capture(storage="segment", args=args, output="~/other", overwrite=overwrite)
    assert cluster.files() == before


def test_a_capture_that_was_moved_resumes_only_where_it_was_made(cluster):
    """Its plans name the old output path, which may also be a shard directory of another."""
    cluster.capture()
    for node in cluster.nodes:
        cluster.capture_dir(node).rename(cluster.disk(node) / "moved")
    cluster.train.append(_sample("t6"))
    before = cluster.files()
    with pytest.raises(ValueError, match=r"capture at ~/capture\. .*was moved here, move it back"):
        cluster.capture(output="~/moved")
    assert cluster.files() == before


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize(
    "name",
    ["models/weights", ".probe-backups/weights", "shard_plan.json.tmp/weights", ".probe-notes"],
)
def test_a_shard_directory_with_other_files_is_refused(cluster, overwrite, name):
    """An overwrite would delete them, also if it is the first capture there.

    Also a directory with the name of a file that a stopped run leaves, or a file whose name
    only looks like one.
    """
    for node in cluster.nodes:
        path = _shard_dir(cluster, node, 0) / name
        path.parent.mkdir(parents=True)
        path.write_text("keep")
    before = cluster.files()
    with pytest.raises(ValueError, match=r"~/disk0/capture on node 10\.0\.0\.2 is not empty"):
        cluster.capture(args={"offline_shard_dirs": SHARD_DIRS}, overwrite=overwrite)
    assert cluster.files() == before


def test_an_overwrite_that_leaves_out_a_directory_is_refused_until_it_is_deleted(cluster):
    cluster.capture(storage="segment", args={"offline_shard_dirs": SHARD_DIRS})
    before, args = cluster.files(), {"offline_shard_dirs": SHARD_DIRS[1:]}
    message = r"also has shard-[\w-]+ on node 10\.0\.0\.2 \(~/disk0/capture\), .*delete it on"
    with pytest.raises(ValueError, match=message):
        cluster.capture(storage="segment", args=args, overwrite=True)
    assert cluster.files() == before
    for node in cluster.nodes:
        shutil.rmtree(_shard_dir(cluster, node, 0))
    with patch.object(sharded_capture.logger, "warning") as warning:
        assert cluster.capture(storage="segment", args=args, overwrite=True) == {
            "train": 6,
            "eval": 2,
        }
    messages = [call.args[0] % call.args[1:] for call in warning.call_args_list]
    assert not [text for text in messages if "Cannot delete" in text]  # No node is gone.


def _link_on_every_node(cluster, name, target):
    for node in cluster.nodes:
        (cluster.disk(node) / name).symlink_to(target(node), target_is_directory=True)


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_shard_directory_named_through_a_link_is_refused(cluster, overwrite):
    """Directories are compared by name: a link can point elsewhere later."""
    cluster.capture(storage="segment", args={"offline_shard_dirs": SHARD_DIRS})
    _link_on_every_node(cluster, "link0", lambda node: _shard_dir(cluster, node, 0))
    cluster.train.append(_sample("t6"))
    before, args = cluster.files(), {"offline_shard_dirs": ["~/link0", SHARD_DIRS[1]]}
    with pytest.raises(ValueError, match=r"as the run that made them named it \(~/disk0/capture\)"):
        cluster.capture(storage="segment", args=args, overwrite=overwrite)
    assert cluster.files() == before


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_link_that_points_elsewhere_later_does_not_change_the_owner(cluster, overwrite):
    for node in cluster.nodes:
        (cluster.disk(node) / "run1").mkdir(parents=True)
    _link_on_every_node(cluster, "latest", lambda node: cluster.disk(node) / "run1")
    cluster.capture(args={"offline_shard_dirs": SHARD_DIRS}, output="~/latest")
    for node in cluster.nodes:
        (cluster.disk(node) / "latest").unlink()
        (cluster.disk(node) / "run2").mkdir()
    _link_on_every_node(cluster, "latest", lambda node: cluster.disk(node) / "run2")
    before = cluster.files()
    with pytest.raises(ValueError, match=r"holds a shard of the capture at ~/latest"):
        cluster.capture(
            args={"offline_shard_dirs": SHARD_DIRS}, output="~/run2", overwrite=overwrite
        )
    assert cluster.files() == before


@pytest.mark.parametrize(
    "damage", ["unreadable", "damaged plan", "plan naming another output", "empty output"]
)
def test_an_overwrite_does_not_pass_over_a_left_out_directory_it_can_not_check(cluster, damage):
    """Nothing shows that it no longer holds a shard of the capture, or where it is."""
    cluster.capture(storage="segment", args={"offline_shard_dirs": SHARD_DIRS})
    denied, inspect = _shard_dir(cluster, "n3", 0).resolve(), sharded_capture._inspect
    if damage == "damaged plan":
        (denied / "shard_plan.json").write_text("{")
    if damage == "plan naming another output":  # Damaged otherwise, so it shows nothing.
        (denied / "shard_plan.json").write_text(json.dumps({"output": "~/elsewhere"}))
    if damage == "empty output":  # Intact otherwise, but it names no capture.
        plan = json.loads((denied / "shard_plan.json").read_text())
        (denied / "shard_plan.json").write_text(json.dumps({**plan, "output": ""}))

    def inspect_(output_dir):
        if damage == "unreadable" and sharded_capture._root(output_dir) == denied:
            raise PermissionError(errno.EACCES, "Permission denied", output_dir)
        return inspect(output_dir)

    before, args = cluster.files(), {"offline_shard_dirs": SHARD_DIRS[1:]}
    with (
        patch.object(sharded_capture, "_inspect", inspect_),
        pytest.raises(ValueError, match=r"node 10\.0\.0\.3 \(~/disk0/capture\)") as error,
    ):
        cluster.capture(storage="segment", args=args, overwrite=True)
    assert cluster.files() == before
    # The other nodes' copies of that directory are this capture's; n3's shows nothing.
    unsure = str(error.value).split("Its plans also name ")[1]
    assert "10.0.0.3" in unsure and "delete" not in unsure


@pytest.mark.parametrize("output", [None, ""])
def test_a_listed_directory_whose_plan_lost_its_output_path_is_damaged(cluster, output):
    """Not a capture from before shard directories at that directory: its shards name places."""
    cluster.capture(args={"offline_shard_dirs": SHARD_DIRS})
    path = _shard_dir(cluster, "n3", 0) / "shard_plan.json"
    plan = json.loads(path.read_text())
    del plan["output"]
    path.write_text(json.dumps(plan if output is None else {**plan, "output": output}))
    cluster.train.append(_sample("t6"))
    before = cluster.files()
    message = r"10\.0\.0\.3 holds a shard that cannot be used: .*Restore the file"
    with pytest.raises(ValueError, match=message) as error:
        cluster.capture(args={"offline_shard_dirs": SHARD_DIRS})
    assert cluster.files() == before
    assert "delete" not in str(error.value).lower()  # It may hold the only copy of its samples.


@pytest.mark.parametrize("old", [True, False])
def test_a_left_out_directory_is_passed_over_only_for_a_plan_from_before_shard_dirs(cluster, old):
    """Such a plan belongs to the capture at its own directory; one that lost the field does not."""
    cluster.capture(storage="segment", args={"offline_shard_dirs": SHARD_DIRS})
    for node in cluster.nodes:
        path = _shard_dir(cluster, node, 0) / "shard_plan.json"
        plan = json.loads(path.read_text())
        del plan["output"]
        if old:  # Another capture, whose shards were at its output path: id and address only.
            plan["capture_id"] = "older"
            plan["shards"] = [entry[:2] for entry in plan["shards"] if entry[0] == plan["shard_id"]]
        path.write_text(json.dumps(plan))
    kept = {path: data for path, data in cluster.files().items() if "disk0" in path.parts}
    args = {"offline_shard_dirs": SHARD_DIRS[1:]}
    if old:
        result = cluster.capture(storage="segment", args=args, overwrite=True)
        assert result == {"train": 6, "eval": 2}
        assert {path: cluster.files().get(path) for path in kept} == kept
        return
    before = cluster.files()
    with pytest.raises(ValueError, match="nothing shows whose shard it holds") as error:
        cluster.capture(storage="segment", args=args, overwrite=True)
    assert "delete" not in str(error.value)  # It may be another capture's.
    assert cluster.files() == before


def test_a_copy_of_a_shard_does_not_hide_the_directory_it_was_copied_from(cluster):
    """The original may have more samples than the copy."""
    cluster.capture(args={"offline_shard_dirs": SHARD_DIRS[:1]})
    for node in cluster.nodes:
        shutil.copytree(_shard_dir(cluster, node, 0), _shard_dir(cluster, node, 1))
    cluster.train.append(_sample("t6"))
    before = cluster.files()
    with pytest.raises(ValueError, match=r"named it \(~/disk0/capture\)"):
        cluster.capture(args={"offline_shard_dirs": SHARD_DIRS[1:]})
    assert cluster.files() == before


def test_an_output_path_named_through_a_link_is_refused(cluster):
    cluster.capture()
    _link_on_every_node(cluster, "alias", cluster.capture_dir)
    cluster.train.append(_sample("t6"))
    before = cluster.files()
    with pytest.raises(ValueError, match=r"holds a shard of the capture at ~/capture") as error:
        cluster.capture(output="~/alias")
    assert cluster.files() == before
    assert "link" in str(error.value) and "delete" not in str(error.value)  # The only copy.


def test_an_unknown_home_in_a_plan_does_not_hide_the_other_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(sharded_capture, "get_current_node_ip", lambda: "10.0.0.9")
    odd, plain = tmp_path / "odd", tmp_path / "plain"
    odd.mkdir()
    plan = {"capture_id": "c", "output": "~no-such-user-here/x", "revision": "1", "shard_id": None}
    (odd / "shard_plan.json").write_text(json.dumps({**plan, "shards": []}))
    found = sharded_capture._inspect_all([str(odd), str(plain)], str(plain))
    assert "error" in found[str(odd)] and "error" not in found[str(plain)]


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_new_shard_directory_inside_an_unlisted_old_one_is_refused(cluster, overwrite):
    """Deleting the old one, as the warning says, would delete the new one."""
    cluster.capture(storage="segment", args={"offline_shard_dirs": SHARD_DIRS[:1]})
    before = cluster.files()
    args = {"offline_shard_dirs": ["~/disk0/capture/new"]}
    with pytest.raises(ValueError, match=r"10\.0\.0\.2 \(~/disk0/capture\), ") as error:
        cluster.capture(storage="segment", args=args, overwrite=overwrite)
    # A resume needs every shard, so only an overwrite may tell to delete one.
    assert ("delete it on" in str(error.value)) == overwrite
    assert cluster.files() == before


def test_a_resume_without_the_plan_beside_the_index_changes_nothing(cluster):
    """Nothing else says where the shards are, and a new capture would delete the index."""
    cluster.capture(args={"offline_shard_dirs": SHARD_DIRS})
    (cluster.capture_dir(cluster.driver) / "shard_plan.json").unlink()
    cluster.train.append(_sample("t6"))
    before = cluster.files()
    with pytest.raises(ValueError, match="holds shards.json but no shard_plan.json"):
        cluster.capture(args={"offline_shard_dirs": ["~/disk2/capture"]})
    assert cluster.files() == before


def test_a_storage_node_may_be_unable_to_read_a_directory_it_does_not_use(cluster):
    """Here the driver's output path, on a storage node that is not the driver."""
    _add_storage(cluster)
    denied, inspect = cluster.capture_dir("s0"), sharded_capture._inspect

    def inspect_(output_dir):
        if sharded_capture._root(output_dir) == denied.resolve():
            raise PermissionError(errno.EACCES, "Permission denied", output_dir)
        return inspect(output_dir)

    args = {"offline_shard_dirs": SHARD_DIRS, "offline_storage_node_ips": ["10.0.1.0"]}
    with patch.object(sharded_capture, "_inspect", inspect_):
        assert cluster.capture(args=args) == {"train": 6, "eval": 2}


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_damaged_plan_on_a_node_that_stores_no_more_is_named(cluster, overwrite):
    _add_storage(cluster)
    args = {
        "offline_shard_dirs": SHARD_DIRS[:1],
        "offline_storage_node_ips": ["10.0.1.0", "10.0.1.1"],
    }
    cluster.capture(args=args)
    (_shard_dir(cluster, "s0", 0) / "shard_plan.json").write_text("{")
    cluster.train.append(_sample("t6"))
    message = r"shard-[\w-]+ on node 10\.0\.1\.0 .*10\.0\.1\.0 holds damaged files: "
    args = {**args, "offline_storage_node_ips": ["10.0.1.1"]}
    if not overwrite:
        with pytest.raises(ValueError, match=message):
            cluster.capture(args=args)
        return
    with patch.object(sharded_capture.logger, "warning") as warning:
        cluster.capture(args=args, overwrite=True)
    messages = [call.args[0] % call.args[1:] for call in warning.call_args_list]
    assert [text for text in messages if re.search(message, text)]


def test_a_directory_that_an_old_storage_node_can_not_read_does_not_hide_its_shard(cluster):
    _add_storage(cluster)
    cluster.capture(args={"offline_shard_dirs": SHARD_DIRS[:1]})
    cluster.train.append(_sample("t6"))
    denied, inspect = cluster.disk("n3") / "disk1", sharded_capture._inspect

    def inspect_(output_dir):
        if sharded_capture._root(output_dir).is_relative_to(denied.resolve()):
            raise PermissionError(errno.EACCES, "Permission denied", output_dir)
        return inspect(output_dir)

    # n3 stores nothing new, so it may be unable to read the new directory.
    args = {"offline_shard_dirs": SHARD_DIRS, "offline_storage_node_ips": ["10.0.1.0", "10.0.1.1"]}
    denied.mkdir(parents=True)
    with patch.object(sharded_capture, "_inspect", inspect_):
        assert cluster.capture(args=args) == {"train": 7, "eval": 2}
    assert cluster.inferred == ["t6"]


def test_a_capture_whose_plans_name_no_output_path_resumes(cluster):
    """Plans from before shard directories: every shard is at the output path."""
    cluster.capture()
    for path in cluster.root.rglob("shard_plan.json"):
        plan = json.loads(path.read_text())
        del plan["output"]
        path.write_text(json.dumps(plan))
    cluster.train.append(_sample("t6"))
    assert cluster.capture() == {"train": 7, "eval": 2}
    assert cluster.inferred == ["t6"]


def test_an_overwrite_stopped_in_a_shard_directory_can_run_again(cluster):
    """The plan goes last, so the directory still says that it belongs to this capture."""
    args = {"offline_shard_dirs": SHARD_DIRS}
    cluster.capture(storage="segment", args=args)
    stopped, unlink = cluster.disk("n2") / "disk0" / "capture" / "dataset.json", Path.unlink

    def unlink_(path, *args, **kwargs):
        if path == stopped:
            raise OSError("crash")
        return unlink(path, *args, **kwargs)

    with patch.object(Path, "unlink", unlink_), pytest.raises(OSError, match="crash"):
        cluster.capture(storage="segment", args=args, overwrite=True)
    assert (stopped.parent / "shard_plan.json").exists()
    assert cluster.capture(storage="segment", args=args, overwrite=True) == {"train": 6, "eval": 2}


@pytest.mark.parametrize(
    ("sharded", "advice"),
    [(True, "unset inference.offline.shard_across_nodes"), (False, "this node's own disks")],
)
def test_two_shard_directories_that_are_the_same_place_are_refused(cluster, sharded, advice):
    for node in cluster.nodes:
        (cluster.disk(node) / "disk0").mkdir(parents=True)
        (cluster.disk(node) / "disk1").symlink_to(cluster.disk(node) / "disk0")
    with pytest.raises(ValueError, match="two shard directories are the same") as error:
        cluster.capture(sharded=sharded, args={"offline_shard_dirs": SHARD_DIRS})
    assert advice in str(error.value)
    assert cluster.files() == {}


@pytest.mark.parametrize(
    "directories", [["~/capture/disk0", "~/disk1/capture"], ["~/disk0", "~/disk0/capture"]]
)
def test_a_shard_directory_inside_another_is_refused(cluster, directories):
    with pytest.raises(ValueError, match="is inside"):
        cluster.capture(args={"offline_shard_dirs": directories})
    assert cluster.files() == {}


@pytest.mark.parametrize("linked_on", ["every node", "one node"])
def test_a_shard_directory_inside_another_through_a_link_is_refused(cluster, linked_on):
    """An overwrite would delete the shard under the alias while it clears the output path."""
    # The driver's node is checked first.
    linked, where = (
        (list(cluster.nodes), "10.0.0.2") if linked_on == "every node" else (["n3"], "10.0.0.3")
    )
    for node in cluster.nodes:
        (cluster.disk(node) / "capture").mkdir(parents=True)
        if node in linked:
            (cluster.disk(node) / "alias").symlink_to(cluster.disk(node) / "capture")
    with pytest.raises(ValueError, match=f"~/alias/disk0 is inside ~/capture on node {where}"):
        cluster.capture(args={"offline_shard_dirs": ["~/alias/disk0", SHARD_DIRS[1]]})
    assert cluster.files() == {}


@pytest.mark.parametrize(
    ("overwrite", "message"),
    [
        (False, r"also has shard-[\w-]+ on node 10\.0\.0\.2 \(~/disk0/capture\)"),
        (True, r"~/disk0 on node 10\.0\.0\.2 is not empty"),
    ],
)
def test_a_shard_directory_around_one_of_an_earlier_run_is_refused(cluster, overwrite, message):
    """An overwrite would clear it, and with it the inner shard."""
    cluster.capture(storage="segment", args={"offline_shard_dirs": SHARD_DIRS[:1]})
    before = cluster.files()
    cluster.train.append(_sample("t6"))
    with pytest.raises(ValueError, match=message):
        cluster.capture(
            storage="segment", args={"offline_shard_dirs": ["~/disk0"]}, overwrite=overwrite
        )
    assert cluster.files() == before


def test_a_trailing_slash_names_the_same_directory(cluster):
    args = {"offline_shard_dirs": [OUTPUT + "/", SHARD_DIRS[1]]}
    assert cluster.capture(args=args, output=OUTPUT + "/") == {"train": 6, "eval": 2}
    cluster.train.append(_sample("t6"))
    args = {"offline_shard_dirs": [OUTPUT, SHARD_DIRS[1] + "/"]}
    assert cluster.capture(args=args) == {"train": 7, "eval": 2}
    assert cluster.inferred == ["t6"]  # It found every shard of the first run.


def test_the_shard_directories_expand_a_tilde_like_the_output_path(monkeypatch):
    cli = Namespace(output="~/capture", overwrite=False, allow_changed_input=False)
    args = Namespace(offline_shard_dirs=["~/capture/", "/mnt/disk1/capture"])
    monkeypatch.setattr(generate, "_parse_args", lambda: (cli, args))
    monkeypatch.setattr(generate, "materialize", MagicMock())
    generate.main()
    (call,) = generate.materialize.call_args_list
    home = str(Path("~").expanduser())
    assert call.args[1] == f"{home}/capture"
    assert args.offline_shard_dirs == [f"{home}/capture", "/mnt/disk1/capture"]


def test_the_output_path_can_also_hold_a_shard(cluster):
    args = {"offline_shard_dirs": [OUTPUT, SHARD_DIRS[1]]}
    assert cluster.capture(args=args) == {"train": 6, "eval": 2}
    index = load_shard_index(cluster.capture_dir(cluster.driver))
    assert sorted(shard.get("path", "") for shard in index.shards) == sorted(
        ["", SHARD_DIRS[1]] * 3
    )
    assert len(_locate(cluster, cluster.driver)) == len(index.shards_with_samples())


def test_an_overwrite_replaces_the_shards_in_every_directory(cluster):
    args = {"offline_shard_dirs": SHARD_DIRS}
    cluster.capture(storage="segment", args=args)
    old = {
        read_shard(_shard_dir(cluster, *home))["shard_id"] for home in _homes_with_shards(cluster)
    }
    cluster.train, cluster.eval = [_sample("new")], []
    assert cluster.capture(storage="segment", args=args, overwrite=True) == {"train": 1, "eval": 0}
    homes = _homes_with_shards(cluster)
    assert len(homes) == 6
    assert set().union(*(_ids_in(_shard_dir(cluster, *home)) for home in homes)) == {"new"}
    assert not old & {read_shard(_shard_dir(cluster, *home))["shard_id"] for home in homes}


@pytest.mark.parametrize(
    ("directories", "message"),
    [
        ([], "at least one directory"),
        (["/disk0/capture", "capture"], "absolute paths"),
        (["/disk0/capture", "/disk0/capture"], "more than once"),
        (["/disk0/capture", "/disk0/capture/"], "more than once"),
        (["~/disk0", str(Path("~/disk0").expanduser())], "more than once"),
    ],
)
def test_shard_directories_are_checked_with_the_config(directories, message):
    config = OmegaConf.structured(Config)
    config.inference.offline.shard_dirs = directories
    with pytest.raises(ValueError, match=message):
        _validate_offline_config(config)
    config.inference.offline.shard_dirs = ["/disk0/capture", "~/disk1/capture"]
    _validate_offline_config(config)
