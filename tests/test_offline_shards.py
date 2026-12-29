"""Tests for captures split over the local disks of several nodes."""

import asyncio
import errno
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch

from torchspec import train_entry
from torchspec.config.preflight import resolve_and_validate_config, validate_offline_dataset_config
from torchspec.controller import inference_manager
from torchspec.controller.training_controller import AsyncTrainingController
from torchspec.inference import factory
from torchspec.offline.dataset import OfflineDataset
from torchspec.offline.segment_format import SegmentFormatError
from torchspec.offline.shards import (
    SHARD_PLAN_FILE,
    ShardIndex,
    check_local_shard,
    inspect_shard,
    load_shard_index,
    open_training_dataset,
    shard_digest,
    write_shard,
    write_shard_index,
)
from torchspec.ray import ray_actor

ROOT = Path(__file__).resolve().parents[1]
CAPTURE = {
    "target_model_path": "org/model",
    "aux_hidden_states_layers": [1, 9, 17, 25, 33],
    "store_last_hidden_states": True,
}


def _dataset(root, data_ids, *, storage="pt", capture=CAPTURE, seq_len=3, checksum=False):
    """Write one node's samples; ids that start with "eval" go to the eval split."""
    dataset = OfflineDataset(
        root,
        create=True,
        last_hidden_states_prenorm=True,
        storage=storage,
        capture=capture,
        checksum=checksum,
    )
    for data_id in data_ids:
        dataset.append(
            "eval" if data_id.startswith("eval") else "train",
            data_id=data_id,
            tensors={
                "input_ids": torch.arange(seq_len),
                "hidden_states": torch.full((seq_len, 4), float(len(data_id))),
            },
            packed_loss_mask="0,3",
            input_digest=f"digest-{data_id}",
        )
    dataset.flush()
    dataset.close()
    return OfflineDataset(root)


def _sharded(tmp_path, storage="pt"):
    """Two nodes; the first is the driver. Returns their directories."""
    nodes = [tmp_path / "node0", tmp_path / "node1"]
    shards = [
        write_shard(_dataset(nodes[0], ["b", "d", "eval_0"], storage=storage), "shard-00"),
        write_shard(_dataset(nodes[1], ["a", "c"], storage=storage), "shard-01"),
    ]
    write_shard_index(nodes[0], shards, ["a", "b", "c", "d", "eval_0"], revision="1")
    return nodes


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_index_keeps_training_order_and_the_shard_of_each_sample(tmp_path, storage):
    nodes = _sharded(tmp_path, storage)

    index = open_training_dataset(nodes[0])
    assert isinstance(index, ShardIndex)
    assert index.metadata == {"last_hidden_states_prenorm": True, "capture": CAPTURE}
    assert [(row["data_id"], row["shard_id"]) for row in index.rows("train")] == [
        ("a", "shard-01"),
        ("b", "shard-00"),
        ("c", "shard-01"),
        ("d", "shard-00"),
    ]
    assert [row["data_id"] for row in index.rows("eval")] == ["eval_0"]
    assert index.rows("train")[0]["input_digest"] == "digest-a"
    for node, shard in zip(nodes, index.shards, strict=True):
        check_local_shard(OfflineDataset(node), shard)


def test_files_match_the_documented_layout(tmp_path):
    node = _sharded(tmp_path)[0]
    shard = json.loads((node / "shard.json").read_text())
    index = json.loads((node / "shards.json").read_text())

    assert shard == {
        "version": 1,
        "shard_id": "shard-00",
        "digest": index["shards"][0]["digest"],
    }
    assert index.keys() == {
        "revision",
        "version",
        "last_hidden_states_prenorm",
        "capture",
        "shards",
        "rows",
    }
    assert index["shards"][0].keys() == {
        "shard_id",
        "train",
        "eval",
        "digest",
        "max_sample_size",
        "checksum",
    }
    assert index["rows"][0] == {
        "split": "train",
        "data_id": "a",
        "seq_len": 3,
        "input_digest": "digest-a",
        "shard_id": "shard-01",
    }


def test_digest_ignores_row_order_and_covers_everything_else(tmp_path):
    dataset = _dataset(tmp_path, ["a", "b"])
    metadata, rows = dataset.metadata, dataset.rows("train")
    digest = shard_digest(metadata, rows)

    assert shard_digest(metadata, rows[::-1]) == digest
    changed = [
        (metadata, rows[:1]),
        (metadata, [{**rows[0], "seq_len": 4}, rows[1]]),
        (metadata, [{**rows[0], "split": "eval"}, rows[1]]),
        (metadata, [{**rows[0], "input_digest": "other"}, rows[1]]),
        ({**metadata, "last_hidden_states_prenorm": False}, rows),
        ({**metadata, "capture": {**CAPTURE, "aux_hidden_states_layers": [1, 4]}}, rows),
    ]
    assert digest not in [shard_digest(*case) for case in changed]


def test_single_dataset_opens_as_before(tmp_path):
    _dataset(tmp_path, ["a"])
    assert load_shard_index(tmp_path) is None
    assert isinstance(open_training_dataset(tmp_path), OfflineDataset)


def test_one_piece_of_a_capture_is_refused(tmp_path):
    with pytest.raises(ValueError, match="holds only shard-01"):
        open_training_dataset(_sharded(tmp_path)[1])


def test_part_of_an_unfinished_capture_is_refused(tmp_path):
    _dataset(tmp_path, ["a"])
    (tmp_path / "shard_plan.json").write_text("{}")
    with pytest.raises(ValueError, match="not finished"):
        open_training_dataset(tmp_path)


def test_shard_of_another_capture_is_refused(tmp_path):
    expected = load_shard_index(_sharded(tmp_path)[0]).shards[1]
    # Same ids and lengths, but another model.
    other = _dataset(
        tmp_path / "other", ["a", "c"], capture={**CAPTURE, "target_model_path": "org/other"}
    )
    write_shard(other, "shard-01")
    with pytest.raises(ValueError, match="another capture"):
        check_local_shard(other, expected)


def test_shard_that_grew_after_the_capture_is_refused(tmp_path):
    nodes = _sharded(tmp_path)
    grown = _dataset(nodes[1], ["e"])
    with pytest.raises(ValueError, match="changed after"):
        check_local_shard(grown, load_shard_index(nodes[0]).shards[1])


def test_index_is_not_written_for_shards_that_do_not_fit(tmp_path):
    first = write_shard(_dataset(tmp_path / "0", ["a"]), "shard-00")
    same_sample = write_shard(_dataset(tmp_path / "1", ["a"]), "shard-01")
    other_model = write_shard(
        _dataset(tmp_path / "2", ["b"], capture={**CAPTURE, "target_model_path": "org/other"}),
        "shard-01",
    )
    for shards, order, message in [
        ([first, same_sample], ["a"], "Duplicate data_id"),
        ([first, other_model], ["a", "b"], "other settings"),
        ([first], ["a", "b"], "No shard holds 1 samples"),
    ]:
        with pytest.raises(ValueError, match=message):
            write_shard_index(tmp_path / "0", shards, order, revision="1")
    assert not (tmp_path / "0" / "shards.json").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda index: index.update(version=3), "Unsupported shard index version"),
        # Older code would look for this shard at the capture's path.
        (lambda index: index["shards"][0].update(path="/disk1/capture"), "Invalid path"),
        (
            lambda index: index.update(version=2) or index["shards"][0].update(path="disk1"),
            "relative path",
        ),
        (lambda index: index["rows"].pop(), "counts"),
        (lambda index: index["rows"][0].update(shard_id="shard-09"), "unknown shard"),
        (lambda index: index["rows"][0].update(seq_len=9), "Digest"),
        (lambda index: index["shards"].append(index["shards"][0]), "Duplicate shard_id"),
    ],
)
def test_damaged_index_is_refused(tmp_path, change, message):
    path = _sharded(tmp_path)[0] / "shards.json"
    index = json.loads(path.read_text())
    change(index)
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match=message):
        load_shard_index(path.parent)


def _training_args(node, **overrides):
    values = {
        "inference_engine_type": "offline",
        "offline_data_path": str(node),
        "target_model_path": CAPTURE["target_model_path"],
        "aux_hidden_states_layers": CAPTURE["aux_hidden_states_layers"],
    }
    return Namespace(**(values | overrides))


def test_training_is_validated_against_the_index(tmp_path):
    driver, other = _sharded(tmp_path)
    args = _training_args(driver)
    sources = validate_offline_dataset_config(args)
    assert args.last_hidden_states_prenorm is True
    assert sources["inference.last_hidden_states_prenorm"].endswith("shards.json")

    with pytest.raises(ValueError, match="layers"):
        validate_offline_dataset_config(_training_args(driver, aux_hidden_states_layers=[1, 4]))
    with pytest.raises(ValueError, match="holds only shard-01"):
        validate_offline_dataset_config(_training_args(other))


def test_pool_limit_does_not_grow_with_the_nodes(tmp_path):
    """Replay workers on all nodes share the memory that pooled samples wait in."""
    _dataset(tmp_path / "single", ["a"])
    limits = set()
    for path in (_sharded(tmp_path)[0], tmp_path / "single"):
        _, args, _ = resolve_and_validate_config(
            config_path=str(ROOT / "configs/sglang_qwen3_8b_dflash.yaml"),
            cli_args=[
                "inference.inference_engine_type=offline",
                f"inference.offline.data_path={path}",
                "inference.inference_batch_size=64",
                "inference.max_sample_pool_size=0",  # derive it
            ],
        )
        limits.add(args.max_sample_pool_size)
    assert limits == {128}


def _actor_class(actor):
    # Another test module may have replaced ray.remote before the class was imported.
    metadata = getattr(actor, "__ray_metadata__", None)
    return metadata.modified_class if metadata else actor


def _load(node, split="train"):
    controller = object.__new__(_actor_class(AsyncTrainingController))
    return controller._load_dataset_split(_training_args(node), split)


def test_controller_loads_every_shard_in_training_order(tmp_path):
    samples = _load(_sharded(tmp_path)[0])
    assert [(s["data_id"], s["metadata"].get("offline_shard")) for s in samples] == [
        ("a", "shard-01"),
        ("b", "shard-00"),
        ("c", "shard-01"),
        ("d", "shard-00"),
    ]


def test_controller_loads_a_single_dataset_as_before(tmp_path):
    _dataset(tmp_path, ["a"])
    assert _load(tmp_path) == [{"data_id": "a", "metadata": {"offline_replay": True}, "seq_len": 3}]


class _Engine:
    """A replay worker that can only read the samples on its own node."""

    def __init__(self, node):
        self.dataset = OfflineDataset(node)
        self.batches = []
        self.generate = SimpleNamespace(remote=self._generate)

    async def _generate(self, data_id, **_kwargs):
        self.batches.append(data_id)
        for item in data_id:
            self.dataset.load(item)
        return [{"mooncake_key": f"key-{item}"} for item in data_id]


@pytest.mark.parametrize("batch_size", [1, 3, 4])
def test_two_shards_are_replayed_in_training_order(tmp_path, monkeypatch, batch_size):
    nodes = _sharded(tmp_path)
    monkeypatch.setattr(inference_manager.ray, "put", lambda value: value, raising=False)
    engines = [_Engine(node) for node in nodes for _ in range(2)]
    args = Namespace(offline_engine_shards=["shard-00", "shard-00", "shard-01", "shard-01"])
    manager = _actor_class(inference_manager.AsyncInferenceManager)(
        args, SimpleNamespace(), inference_engines=engines
    )
    entries = [
        inference_manager.InferenceInput(data_id=s["data_id"], metadata=s["metadata"])
        for s in _load(nodes[0])
    ]

    async def replay():
        done = []
        for start in range(0, len(entries), batch_size):
            done += await manager._dispatch_batch(entries[start : start + batch_size])
        return done

    done = asyncio.run(replay())
    assert [(entry.data_id, output["mooncake_key"]) for entry, output in done] == [
        (name, f"key-{name}") for name in "abcd"
    ]
    if batch_size == 1:  # Both workers of each node take part.
        assert [engine.batches for engine in engines] == [[["b"]], [["d"]], [["a"]], [["c"]]]


def test_training_expands_the_home_directory_before_any_file_is_read(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    _dataset(tmp_path / "capture", ["a"])
    args = _training_args("~/capture")
    args.draft_model_config_obj = None
    with patch.object(train_entry, "_get_draft_model_config", side_effect=RuntimeError("opened")):
        with pytest.raises(RuntimeError, match="opened"):
            train_entry.train_async_no_generation(args)
    # The vocabulary mapping is read from this path later.
    assert args.offline_data_path == str(tmp_path / "capture")


def test_the_driver_needs_no_samples_of_its_own(tmp_path, monkeypatch):
    nodes, driver = [tmp_path / "node0", tmp_path / "node1"], tmp_path / "driver"
    shards = [
        write_shard(_dataset(nodes[0], ["b"]), "shard-00"),
        write_shard(_dataset(nodes[1], ["a", "eval_0"], seq_len=5000), "shard-01"),
    ]
    write_shard_index(driver, shards, ["a", "b", "eval_0"], revision="1")
    assert [path.name for path in driver.iterdir()] == ["shards.json"]

    args = _training_args(driver)
    validate_offline_dataset_config(args)
    # Over all shards, to size the replay memory: 5000 int64 ids and 4 float32 states each.
    assert 5000 * 24 <= args.offline_max_sample_size < 5000 * 24 * 1.1
    # The entry point gets past the capture as well.
    args.draft_model_config_obj = None
    with patch.object(train_entry, "_get_draft_model_config", side_effect=RuntimeError("opened")):
        with pytest.raises(RuntimeError, match="opened"):
            train_entry.train_async_no_generation(args)
    assert [(s["data_id"], s["metadata"]["offline_shard"]) for s in _load(driver)] == [
        ("a", "shard-01"),
        ("b", "shard-00"),
    ]
    assert [s["data_id"] for s in _load(driver, "eval")] == ["eval_0"]
    directories = {"driver": driver, "x": nodes[1], "y": nodes[0]}
    assert _locate(monkeypatch, load_shard_index(driver), directories) == ["y", "x"]


def _dispatch(nodes, engines, monkeypatch):
    """Replay all samples of ``_sharded`` as one batch, with one worker per node."""
    monkeypatch.setattr(inference_manager.ray, "put", lambda value: value, raising=False)
    manager = _actor_class(inference_manager.AsyncInferenceManager)(
        Namespace(offline_engine_shards=["shard-00", "shard-01"]),
        SimpleNamespace(set_inference_error=SimpleNamespace(remote=AsyncMock())),
        inference_engines=engines,
    )
    entries = [
        inference_manager.InferenceInput(data_id=s["data_id"], metadata=s["metadata"])
        for s in _load(nodes[0])
    ]
    return manager, manager._dispatch_batch(entries)


def test_samples_of_other_shards_are_kept_when_one_shard_fails(tmp_path, monkeypatch):
    """Their tensors are in Mooncake already, and only the trainers delete them."""
    nodes = _sharded(tmp_path)
    engines = [_Engine(node) for node in nodes]
    error = OSError("disk error")
    engines[0].generate.remote = AsyncMock(side_effect=error)

    manager, batch = _dispatch(nodes, engines, monkeypatch)
    assert [(entry.data_id, output) for entry, output in asyncio.run(batch)] == [
        ("a", {"mooncake_key": "key-a"}),
        ("b", error),
        ("c", {"mooncake_key": "key-c"}),
        ("d", error),
    ]
    assert [samples for samples, *_ in manager._batch_times] == [2]


def test_a_damaged_sample_in_any_shard_stops_training(tmp_path, monkeypatch):
    nodes = _sharded(tmp_path)
    engines = [_Engine(node) for node in nodes]
    engines[0].generate.remote = AsyncMock(side_effect=OSError("disk error"))
    engines[1].generate.remote = AsyncMock(side_effect=SegmentFormatError("damaged"))

    manager, batch = _dispatch(nodes, engines, monkeypatch)
    with pytest.raises(SegmentFormatError, match="damaged"):
        asyncio.run(batch)
    assert not manager._running
    manager.controller.set_inference_error.remote.assert_awaited_once_with("damaged")


def _locate(monkeypatch, index, directories):
    """Find the shards on fake Ray nodes that each see their own directory at the data path.

    An exception in place of a directory is what that node raises. ``directories`` may also map
    a node to a dict from the paths it is asked about to its directories.
    """

    class Probe:
        def __init__(self, function):
            self.function = function

        def options(self, *, scheduling_strategy, **kwargs):
            assert "runtime_env" not in kwargs  # it has HF_TOKEN, and this runs on every node
            assert kwargs["num_cpus"] == 0  # the trainers may have reserved every CPU
            directory = directories[scheduling_strategy.node_id]
            return SimpleNamespace(
                remote=lambda paths, *args: (self.function, directory, paths, args)
            )

    def get(refs, timeout):
        if isinstance(refs, list):
            return [get(ref, timeout) for ref in refs]
        function, directory, paths, args = refs
        if isinstance(directory, Exception):
            raise directory
        if not isinstance(directory, dict):
            directory = {"/data/capture": directory}
        # Each path the node is asked about, as it sees it; a path it lacks is an empty directory.
        local = {path: directory.get(path, Path("/nonexistent/torchspec")) for path in paths}
        found = function(list(local.values()), *args)
        return {path: found[local[path]] for path in paths}

    nodes = [
        {"NodeID": name, "NodeManagerAddress": f"ip-{name}", "Alive": True} for name in directories
    ]
    nodes.append({"NodeID": "dead", "NodeManagerAddress": "ip-dead", "Alive": False})
    fake_ray = SimpleNamespace(
        nodes=lambda: nodes,
        remote=Probe,
        wait=lambda refs, **_kwargs: (refs, []),
        get=get,
    )
    for module in (factory, ray_actor):
        monkeypatch.setattr(module, "ray", fake_ray)
        monkeypatch.setattr(
            module,
            "NodeAffinitySchedulingStrategy",
            lambda node_id, soft: Namespace(node_id=node_id),
        )
    return factory._locate_shards("/data/capture", index)


def test_each_shard_is_found_on_its_node(tmp_path, monkeypatch):
    nodes = _sharded(tmp_path)
    index = load_shard_index(nodes[0])
    directories = {"trainer": tmp_path / "empty", "x": nodes[1], "y": nodes[0]}
    assert _locate(monkeypatch, index, directories) == ["y", "x"]


def test_an_empty_shard_needs_no_worker_and_no_live_node(tmp_path, monkeypatch):
    full, empty = tmp_path / "full", tmp_path / "empty"
    shards = [
        write_shard(_dataset(empty, []), "shard-00"),
        write_shard(_dataset(full, ["a"]), "shard-01"),
    ]
    index = write_shard_index(empty, shards, ["a"], revision="1")
    assert [shard["shard_id"] for shard in index.shards_with_samples()] == ["shard-01"]
    assert _locate(monkeypatch, index, {"x": empty, "y": full}) == ["y"]
    assert _locate(monkeypatch, index, {"y": full}) == ["y"]


def test_missing_repeated_and_mixed_shards_are_refused(tmp_path, monkeypatch):
    nodes = _sharded(tmp_path)
    index = load_shard_index(nodes[0])
    other = tmp_path / "other"
    write_shard(_dataset(other, ["a", "c", "e"]), "shard-01")

    with pytest.raises(ValueError, match="No live node holds shard-01 .* 2 of 5 samples"):
        _locate(monkeypatch, index, {"x": nodes[0]})
    with pytest.raises(ValueError, match="Several nodes .*'shard-01': .*'ip-y', 'ip-z'"):
        _locate(monkeypatch, index, {"x": nodes[0], "y": nodes[1], "z": nodes[1]})
    with pytest.raises(ValueError, match="Node ip-y holds shard-01 of another capture"):
        _locate(monkeypatch, index, {"x": nodes[0], "y": other})


def test_a_node_that_cannot_answer_matters_only_if_a_shard_is_missing(tmp_path, monkeypatch):
    nodes = _sharded(tmp_path)
    index = load_shard_index(nodes[0])
    broken = RuntimeError("Traceback\nModuleNotFoundError: No module named 'torchspec'")
    warning = MagicMock()
    monkeypatch.setattr(factory.logger, "warning", warning)

    found = _locate(monkeypatch, index, {"other": broken, "x": nodes[1], "y": nodes[0]})
    assert found == ["y", "x"]
    assert "ip-other (ModuleNotFoundError" in str(warning.call_args)

    with pytest.raises(ValueError, match="No live node holds shard-01 .*may hold them: ip-x "):
        _locate(monkeypatch, index, {"x": broken, "y": nodes[0]})


def _write_plan(node, shard_id, shards, revision="1"):
    plan = {
        "capture_id": "c",
        "revision": revision,
        "shard_id": shard_id,
        "shards": [[s, f"ip-{s}"] for s in shards],
    }
    (node / "shard_plan.json").write_text(json.dumps(plan))


def test_an_index_from_before_the_capture_grew_is_refused(tmp_path, monkeypatch):
    """The old shards did not change, so their digests still match the old index."""
    nodes = _sharded(tmp_path)
    index = load_shard_index(nodes[0])
    left_over = tmp_path / "left_over"
    left_over.mkdir()
    directories = {"x": nodes[0], "y": nodes[1], "z": left_over}

    for node, shard_id in zip(nodes, ("shard-00", "shard-01"), strict=True):
        _write_plan(node, shard_id, ["shard-00", "shard-01"])
    _write_plan(left_over, None, ["shard-of-another-capture"])
    assert _locate(monkeypatch, index, directories) == ["x", "y"]

    _write_plan(nodes[1], "shard-01", ["shard-00", "shard-01", "shard-02"])
    with pytest.raises(ValueError, match="out of date.* shard-02 on node ip-shard-02"):
        _locate(monkeypatch, index, directories)

    # The new node says the same when it answers, even before the others.
    added = tmp_path / "added"
    write_shard(_dataset(added, ["f"]), "shard-02")
    _write_plan(added, "shard-02", ["shard-00", "shard-01", "shard-02"])
    with pytest.raises(ValueError, match="out of date.* shard-02 on node ip-shard-02"):
        _locate(monkeypatch, index, {"w": added, **directories})


def test_an_index_from_before_an_empty_shard_was_filled_is_refused(tmp_path, monkeypatch):
    """No shard was added, and the node that got the new samples is offline."""
    full, empty = tmp_path / "full", tmp_path / "empty"
    shards = [write_shard(_dataset(full, ["a"]), "shard-00"), write_shard(_dataset(empty, []), "b")]
    index = write_shard_index(tmp_path / "driver", shards, ["a"], revision="1")
    assert index.revision == load_shard_index(tmp_path / "driver").revision == "1"
    _write_plan(full, "shard-00", ["shard-00", "b"])
    assert _locate(monkeypatch, index, {"x": full}) == ["x"]

    _write_plan(full, "shard-00", ["shard-00", "b"], revision="2")
    with pytest.raises(ValueError, match="out of date.* another revision on node ip-x"):
        _locate(monkeypatch, index, {"x": full})


def test_an_ordinary_capture_beside_an_index_is_refused(tmp_path):
    """The index would win, and training would leave out the newer capture."""
    driver = tmp_path / "driver"
    shards = [write_shard(_dataset(tmp_path / "node0", ["a", "b"]), "shard-00")]
    write_shard_index(driver, shards, ["a", "b"], revision="1")
    _dataset(driver, ["x", "y", "z"])
    # That capture also replaced the vocabulary mapping of a draft with a reduced vocabulary.
    with pytest.raises(ValueError, match="another capture.*vocab_mapping.pt"):
        open_training_dataset(driver)


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_samples_added_to_an_empty_shard_are_refused(tmp_path, monkeypatch, storage):
    """An empty shard gets no replay worker, so no worker would notice them."""
    empty, full = tmp_path / "empty", tmp_path / "full"
    shards = [
        write_shard(_dataset(empty, [], storage=storage), "shard-00"),
        write_shard(_dataset(full, ["a", "b"], storage=storage), "shard-01"),
    ]
    index = write_shard_index(tmp_path / "driver", shards, ["a", "b"], revision="1")
    directories = {"x": empty, "y": full}
    assert _locate(monkeypatch, index, directories) == ["y"]
    _dataset(empty, ["x", "y", "z"], storage=storage)
    with pytest.raises(ValueError, match="node ip-x, samples were added to shard-00 .*--overwrite"):
        _locate(monkeypatch, index, directories)


def test_an_empty_shard_that_cannot_be_read_is_refused(tmp_path, monkeypatch):
    """It could hold new samples, so it must not pass as a node that did not answer."""
    empty, full = tmp_path / "empty", tmp_path / "full"
    shards = [
        write_shard(_dataset(empty, []), "shard-00"),
        write_shard(_dataset(full, ["a"]), "shard-01"),
    ]
    index = write_shard_index(tmp_path / "driver", shards, ["a"], revision="1")
    directories = {"x": empty, "y": full}
    (empty / "dataset.json").write_text("{")
    with pytest.raises(ValueError, match="node ip-x, shard-00 cannot be read.*--overwrite"):
        _locate(monkeypatch, index, directories)
    _write_plan(empty, "shard-00", ["shard-00", "shard-01"], revision="2")
    with pytest.raises(ValueError, match="another revision on node ip-x"):
        _locate(monkeypatch, index, directories)


@pytest.mark.parametrize("content", ["{", "null", "[]"])
@pytest.mark.parametrize("name", ["shard.json", "shard_plan.json"])
def test_a_damaged_shard_file_is_refused(tmp_path, monkeypatch, name, content):
    """The node could hold new samples, so a warning is not enough."""
    empty, full = tmp_path / "empty", tmp_path / "full"
    shards = [
        write_shard(_dataset(empty, []), "shard-00"),
        write_shard(_dataset(full, ["a"]), "shard-01"),
    ]
    index = write_shard_index(tmp_path / "driver", shards, ["a"], revision="1")
    (empty / name).write_text(content)
    with pytest.raises(ValueError, match="node ip-x, shard.json or shard_plan.json is damaged"):
        _locate(monkeypatch, index, {"x": empty, "y": full})


def test_a_shard_path_that_this_user_cannot_open_only_gives_a_warning(tmp_path, monkeypatch):
    """The path on that node may have nothing to do with training."""
    denied, full = tmp_path / "denied", tmp_path / "full"
    shards = [write_shard(_dataset(full, ["a"]), "shard-00")]
    index = write_shard_index(tmp_path / "driver", shards, ["a"], revision="1")
    read_text = Path.read_text

    def read(path, *args, **kwargs):
        if denied in path.parents:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return read_text(path, *args, **kwargs)

    # Not chmod, which does not stop root.
    monkeypatch.setattr(Path, "read_text", read)
    with pytest.raises(PermissionError):
        inspect_shard(denied)
    with patch.object(factory.logger, "warning") as warning:
        assert _locate(monkeypatch, index, {"x": denied, "y": full}) == ["y"]
    (message,) = [call.args[0] % call.args[1:] for call in warning.call_args_list]
    assert "ip-x" in message and "Permission denied" in message


@pytest.mark.parametrize("output", ["/other", None])
def test_a_shard_of_another_capture_in_a_directory_of_the_same_name_is_ignored(
    tmp_path, monkeypatch, output
):
    """Two captures may use the same shard directories on different nodes."""
    ours, theirs = tmp_path / "ours", tmp_path / "theirs"
    shards = [{**write_shard(_dataset(ours, ["a"]), "shard-00"), "path": "/disk0"}]
    index = write_shard_index(tmp_path / "driver", shards, ["a"], revision="1")
    write_shard(_dataset(theirs, ["z"]), "shard-00")
    plan = {"capture_id": "c", "revision": "r", "shard_id": "shard-00", "shards": []}
    if output:
        plan["output"] = output  # Without one, a plan belongs to the capture at its directory.
    (theirs / SHARD_PLAN_FILE).write_text(json.dumps(plan))
    directories = {"x": {"/disk0": ours}, "y": {"/disk0": theirs}}
    assert _locate(monkeypatch, index, directories) == ["x"]


def test_a_capture_that_was_moved_is_found_although_its_plans_name_the_old_path(
    tmp_path, monkeypatch
):
    full = tmp_path / "full"
    shards = [write_shard(_dataset(full, ["a"]), "shard-00")]
    index = write_shard_index(tmp_path / "driver", shards, ["a"], revision="1")
    plan = {"capture_id": "c", "output": "/old/capture", "revision": "1", "shard_id": "shard-00"}
    (full / SHARD_PLAN_FILE).write_text(json.dumps({**plan, "shards": [["shard-00", "ip-x"]]}))
    assert _locate(monkeypatch, index, {"x": full}) == ["x"]


def test_a_directory_that_a_node_can_not_read_does_not_hide_its_other_shards(tmp_path, monkeypatch):
    """After the directories change, a node may hold a shard and be kept out of another path."""
    disk0, disk1, denied = tmp_path / "disk0", tmp_path / "disk1", tmp_path / "denied"
    shards = [
        {**write_shard(_dataset(disk0, ["a"]), "shard-00"), "path": "/disk0"},
        {**write_shard(_dataset(disk1, ["b"]), "shard-01"), "path": "/disk1"},
    ]
    index = write_shard_index(tmp_path / "driver", shards, ["a", "b"], revision="1")
    read_text = Path.read_text

    def read(path, *args, **kwargs):
        if denied in path.parents:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    directories = {"x": {"/disk0": disk0, "/disk1": denied}, "y": {"/disk1": disk1}}
    with patch.object(factory.logger, "warning") as warning:
        assert _locate(monkeypatch, index, directories) == ["x", "y"]
    (message,) = [call.args[0] % call.args[1:] for call in warning.call_args_list]
    assert "ip-x (/disk1) (" in message and "Permission denied" in message

    # If no node can read the shard's directory, the error says where it may be.
    with pytest.raises(
        ValueError, match=r"No live node holds shard-01 at /disk1, .*ip-x \(/disk1\) \("
    ):
        _locate(monkeypatch, index, {"x": {"/disk0": disk0, "/disk1": denied}})


def test_a_shard_of_another_capture_is_refused_without_reading_its_samples(tmp_path, monkeypatch):
    """Shard ids repeat between captures, and the other capture can be large or damaged."""
    other, full = tmp_path / "other", tmp_path / "full"
    shards = [
        write_shard(_dataset(tmp_path / "empty", []), "shard-00"),
        write_shard(_dataset(full, ["a"]), "shard-01"),
    ]
    index = write_shard_index(tmp_path / "driver", shards, ["a"], revision="1")
    write_shard(_dataset(other, ["x", "y"]), "shard-00")
    scan = MagicMock(side_effect=AssertionError("scanned the samples"))
    monkeypatch.setattr("torchspec.offline.shards.OfflineDataset", scan)
    with pytest.raises(ValueError, match="ip-x holds shard-00 of another capture"):
        _locate(monkeypatch, index, {"x": other, "y": full})
    scan.assert_not_called()


def test_finding_shards_does_not_scan_the_samples_that_replay_workers_check(tmp_path, monkeypatch):
    """A scan visits every sample file."""
    nodes = _sharded(tmp_path)
    index = load_shard_index(nodes[0])
    scan = MagicMock(side_effect=AssertionError("scanned the samples"))
    monkeypatch.setattr("torchspec.offline.shards.OfflineDataset", scan)
    assert _locate(monkeypatch, index, {"x": nodes[0], "y": nodes[1]}) == ["x", "y"]


def test_checksums_that_a_shard_lacks_are_refused_before_launch(tmp_path):
    shards = [
        write_shard(_dataset(tmp_path / "0", ["a"], storage="segment", checksum=True), "shard-00"),
        write_shard(_dataset(tmp_path / "1", ["b"], storage="segment"), "shard-01"),
        write_shard(_dataset(tmp_path / "2", []), "shard-02"),  # Empty, so it does not matter.
    ]
    driver = tmp_path / "driver"
    write_shard_index(driver, [shards[0], shards[2]], ["a"], revision="1")
    validate_offline_dataset_config(_training_args(driver, offline_checksum=True))
    write_shard_index(driver, shards, ["a", "b"], revision="1")
    validate_offline_dataset_config(_training_args(driver))
    with pytest.raises(
        ValueError, match="shard-01 .*without checksums.*storage_backend=segment.*--overwrite"
    ):
        validate_offline_dataset_config(_training_args(driver, offline_checksum=True))


def test_shard_files_can_be_read_by_the_users_who_can_read_the_dataset(tmp_path):
    node = _sharded(tmp_path)[0]
    modes = {
        name: (node / name).stat().st_mode for name in ("dataset.json", "shard.json", "shards.json")
    }
    assert len(set(modes.values())) == 1, modes
    assert not [path.name for path in node.iterdir() if path.name.startswith(".")]
