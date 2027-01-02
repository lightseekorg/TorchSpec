"""Tests for the offline dataset, saver, and replay contract."""

import ctypes
import json
from argparse import Namespace
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from ray.exceptions import RayTaskError

from torchspec.config.mooncake_config import MooncakeConfig
from torchspec.config.preflight import resolve_batch_size
from torchspec.config.train_config import config_to_flat_args, load_config
from torchspec.inference.factory import (
    _prepare_offline_replay_engines,
    _replay_segment_size,
    _warn_if_step_may_not_fit,
)
from torchspec.offline.dataset import (
    OFFLINE_SCHEMA_VERSION,
    OfflineDataset,
    configure_offline_args,
)
from torchspec.offline.disk_budget import NoRoomError
from torchspec.offline.segment_format import SegmentFormatError
from torchspec.offline.segment_store import segment_layout
from torchspec.offline.shards import write_shard, write_shard_index


def _args(tmp_path, **overrides):
    values = {
        "offline_data_path": str(tmp_path),
        "target_model_path": "/models/target/model",
        "target_model_backend": "sglang",
        "inference_engine_type": "sgl",
        "last_hidden_states_prenorm": False,
        "chat_template": "llama3",
        "max_seq_length": 128,
        "aux_hidden_states_layers": [1, 2, 3],
        "attention_backend": "sdpa",
        "sp_ulysses_size": 1,
        "sp_ring_size": 1,
        "ttt_length": 7,
        "offline_disk_limit_gb": None,
        "offline_disk_reserve_gb": 0.0,
    }
    values.update(overrides)
    return Namespace(**values)


def _tensors(seq_len=4):
    return {
        "input_ids": torch.arange(seq_len, dtype=torch.int64).unsqueeze(0),
        "hidden_states": torch.randn(1, seq_len, 6, dtype=torch.bfloat16),
        "last_hidden_states": torch.randn(1, seq_len, 2, dtype=torch.bfloat16),
        "target": None,
    }


def _write_dataset(tmp_path, storage="pt", *, train_id="train-1", eval_id="eval-1"):
    args = _args(tmp_path)
    writer = OfflineDataset(
        tmp_path, create=True, last_hidden_states_prenorm=False, storage=storage
    )
    writer.append(
        "train",
        data_id=train_id,
        tensors=_tensors(),
        packed_loss_mask="2,2",
        metadata={"source": "test"},
    )
    writer.append(
        "eval",
        data_id=eval_id,
        tensors=_tensors(3),
        packed_loss_mask="1,2",
    )
    writer.flush()
    return args, writer


def test_offline_dataset_round_trip_and_resume(tmp_path):
    _args_obj, writer = _write_dataset(tmp_path)

    assert writer.count("train") == 1
    assert not writer.append(
        "train",
        data_id="train-1",
        tensors=_tensors(),
        packed_loss_mask="2,2",
    )

    resumed = OfflineDataset(tmp_path)
    assert resumed.count("train") == 1
    assert resumed.metadata["version"] == OFFLINE_SCHEMA_VERSION
    assert (tmp_path / "manifest.jsonl").is_file()
    assert not (tmp_path / "train" / "manifest.jsonl").exists()
    record = resumed.load(resumed.rows("train")[0])
    assert record["data_id"] == "train-1"
    assert record["packed_loss_mask"] == "2,2"
    assert set(record) >= {"input_ids", "hidden_states", "last_hidden_states"}
    assert "input_ids_cpu" not in record


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_offline_dataset_accepts_dflash_hidden_states_only(tmp_path, storage):
    writer = OfflineDataset(
        tmp_path, create=True, last_hidden_states_prenorm=False, storage=storage
    )
    tensors = _tensors()
    tensors["last_hidden_states"] = None

    assert writer.append(
        "train",
        data_id="dflash-1",
        tensors=tensors,
        packed_loss_mask=None,
    )
    writer.close()

    record = OfflineDataset(tmp_path).load("dflash-1")
    assert set(record) >= {"input_ids", "hidden_states"}
    assert "last_hidden_states" not in record
    assert "target" not in record


def test_offline_dataset_rejects_cross_split_ids_and_missing_tensors(tmp_path):
    _args_obj, writer = _write_dataset(tmp_path)

    with pytest.raises(ValueError, match="already exists in another split"):
        writer.append(
            "eval",
            data_id="train-1",
            tensors=_tensors(),
            packed_loss_mask="2,2",
        )

    with pytest.raises(ValueError, match="missing tensors"):
        writer.append(
            "train",
            data_id="broken",
            tensors={"input_ids": torch.ones(1, 2)},
            packed_loss_mask=None,
        )


class _FakeMooncakeStore:
    def __init__(self):
        self.put_calls = []
        self.direct_keys = []
        self.flush_count = 0

    @staticmethod
    def _meta(kwargs):
        tensors = {
            key: value
            for key, value in kwargs.items()
            if key in ("input_ids", "hidden_states", "target", "last_hidden_states")
            and isinstance(value, torch.Tensor)
        }
        return {
            "shapes": {key: tuple(value.shape) for key, value in tensors.items()},
            "dtypes": {key: value.dtype for key, value in tensors.items()},
        }

    def put(self, **kwargs):
        self.put_calls.append(kwargs)
        return self._meta(kwargs)

    def put_from_reader(self, key, nbytes, read):
        sample = read(torch.empty(nbytes, dtype=torch.uint8))
        self.direct_keys.append(key)
        return sample, self.put(key=key, **{name: sample.get(name) for name in _tensors()})

    def flush(self):
        self.flush_count += 1


def _make_replay_engine(tmp_path, args):
    from torchspec.inference.engine.offline_replay_engine import OfflineReplayEngine

    with patch("torchspec.inference.engine.offline_replay_engine.setup_file_logging"):
        engine = OfflineReplayEngine(args, rank=0)
    dataset = OfflineDataset(tmp_path)
    engine._dataset = dataset
    rows = dataset.rows("train") + dataset.rows("eval")
    engine._rows_by_id = {row["data_id"]: row for row in rows}
    engine._mooncake_store = _FakeMooncakeStore()
    engine._mooncake_config = SimpleNamespace(host_buffer_size=1 << 20)
    return engine


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_replay_engine_returns_live_engine_contract(tmp_path, storage):
    args, writer = _write_dataset(tmp_path, storage)
    writer.close()
    engine = _make_replay_engine(tmp_path, args)

    outputs = engine.generate(data_id=["train-1"])

    assert len(outputs) == 1
    output = outputs[0]
    assert output["mooncake_key"]
    assert output["packed_loss_mask"] == "2,2"
    assert output["metadata"]["source"] == "test"
    assert output["tensor_shapes"]["input_ids"] == (1, 4)
    assert len(engine._mooncake_store.put_calls) == 1
    assert engine._mooncake_store.flush_count == 1


@pytest.mark.parametrize("damage", ["empty", "truncated", "garbage", "dict", "other", "tensors"])
def test_a_damaged_pt_sample_stops_training(tmp_path, damage):
    """The inference manager stops for this error, and drops the sample for any other one."""
    args, writer = _write_dataset(tmp_path, "pt")
    engine = _make_replay_engine(tmp_path, args)
    path = tmp_path / writer.rows("train")[0]["file"]
    data, record = path.read_bytes(), torch.load(path)
    if damage == "dict":
        torch.save([record], path)
    elif damage == "other":
        torch.save({**record, "data_id": "train-2"}, path)
    elif damage == "tensors":
        torch.save({**record, "hidden_states": None}, path)
    else:
        path.write_bytes(
            {"empty": b"", "truncated": data[: len(data) // 2], "garbage": b"x"}[damage]
        )

    with pytest.raises(SegmentFormatError, match=f"'train-1' at .*{path.name} cannot be read"):
        engine.generate(data_id=["eval-1", "train-1"])


def test_a_pt_sample_lost_during_training_stops_it(tmp_path):
    args, writer = _write_dataset(tmp_path, "pt")
    engine = _make_replay_engine(tmp_path, args)
    (tmp_path / writer.rows("train")[0]["file"]).unlink()
    with pytest.raises(SegmentFormatError, match="'train-1' at .* No such file"):
        engine.generate(data_id=["train-1"])


def test_replay_engine_rejects_unknown_data_id(tmp_path):
    args, _writer = _write_dataset(tmp_path)
    engine = _make_replay_engine(tmp_path, args)

    with pytest.raises(KeyError, match="missing"):
        engine.generate(data_id="missing")


def test_saving_actor_consumes_normal_train_sample(tmp_path):
    from torchspec.offline.saving_actor import OfflineSavingActor
    from torchspec.training.data_fetcher import TrainSample

    actor_class = OfflineSavingActor.__ray_metadata__.modified_class
    actor = object.__new__(actor_class)
    actor.dataset = MagicMock()
    actor.dataset.append.return_value = True
    actor.store = MagicMock()
    actor.store.get.return_value.to_tensor_dict.return_value = _tensors()
    actor.input_digests = {"train": {"train-1": "digest"}}
    actor.queues = {"train": Queue()}
    actor.queues["train"].put(
        TrainSample(
            data_id="train-1",
            mooncake_key="key",
            tensor_shapes={"input_ids": (1, 4), "hidden_states": (1, 4, 6)},
            tensor_dtypes={"input_ids": "int64"},
            packed_loss_mask="2,2",
            metadata={"source": "test"},
        )
    )

    assert actor.save_from_queue("train") == 1
    assert actor.dataset.append.call_args.kwargs["data_id"] == "train-1"
    assert actor.dataset.append.call_args.kwargs["input_digest"] == "digest"
    actor.store.remove_eagle3_tensors.assert_called_once()


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_saving_actor_rejects_a_dataset_replaced_since_the_driver_opened_it(tmp_path, storage):
    from torchspec.offline import saving_actor

    metadata = {}
    for prenorm in (True, False):
        dataset = OfflineDataset(
            tmp_path,
            create=True,
            last_hidden_states_prenorm=prenorm,
            overwrite=True,
            storage=storage,
        )
        metadata[prenorm] = dataset.metadata
        dataset.close()
    actor_class = saving_actor.OfflineSavingActor.__ray_metadata__.modified_class
    with (
        patch.object(saving_actor.dataclasses, "replace"),
        patch.object(saving_actor, "RayActor"),
        patch.object(saving_actor, "EagleMooncakeStore"),
    ):
        with pytest.raises(RuntimeError, match="replaced"):
            actor_class(tmp_path, MagicMock(), metadata[True], {})
        saving_actor.EagleMooncakeStore.return_value.setup.side_effect = OSError("no store")
        with pytest.raises(OSError, match="no store"):
            actor_class(tmp_path, MagicMock(), metadata[False], {})
        saving_actor.EagleMooncakeStore.return_value.setup.side_effect = None

        # Neither failure kept the writer lock.
        actor = actor_class(tmp_path, MagicMock(), metadata[False], {})
        if storage == "segment":
            with pytest.raises(RuntimeError, match="Another process is writing"):
                OfflineDataset(tmp_path, create=True, storage=storage)
        actor.close()


def test_saving_actor_stops_at_the_disk_limit(tmp_path, monkeypatch):
    from torchspec.offline import saving_actor
    from torchspec.offline.disk_budget import DiskBudget, DiskFullError
    from torchspec.offline.segment_store import segment_layout

    layout = segment_layout(checksum=False) | {"segment_bytes": 8192}  # two samples
    monkeypatch.setattr("torchspec.offline.dataset.segment_layout", lambda **_: layout)
    dataset = OfflineDataset(
        tmp_path, create=True, last_hidden_states_prenorm=False, storage="segment"
    )
    dataset.close()
    actor_class = saving_actor.OfflineSavingActor.__ray_metadata__.modified_class
    with patch.object(actor_class, "_connect"):
        actor = actor_class(
            tmp_path, MagicMock(), dataset.metadata, {}, DiskBudget(limit_gb=8192 / (1 << 30))
        )
    sample = {"tensors": _tensors(), "packed_loss_mask": "2,2"}
    actor.dataset.append("train", data_id="0", **sample)
    actor.dataset.append("train", data_id="1", **sample)
    with pytest.raises(DiskFullError):
        actor.dataset.append("train", data_id="2", **sample)
    actor.close()


def test_a_capture_the_draft_cannot_use_keeps_the_dataset_it_would_overwrite(tmp_path):
    from torchspec.offline import generate

    args, writer = _write_dataset(tmp_path, "pt")
    writer.close()
    args.inference_engine_type = "sgl"
    args.aux_hidden_states_layers = [1, 17]
    args.offline_storage_backend = "pt"
    args.offline_checksum = False
    before = sorted(tmp_path.rglob("*"))
    with (
        patch.object(generate, "_get_draft_model_config", return_value=SimpleNamespace()),
        patch.object(generate, "_validate_and_configure_dflash"),
        pytest.raises(ValueError, match="2 layers .* takes 3"),
    ):
        generate.materialize(args, str(tmp_path), overwrite=True)
    assert sorted(tmp_path.rglob("*")) == before


def test_a_failing_config_class_keeps_the_dataset_a_capture_would_overwrite(tmp_path):
    from torchspec.offline import generate

    args, writer = _write_dataset(tmp_path, "pt")
    writer.close()
    args.target_model_path = str(tmp_path / "model")
    args.inference_engine_type = "vllm"
    args.aux_hidden_states_layers = [1, 17, 32]
    args.offline_storage_backend = "pt"
    args.offline_checksum = False
    before = sorted(tmp_path.rglob("*"))
    with (
        patch.object(generate, "_get_draft_model_config", return_value=SimpleNamespace()),
        patch.object(generate, "_validate_and_configure_dflash"),
        patch.object(generate, "_ensure_ray_initialized", side_effect=RuntimeError("too late")),
        patch(
            "torchspec.utils.misc.AutoConfig.from_pretrained",
            side_effect=ImportError("missing package"),
        ),
        pytest.raises(ImportError, match="missing package"),
    ):
        # The engine would fail on the same error, after the old samples are gone.
        generate.materialize(args, str(tmp_path), overwrite=True)
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize(
    ("engine", "layers", "reason"),
    [
        *((engine, [1, 1, 2], "repeated") for engine in ("hf", "sgl", "vllm", "trtllm")),
        ("vllm", [17, 1, 32], "ascending order"),
        *((engine, [1, 17, 36], "cannot capture") for engine in ("hf", "sgl", "tokenspeed")),
        *((engine, [-1, 1, 17], "cannot capture") for engine in ("hf", "tokenspeed")),
        *((engine, [-2, 1, 17], "cannot capture") for engine in ("sgl", "vllm")),
    ],
)
def test_layers_the_engine_cannot_capture_keep_the_dataset_to_overwrite(
    tmp_path, engine, layers, reason
):
    from torchspec.offline import generate

    args, writer = _write_dataset(tmp_path, "pt")
    writer.close()
    args.target_model_path = str(tmp_path / "model")
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text(json.dumps({"num_hidden_layers": 36}))
    args.inference_engine_type = engine
    args.aux_hidden_states_layers = layers
    args.offline_storage_backend = "pt"
    args.offline_checksum = False
    before = sorted(tmp_path.rglob("*"))
    with (
        patch.object(generate, "_get_draft_model_config", return_value=SimpleNamespace()),
        patch.object(generate, "_validate_and_configure_dflash"),
        patch.object(generate, "_ensure_ray_initialized", side_effect=RuntimeError("too late")),
        pytest.raises(ValueError, match=reason),
    ):
        generate.materialize(args, str(tmp_path), overwrite=True)
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("engine", ["sgl", "vllm"])
def test_a_capture_without_loss_masks_is_refused_before_it_starts(tmp_path, engine):
    from torchspec.offline import generate

    args, writer = _write_dataset(tmp_path, "pt")
    writer.close()
    args.inference_engine_type = engine
    args.defer_tokenization = True
    before = sorted(tmp_path.rglob("*"))
    with (
        patch.object(generate, "_get_draft_model_config", side_effect=RuntimeError("too late")),
        pytest.raises(ValueError, match="dataset.defer_tokenization=false"),
    ):
        generate.materialize(args, str(tmp_path), overwrite=True)
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("deferred", [False, True])
def test_a_capture_with_decode_is_refused_before_it_starts(tmp_path, deferred):
    from torchspec.offline import generate

    args = _args(tmp_path, train_with_decode=True, defer_tokenization=deferred)
    with (
        patch.object(generate, "_get_draft_model_config", side_effect=RuntimeError("too late")),
        pytest.raises(ValueError, match="training.train_with_decode"),
    ):
        generate.materialize(args, str(tmp_path / "out"))


@pytest.mark.parametrize(
    "settings", [{}, {"defer_tokenization": False, "train_with_decode": False}]
)
def test_a_capture_with_loss_masks_is_not_refused(tmp_path, settings):
    from torchspec.offline import generate

    args = _args(tmp_path, **settings)
    with (
        patch.object(generate, "_get_draft_model_config", side_effect=RuntimeError("passed")),
        pytest.raises(RuntimeError, match="passed"),
    ):
        generate.materialize(args, str(tmp_path / "out"))


def test_a_failed_capture_startup_releases_the_dataset(tmp_path):
    from torchspec.offline import generate

    args, writer = _write_dataset(tmp_path, "segment")
    writer.close()
    args.offline_storage_backend = "segment"
    args.offline_checksum = False
    names = ("_get_draft_model_config", "_validate_and_configure_dflash")
    with patch.multiple(generate, **{name: MagicMock() for name in names}):
        with patch.object(
            generate, "_ensure_ray_initialized", side_effect=RuntimeError("no cluster")
        ):
            with pytest.raises(RuntimeError, match="no cluster") as error:
                generate.materialize(args, str(tmp_path))
    assert error.tb is not None  # keeps the failed frame, and so its dataset, alive
    OfflineDataset(tmp_path, create=True, storage="segment").close()


class _FragmentStore:
    """Mooncake stand-in holding vLLM per-layer fragments."""

    def __init__(self, fragments):
        self.fragments = dict(fragments)
        self.removed = []

    def get(self, key, shapes, dtypes, device):
        from torchspec.models.target.eagle3_target_model import Eagle3TargetOutput

        tensors = self.fragments[key]
        for name, tensor in tensors.items():
            assert tuple(tensor.shape) == shapes[name]
            assert tensor.dtype == dtypes[name]
        return Eagle3TargetOutput(target=None, **tensors)

    def remove_eagle3_tensors(self, key, **_kwargs):
        self.removed.append(key)
        self.fragments.pop(key, None)


def _vllm_sample(last=True):
    from torchspec.training.data_fetcher import TrainSample

    seq_len, hidden_size = 5, 3
    layers = {3: "hidden_states", 31: "hidden_states"}
    if last:
        layers[64] = "last_hidden_states"
    fragments = {
        f"key_layer{layer}": {
            "hidden_states": torch.randn(seq_len, hidden_size).to(torch.bfloat16),
            "input_ids": torch.arange(seq_len),
        }
        for layer in layers
    }
    sample = TrainSample(
        data_id="train-1",
        mooncake_key="key",
        tensor_shapes={
            "hidden_states": (seq_len, 2 * hidden_size),
            "input_ids": (seq_len,),
            "last_hidden_states": (seq_len, hidden_size),
        },
        tensor_dtypes={
            "hidden_states": "bfloat16",
            "input_ids": "int64",
            "last_hidden_states": "bfloat16",
        },
        packed_loss_mask="2,3",
        metadata={
            "source": "test",
            "vllm_pp_complete": True,
            "vllm_pp_layer_manifest": [
                {"layer_id": layer, "mooncake_key": f"key_layer{layer}", "role": role}
                for layer, role in layers.items()
            ],
        },
    )
    if not last:
        del sample.tensor_shapes["last_hidden_states"], sample.tensor_dtypes["last_hidden_states"]
    return sample, fragments


def _make_saving_actor(dataset, store, sample):
    from torchspec.offline.saving_actor import OfflineSavingActor

    actor = object.__new__(OfflineSavingActor.__ray_metadata__.modified_class)
    actor.dataset = dataset
    actor.store = store
    actor.input_digests = {"train": {sample.data_id: "digest"}}
    actor.queues = {"train": Queue()}
    actor.queues["train"].put(sample)
    return actor


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_saving_actor_saves_vllm_fragments_as_the_trainer_reads_them(
    tmp_path, storage, first, last
):
    """``first`` is the sample that waits in memory while an overwrite deletes the old data."""
    from torchspec.training.data_fetcher import MooncakeDataset

    sample, fragments = _vllm_sample(last)
    sample.metadata["source"] = "x" * 10_000  # More than the alignment of a segment hides.
    dataset = OfflineDataset(
        tmp_path, create=True, last_hidden_states_prenorm=True, storage=storage
    )
    actor = _make_saving_actor(dataset, _FragmentStore(fragments), sample)

    if first:
        actor.layout = segment_layout(checksum=False) if storage == "segment" else None
        size = actor.receive_from_queue("train")
        assert sorted(actor.store.removed) == sorted(fragments) and dataset.count("train") == 0
        assert actor.save_received()
        dataset.flush()
        segments = [path.stat().st_size for path in tmp_path.glob("segments/*")]
        assert segments == ([size] if storage == "segment" else [])
    else:
        assert actor.save_from_queue("train") == 1
    assert sorted(actor.store.removed) == sorted(fragments)
    dataset.close()

    record = OfflineDataset(tmp_path).load("train-1")
    assert record["metadata"] == {"source": "x" * 10_000}
    assert record["packed_loss_mask"] == "2,3"

    trainer = MooncakeDataset(Queue(), _FragmentStore(fragments), torch.device("cpu"))
    streamed = trainer._load_from_mooncake(sample)
    assert sorted(trainer.mooncake_store.removed) == sorted(fragments)
    assert record["hidden_states"].shape == sample.tensor_shapes["hidden_states"]
    for name in ("input_ids", "hidden_states", "last_hidden_states")[: 2 + last]:
        assert record[name].dtype == streamed[name].dtype
        assert torch.equal(record[name], streamed[name]), name
    if not last:
        assert record.get("last_hidden_states") is None
        assert streamed.get("last_hidden_states") is None


def test_a_saver_without_room_leaves_the_vllm_fragments_to_another_one(tmp_path):
    """vLLM sends every sample as layer fragments, so a refused sample is read from them twice."""
    from torchspec.training.data_fetcher import MooncakeDataset

    sample, fragments = _vllm_sample()
    store = _FragmentStore(fragments)  # Drops a fragment once a saver removes it.
    full = _make_saving_actor(MagicMock(), store, sample)
    full.node, full.no_room, full.held = "10.0.0.1 (/disk0)", None, set()
    full.dataset.append.side_effect = NoRoomError("There are 5.0 GiB free.")
    full.dataset.ids.return_value = set()

    reason = "Node 10.0.0.1 (/disk0): There are 5.0 GiB free."
    assert full.save_if_room("train", sample, "digest") == reason
    assert store.removed == []
    # Later samples are refused without being read, and stay too.
    later, _ = _vllm_sample()
    later.data_id = "train-2"
    assert full.save_if_room("train", later, "digest") == reason
    assert full.dataset.append.call_count == 1 and store.removed == []

    dataset = OfflineDataset(
        tmp_path, create=True, last_hidden_states_prenorm=True, storage="segment"
    )
    other = _make_saving_actor(dataset, store, sample)
    other.node, other.no_room, other.held = "10.0.0.1 (/disk1)", None, set()
    assert other.save_if_room("train", sample, "digest") is True
    assert sorted(store.removed) == sorted(fragments)
    dataset.close()

    record = OfflineDataset(tmp_path).load("train-1")
    trainer = MooncakeDataset(Queue(), _FragmentStore(fragments), torch.device("cpu"))
    streamed = trainer._load_from_mooncake(sample)
    for name in ("input_ids", "hidden_states", "last_hidden_states"):
        assert torch.equal(record[name], streamed[name]), name


def test_a_saver_without_room_still_refuses_an_id_of_the_other_split(tmp_path):
    """Else the sample would go to another shard, and the capture would hold its id twice."""
    sample, fragments = _vllm_sample()
    dataset = OfflineDataset(tmp_path, create=True, last_hidden_states_prenorm=True)
    actor = _make_saving_actor(dataset, _FragmentStore(fragments), sample)
    actor.node, actor.no_room, actor.held = "10.0.0.1 (/disk0)", None, set()
    assert actor.save_if_room("train", sample, "digest") is True

    later, fragments = _vllm_sample()
    later.data_id = "train-2"
    actor.store = _FragmentStore(fragments)
    with patch.object(dataset, "append", side_effect=NoRoomError("There are 5.0 GiB free.")):
        assert actor.save_if_room("train", later, "digest").endswith("There are 5.0 GiB free.")

    again, fragments = _vllm_sample()  # The id of the saved sample, in the other split.
    actor.store = _FragmentStore(fragments)
    with pytest.raises(ValueError, match="already exists in another split"):
        actor.save_if_room("eval", again, "digest")


def test_saving_actor_removes_vllm_fragments_when_the_write_fails():
    sample, fragments = _vllm_sample()
    dataset = MagicMock()
    dataset.append.side_effect = OSError("disk full")
    actor = _make_saving_actor(dataset, _FragmentStore(fragments), sample)

    with pytest.raises(OSError, match="disk full"):
        actor.save_from_queue("train")

    assert sorted(actor.store.removed) == sorted(fragments)


def test_saving_actor_removes_vllm_fragments_when_a_read_fails():
    sample, fragments = _vllm_sample()
    store = _FragmentStore(fragments)
    del store.fragments["key_layer31"]
    actor = _make_saving_actor(MagicMock(), store, sample)

    with pytest.raises(KeyError, match="key_layer31"):
        actor.save_from_queue("train")

    actor.dataset.append.assert_not_called()
    assert sorted(store.removed) == sorted(fragments)


@pytest.mark.parametrize("missing", ["commit", "hidden_layer", "last_layer", "all_layers"])
def test_saving_actor_refuses_incomplete_vllm_manifest(missing):
    sample, fragments = _vllm_sample()
    manifest = sample.metadata["vllm_pp_layer_manifest"]
    if missing == "commit":
        sample.metadata["vllm_pp_complete"] = False
    elif missing == "hidden_layer":
        del manifest[0]
    elif missing == "last_layer":
        del manifest[-1]
    else:
        manifest.clear()
    actor = _make_saving_actor(MagicMock(), _FragmentStore(fragments), sample)

    with pytest.raises(RuntimeError, match="Incomplete vLLM PP|Invalid vLLM PP"):
        actor.save_from_queue("train")

    actor.dataset.append.assert_not_called()
    assert actor.store.removed == [entry["mooncake_key"] for entry in manifest]


def test_controller_sources_manifest_ids_without_retokenizing(tmp_path):
    args, _writer = _write_dataset(tmp_path)
    args.inference_engine_type = "offline"
    args.per_dp_rank_batch_size = 1
    args.shuffle_dataset = False
    args.seed = 0

    from torchspec.controller.training_controller import AsyncTrainingController

    controller_class = AsyncTrainingController.__ray_metadata__.modified_class
    with patch("torchspec.controller.training_controller.Queue", side_effect=lambda: MagicMock()):
        controller = controller_class(args, dp_size=1)

    assert controller.load_dataset(args) == 1
    assert controller.load_eval_dataset(args) == 1
    assert controller._stored_dataset == [
        {"data_id": "train-1", "metadata": {"offline_replay": True}, "seq_len": 4}
    ]

    controller.submit_eval_chunk(0, 1)
    entry = controller.prompt_buffer.popleft()
    assert entry.data_id == "eval-1"
    assert entry.input_ids is None


def test_controller_common_loader_handles_online_train_and_eval(tmp_path):
    from torchspec.controller.training_controller import AsyncTrainingController

    args = _args(
        tmp_path,
        train_data_path="train.jsonl",
        eval_data_path="eval.jsonl",
        eval_prompt_key="eval_prompt",
        per_dp_rank_batch_size=1,
    )
    controller_class = AsyncTrainingController.__ray_metadata__.modified_class
    with patch("torchspec.controller.training_controller.Queue", side_effect=lambda: MagicMock()):
        controller = controller_class(args, dp_size=2)

    train_rows = [{"data_id": "train-1"}]
    eval_rows = [{"data_id": f"eval-{i}"} for i in range(3)]
    with patch(
        "torchspec.controller.training_controller.load_conversation_dataset",
        side_effect=[train_rows, eval_rows],
    ) as load_conversation_dataset:
        assert controller.load_dataset(args) == 1
        assert controller.load_eval_dataset(args) == 2

    train_args = load_conversation_dataset.call_args_list[0].args[0]
    eval_args = load_conversation_dataset.call_args_list[1].args[0]
    assert train_args is args
    assert eval_args is not args
    assert eval_args.train_data_path == "eval.jsonl"
    assert eval_args.prompt_key == "eval_prompt"


def test_controller_preserves_data_id_in_train_queue(tmp_path):
    from torchspec.controller.training_controller import AsyncTrainingController
    from torchspec.utils.types import InferenceOutput

    args, _writer = _write_dataset(tmp_path)
    args.per_dp_rank_batch_size = 1
    controller_class = AsyncTrainingController.__ray_metadata__.modified_class
    with patch("torchspec.controller.training_controller.Queue", side_effect=lambda: MagicMock()):
        controller = controller_class(args, dp_size=1)

    controller._dispatch_to_queues(
        [
            InferenceOutput(
                data_id="source-id",
                mooncake_key="key",
                tensor_shapes={},
                tensor_dtypes={},
            )
        ],
        controller.train_queues,
    )

    sample = controller.train_queues[0].put.call_args.args[0]
    assert sample.data_id == "source-id"


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_only_a_segment_capture_skips_inference_for_saved_samples(tmp_path, storage):
    from torchspec.offline import generate

    args, writer = _write_dataset(tmp_path, storage)
    writer.close()
    args.offline_storage_backend = storage
    args.offline_checksum = False
    controller = MagicMock()
    controller.load_dataset.remote.return_value = 1
    controller.load_eval_dataset.remote.return_value = 1
    controller.skip_saved.remote.return_value = (0, 0)
    controller.input_digests.remote.return_value = {"train": {}, "eval": {}}
    names = ("_ensure_ray_initialized", "_get_draft_model_config", "_save_vocab_mapping")
    names += ("_validate_and_configure_dflash", "NodeAffinitySchedulingStrategy", "ray")
    names += ("_compute_vocab_mapping", "AsyncTrainingController", "create_placement_groups")
    with patch.multiple(generate, **{name: MagicMock() for name in names}):
        generate.ray.get = lambda value: value
        generate.AsyncTrainingController.options.return_value.remote.return_value = controller
        generate.create_placement_groups.side_effect = RuntimeError("inference started")
        if storage == "pt":
            with pytest.raises(RuntimeError, match="inference started"):
                generate.materialize(args, str(tmp_path))
            controller.skip_saved.remote.assert_not_called()
        else:
            assert generate.materialize(args, str(tmp_path)) == {"train": 1, "eval": 1}
            controller.skip_saved.remote.assert_called_once_with(
                {"train": {"train-1"}, "eval": {"eval-1"}}
            )


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_a_refused_resume_starts_no_inference_and_writes_nothing(tmp_path, storage):
    from torchspec.offline import generate
    from torchspec.offline.dataset import capture_settings

    args = _args(tmp_path, offline_storage_backend=storage, offline_checksum=False)
    dataset = OfflineDataset(
        tmp_path,
        create=True,
        last_hidden_states_prenorm=False,
        storage=storage,
        capture=capture_settings(args),
    )
    dataset.append(
        "train", data_id="a", tensors=_tensors(), packed_loss_mask="2,2", input_digest="before"
    )
    dataset.close()
    files = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    controller = MagicMock()
    controller.load_dataset.remote.return_value = 1
    controller.load_eval_dataset.remote.return_value = 0
    controller.input_digests.remote.return_value = {"train": {"a": "after"}, "eval": {}}
    controller.skip_saved.remote.return_value = (1, 0)
    names = ("_ensure_ray_initialized", "_get_draft_model_config", "_save_vocab_mapping")
    names += ("_validate_and_configure_dflash", "NodeAffinitySchedulingStrategy", "ray")
    names += ("_compute_vocab_mapping", "AsyncTrainingController", "create_placement_groups")
    with patch.multiple(generate, **{name: MagicMock() for name in names}):
        generate.ray.get = lambda value: value
        generate.AsyncTrainingController.options.return_value.remote.return_value = controller
        with pytest.raises(ValueError, match="different input in this run, for example 'a'"):
            generate.materialize(args, str(tmp_path))
        generate._save_vocab_mapping.assert_not_called()
        generate.create_placement_groups.assert_not_called()
        generate.create_placement_groups.side_effect = RuntimeError("inference started")
        draft = generate._get_draft_model_config.return_value
        draft.vocab_size, draft.draft_vocab_size = 100, 10
        with pytest.raises(ValueError, match="does not work with a reduced draft vocabulary"):
            generate.materialize(args, str(tmp_path), allow_changed_input=True)
        generate._save_vocab_mapping.assert_not_called()
        draft.draft_vocab_size = 100
        with pytest.raises(RuntimeError, match="inference started"):
            generate.materialize(args, str(tmp_path), allow_changed_input=True)

        args.target_model_path = "/models/other/model"
        with pytest.raises(ValueError, match="target_model_path was '/models/target/model'"):
            generate.materialize(args, str(tmp_path))
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == files


class _DirectSaver:
    """The saving actor without Ray and Mooncake: saves ``samples`` missing from the dataset."""

    def __init__(self, samples, output_dir, _mooncake_config, _metadata, _digests, disk):
        self.dataset = OfflineDataset(output_dir, disk=disk)
        self.dataset.open_writer()
        self.left = [name for name in samples if name not in self.dataset.ids("train")]
        self.set_queues = MagicMock()
        for name in ("set_queues", "save_from_queue", "flush", "counts", "close"):
            setattr(self, name, SimpleNamespace(remote=getattr(self, name)))

    def save_from_queue(self, split):
        try:
            return self.dataset.append(
                split, data_id=self.left.pop(0), tensors=_tensors(), packed_loss_mask="2,2"
            )
        except Exception as exc:  # as ray.get raises it
            raise RayTaskError("save", "actor traceback", exc).as_instanceof_cause() from None

    def flush(self):
        self.dataset.flush()

    def counts(self):
        return {split: self.dataset.count(split) for split in ("train", "eval")}

    def close(self):
        self.dataset.close()


def test_generate_reports_a_full_disk_and_resumes(tmp_path, monkeypatch):
    from torchspec.offline import generate
    from torchspec.offline.segment_store import segment_layout

    layout = segment_layout(checksum=False) | {"segment_bytes": 8192}  # two samples
    monkeypatch.setattr("torchspec.offline.dataset.segment_layout", lambda **_: layout)
    args = _args(tmp_path, offline_storage_backend="segment", offline_checksum=False)
    args.offline_disk_limit_gb = 2 * 8192 / (1 << 30)
    samples = [str(index) for index in range(7)]

    controller = MagicMock()
    controller.load_dataset.remote.return_value = 7
    controller.load_eval_dataset.remote.return_value = 0
    controller.input_digests.remote.return_value = {"train": dict.fromkeys(samples), "eval": {}}
    controller.skip_saved.remote.side_effect = lambda saved: (7 - len(saved["train"]), 0)
    names = ("_ensure_ray_initialized", "_get_draft_model_config", "_save_vocab_mapping")
    names += ("_validate_and_configure_dflash", "NodeAffinitySchedulingStrategy", "ray")
    names += (
        "_compute_vocab_mapping",
        "AsyncTrainingController",
        "create_placement_groups",
        "launch_mooncake_master",
    )
    names += ("build_mooncake_config", "create_inference_engines", "AsyncInferenceManager")
    names += ("_safe_training_cleanup", "OfflineSavingActor", "_parse_args")
    with patch.multiple(generate, **{name: MagicMock() for name in names}):
        generate.ray.get = lambda value: value
        generate.AsyncTrainingController.options.return_value.remote.return_value = controller
        generate.OfflineSavingActor.remote = lambda *actor, **_: _DirectSaver(samples, *actor)
        cli = Namespace(output=str(tmp_path), overwrite=False, allow_changed_input=False)
        generate._parse_args.return_value = (cli, args)

        with pytest.raises(SystemExit, match="4 of 7 samples are saved.*disk_limit_gb") as stop:
            generate.main()
        assert "actor traceback" not in str(stop.value)
        assert OfflineDataset(tmp_path).ids("train") == set(samples[:4])
        generate._safe_training_cleanup.assert_called_once()

        # Without more room, a resume stops before it writes a file or loads the target model.
        generate.create_inference_engines.reset_mock()
        generate._save_vocab_mapping.reset_mock()
        with pytest.raises(SystemExit, match="4 of 7 samples are saved"):
            generate.main()
        generate.create_inference_engines.assert_not_called()
        generate._save_vocab_mapping.assert_not_called()

        args.offline_disk_limit_gb = None
        generate.main()
        assert OfflineDataset(tmp_path).ids("train") == set(samples)

        # A complete capture needs no room.
        args.offline_disk_limit_gb = 2 * 8192 / (1 << 30)
        generate.main()

        cli.overwrite = True
        args.offline_disk_limit_gb = 4096 / (1 << 30)
        with pytest.raises(SystemExit, match="Not overwriting"):
            generate.main()
        assert OfflineDataset(tmp_path).ids("train") == set(samples)


def test_training_rejects_a_capture_of_other_layers_before_starting_ray(tmp_path):
    from torchspec import train_entry
    from torchspec.offline.dataset import capture_settings

    OfflineDataset(
        tmp_path,
        create=True,
        last_hidden_states_prenorm=False,
        capture=capture_settings(_args(tmp_path)),
    ).close()
    args = _args(tmp_path, inference_engine_type="offline", draft_model_config_obj=MagicMock())

    def resolve_layers(args, _config):
        args.aux_hidden_states_layers = [4, 5, 6]

    with patch.object(train_entry, "_validate_and_configure_dflash", resolve_layers):
        with pytest.raises(ValueError, match=r"layers \[1, 2, 3\], but training expects"):
            train_entry.train_async_no_generation(args)


def test_training_rejects_missing_checksums_before_starting_ray(tmp_path):
    from torchspec.train_entry import train_async_no_generation

    _write_dataset(tmp_path, storage="segment")
    args = _args(tmp_path, inference_engine_type="offline", offline_checksum=True)

    with pytest.raises(ValueError, match="captured without checksums"):
        train_async_no_generation(args)


def test_factory_creates_cpu_replay_actors_on_the_node_that_has_the_capture(tmp_path):
    args, _writer = _write_dataset(tmp_path)
    args.offline_num_engines = 2
    args.inference_batch_size = 1
    args.max_concurrent_batches = 1
    args.global_batch_size = 1
    args.offline_max_sample_size = 256 * 1024**2
    node_id = "a" * 56
    actor_class = MagicMock()
    actor_class.options.return_value.remote.side_effect = [MagicMock(), MagicMock()]

    with (
        patch("torchspec.inference.factory.ray.remote", return_value=actor_class),
        patch("torchspec.inference.factory.ray.get_runtime_context") as context,
        patch("torchspec.inference.factory.get_torchspec_env_vars", return_value={}),
    ):
        context.return_value.get_node_id.return_value = node_id
        config = MooncakeConfig(global_segment_size="8GB")
        engines, refs = _prepare_offline_replay_engines(args, config)

    assert len(engines) == 2
    assert len(refs) == 2
    for call in actor_class.options.call_args_list:
        assert call.kwargs["num_gpus"] == 0
        assert call.kwargs["num_cpus"] == 0  # must start when training has every CPU
        assert call.kwargs["scheduling_strategy"].node_id == node_id
        assert not call.kwargs["scheduling_strategy"].soft
    for engine in engines:
        used = engine.init.remote.call_args.kwargs["mooncake_config"]
        # Half of the setting, plus room for the sample the other engine has in progress.
        assert used.global_segment_size == 4.28125 * 1024**3
    assert config.global_segment_size == 8 * 1024**3


# Two shards on one node, as with two shard directories, are counted as one node.
@pytest.mark.parametrize("nodes", [["a", "b"], ["a", "a"]])
def test_factory_creates_replay_actors_on_every_node_with_a_shard(tmp_path, monkeypatch, nodes):
    args, writer = _write_dataset(tmp_path)
    _args_obj, other = _write_dataset(tmp_path / "other", eval_id="eval-2", train_id="train-2")
    shards = [write_shard(writer, "shard-00"), write_shard(other, "shard-01")]
    index = write_shard_index(tmp_path, shards, ["train-2", "train-1"], revision="1")
    monkeypatch.setenv("HOME", str(tmp_path.parent))
    args.offline_data_path = f"~/{tmp_path.name}"
    args.offline_num_engines = 2
    args.inference_batch_size = 1
    args.max_concurrent_batches = 1
    args.global_batch_size = 1
    args.offline_max_sample_size = 256 * 1024**2
    node_ids = [name * 56 for name in nodes]
    actor_class = MagicMock()
    actor_class.options.return_value.remote.side_effect = [MagicMock() for _ in range(4)]

    with (
        patch("torchspec.inference.factory.ray.remote", return_value=actor_class),
        patch("torchspec.inference.factory._locate_shards", return_value=node_ids) as locate,
        patch("torchspec.inference.factory.get_torchspec_env_vars", return_value={}),
        patch("torchspec.inference.factory.logger.info") as info,
    ):
        config = MooncakeConfig(global_segment_size="8GB")
        engines, refs = _prepare_offline_replay_engines(args, config)

    assert len(engines) == len(refs) == 4
    assert info.call_args.args[1:] == (4, len(set(nodes)))
    # Other nodes have another working directory, and may have another home directory.
    assert locate.call_args.args[0] == args.offline_data_path == str(tmp_path)
    used_nodes = [
        call.kwargs["scheduling_strategy"].node_id for call in actor_class.options.call_args_list
    ]
    assert used_nodes == [node_ids[0], node_ids[0], node_ids[1], node_ids[1]]
    assert args.offline_engine_shards == ["shard-00", "shard-00", "shard-01", "shard-01"]
    for engine, shard_id in zip(engines, args.offline_engine_shards, strict=True):
        shard = engine.init.remote.call_args.kwargs["shard"]
        assert shard == next(s for s in index.shards if s["shard_id"] == shard_id)
    # Mooncake is one pool, so engines on different nodes share the setting as well.
    # Each one after the first adds 2.25 times the largest sample.
    for engine in engines:
        used = engine.init.remote.call_args.kwargs["mooncake_config"]
        assert used.global_segment_size == (8 + 3 * 0.25 * 2.25) * 1024**3 / 4
    for call in actor_class.options.call_args_list:
        assert call.kwargs["num_cpus"] == 0


def test_replay_engine_refuses_a_shard_of_another_capture(tmp_path):
    from torchspec.inference.engine.offline_replay_engine import OfflineReplayEngine

    args, writer = _write_dataset(tmp_path)
    shard = write_shard(writer, "shard-00")
    module = "torchspec.inference.engine.offline_replay_engine"
    with (
        patch(f"{module}.setup_file_logging"),
        patch(f"{module}.EagleMooncakeStore") as store,
        patch(f"{module}.check_mooncake_master_available"),
        patch.object(OfflineReplayEngine, "get_node_ip", return_value="127.0.0.1"),
    ):
        engine = OfflineReplayEngine(args, rank=0)
        with pytest.raises(ValueError, match="another capture"):
            engine.init(MooncakeConfig(), shard={**shard, "digest": "0" * 64})
        store.assert_not_called()
        engine.init(MooncakeConfig(), shard=shard)
    assert engine.health_check()


def test_replay_engine_opens_a_shard_in_its_own_directory(tmp_path):
    # Imported here like the tests above: the engine needs Mooncake, which may be stubbed.
    from torchspec.inference.engine.offline_replay_engine import OfflineReplayEngine

    args, writer = _write_dataset(tmp_path / "disk1")
    shard = {**write_shard(writer, "shard-00"), "path": str(tmp_path / "disk1")}
    args.offline_data_path = str(tmp_path / "capture")  # Holds only the index.
    module = "torchspec.inference.engine.offline_replay_engine"
    with (
        patch(f"{module}.setup_file_logging"),
        patch(f"{module}.EagleMooncakeStore"),
        patch(f"{module}.check_mooncake_master_available"),
        patch.object(OfflineReplayEngine, "get_node_ip", return_value="127.0.0.1"),
    ):
        engine = OfflineReplayEngine(args, rank=0)
        engine.init(MooncakeConfig(), shard=shard)
    assert engine.get_status()["data_path"] == str(tmp_path / "disk1")
    assert engine.get_status()["records"] == 2


@pytest.mark.parametrize("engines", [1, 2, 3, 8])
@pytest.mark.parametrize("samples_per_engine", [1, 4])
@pytest.mark.parametrize("total", [3000, 3400, 3900, 4125, 4500])
@pytest.mark.parametrize("reserves_rounded_size", [True, False])
def test_memory_enough_for_one_replay_engine_is_enough_for_several(
    engines, samples_per_engine, total, reserves_rounded_size
):
    """Whole samples must fit, since none can span two segments."""
    sample_size = 1000
    # Mooncake needs a free region of the rounded size, and may reserve all of it.
    rounded_size = 1125
    reserved = rounded_size if reserves_rounded_size else sample_size

    def fits(segment):
        return (segment - rounded_size) // reserved + 1

    config = SimpleNamespace(global_segment_size=total)

    segment = _replay_segment_size(config, engines, samples_per_engine, sample_size)

    waiting = (engines - 1) * samples_per_engine
    assert engines * fits(segment) >= fits(total) + waiting


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_max_sample_size_is_measured_from_the_largest_saved_sample(tmp_path, storage):
    writer = OfflineDataset(tmp_path, create=True, last_hidden_states_prenorm=True, storage=storage)
    largest = _tensors(9000)
    longest = {**_tensors(9500), "last_hidden_states": None}  # Longer, but smaller.
    for split, data_id, tensors in (
        ("train", "short", _tensors(1000)),
        ("eval", "largest", largest),
        ("train", "longest", longest),
    ):
        writer.append(split, data_id=data_id, tensors=tensors, packed_loss_mask=None)
    writer.flush()
    writer.close()
    args = Namespace()

    configure_offline_args(OfflineDataset(tmp_path), args)

    tensor_bytes = sum(value.nbytes for value in largest.values() if value is not None)
    assert tensor_bytes <= args.offline_max_sample_size < tensor_bytes * 1.1
    assert writer.max_sample_size() == args.offline_max_sample_size


def _pt_capture(root):
    writer = OfflineDataset(root, create=True, last_hidden_states_prenorm=True, storage="pt")
    writer.append("train", data_id="a", tensors=_tensors(), packed_loss_mask=None)
    writer.close()
    return root / writer.rows("train")[0]["file"]


@pytest.mark.parametrize("problem", ["missing", "directory", "parent is a file", "outside"])
def test_opening_a_pt_capture_rejects_a_sample_that_is_not_its_file(tmp_path, problem):
    root = tmp_path / "capture"
    sample = _pt_capture(root)
    sample.rename(tmp_path / "moved.pt")
    if problem == "directory":
        sample.mkdir()
    elif problem == "parent is a file":
        sample.parent.rmdir()
        sample.parent.touch()
    elif problem == "outside":
        sample.symlink_to(tmp_path / "moved.pt")

    with pytest.raises(FileNotFoundError, match="Offline sample not found"):
        OfflineDataset(root)


@pytest.mark.parametrize(
    ("accumulation_steps", "inference_batch_size", "warns"),
    [
        (1, 1, False),
        (8, 1, True),
        (2, 3, False),
        (3, 2, False),
        (2, 8, True),  # Whole batches: 8 samples are stored for a step of 2.
        (2, 4, True),  # With 1 left over, which a partial batch at an epoch's end can cause.
    ],
)
def test_warns_when_a_training_step_may_not_fit_in_mooncake(
    accumulation_steps, inference_batch_size, warns
):
    config = MooncakeConfig(global_segment_size="1GB")
    args = Namespace(
        training_num_nodes=1,
        training_num_gpus_per_node=1,
        micro_batch_size=1,
        draft_accumulation_steps=accumulation_steps,
        inference_batch_size=inference_batch_size,
        offline_max_sample_size=256 * 1024**2,
    )
    resolve_batch_size(args)
    with patch("torchspec.inference.factory.logger.warning") as warning:
        _warn_if_step_may_not_fit(args, config)
    assert warning.called == warns


def test_offline_training_uses_two_replay_engines_by_default(tmp_path):
    config = load_config(
        cli_args=[
            "inference.inference_engine_type=offline",
            f"inference.offline.data_path={tmp_path}",
        ]
    )
    assert config_to_flat_args(config).offline_num_engines == 2


def test_offline_training_is_selected_by_engine_type(tmp_path):
    config = load_config(
        cli_args=[
            "inference.inference_engine_type=offline",
            f"inference.offline.data_path={tmp_path}",
            "inference.offline.num_engines=3",
            "dataset.defer_tokenization=true",
        ]
    )
    args = config_to_flat_args(config)

    assert args.inference_engine_type == "offline"
    assert args.offline_data_path == str(tmp_path)
    assert args.offline_num_engines == 3
    assert not hasattr(args, "offline_enabled")
    assert args.last_hidden_states_prenorm is None
    assert args.defer_tokenization is False
    assert args.dynamic_loss_mask is False


def test_inference_manager_uses_its_normal_input_path_for_offline(tmp_path):
    from torchspec.controller.inference_manager import AsyncInferenceManager
    from torchspec.utils.types import InferenceInput

    args = _args(tmp_path, inference_engine_type="offline", defer_tokenization=False)
    manager_class = AsyncInferenceManager.__ray_metadata__.modified_class
    manager = manager_class(
        args,
        controller=MagicMock(),
        inference_engines=[MagicMock()],
    )
    entry = InferenceInput(data_id="train-1")

    with patch(
        "torchspec.controller.inference_manager.ray.put", return_value="input-ref"
    ) as ray_put:
        inputs = manager._prepare_engine_inputs([entry])

    ray_put.assert_called_once_with([None])
    assert inputs["input_ids_ref"] == "input-ref"


def test_offline_rejects_usp(tmp_path):
    from torchspec.config.train_config import load_config

    with pytest.raises(ValueError, match="usp is not supported offline"):
        load_config(
            cli_args=[
                "inference.inference_engine_type=offline",
                f"inference.offline.data_path={tmp_path}",
                "training.attention_backend=usp",
            ]
        )


def test_mooncake_put_accepts_cpu_replay_tensors_without_cuda_events():
    from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore

    store = object.__new__(EagleMooncakeStore)
    store._gpu_direct_available = False
    store._gpu_send_buffer = None
    buffer = MagicMock(ptr=123)
    store._host_buffer_pool = MagicMock()
    store._host_buffer_pool.get_buffer.return_value = buffer
    store._async_put_manager = MagicMock()
    store._stage_tensors_into_buffer = MagicMock(return_value=([123], [8]))

    store._put_raw_tensors(["key"], [torch.ones(2)])

    store._async_put_manager.submit.assert_called_once_with(["key"], [123], [8], 123)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_put_from_reader_publishes_the_same_bytes_as_put(dtype):
    from torchspec.transfer.mooncake.buffers import HostBuffer
    from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore

    ids = torch.arange(4)
    hidden = torch.arange(8, dtype=dtype).reshape(1, 4, 2)
    published = {}

    def submit(keys, pointers, sizes, _owner):
        published.update(
            {key: ctypes.string_at(p, n) for key, p, n in zip(keys, pointers, sizes, strict=True)}
        )

    buffer = object.__new__(HostBuffer)
    buffer.size = 256
    buffer._tensor = torch.zeros(256, dtype=torch.uint8)
    buffer._ptr = buffer._tensor.data_ptr()
    store = object.__new__(EagleMooncakeStore)
    store._ensure_initialized = lambda: None
    store._gpu_direct_available = False
    store._gpu_send_buffer = None
    store._host_buffer_pool = MagicMock()
    store._host_buffer_pool.get_buffer.return_value = buffer
    store._async_put_manager = MagicMock()
    store._async_put_manager.submit.side_effect = submit

    def read(raw):
        raw[8:40] = ids.view(torch.uint8)
        raw[128 : 128 + hidden.nbytes] = hidden.reshape(-1).view(torch.uint8)
        return {
            "input_ids": raw[8:40].view(torch.int64),
            "hidden_states": raw[128 : 128 + hidden.nbytes].view(dtype).reshape(1, 4, 2),
            "metadata": {},
        }

    _, meta = store.put_from_reader("a", 200, read)
    direct = {key.removeprefix("a_"): value for key, value in published.items()}
    published.clear()
    expected_meta = store.put(key="b", hidden_states=hidden, input_ids=ids, last_hidden_states=None)

    assert direct == {key.removeprefix("b_"): value for key, value in published.items()}
    assert meta == expected_meta


def test_replay_reads_a_segment_sample_straight_into_the_staging_buffer(tmp_path):
    args, _dataset = _write_dataset(tmp_path, storage="segment")
    engine = _make_replay_engine(tmp_path, args)
    engine.generate("train-1")
    assert len(engine._mooncake_store.direct_keys) == 1

    engine._mooncake_config.host_buffer_size = 16  # too small, so put() takes its normal path
    engine.generate("train-1")
    assert len(engine._mooncake_store.direct_keys) == 1
    assert len(engine._mooncake_store.put_calls) == 2


def test_mooncake_cpu_client_does_not_create_cuda_stream():
    from torchspec.config.mooncake_config import MooncakeConfig
    from torchspec.transfer.mooncake.store import MooncakeHiddenStateStore

    client = MagicMock()
    client.setup.return_value = 0
    client.batch_remove.__doc__ = "batch_remove(keys, force=False)"
    config = MooncakeConfig(async_put_pool_size=0, enable_gpu_direct=False)
    store = MooncakeHiddenStateStore(config)

    with (
        patch(
            "torchspec.transfer.mooncake.store.MooncakeDistributedStore",
            return_value=client,
        ),
        patch("torchspec.transfer.mooncake.store.torch.cuda.is_available", return_value=True),
        patch("torchspec.transfer.mooncake.store.torch.cuda.Stream") as cuda_stream,
    ):
        store.setup(device=torch.device("cpu"))

    cuda_stream.assert_not_called()
    store.close()


def test_mooncake_cpu_client_starts_on_a_node_without_a_gpu():
    from torchspec.transfer.mooncake.store import MooncakeHiddenStateStore

    allocate = torch.empty

    def empty_without_accelerator(*args, pin_memory=False, **kwargs):
        if pin_memory:
            raise RuntimeError("Cannot access accelerator device when none is available.")
        return allocate(*args, **kwargs)

    client = MagicMock()
    client.setup.return_value = 0
    client.batch_remove.__doc__ = "batch_remove(keys, force=False)"
    config = MooncakeConfig(async_put_pool_size=1, host_buffer_size=64, enable_gpu_direct=False)
    store = MooncakeHiddenStateStore(config)
    with (
        patch(
            "torchspec.transfer.mooncake.store.MooncakeDistributedStore",
            return_value=client,
        ),
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.empty", empty_without_accelerator),
    ):
        store.setup(device=torch.device("cpu"))

    buffer = store._host_buffer_pool.get_buffer()
    buffer.copy_from_tensor(torch.arange(4))
    assert buffer.view(32).view(torch.int64).tolist() == [0, 1, 2, 3]
    store.close()
