import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch
from omegaconf import OmegaConf

from torchspec.controller import eval as eval_utils
from torchspec.ray.train_group import RayTrainGroup
from torchspec.training.trainer_actor import TrainerActor


def _args(**overrides):
    settings = {
        "eval_interval": 1,
        "dp_size": 2,
        "inference_batch_size": 2,
        "checkpoint_dir": None,
        "eval_data_path": "eval.jsonl",
        "target_model_path": "model",
        "max_seq_length": 128,
        "chat_template": "qwen",
        "rendering_backend": "huggingface",
    }
    settings.update(overrides)
    return SimpleNamespace(**settings)


@pytest.mark.parametrize(
    ("settings", "changed"),
    [
        ({}, {"dp_size": 4}),
        ({}, {"world_size": 4}),
        ({}, {"attention_backend": "usp"}),
        ({"attention_backend": "usp"}, {"sp_ulysses_size": 2}),
        ({"attention_backend": "usp"}, {"sp_ring_size": 2}),
        ({"attention_backend": "usp"}, {"ttt_length": 7}),
        ({}, {"store_last_hidden_states": False}),
        ({"last_hidden_states_prenorm": False}, {"last_hidden_states_prenorm": True}),
        ({"inference_engine_type": "sgl"}, {"inference_engine_type": "vllm"}),
        ({}, {"last_turn_loss_only": "auto"}),
        ({}, {"chat_template": "llama3"}),
        ({}, {"renderer": "kimi-k3"}),
        ({}, {"min_loss_tokens": 8}),
        ({}, {"eval_prompt_key": "messages"}),
        ({}, {"defer_tokenization": True}),
        ({"rendering_backend": "smg"}, {"smg_revision": "rev2"}),
        ({"rendering_backend": "smg"}, {"smg_include_end_token": False}),
        ({"rendering_backend": "smg"}, {"smg_render_instant": "2026-01-01T00:00:00Z"}),
        (
            {"rendering_backend": "smg", "smg_template_kwargs": OmegaConf.create({"think": True})},
            {"smg_template_kwargs": OmegaConf.create({"think": False})},
        ),
    ],
)
def test_prefill_cache_key_tracks_sharding_and_sample_representation(settings, changed):
    before = eval_utils._build_eval_cache_key(_args(**settings), eval_dataset_size=4)
    after = eval_utils._build_eval_cache_key(_args(**(settings | changed)), eval_dataset_size=4)

    assert before != after


def test_prefill_cache_key_tracks_checksum_verification():
    """Otherwise batches cached without verification would skip it."""
    offline = {"inference_engine_type": "offline", "offline_data_path": ""}
    offline["last_hidden_states_prenorm"] = True
    unset, off, on = (
        eval_utils._build_eval_cache_key(_args(**offline, **checksum), eval_dataset_size=4)
        for checksum in ({}, {"offline_checksum": False}, {"offline_checksum": True})
    )
    assert unset == off != on


@pytest.mark.parametrize(
    ("settings", "changes"),
    [
        ({"inference_engine_type": "vllm", "defer_tokenization": True}, True),
        # vLLM also expands the images of a sample that the dataset tokenized.
        ({"inference_engine_type": "vllm"}, True),
        ({"inference_engine_type": "sgl", "defer_tokenization": True}, False),
    ],
)
def test_prefill_cache_key_leaves_out_older_vllm_caches_with_long_samples(
    monkeypatch, settings, changes
):
    """vLLM used to keep samples above max_seq_length."""
    payloads = []
    dumps = eval_utils.json.dumps

    def record(value, **kwargs):
        payloads.append(value)
        return dumps(value, **kwargs)

    monkeypatch.setattr(eval_utils.json, "dumps", record)
    eval_utils._build_eval_cache_key(_args(**settings), eval_dataset_size=4)

    assert ("prompts_cut_to_max_seq_length" in payloads[-1]) == changes


def test_prefill_cache_key_is_stable_and_tracks_sample_count():
    args = _args()
    key = eval_utils._build_eval_cache_key(args, eval_dataset_size=4)

    assert eval_utils._build_eval_cache_key(_args(), eval_dataset_size=4) == key
    assert eval_utils._build_eval_cache_key(args, eval_dataset_size=8) != key


@pytest.mark.parametrize(
    ("filename", "before_contents", "after_contents"),
    [
        ("eval.jsonl", '{"data_id": "a"}\n', '{"data_id": "changed"}\n'),
        ("manifest.jsonl", '{"data_id": "a"}\n', '{"data_id": "changed"}\n'),
        ("journal.log", "one commit", "one commit and another"),
        ("shards.json", "one shard", "one shard and another"),
        (
            "dataset.json",
            '{"last_hidden_states_prenorm": false}',
            '{"last_hidden_states_prenorm": true}',
        ),
    ],
)
def test_prefill_cache_key_tracks_local_source_updates(
    tmp_path, filename, before_contents, after_contents
):
    source = tmp_path / filename
    if filename == "eval.jsonl":
        args = _args(eval_data_path=str(source))
    else:
        args = _args(inference_engine_type="offline", offline_data_path=str(tmp_path))
    source.write_text(before_contents, encoding="utf-8")
    before = eval_utils._build_eval_cache_key(args, eval_dataset_size=4)

    source.write_text(after_contents, encoding="utf-8")

    assert eval_utils._build_eval_cache_key(args, eval_dataset_size=4) != before


@pytest.mark.parametrize(
    ("settings", "renderer_class"),
    [
        ({"renderer": "kimi-k3"}, "torchspec.data.renderers.kimi_k3.K3Renderer"),
        ({"rendering_backend": "smg"}, "torchspec.data.renderers.smg.SmgRenderer"),
        (
            {"renderer": "kimi-k3", "rendering_backend": "smg"},
            "torchspec.data.renderers.smg_k3.SmgK3Renderer",
        ),
    ],
)
def test_prefill_cache_key_tracks_renderer_version(settings, renderer_class):
    args = _args(**settings)
    before = eval_utils._build_eval_cache_key(args, eval_dataset_size=4)

    with mock.patch(f"{renderer_class}.CACHE_VERSION", "synthetic-new-version"):
        assert eval_utils._build_eval_cache_key(args, eval_dataset_size=4) != before


@pytest.fixture
def local_ray(monkeypatch):
    monkeypatch.setattr(eval_utils.ray, "get", lambda result: result)


@pytest.mark.parametrize(
    ("world_size", "counts", "hit"),
    [
        (2, [4, 4], True),
        (2, [0, 0], False),
        (2, [], False),
        (2, [4, 0], False),
        (2, [2, 4], False),
        (2, [2, 2], False),
        (4, [4, 4], False),
        (4, [4, 4, 4, 4], True),
    ],
)
def test_prefill_cache_requires_exact_counts_on_every_training_rank(
    local_ray, world_size, counts, hit
):
    group = mock.Mock()
    group.load_eval_cache.return_value = counts
    controller = mock.Mock()

    state = eval_utils.setup_eval(
        controller, group, _args(world_size=world_size), eval_dataset_size=8
    )

    assert state.eval_cache_loaded is hit
    assert group.clear_eval_cache.call_count == (0 if hit else int(any(counts)))
    assert controller.submit_eval_chunk.remote.call_count == int(not hit)


def test_train_with_decode_uses_existing_eval_cache(local_ray):
    group = mock.Mock()
    group.load_eval_cache.return_value = [1, 2]
    controller = mock.Mock()
    args = _args(train_with_decode=True)

    state = eval_utils.setup_eval(controller, group, args, eval_dataset_size=4)

    legacy_key = hashlib.md5(b"eval.jsonl|model|128|null").hexdigest()[:12]
    assert Path(state.eval_cache_path).name == legacy_key
    assert state.eval_cache_loaded
    group.clear_eval_cache.assert_not_called()
    controller.submit_eval_chunk.remote.assert_not_called()


@pytest.fixture
def trainer_type(monkeypatch):
    """Import the actual rank cache implementation without the Mooncake runtime."""
    mooncake = ModuleType("mooncake")
    mooncake.__path__ = []
    store = ModuleType("mooncake.store")
    store.MooncakeDistributedStore = type("MooncakeDistributedStore", (), {})
    store.ReplicateConfig = type("ReplicateConfig", (), {})
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "mooncake", mooncake)
        imports.setitem(sys.modules, "mooncake.store", store)
        from torchspec.training.trainer import Trainer

    return Trainer


def _rank_group(trainer_type, io_executor, sample_ids):
    """Use real trainer and actor methods with local stand-ins for Ray calls."""
    group = RayTrainGroup.__new__(RayTrainGroup)
    group._actor_handlers = []
    ranks = []
    for index, ids in enumerate(sample_ids):
        rank = SimpleNamespace(
            args=_args(),
            cache_rank=index,
            dp_rank=index,
            _eval_cache=[],
            _eval_data_fetcher=iter({"id": torch.tensor(value)} for value in ids),
            _eval_cache_save_future=None,
            _io_executor=io_executor,
        )
        rank._wait_for_eval_cache_save = MethodType(trainer_type._wait_for_eval_cache_save, rank)
        actor = TrainerActor.__new__(TrainerActor)
        actor._trainer = rank
        handle = mock.Mock()
        for method in (
            "load_eval_cache",
            "clear_eval_cache",
            "cache_eval_samples",
            "save_eval_cache",
        ):
            setattr(rank, method, MethodType(getattr(trainer_type, method), rank))
            getattr(handle, method).remote.side_effect = getattr(actor, method)
        group._actor_handlers.append(handle)
        ranks.append(rank)
    return group, ranks


@pytest.mark.parametrize("rank_one", ["missing", "corrupt", "not-a-list", "invalid-batch", "short"])
def test_prefill_eval_rebuilds_partial_cache_and_reuses_fresh_batches(
    tmp_path, local_ray, trainer_type, rank_one
):
    args = _args(cache_dir=str(tmp_path))
    cache_dir = (
        tmp_path / "eval_cache" / eval_utils._build_eval_cache_key(args, eval_dataset_size=4)
    )
    cache_dir.mkdir(parents=True)
    torch.save([{"id": torch.tensor(99)}, {"id": torch.tensor(98)}], cache_dir / "eval_rank_0.pt")
    second = cache_dir / "eval_rank_1.pt"
    if rank_one == "corrupt":
        second.write_bytes(b"not a checkpoint")
    elif rank_one != "missing":
        broken = {
            "not-a-list": {"id": torch.tensor(97)},
            "invalid-batch": [None, None],
            "short": [{"id": torch.tensor(97)}],
        }
        torch.save(broken[rank_one], second)

    controller = mock.Mock()
    controller.try_dispatch_eval_batch.remote.side_effect = [True, True]
    expected_ids = [[10, 11], [20, 21]]
    with ThreadPoolExecutor(max_workers=2) as executor:
        group, ranks = _rank_group(trainer_type, executor, expected_ids)
        state = eval_utils.setup_eval(controller, group, args, eval_dataset_size=4)

        assert not state.eval_cache_loaded
        assert all(not rank._eval_cache for rank in ranks)
        eval_utils.generate_eval_cache(controller, group, state)
        for rank in ranks:
            rank._wait_for_eval_cache_save()
        assert [
            [batch["id"].item() for batch in rank._eval_cache] for rank in ranks
        ] == expected_ids

        warm_controller = mock.Mock()
        warm_group, warm_ranks = _rank_group(trainer_type, executor, [[], []])
        warm_state = eval_utils.setup_eval(warm_controller, warm_group, args, eval_dataset_size=4)

    assert warm_state.eval_cache_loaded
    assert [
        [batch["id"].item() for batch in rank._eval_cache] for rank in warm_ranks
    ] == expected_ids
    warm_controller.submit_eval_chunk.remote.assert_not_called()
