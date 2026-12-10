from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from omegaconf import OmegaConf

from torchspec.controller import eval as eval_utils
from torchspec.controller import loop


def test_write_training_metrics_logs_each_step_loss():
    with (
        mock.patch("torchspec.controller.loop.logger.info") as mock_log,
        mock.patch("torchspec.controller.loop.get_tb_writer", return_value=None),
    ):
        loop._write_training_metrics({"train/avg_loss": 1.23456789}, train_step=2, inference_step=3)

    mock_log.assert_called_once_with("TRAIN_STEP step=2 loss=1.234568")


class TestTrainingLoopCleanup:
    def test_safe_cleanup_stops_inference_and_shutdowns_mooncake_actor(self):
        args = SimpleNamespace(_mooncake_master_actor=mock.MagicMock())
        inference_manager = mock.MagicMock()
        inference_future = object()

        stop_ref = inference_manager.stop.remote.return_value
        shutdown_ref = args._mooncake_master_actor.shutdown.remote.return_value

        with mock.patch("torchspec.controller.loop.ray.get") as mock_ray_get:
            loop._safe_training_cleanup(args, inference_manager, inference_future)

        mock_ray_get.assert_any_call(stop_ref)
        mock_ray_get.assert_any_call(inference_future)
        mock_ray_get.assert_any_call(shutdown_ref, timeout=10)

    def test_safe_cleanup_skips_mooncake_shutdown_when_actor_missing(self):
        args = SimpleNamespace()
        inference_manager = mock.MagicMock()
        inference_future = object()

        with mock.patch("torchspec.controller.loop.ray.get"):
            loop._safe_training_cleanup(args, inference_manager, inference_future)

        inference_manager.stop.remote.assert_called_once()

    def test_run_training_loop_finally_runs_cleanup_on_success(self):
        args = SimpleNamespace(_mooncake_master_actor=mock.MagicMock())
        inference_manager = mock.MagicMock()
        inference_future = inference_manager.run.remote.return_value

        with (
            mock.patch("torchspec.controller.loop.training_loop", return_value="ok") as mock_impl,
            mock.patch("torchspec.controller.loop._safe_training_cleanup") as mock_cleanup,
        ):
            result = loop.run_training_loop(args, object(), inference_manager, object())

        assert result == "ok"
        mock_impl.assert_called_once()
        mock_cleanup.assert_called_once_with(
            args=args,
            inference_manager=inference_manager,
            inference_future=inference_future,
            inference_engines=None,
        )

    def test_run_training_loop_finally_runs_cleanup_on_exception(self):
        args = SimpleNamespace(_mooncake_master_actor=mock.MagicMock())
        inference_manager = mock.MagicMock()
        inference_future = inference_manager.run.remote.return_value

        with (
            mock.patch(
                "torchspec.controller.loop.training_loop",
                side_effect=RuntimeError("training failed"),
            ),
            mock.patch("torchspec.controller.loop._safe_training_cleanup") as mock_cleanup,
        ):
            with pytest.raises(RuntimeError, match="training failed"):
                loop.run_training_loop(args, object(), inference_manager, object())

        mock_cleanup.assert_called_once_with(
            args=args,
            inference_manager=inference_manager,
            inference_future=inference_future,
            inference_engines=None,
        )


def _run_mock_training_loop(
    *,
    prefetch_depth: int,
    num_steps: int,
    steps_per_epoch: int,
    dispatch_results=None,
):
    args = SimpleNamespace(
        training_num_nodes=1,
        training_num_gpus_per_node=1,
        num_train_steps=num_steps,
        draft_accumulation_steps=1,
        steps_per_epoch=steps_per_epoch,
        num_epochs=(num_steps + steps_per_epoch - 1) // steps_per_epoch,
        global_batch_size=1,
        per_dp_rank_batch_size=1,
        prefetch_depth=prefetch_depth,
        enable_perf_metrics=False,
        save_interval=0,
        checkpoint_dir=None,
        save_per_epoch=False,
        train_with_decode=False,
    )
    events = []
    results = iter(dispatch_results) if dispatch_results is not None else None

    controller = mock.MagicMock()
    controller.submit_training_dataset.remote.return_value = None
    controller.reload_dataset.remote.return_value = None

    def dispatch():
        result = next(results) if results is not None else True
        events.append(f"dispatch:{result}")
        return result

    controller.try_dispatch_batch.remote.side_effect = dispatch
    controller.get_full_status.remote.return_value = {
        "inference_speed": 0.0,
        "sample_pool_size": 0,
        "elapsed_seconds": 0.0,
        "avg_inference_speed": 0.0,
        "avg_training_speed": 0.0,
    }

    actor = mock.MagicMock()
    actor.get_global_step.remote.return_value = 0

    def train(*, step, num_batches):
        assert num_batches == 1
        events.append(f"train:{step}")
        return {}

    actor.train_from_queue.remote.side_effect = train
    train_group = mock.MagicMock()
    train_group._actor_handlers = [actor]

    eval_state = eval_utils.EvalSetupState(
        eval_interval=0,
        eval_enabled=False,
        eval_cache_loaded=False,
        eval_cache_path=None,
        best_eval_score=0.0,
        eval_dispatch_bs=0,
        eval_dataset_size=0,
        dp_size=1,
    )

    with (
        mock.patch("torchspec.controller.loop.setup_eval", return_value=eval_state),
        mock.patch("torchspec.controller.loop.ray.get", side_effect=lambda value: value),
        mock.patch("torchspec.controller.loop.time.sleep") as mock_sleep,
        mock.patch("torchspec.controller.loop.tqdm"),
    ):
        loop.training_loop(
            args,
            controller,
            mock.MagicMock(),
            train_group,
            dataset_size=max(num_steps, 1),
            eval_dataset_size=0,
        )

    return events, controller, mock_sleep


def test_training_loop_prefills_and_refills_controller_queue():
    events, _, _ = _run_mock_training_loop(
        prefetch_depth=2,
        num_steps=3,
        steps_per_epoch=3,
    )

    assert events == [
        "dispatch:True",
        "dispatch:True",
        "train:0",
        "dispatch:True",
        "train:1",
        "train:2",
    ]


def test_training_loop_prefetch_zero_preserves_one_step_dispatching():
    events, _, _ = _run_mock_training_loop(
        prefetch_depth=0,
        num_steps=3,
        steps_per_epoch=3,
    )

    assert events == [
        "dispatch:True",
        "train:0",
        "dispatch:True",
        "train:1",
        "dispatch:True",
        "train:2",
    ]


def test_training_loop_runs_ready_step_when_lookahead_cannot_be_filled():
    events, _, mock_sleep = _run_mock_training_loop(
        prefetch_depth=2,
        num_steps=3,
        steps_per_epoch=3,
        dispatch_results=[True, False, True, True],
    )

    assert events == [
        "dispatch:True",
        "dispatch:False",
        "train:0",
        "dispatch:True",
        "dispatch:True",
        "train:1",
        "train:2",
    ]
    mock_sleep.assert_not_called()


def test_training_loop_does_not_prefetch_across_epoch_boundary():
    events, controller, _ = _run_mock_training_loop(
        prefetch_depth=3,
        num_steps=4,
        steps_per_epoch=2,
    )

    assert events == [
        "dispatch:True",
        "dispatch:True",
        "train:0",
        "train:1",
        "dispatch:True",
        "dispatch:True",
        "train:2",
        "train:3",
    ]
    controller.reload_dataset.remote.assert_called_once_with()


def test_generate_eval_cache_dispatches_and_finalizes():
    controller = mock.MagicMock()
    train_group = mock.MagicMock()

    controller.try_dispatch_eval_batch.remote.side_effect = [True, True, True, True]

    state = eval_utils.EvalSetupState(
        eval_interval=0,
        eval_enabled=True,
        eval_cache_loaded=False,
        eval_cache_path=None,
        best_eval_score=0.0,
        eval_dispatch_bs=2,
        eval_dataset_size=8,
        dp_size=2,
        initial_eval_submit_count=8,
    )

    with (
        mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x),
        mock.patch("torchspec.controller.eval.time.sleep"),
    ):
        eval_utils.generate_eval_cache(controller, train_group, state)

    assert train_group.cache_eval_samples.call_count == 4
    train_group.cache_eval_samples.assert_called_with(1)
    controller.finalize_eval_dispatch.remote.assert_called_once()


def test_generate_eval_cache_interleaves_refill_and_drain_without_stalling():
    controller = mock.MagicMock()
    train_group = mock.MagicMock()

    controller.try_dispatch_eval_batch.remote.side_effect = [
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
    ]

    state = eval_utils.EvalSetupState(
        eval_interval=0,
        eval_enabled=True,
        eval_cache_loaded=False,
        eval_cache_path=None,
        best_eval_score=0.0,
        eval_dispatch_bs=2,
        eval_dataset_size=8,
        dp_size=2,
        initial_eval_submit_count=4,
    )

    with (
        mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x),
        mock.patch("torchspec.controller.eval.time.sleep") as mock_sleep,
    ):
        eval_utils.generate_eval_cache(controller, train_group, state)

    assert train_group.cache_eval_samples.call_count == 4
    assert controller.submit_eval_chunk.remote.call_args_list == [
        mock.call(4, 6),
        mock.call(6, 8),
    ]
    controller.finalize_eval_dispatch.remote.assert_called_once()
    assert mock_sleep.call_count == 4


def test_generate_eval_cache_times_out_when_eval_never_arrives():
    controller = mock.MagicMock()
    train_group = mock.MagicMock()

    state = eval_utils.EvalSetupState(
        eval_interval=0,
        eval_enabled=True,
        eval_cache_loaded=False,
        eval_cache_path=None,
        best_eval_score=0.0,
        eval_dispatch_bs=2,
        eval_dataset_size=8,
        dp_size=2,
        initial_eval_submit_count=4,
    )

    controller.try_dispatch_eval_batch.remote.return_value = False
    with (
        mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x),
        mock.patch("torchspec.controller.eval.time.sleep") as mock_sleep,
        mock.patch("torchspec.controller.eval.EVAL_CACHE_IDLE_TIMEOUT", 0.0),
    ):
        with pytest.raises(TimeoutError, match="Timed out while waiting for eval cache generation"):
            eval_utils.generate_eval_cache(controller, train_group, state)

    train_group.cache_eval_samples.assert_not_called()
    controller.finalize_eval_dispatch.remote.assert_not_called()
    mock_sleep.assert_not_called()


def test_setup_eval_dispatch_bs_is_dp_size():
    controller = mock.MagicMock()
    train_group = mock.MagicMock()
    train_group.load_eval_cache.return_value = [0]
    controller.submit_eval_chunk.remote.return_value = 4

    args = SimpleNamespace(
        eval_interval=50,
        dp_size=2,
        inference_batch_size=4,
        max_sample_pool_size=64,
        checkpoint_dir=None,
        cache_dir="./cache",
        eval_data_path="eval.jsonl",
        target_model_path="model",
        max_seq_length=4096,
    )

    with mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x):
        state = eval_utils.setup_eval(
            controller=controller,
            train_group=train_group,
            args=args,
            eval_dataset_size=16,
        )

    assert state.eval_enabled is True
    assert state.eval_dispatch_bs == 2
    assert state.eval_dataset_size == 16
    assert state.initial_eval_submit_count == 4
    controller.submit_eval_chunk.remote.assert_called_once_with(0, 4)


def test_setup_eval_dispatch_bs_caps_at_dataset_size():
    controller = mock.MagicMock()
    train_group = mock.MagicMock()
    train_group.load_eval_cache.return_value = [0]
    controller.submit_eval_chunk.remote.return_value = 4

    args = SimpleNamespace(
        eval_interval=50,
        dp_size=8,
        inference_batch_size=4,
        max_sample_pool_size=64,
        checkpoint_dir=None,
        cache_dir="./cache",
        eval_data_path="eval.jsonl",
        target_model_path="model",
        max_seq_length=4096,
    )

    with mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x):
        state = eval_utils.setup_eval(
            controller=controller,
            train_group=train_group,
            args=args,
            eval_dataset_size=4,
        )

    assert state.eval_dispatch_bs == 4
    assert state.initial_eval_submit_count == 4
    controller.submit_eval_chunk.remote.assert_called_once_with(0, 4)


def test_setup_eval_cache_key_includes_aux_hidden_state_layers():
    controller = mock.MagicMock()
    train_group = mock.MagicMock()
    train_group.load_eval_cache.return_value = [0]
    controller.submit_eval_chunk.remote.return_value = 1

    args = SimpleNamespace(
        eval_interval=50,
        dp_size=1,
        inference_batch_size=1,
        checkpoint_dir=None,
        cache_dir="./cache",
        eval_data_path="eval.jsonl",
        target_model_path="model",
        max_seq_length=4096,
        aux_hidden_states_layers=[1, 17, 32],
    )

    with mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x):
        first = eval_utils.setup_eval(
            controller=controller,
            train_group=train_group,
            args=args,
            eval_dataset_size=1,
        )
        args.aux_hidden_states_layers = [1, 8, 16, 24, 32]
        second = eval_utils.setup_eval(
            controller=controller,
            train_group=train_group,
            args=args,
            eval_dataset_size=1,
        )

    assert first.eval_cache_path != second.eval_cache_path


def test_setup_eval_cache_key_accepts_omegaconf_list():
    controller = mock.MagicMock()
    train_group = mock.MagicMock()
    train_group.load_eval_cache.return_value = [0]
    controller.submit_eval_chunk.remote.return_value = 1

    args = SimpleNamespace(
        eval_interval=50,
        dp_size=1,
        inference_batch_size=1,
        checkpoint_dir=None,
        cache_dir="./cache",
        eval_data_path="eval.jsonl",
        target_model_path="model",
        max_seq_length=4096,
        aux_hidden_states_layers=OmegaConf.create([2, 46, 90, 93]),
    )

    with mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x):
        state = eval_utils.setup_eval(
            controller=controller,
            train_group=train_group,
            args=args,
            eval_dataset_size=1,
        )

    assert state.eval_enabled is True
    train_group.load_eval_cache.assert_called_once()


@pytest.mark.parametrize(
    ("settings", "version"),
    [
        ({"dynamic_loss_mask": True}, "DYNAMIC_LOSS_MASK_CACHE_VERSION"),
        ({"chat_template": "kimi-k25-vlm"}, "KimiK25Parser.CACHE_VERSION"),
        ({"chat_template": "qwen", "rendering_backend": "smg"}, "SMG_MIN_BINDING_VERSION"),
    ],
)
def test_setup_eval_cache_key_includes_rendering_and_mask_versions(settings, version):
    train_group = mock.MagicMock()
    train_group.load_eval_cache.return_value = [1]
    args = SimpleNamespace(
        eval_interval=50,
        dp_size=1,
        checkpoint_dir=None,
        eval_data_path="eval.jsonl",
        target_model_path="model",
        **settings,
    )

    cached = eval_utils.setup_eval(mock.MagicMock(), train_group, args, eval_dataset_size=1)
    with mock.patch(f"torchspec.controller.eval.{version}", "different"):
        updated = eval_utils.setup_eval(mock.MagicMock(), train_group, args, eval_dataset_size=1)

    assert updated.eval_cache_path != cached.eval_cache_path


@pytest.mark.parametrize(
    ("base_overrides", "changed_overrides", "base_size", "changed_size"),
    [
        ({"dp_size": 4}, {"dp_size": 2}, 8, 8),
        ({"dp_size": 2}, {"dp_size": 2}, 8, 16),
        ({}, {"attention_backend": "usp"}, 4, 4),
        (
            {"attention_backend": "usp", "sp_ulysses_size": 1},
            {"attention_backend": "usp", "sp_ulysses_size": 2},
            4,
            4,
        ),
        (
            {"attention_backend": "usp", "sp_ring_size": 1},
            {"attention_backend": "usp", "sp_ring_size": 2},
            4,
            4,
        ),
        (
            {"attention_backend": "usp", "ttt_length": 1},
            {"attention_backend": "usp", "ttt_length": 7},
            4,
            4,
        ),
        ({"store_last_hidden_states": True}, {"store_last_hidden_states": False}, 4, 4),
        ({"last_hidden_states_prenorm": False}, {"last_hidden_states_prenorm": True}, 4, 4),
        ({"inference_engine_type": "sglang"}, {"inference_engine_type": "vllm"}, 4, 4),
        ({"last_turn_loss_only": False}, {"last_turn_loss_only": True}, 4, 4),
        ({"last_turn_loss_only": True}, {"last_turn_loss_only": "auto"}, 4, 4),
        ({"chat_template": "qwen"}, {"chat_template": "llama3"}, 4, 4),
        ({"renderer": None}, {"renderer": "kimi-k3"}, 4, 4),
        ({"min_loss_tokens": 0}, {"min_loss_tokens": 8}, 4, 4),
        ({"eval_prompt_key": None}, {"eval_prompt_key": "messages"}, 4, 4),
        ({"defer_tokenization": False}, {"defer_tokenization": True}, 4, 4),
        ({"train_with_decode": False}, {"train_with_decode": True}, 4, 4),
        (
            {
                "chat_template": "qwen",
                "rendering_backend": "smg",
                "smg_template_kwargs": OmegaConf.create({"enable_thinking": False}),
            },
            {
                "chat_template": "qwen",
                "rendering_backend": "smg",
                "smg_template_kwargs": OmegaConf.create({"enable_thinking": True}),
            },
            4,
            4,
        ),
        (
            {"chat_template": "qwen", "rendering_backend": "smg", "smg_include_end_token": True},
            {"chat_template": "qwen", "rendering_backend": "smg", "smg_include_end_token": False},
            4,
            4,
        ),
        (
            {"chat_template": "qwen", "rendering_backend": "smg", "smg_render_instant": None},
            {
                "chat_template": "qwen",
                "rendering_backend": "smg",
                "smg_render_instant": "2026-01-01T00:00:00Z",
            },
            4,
            4,
        ),
        (
            {"chat_template": "qwen", "rendering_backend": "smg", "smg_revision": "rev1"},
            {"chat_template": "qwen", "rendering_backend": "smg", "smg_revision": "rev2"},
            4,
            4,
        ),
        (
            {"inference_engine_type": "sglang", "eval_data_path": "shared_path"},
            {"inference_engine_type": "offline", "offline_data_path": "shared_path"},
            4,
            4,
        ),
    ],
)
def test_setup_eval_cache_key_isolates_topology_hidden_state_and_rendering_settings(
    base_overrides, changed_overrides, base_size, changed_size
):
    def _make_args(overrides):
        defaults = {
            "eval_interval": 50,
            "dp_size": 2,
            "inference_batch_size": 2,
            "checkpoint_dir": None,
            "cache_dir": "./cache",
            "eval_data_path": "eval.jsonl",
            "target_model_path": "model",
            "max_seq_length": 4096,
            "chat_template": "qwen",
            "rendering_backend": "huggingface",
        }
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    train_group = mock.MagicMock()
    train_group.load_eval_cache.return_value = [0]
    with mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x):
        first = eval_utils.setup_eval(
            mock.MagicMock(), train_group, _make_args(base_overrides), eval_dataset_size=base_size
        )
        second = eval_utils.setup_eval(
            mock.MagicMock(),
            train_group,
            _make_args(changed_overrides),
            eval_dataset_size=changed_size,
        )

    assert first.eval_cache_path != second.eval_cache_path


def test_setup_eval_cache_key_invalidates_on_local_source_update(tmp_path):
    eval_file = tmp_path / "eval.jsonl"
    eval_file.write_text('{"conversations": []}\n', encoding="utf-8")

    train_group = mock.MagicMock()
    train_group.load_eval_cache.return_value = [0]
    args = SimpleNamespace(
        eval_interval=50,
        dp_size=1,
        inference_batch_size=1,
        checkpoint_dir=None,
        cache_dir=str(tmp_path / "cache"),
        eval_data_path=str(eval_file),
        target_model_path="model",
        max_seq_length=1024,
        chat_template="qwen",
        rendering_backend="huggingface",
    )

    with mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x):
        first = eval_utils.setup_eval(mock.MagicMock(), train_group, args, eval_dataset_size=1)
        eval_file.write_text(
            '{"conversations": [{"role": "user", "content": "updated"}]}\n', encoding="utf-8"
        )
        second = eval_utils.setup_eval(mock.MagicMock(), train_group, args, eval_dataset_size=1)

    assert first.eval_cache_path != second.eval_cache_path

    offline_dir = tmp_path / "offline_ds"
    offline_dir.mkdir()
    (offline_dir / "dataset.json").write_text(
        '{"version": 1, "last_hidden_states_prenorm": false}\n', encoding="utf-8"
    )
    (offline_dir / "manifest.jsonl").write_text(
        '{"split": "eval", "data_id": "a", "file": "samples/a.pt", "seq_len": 4}\n',
        encoding="utf-8",
    )
    offline_args = SimpleNamespace(
        eval_interval=50,
        dp_size=1,
        inference_batch_size=1,
        checkpoint_dir=None,
        cache_dir=str(tmp_path / "cache"),
        inference_engine_type="offline",
        offline_data_path=str(offline_dir),
        target_model_path="model",
        max_seq_length=1024,
    )

    with mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x):
        off_first = eval_utils.setup_eval(
            mock.MagicMock(), train_group, offline_args, eval_dataset_size=1
        )
        (offline_dir / "dataset.json").write_text(
            '{"version": 1, "last_hidden_states_prenorm": true}\n', encoding="utf-8"
        )
        off_second = eval_utils.setup_eval(
            mock.MagicMock(), train_group, offline_args, eval_dataset_size=1
        )

    assert off_first.eval_cache_path != off_second.eval_cache_path


@pytest.mark.parametrize(
    ("settings", "target"),
    [
        (
            {"renderer": "kimi-k3", "rendering_backend": "huggingface"},
            "torchspec.data.renderers.kimi_k3.K3Renderer.CACHE_VERSION",
        ),
        (
            {"chat_template": "qwen", "rendering_backend": "smg"},
            "torchspec.controller.eval.SmgRenderer.CACHE_VERSION",
        ),
        (
            {"renderer": "kimi-k3", "rendering_backend": "smg"},
            "torchspec.controller.eval.SmgK3Renderer.CACHE_VERSION",
        ),
    ],
)
def test_setup_eval_cache_key_tracks_renderer_cache_versions(settings, target):
    train_group = mock.MagicMock()
    train_group.load_eval_cache.return_value = [1]
    args = SimpleNamespace(
        eval_interval=50,
        dp_size=1,
        inference_batch_size=1,
        checkpoint_dir=None,
        eval_data_path="eval.jsonl",
        target_model_path="model",
        **settings,
    )

    cached = eval_utils.setup_eval(mock.MagicMock(), train_group, args, eval_dataset_size=1)
    with mock.patch(target, "different-cache-version"):
        updated = eval_utils.setup_eval(mock.MagicMock(), train_group, args, eval_dataset_size=1)

    assert updated.eval_cache_path != cached.eval_cache_path


@pytest.mark.parametrize(
    ("loaded_counts", "expect_loaded", "expect_clear"),
    [
        ([4, 4], True, False),
        ([0, 0], False, False),
        ([], False, False),
        ([4, 0], False, True),
        ([2, 4], False, True),
        ([2, 2], False, True),
    ],
)
def test_setup_eval_validates_loaded_counts_and_clears_partial_cache(
    loaded_counts, expect_loaded, expect_clear
):
    controller = mock.MagicMock()
    controller.submit_eval_chunk.remote.return_value = 4
    train_group = mock.MagicMock()
    train_group.load_eval_cache.return_value = loaded_counts

    args = SimpleNamespace(
        eval_interval=50,
        dp_size=2,
        inference_batch_size=4,
        checkpoint_dir=None,
        cache_dir="./cache",
        eval_data_path="eval.jsonl",
        target_model_path="model",
        max_seq_length=4096,
    )

    with mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x):
        state = eval_utils.setup_eval(controller, train_group, args, eval_dataset_size=8)

    assert state.eval_cache_loaded is expect_loaded
    if expect_clear:
        train_group.clear_eval_cache.assert_called_once_with()
    else:
        train_group.clear_eval_cache.assert_not_called()
    if expect_loaded:
        controller.submit_eval_chunk.remote.assert_not_called()
    else:
        controller.submit_eval_chunk.remote.assert_called_once_with(0, 4)


def test_partial_eval_cache_load_clears_before_regeneration(tmp_path):
    import torch

    from torchspec.ray.train_group import RayTrainGroup
    from torchspec.training.trainer_actor import TrainerActor

    class _RankCache:
        def __init__(self, rank: int, fresh_samples: list[dict]):
            self.rank = rank
            self._eval_cache: list[dict] = []
            self._fresh = iter(fresh_samples)

        def load_eval_cache(self, cache_dir: str) -> int:
            loaded = eval_utils.load_eval_cache_file(cache_dir, self.rank, dp_rank=self.rank)
            if loaded is None:
                self._eval_cache = []
                return 0
            self._eval_cache = loaded
            return len(self._eval_cache)

        def clear_eval_cache(self) -> None:
            self._eval_cache = []

        def cache_eval_samples(self, count: int) -> int:
            for _ in range(count):
                self._eval_cache.append(next(self._fresh))
            return len(self._eval_cache)

    rank0 = _RankCache(0, [{"id": torch.tensor([10])}, {"id": torch.tensor([11])}])
    rank1 = _RankCache(1, [{"id": torch.tensor([20])}, {"id": torch.tensor([21])}])
    ranks = [rank0, rank1]

    # Verify RayTrainGroup.clear_eval_cache and TrainerActor.clear_eval_cache delegation.
    actor = TrainerActor.__new__(TrainerActor)
    actor._trainer = mock.MagicMock()
    actor.clear_eval_cache()
    actor._trainer.clear_eval_cache.assert_called_once_with()

    group = RayTrainGroup.__new__(RayTrainGroup)
    actor_handle = mock.MagicMock()
    actor_handle.clear_eval_cache.remote.return_value = "cleared"
    group._actor_handlers = [actor_handle]
    with mock.patch("torchspec.ray.train_group.ray.get", side_effect=lambda refs: refs):
        assert group.clear_eval_cache() == ["cleared"]

    class _FakeTrainGroup:
        def load_eval_cache(self, cache_dir):
            return [r.load_eval_cache(cache_dir) for r in ranks]

        def clear_eval_cache(self):
            for r in ranks:
                r.clear_eval_cache()

        def cache_eval_samples(self, count):
            return [r.cache_eval_samples(count) for r in ranks]

        def async_save_eval_cache(self, cache_dir):
            return []

    args = SimpleNamespace(
        eval_interval=1,
        dp_size=2,
        inference_batch_size=2,
        checkpoint_dir=None,
        cache_dir=str(tmp_path),
        eval_data_path="eval.jsonl",
        target_model_path="model",
        max_seq_length=1024,
    )
    train_group = _FakeTrainGroup()
    controller = mock.MagicMock()
    controller.try_dispatch_eval_batch.remote.side_effect = [True, True]

    # Seed rank 0 with a valid cache and rank 1 with a corrupt non-list file.
    with mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x):
        probe = eval_utils.setup_eval(mock.MagicMock(), train_group, args, eval_dataset_size=4)
    cache_dir = Path(probe.eval_cache_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        [{"id": torch.tensor([99])}, {"id": torch.tensor([98])}], cache_dir / "eval_rank_0.pt"
    )
    torch.save({"corrupt": "not-a-list"}, cache_dir / "eval_rank_1.pt")
    assert eval_utils.load_eval_cache_file(str(cache_dir), 1) is None
    assert eval_utils.load_eval_cache_file(str(cache_dir), 99) is None

    with (
        mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x),
        mock.patch("torchspec.controller.eval.time.sleep"),
    ):
        state = eval_utils.setup_eval(controller, train_group, args, eval_dataset_size=4)
        assert state.eval_cache_loaded is False
        assert rank0._eval_cache == []
        assert rank1._eval_cache == []
        eval_utils.generate_eval_cache(controller, train_group, state)

    assert [int(item["id"].item()) for item in rank0._eval_cache] == [10, 11]
    assert [int(item["id"].item()) for item in rank1._eval_cache] == [20, 21]
