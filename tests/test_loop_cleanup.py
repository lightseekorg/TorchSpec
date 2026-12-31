import json
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed.checkpoint as dcp
from omegaconf import OmegaConf

from torchspec.controller import eval as eval_utils
from torchspec.controller import loop
from torchspec.training import checkpoint


def _write_checkpoint(root, iteration, score=None, accept_len=None):
    checkpoint = root / f"iter_{iteration:07d}"
    dcp.save(
        {"weight": torch.tensor([iteration])}, checkpoint_id=checkpoint / "model", no_dist=True
    )
    metadata = {"iteration": iteration}
    if score is not None:
        metadata["eval/simulated_acc_len"] = score
    if accept_len is not None:
        metadata["eval/accept_len"] = accept_len
    (checkpoint / "meta.json").write_text(json.dumps(metadata))


def test_checkpoint_rotation_reselects_best_retained_checkpoint(tmp_path):
    _write_checkpoint(tmp_path, 1, 0.9)
    _write_checkpoint(tmp_path, 2, 0.5)
    _write_checkpoint(tmp_path, 3, 0.4)
    latest = tmp_path / "latest_checkpointed_iteration.txt"
    latest.write_text("3")
    best_tracker = tmp_path / "best_checkpointed_iteration.txt"
    best_tracker.write_text("1")
    best_meta = tmp_path / "best_meta.json"
    best_meta.write_text((tmp_path / "iter_0000001" / "meta.json").read_text())

    score = loop._cleanup_old_checkpoints(str(tmp_path), 2)

    assert sorted(path.name for path in tmp_path.iterdir() if path.is_dir()) == [
        "iter_0000002",
        "iter_0000003",
    ]
    latest_model = checkpoint.resolve_resume_model_dir(SimpleNamespace(load_path=str(tmp_path)))
    assert latest_model == tmp_path / "iter_0000003" / "model"
    state = {"weight": torch.zeros(1, dtype=torch.long)}
    dcp.load(state, checkpoint_id=latest_model, no_dist=True)
    assert state["weight"].tolist() == [3]
    assert best_tracker.read_text() == "2"
    assert json.loads(best_meta.read_text()) == {"iteration": 2, "eval/simulated_acc_len": 0.5}
    assert score == 0.5

    _write_checkpoint(tmp_path, 4)
    eval_utils.update_checkpoint_eval_meta(str(tmp_path), 3, {"eval/simulated_acc_len": 0.6}, score)
    assert best_tracker.read_text() == "4"


def test_checkpoint_rotation_ranks_by_accept_len_when_scored(tmp_path):
    # The independence product can rank checkpoints the other way round.
    _write_checkpoint(tmp_path, 1, 0.9, accept_len=3.0)
    _write_checkpoint(tmp_path, 2, 0.5, accept_len=3.4)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("2")

    score = loop._cleanup_old_checkpoints(str(tmp_path), 2)

    assert (tmp_path / "best_checkpointed_iteration.txt").read_text() == "2"
    assert score == 3.4


def test_checkpoint_rotation_ignores_scores_from_the_old_key(tmp_path):
    # A run resumed across the upgrade: iter 1 predates accept_len.
    _write_checkpoint(tmp_path, 1, 5.0)
    _write_checkpoint(tmp_path, 2, 0.4, accept_len=2.0)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("2")

    score = loop._cleanup_old_checkpoints(str(tmp_path), 2)

    assert (tmp_path / "best_checkpointed_iteration.txt").read_text() == "2"
    assert score == 2.0


def test_eval_meta_restarts_best_tracking_when_the_ranking_key_changes(tmp_path):
    _write_checkpoint(tmp_path, 1, 5.0)
    (tmp_path / "best_checkpointed_iteration.txt").write_text("1")
    (tmp_path / "best_meta.json").write_text((tmp_path / "iter_0000001" / "meta.json").read_text())
    _write_checkpoint(tmp_path, 2)

    eval_metrics = {"eval/simulated_acc_len": 0.4, "eval/accept_len": 2.0}
    best = eval_utils.update_checkpoint_eval_meta(str(tmp_path), 1, eval_metrics, 5.0)

    assert best == 2.0
    assert (tmp_path / "best_checkpointed_iteration.txt").read_text() == "2"
    saved = json.loads((tmp_path / "iter_0000002" / "meta.json").read_text())
    assert saved["eval/accept_len"] == 2.0
    assert saved["eval/simulated_acc_len"] == 0.4


def test_eval_meta_keeps_accept_len_best_when_an_eval_lacks_it(tmp_path):
    # max_checkpoints=0 never rotates, so update_checkpoint_eval_meta alone decides.
    for iteration in (1, 2, 3):
        _write_checkpoint(tmp_path, iteration)
    best = eval_utils.update_checkpoint_eval_meta(
        str(tmp_path), 0, {"eval/accept_len": 3.5, "eval/simulated_acc_len": 2.0}, -float("inf")
    )
    best = eval_utils.update_checkpoint_eval_meta(
        str(tmp_path), 1, {"eval/simulated_acc_len": 0.5}, best
    )
    best = eval_utils.update_checkpoint_eval_meta(
        str(tmp_path), 2, {"eval/accept_len": 2.0, "eval/simulated_acc_len": 1.0}, best
    )

    assert best == 3.5
    assert (tmp_path / "best_checkpointed_iteration.txt").read_text() == "1"


def test_eval_meta_keeps_best_when_the_key_is_unchanged(tmp_path):
    _write_checkpoint(tmp_path, 1, accept_len=3.0)
    (tmp_path / "best_checkpointed_iteration.txt").write_text("1")
    (tmp_path / "best_meta.json").write_text((tmp_path / "iter_0000001" / "meta.json").read_text())
    _write_checkpoint(tmp_path, 2)

    best = eval_utils.update_checkpoint_eval_meta(str(tmp_path), 1, {"eval/accept_len": 2.5}, 3.0)

    assert best == 3.0
    assert (tmp_path / "best_checkpointed_iteration.txt").read_text() == "1"


def test_best_score_key_skips_non_finite_and_non_numeric_values():
    assert eval_utils._best_score_key({"eval/accept_len": float("nan")}) is None
    assert eval_utils._best_score_key({"eval/accept_len": True}) is None
    metadata = {"eval/accept_len": float("inf"), "eval/simulated_acc_len": 0.7}
    assert eval_utils._best_score_key(metadata) == "eval/simulated_acc_len"
    assert eval_utils._best_score_key(None) is None


def test_checkpoint_rotation_clears_best_when_no_retained_checkpoint_has_a_score(tmp_path):
    _write_checkpoint(tmp_path, 1, 0.9)
    _write_checkpoint(tmp_path, 2)
    _write_checkpoint(tmp_path, 3, float("nan"))
    best_tracker = tmp_path / "best_checkpointed_iteration.txt"
    best_tracker.write_text("1")
    best_meta = tmp_path / "best_meta.json"
    best_meta.write_text((tmp_path / "iter_0000001" / "meta.json").read_text())

    score = loop._cleanup_old_checkpoints(str(tmp_path), 2)

    assert not best_tracker.exists()
    assert not best_meta.exists()
    assert score == -float("inf")


def test_checkpoint_rotation_does_not_delete_best_if_metadata_update_fails(tmp_path):
    _write_checkpoint(tmp_path, 1, 0.9)
    _write_checkpoint(tmp_path, 2, 0.5)
    best_tracker = tmp_path / "best_checkpointed_iteration.txt"
    best_tracker.write_text("1")

    with (
        mock.patch.object(
            eval_utils, "_write_checkpoint_metadata", side_effect=OSError("disk full")
        ),
        pytest.raises(OSError, match="disk full"),
    ):
        loop._cleanup_old_checkpoints(str(tmp_path), 1)

    assert best_tracker.read_text() == "1"
    assert (tmp_path / "iter_0000001" / "model" / ".metadata").is_file()


def test_write_training_metrics_logs_each_step_loss():
    with (
        mock.patch("torchspec.controller.loop.logger.info") as mock_log,
        mock.patch("torchspec.controller.loop.get_tb_writer", return_value=None),
    ):
        loop._write_training_metrics({"train/avg_loss": 1.23456789}, train_step=2, inference_step=3)

    mock_log.assert_called_once()
    pattern, *args = mock_log.call_args.args
    assert pattern % tuple(args) == "TRAIN_STEP step=2 loss=1.234568"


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
    start_step: int = 0,
    inference=None,
    checkpoint_dir=None,
    save_interval=0,
    save_error=None,
    eval_scores=None,
    pending_metrics=None,
    step_metrics=None,
    **training,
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
        save_interval=save_interval,
        checkpoint_dir=checkpoint_dir,
        save_per_epoch=False,
        train_with_decode=False,
        **training,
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

    inference_manager = mock.MagicMock()
    if inference is not None:
        controller.submit_training_dataset.remote.side_effect = inference.submit
        controller.reload_dataset.remote.side_effect = inference.submit
        controller.try_dispatch_batch.remote.side_effect = inference.dispatch
        controller.get_full_status.remote.side_effect = inference.controller_status
        inference_manager.get_status.remote.side_effect = inference.manager_status

    actor = mock.MagicMock()
    actor.get_global_step.remote.return_value = start_step
    reported = iter(step_metrics or ())

    def train(*, step, num_batches):
        assert num_batches == 1
        events.append(f"train:{step}")
        return next(reported, {})

    actor.train_from_queue.remote.side_effect = train
    train_group = mock.MagicMock()
    train_group._actor_handlers = [actor]

    def save(step, force_sync=False):
        if inference is not None:
            inference.saved_steps.append(step)
        if save_error is not None:
            raise save_error

    train_group.save_model.side_effect = save
    if pending_metrics is not None:
        train_group.flush_pending_train_metrics.side_effect = [[pending_metrics]]
    scores = iter(eval_scores or ())

    def run_eval():
        events.append("eval")
        return [{"eval/accept_len": next(scores)}]

    train_group.run_eval.side_effect = run_eval

    eval_state = eval_utils.EvalSetupState(
        eval_interval=0 if eval_scores is None else 1,
        eval_enabled=eval_scores is not None,
        eval_cache_loaded=True,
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
            inference_manager,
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
        ({"chat_template": "qwen", "rendering_backend": "smg"}, "INSTALLED_SMG_VERSION"),
        ({"chat_template": "qwen", "rendering_backend": "smg"}, "SmgRenderer.CACHE_VERSION"),
        ({"renderer": "kimi-k3", "rendering_backend": "smg"}, "SmgK3Renderer.CACHE_VERSION"),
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


class _Inference:
    """Inference that produces ``produced[i]`` samples in pass ``i`` over the dataset.

    A pass takes ``duration`` attempts to dispatch a batch of four samples. ``where`` says where
    its prompts are meanwhile: in the queue of the controller, or taken by the manager.
    """

    def __init__(self, produced, duration=0, where="taken"):
        self.produced, self.duration, self.where = list(produced), duration, where
        self.passes = self.finished = self.pool = self.waiting = self.attempts = 0
        self.saved_steps = []

    def submit(self, **_):
        self.passes += 1
        self.waiting = self.duration

    def dispatch(self):
        self.attempts += 1
        assert self.attempts < 20_000, "training hangs"
        if self.waiting:
            self.waiting -= 1
        elif self.passes > self.finished:
            self.finished = self.passes
            self.pool += self.produced.pop(0)
        if self.pool < 4:
            return False
        self.pool -= 4
        return True

    def _is_queued(self):
        return self.waiting > 0 and self.where == "queue"

    def controller_status(self):
        return {
            "prompt_buffer_size": 3 if self._is_queued() else 0,
            "prompts_taken": 3 * (self.passes - self._is_queued()),
            "sample_pool_size": self.pool,
            "dispatch_batch_size": 4,
            "inference_speed": 0.0,
            "elapsed_seconds": 0.0,
            "avg_inference_speed": 0.0,
            "avg_training_speed": 0.0,
        }

    def manager_status(self):
        return {"prompts_done": 3 * (self.passes - (self.waiting > 0))}


def _train_with(inference, start_step=0, num_steps=1, steps_per_epoch=None, **settings):
    return _run_mock_training_loop(
        prefetch_depth=0,
        num_steps=start_step + num_steps,
        steps_per_epoch=steps_per_epoch or start_step + num_steps,
        start_step=start_step,
        inference=inference,
        **settings,
    )[0]


def test_training_stops_if_all_first_samples_fail():
    inference = _Inference([0])
    with pytest.raises(RuntimeError, match="produced no new samples.*Engine dispatch failed"):
        _train_with(inference)
    assert inference.passes == 1


@pytest.mark.parametrize("where", ["queue", "taken"])
def test_training_waits_for_slow_first_samples(where):
    inference = _Inference([4], duration=5000, where=where)
    assert _train_with(inference) == ["train:0"]
    assert inference.passes == 1


def test_training_sees_a_sample_that_arrives_between_two_status_calls():
    inference = _Inference([0], duration=0)
    status = inference.manager_status

    def last_samples_arrive():
        inference.pool += 4
        return status()

    inference.manager_status = last_samples_arrive
    assert _train_with(inference) == ["train:0"]
    assert inference.passes == 1


def test_a_first_batch_can_need_several_passes():
    inference = _Inference([1, 3])
    assert _train_with(inference) == ["train:0"]
    assert inference.passes == 2


def test_training_stops_if_the_first_batch_stays_incomplete():
    inference = _Inference([1, 0])
    with pytest.raises(RuntimeError, match="produced no new samples"):
        _train_with(inference)
    assert inference.passes == 2


def test_a_resumed_run_tries_the_whole_dataset_before_it_stops():
    """The rest of an epoch can be a few samples that all fail."""
    assert _train_with(_Inference([0, 4]), start_step=3) == ["train:3"]
    inference = _Inference([0, 0])
    with pytest.raises(RuntimeError, match="produced no new samples"):
        _train_with(inference, start_step=3)
    assert inference.passes == 2


@pytest.mark.parametrize("steps_per_epoch", [1, 5], ids=["at-epoch-end", "within-epoch"])
def test_training_stops_if_all_later_samples_fail(steps_per_epoch):
    inference = _Inference([4, 0])
    with pytest.raises(RuntimeError, match="after step 1.*produced no new samples"):
        _train_with(inference, num_steps=5, steps_per_epoch=steps_per_epoch)
    assert inference.passes == 2


def test_samples_left_from_an_earlier_pass_do_not_hide_that_all_samples_fail():
    inference = _Inference([10, 0, 0])
    with pytest.raises(RuntimeError, match="after step 2.*produced no new samples"):
        _train_with(inference, num_steps=5, steps_per_epoch=1)
    assert inference.passes == 3


def test_a_sample_that_arrives_after_the_last_step_of_an_epoch_does_not_count_as_new():
    """Saving a checkpoint at the end of an epoch gives such samples time to arrive."""
    inference = _Inference([4, 0])

    def last_sample_arrives(*_):
        inference.pool += 1

    with mock.patch("torchspec.controller.loop._maybe_sync_draft_weights", last_sample_arrives):
        with pytest.raises(RuntimeError, match="after step 1.*produced no new samples"):
            _train_with(inference, num_steps=5, steps_per_epoch=1)
    assert inference.passes == 2


@pytest.mark.parametrize("where", ["queue", "taken"])
def test_training_waits_for_slow_later_samples(where):
    inference = _Inference([4, 4, 4], duration=3000, where=where)
    assert _train_with(inference, num_steps=3, steps_per_epoch=1) == [
        "train:0",
        "train:1",
        "train:2",
    ]
    assert inference.passes == 3


def test_later_batches_can_need_several_passes():
    inference = _Inference([5, 1, 1, 1, 3, 1])
    assert _train_with(inference, num_steps=3) == ["train:0", "train:1", "train:2"]
    assert inference.passes == 6


@pytest.mark.parametrize(
    ("save_interval", "saved_steps"),
    [(0, [5]), (4, [4, 5]), (5, [5])],
    ids=["no-periodic-save", "steps-since-last-save", "just-saved"],
)
def test_training_saves_a_checkpoint_before_it_stops(tmp_path, save_interval, saved_steps):
    inference = _Inference([8, 0, 0])
    with pytest.raises(RuntimeError, match="after step 5.*produced no new samples"):
        _train_with(
            inference,
            start_step=3,
            num_steps=6,
            checkpoint_dir=str(tmp_path),
            save_interval=save_interval,
        )
    assert inference.saved_steps == saved_steps


@pytest.mark.parametrize("start_step", [0, 3])
def test_training_that_stops_without_a_new_step_saves_nothing(tmp_path, start_step):
    inference = _Inference([0, 0])
    with pytest.raises(RuntimeError, match="produced no new samples"):
        _train_with(inference, start_step=start_step, checkpoint_dir=str(tmp_path))
    assert inference.saved_steps == []


def test_a_failed_save_does_not_hide_why_training_stops(tmp_path):
    inference = _Inference([4, 0, 0])
    with pytest.raises(RuntimeError, match="after step 1.*produced no new samples"):
        _train_with(
            inference,
            num_steps=5,
            checkpoint_dir=str(tmp_path),
            save_error=RuntimeError("disk full"),
        )
    assert inference.saved_steps == [1]


def _step(step, grad_norm=1.0):
    return {
        "train/avg_loss": 1.0,
        "train/grad_norm": grad_norm,
        "train/step_lr": 1e-4,
        "train/supervised_tokens": 8,
        "_metrics_step": step,
    }


@pytest.mark.parametrize(
    ("bad_steps", "trained", "saved_steps", "rotations", "stopped"),
    [(1, False, [], [], True), (2, True, [3], [0], False), (10, True, [11], [], True)],
    ids=["never-trained", "below-the-limit", "at-the-limit"],
)
def test_an_unhealthy_last_step_does_not_hide_why_training_stops(
    tmp_path, bad_steps, trained, saved_steps, rotations, stopped
):
    steps = [_step(1)] if trained else []
    steps += [_step(len(steps) + n, grad_norm=float("nan")) for n in range(1, bad_steps + 1)]
    inference = _Inference([4 * len(steps), 0, 0])
    with (
        mock.patch.object(loop.logger, "exception") as failed_save,
        mock.patch.object(loop.logger, "error") as unhealthy,
        mock.patch.object(loop, "update_checkpoint_eval_meta", return_value=0.0),
        mock.patch.object(loop, "_cleanup_old_checkpoints", return_value=0.0) as rotate,
        pytest.raises(RuntimeError, match=f"after step {len(steps)}.*produced no new samples"),
    ):
        _train_with(
            inference,
            num_steps=20,
            checkpoint_dir=str(tmp_path),
            max_checkpoints=1,
            step_metrics=[{}, *steps[:-1]],
            pending_metrics=steps[-1],
        )
    assert inference.saved_steps == saved_steps
    assert [call.args[1] for call in rotate.call_args_list] == rotations
    failed_save.assert_not_called()
    # The skill's grep looks for the class name.
    assert ["TrainingUnhealthy" in call.args[0] for call in unhealthy.call_args_list] == (
        [True] if stopped else []
    )


@pytest.mark.parametrize("grad_norm", [1.0, float("nan")], ids=["saved", "skipped"])
def test_each_due_step_is_evaluated_once_even_if_its_save_is_skipped(tmp_path, grad_norm):
    inference = _Inference([8])
    events = _train_with(
        inference,
        start_step=3,
        num_steps=2,
        checkpoint_dir=str(tmp_path),
        save_interval=1,
        eval_scores=[3.0] * 5,
        step_metrics=[_step(4, grad_norm), _step(5, grad_norm)],
    )
    assert inference.saved_steps == ([4, 5] if grad_norm == 1.0 else [])
    after_training = events[events.index("train:3") :]
    assert after_training == ["train:3", "eval", "train:4", "eval"]


def test_a_failed_eval_does_not_lose_the_final_checkpoint(tmp_path):
    inference = _Inference([4, 0, 0])
    with mock.patch("torchspec.controller.loop.run_eval", side_effect=RuntimeError("eval failed")):
        with pytest.raises(RuntimeError, match="after step 1.*produced no new samples"):
            _train_with(inference, num_steps=5, checkpoint_dir=str(tmp_path))
    assert inference.saved_steps == [1]


def test_a_collapse_at_the_final_checkpoint_is_the_reported_error(tmp_path):
    collapsed = eval_utils.TrainingCollapsed("below the limit")
    with mock.patch("torchspec.controller.loop.run_eval", side_effect=collapsed):
        with pytest.raises(eval_utils.TrainingCollapsed, match="below the limit"):
            _train_with(_Inference([4, 0, 0]), num_steps=5, checkpoint_dir=str(tmp_path))


def test_checkpoint_rotation_does_not_count_an_unfinished_checkpoint(tmp_path):
    for iteration in (6, 8, 11):
        (tmp_path / f"iter_{iteration:07d}").mkdir()
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("8")

    loop._cleanup_old_checkpoints(str(tmp_path), max_checkpoints=1)

    assert sorted(d.name for d in tmp_path.glob("iter_*")) == ["iter_0000008", "iter_0000011"]


def test_a_run_that_falls_below_its_initial_weights_stops(tmp_path):
    def train(scores, **settings):
        return _run_mock_training_loop(
            prefetch_depth=0,
            num_steps=4,
            steps_per_epoch=4,
            checkpoint_dir=str(tmp_path),
            eval_scores=scores,
            max_accept_len_drop=0.05,
            **settings,
        )[0]

    with pytest.raises(eval_utils.TrainingCollapsed, match="step 2: eval/accept_len is 2.940"):
        train([3.0, 2.96, 2.94])
    # A resumed run still compares with the initial weights, without scoring them again.
    with pytest.raises(eval_utils.TrainingCollapsed, match="step 3.*below 3.000"):
        train([2.94], start_step=2)
    events = train([3.0, 2.96, 3.2, 3.1, 3.1, 3.1])
    assert events[0] == "eval" and events.count("eval") == 6 and "train:3" in events


def _guard(root, enabled=True, **limits):
    return eval_utils.CollapseGuard(SimpleNamespace(checkpoint_dir=str(root), **limits), enabled)


def test_a_resume_into_another_directory_keeps_the_initial_score(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    _guard(old, max_accept_len_drop=0.05).check(0, {"eval/accept_len": 3.0})
    _guard(new, max_accept_len_drop=0.05).check(0, {"eval/accept_len": 2.0})  # Another run.
    for load_path in (old, new):  # Then a resume from the new directory.
        guard = _guard(new, max_accept_len_drop=0.05, load_path=str(load_path))
        guard.start(5, evaluate=None)
        with pytest.raises(eval_utils.TrainingCollapsed, match="below 3.000"):
            guard.check(5, {"eval/accept_len": 2.9})


def test_a_guard_stops_on_unbalanced_experts(tmp_path):
    guard = _guard(tmp_path, max_expert_share=0.3)
    guard.check(1, {"eval/max_expert_share_0": 0.1, "eval/max_expert_share_1": 0.3})
    with pytest.raises(eval_utils.TrainingCollapsed, match="share_1 is 0.310"):
        guard.check(2, {"eval/max_expert_share_0": 0.1, "eval/max_expert_share_1": 0.31})
    with pytest.raises(ValueError, match="needs eval/max_expert_share"):
        guard.check(3, {"eval/accept_len": 2.0})


def test_a_guard_stops_on_nan_and_needs_an_eval_dataset(tmp_path):
    guard = _guard(tmp_path, max_accept_len_drop=0.05)
    guard.check(0, {"eval/accept_len": 2.0})
    with pytest.raises(eval_utils.TrainingCollapsed):
        guard.check(1, {"eval/accept_len": float("nan")})
    with pytest.raises(ValueError, match="need an eval dataset"):
        _guard(tmp_path, enabled=False, max_accept_len_drop=0.05)
    _guard(tmp_path, enabled=False)  # Off by default.
