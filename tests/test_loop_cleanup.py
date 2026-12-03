from types import SimpleNamespace
from unittest import mock

import pytest
from omegaconf import OmegaConf

from torchspec.controller import eval as eval_utils
from torchspec.controller import loop
from torchspec.ray.train_group import RayTrainGroup
from torchspec.training.data_fetcher import release_mooncake_samples
from torchspec.utils.types import InferenceOutput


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
    train_group.release_eval_samples.assert_not_called()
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


def test_generate_eval_cache_handles_non_divisible_dataset_size():
    controller = mock.MagicMock()
    train_group = mock.MagicMock()
    events = []
    leftovers = [
        InferenceOutput(
            data_id="eval_8",
            mooncake_key="mc_eval_8",
            tensor_shapes={"hidden_states": (1, 4, 8), "last_hidden_states": (1, 4, 8)},
        ),
        InferenceOutput(
            data_id="eval_9",
            mooncake_key="mc_eval_9",
            tensor_shapes={"hidden_states": (1, 4, 8), "target": (1, 4, 16)},
        ),
    ]

    controller.try_dispatch_eval_batch.remote.side_effect = [True, True]
    controller.get_eval_pool_size.remote.side_effect = [0, 1, 2]
    controller.get_eval_pool_samples.remote.return_value = leftovers
    train_group.release_eval_samples.side_effect = lambda samples: events.append(
        ("release", [s.mooncake_key for s in samples])
    )
    controller.finalize_eval_dispatch.remote.side_effect = lambda: events.append(("finalize", None))

    state = eval_utils.EvalSetupState(
        eval_interval=0,
        eval_enabled=True,
        eval_cache_loaded=False,
        eval_cache_path="/tmp/eval_cache",
        best_eval_score=0.0,
        eval_dispatch_bs=4,
        eval_dataset_size=10,
        dp_size=4,
        initial_eval_submit_count=8,
    )

    with (
        mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x),
        mock.patch("torchspec.controller.eval.time.sleep") as mock_sleep,
    ):
        eval_utils.generate_eval_cache(controller, train_group, state)

    assert train_group.cache_eval_samples.call_count == 2
    train_group.cache_eval_samples.assert_called_with(1)
    assert controller.submit_eval_chunk.remote.call_args_list == [mock.call(8, 10)]
    train_group.release_eval_samples.assert_called_once_with(leftovers)
    controller.finalize_eval_dispatch.remote.assert_called_once()
    assert events == [("release", ["mc_eval_8", "mc_eval_9"]), ("finalize", None)]
    train_group.async_save_eval_cache.assert_called_once_with("/tmp/eval_cache")
    assert mock_sleep.call_count == 2


def test_generate_eval_cache_skips_dispatch_when_dataset_smaller_than_dp():
    controller = mock.MagicMock()
    train_group = mock.MagicMock()
    leftovers = [
        InferenceOutput(
            data_id=f"eval_{i}",
            mooncake_key=f"mc_eval_{i}",
            tensor_shapes={"hidden_states": (1, 4, 8), "last_hidden_states": (1, 4, 8)},
        )
        for i in range(3)
    ]
    controller.get_eval_pool_size.remote.side_effect = [3]
    controller.get_eval_pool_samples.remote.return_value = leftovers

    state = eval_utils.EvalSetupState(
        eval_interval=0,
        eval_enabled=True,
        eval_cache_loaded=False,
        eval_cache_path="/tmp/eval_cache",
        best_eval_score=0.0,
        eval_dispatch_bs=3,
        eval_dataset_size=3,
        dp_size=4,
        initial_eval_submit_count=3,
    )

    with (
        mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x),
        mock.patch("torchspec.controller.eval.time.sleep") as mock_sleep,
    ):
        eval_utils.generate_eval_cache(controller, train_group, state)

    controller.try_dispatch_eval_batch.remote.assert_not_called()
    train_group.cache_eval_samples.assert_not_called()
    train_group.release_eval_samples.assert_called_once_with(leftovers)
    controller.finalize_eval_dispatch.remote.assert_called_once()
    train_group.async_save_eval_cache.assert_not_called()
    mock_sleep.assert_not_called()


def test_generate_eval_cache_times_out_when_remainder_never_arrives():
    controller = mock.MagicMock()
    train_group = mock.MagicMock()
    controller.try_dispatch_eval_batch.remote.side_effect = [True]
    controller.get_eval_pool_size.remote.return_value = 1

    state = eval_utils.EvalSetupState(
        eval_interval=0,
        eval_enabled=True,
        eval_cache_loaded=False,
        eval_cache_path=None,
        best_eval_score=0.0,
        eval_dispatch_bs=4,
        eval_dataset_size=6,
        dp_size=4,
        initial_eval_submit_count=6,
    )

    with (
        mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x),
        mock.patch("torchspec.controller.eval.time.sleep") as mock_sleep,
        mock.patch("torchspec.controller.eval.EVAL_CACHE_IDLE_TIMEOUT", 0.0),
    ):
        with pytest.raises(TimeoutError, match="Timed out while waiting for eval cache generation"):
            eval_utils.generate_eval_cache(controller, train_group, state)

    assert train_group.cache_eval_samples.call_count == 1
    train_group.release_eval_samples.assert_not_called()
    controller.finalize_eval_dispatch.remote.assert_not_called()
    mock_sleep.assert_not_called()


def _create_local_controller(dp_size: int = 4):
    import importlib
    import sys
    from queue import Queue as StdQueue

    module_name = "torchspec.controller.training_controller"
    saved_module = sys.modules.pop(module_name, None)
    try:
        with (
            mock.patch("ray.remote", lambda cls: cls),
            mock.patch("ray.util.queue.Queue", StdQueue),
        ):
            ctrl_module = importlib.import_module(module_name)
            return ctrl_module.AsyncTrainingController(
                SimpleNamespace(per_dp_rank_batch_size=1),
                dp_size=dp_size,
            )
    finally:
        if saved_module is not None:
            sys.modules[module_name] = saved_module


def _load_eagle_mooncake_store_cls():
    import importlib
    import sys
    from types import ModuleType

    try:
        return importlib.import_module("torchspec.transfer.mooncake.eagle_store").EagleMooncakeStore
    except ModuleNotFoundError as exc:
        if exc.name not in ("mooncake", "mooncake.store"):
            raise

    mooncake_pkg = ModuleType("mooncake")
    mooncake_store_mod = ModuleType("mooncake.store")
    mooncake_store_mod.MooncakeDistributedStore = mock.MagicMock()
    mooncake_pkg.store = mooncake_store_mod
    with mock.patch.dict(
        sys.modules,
        {"mooncake": mooncake_pkg, "mooncake.store": mooncake_store_mod},
    ):
        return importlib.import_module("torchspec.transfer.mooncake.eagle_store").EagleMooncakeStore


class _RemoteMethod:
    def __init__(self, fn):
        self._fn = fn

    def remote(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class _RemoteProxy:
    def __init__(self, obj):
        self._obj = obj

    def __getattr__(self, name):
        return _RemoteMethod(getattr(self._obj, name))


def test_generate_eval_cache_releases_only_discarded_remainder_before_finalize():
    controller = _create_local_controller(dp_size=4)
    controller._stored_eval_dataset = [{"data_id": str(i), "prompt": f"p{i}"} for i in range(6)]
    controller.submit_eval_chunk(0, 6)

    pinned_keys = {f"mc_eval_{i}" for i in range(6)}
    outputs = [
        InferenceOutput(
            data_id=f"eval_{i}",
            mooncake_key=f"mc_eval_{i}",
            tensor_shapes={"hidden_states": (1, 4, 8), "last_hidden_states": (1, 4, 8)},
        )
        for i in range(6)
    ]
    controller.push_inference_results(outputs)

    store_events: list[tuple] = []
    pool_size_during_release: list[int] = []

    class FakeStore:
        def wait_for_keys(self, keys) -> None:
            pool_size_during_release.append(controller.get_pool_size())
            store_events.append(("wait", list(keys)))

        def remove_eagle3_tensors(
            self,
            key: str,
            has_last_hidden_states: bool = False,
            has_target: bool = False,
        ) -> None:
            pool_size_during_release.append(controller.get_pool_size())
            pinned_keys.remove(key)
            store_events.append(("remove", key, has_last_hidden_states, has_target))

    class FakeTrainerActor:
        def __init__(self, store):
            self._store = store

        def release_eval_samples(self, samples: list) -> int:
            return release_mooncake_samples(self._store, samples, sp_size=1)

    group = object.__new__(RayTrainGroup)
    group._actor_handlers = [_RemoteProxy(FakeTrainerActor(FakeStore()))]

    dispatched_keys: list[str] = []

    def _consume_dispatched(count: int) -> None:
        for q in controller.eval_queues:
            for _ in range(count):
                sample = q.get_nowait()
                dispatched_keys.append(sample.mooncake_key)
                pinned_keys.remove(sample.mooncake_key)

    group.cache_eval_samples = _consume_dispatched
    group.async_save_eval_cache = mock.MagicMock()

    state = eval_utils.EvalSetupState(
        eval_interval=0,
        eval_enabled=True,
        eval_cache_loaded=False,
        eval_cache_path=None,
        best_eval_score=0.0,
        eval_dispatch_bs=4,
        eval_dataset_size=6,
        dp_size=4,
        initial_eval_submit_count=6,
    )

    with (
        mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x),
        mock.patch("torchspec.ray.train_group.ray.get", side_effect=lambda x: x),
    ):
        eval_utils.generate_eval_cache(_RemoteProxy(controller), group, state)

    assert dispatched_keys == ["mc_eval_0", "mc_eval_1", "mc_eval_2", "mc_eval_3"]
    assert store_events == [
        ("wait", ["mc_eval_4_hs", "mc_eval_4_ids", "mc_eval_4_lhs"]),
        ("remove", "mc_eval_4", True, False),
        ("wait", ["mc_eval_5_hs", "mc_eval_5_ids", "mc_eval_5_lhs"]),
        ("remove", "mc_eval_5", True, False),
    ]
    # Pool still reports the 2 remainder samples while waiting and freeing Mooncake tensors,
    # then drops to 0 only after finalize_eval_dispatch completes.
    assert pool_size_during_release == [2, 2, 2, 2]
    assert controller.get_pool_size() == 0
    assert pinned_keys == set()


def test_generate_eval_cache_waits_for_deferred_async_puts_when_smaller_than_dp():
    import threading

    from torchspec.config.mooncake_config import MooncakeConfig
    from torchspec.transfer.mooncake.buffers import AsyncPutManager

    EagleMooncakeStore = _load_eagle_mooncake_store_cls()

    allow_put = threading.Event()
    saw_missing_poll = threading.Event()
    pool_size_during_remove: list[int] = []
    controller = _create_local_controller(dp_size=4)

    class _InMemoryRawMooncakeStore:
        def __init__(self, pre_stored: set[str]):
            self._lock = threading.Lock()
            self.stored: set[str] = set(pre_stored)
            self.removed: list[str] = []
            self.not_found_removes: list[str] = []
            self.wait_polls = 0

        def batch_put_from(self, keys, buffer_ptrs, sizes, config=None):
            assert allow_put.wait(timeout=5.0), "timed out waiting for deferred put gate"
            with self._lock:
                self.stored.update(keys)
            return [0] * len(keys)

        def batch_is_exist(self, keys):
            with self._lock:
                self.wait_polls += 1
                results = [1 if key in self.stored else 0 for key in keys]
            if any(result == 0 for result in results):
                saw_missing_poll.set()
            return results

        def batch_remove(self, keys, force=True):
            pool_size_during_remove.append(controller.get_pool_size())
            results = []
            with self._lock:
                for key in keys:
                    if key in self.stored:
                        self.stored.remove(key)
                        self.removed.append(key)
                        results.append(0)
                    else:
                        self.not_found_removes.append(key)
                        results.append(-704)
            return results

    # Model registered-cache GPUDirect where sample 0's _hs fragments are published
    # synchronously while sample 0's _ids and all of sample 1's fragments are published
    # asynchronously via AsyncPutManager after get_finished() returns.
    raw_store = _InMemoryRawMooncakeStore(
        pre_stored={"eval_0_layer2_hs", "eval_0_layer4_hs"},
    )
    store = EagleMooncakeStore(
        MooncakeConfig(get_retry_wait_seconds=0.005, get_retry_max_wait_seconds=2.0)
    )
    store._store = raw_store
    store._initialized = True
    store._init_event.set()

    put_manager = AsyncPutManager(store=raw_store, max_workers=1)
    put_manager.submit(
        ["eval_0_layer2_ids", "eval_0_layer4_ids"],
        [100, 200],
        [16, 16],
        owner_buffer_ptr=1,
    )
    put_manager.submit(
        ["eval_1_layer2_hs", "eval_1_layer2_ids", "eval_1_layer4_hs", "eval_1_layer4_ids"],
        [300, 400, 500, 600],
        [64, 16, 64, 16],
        owner_buffer_ptr=2,
    )

    controller._stored_eval_dataset = [{"data_id": str(i), "prompt": f"p{i}"} for i in range(2)]
    controller.submit_eval_chunk(0, 2)
    outputs = [
        InferenceOutput(
            data_id=f"eval_{i}",
            mooncake_key=f"eval_{i}",
            tensor_shapes={
                "hidden_states": (1, 4, 8),
                "input_ids": (4,),
                "last_hidden_states": (1, 4, 8),
            },
            metadata={
                "vllm_pp_complete": True,
                "vllm_pp_layer_manifest": [
                    {"layer_id": 2, "mooncake_key": f"eval_{i}_layer2", "role": "hidden_states"},
                    {
                        "layer_id": 4,
                        "mooncake_key": f"eval_{i}_layer4",
                        "role": "last_hidden_states",
                    },
                ],
            },
        )
        for i in range(2)
    ]
    controller.push_inference_results(outputs)

    class FakeTrainerActor:
        def release_eval_samples(self, samples: list) -> int:
            return release_mooncake_samples(store, samples, sp_size=1)

    group = object.__new__(RayTrainGroup)
    group._actor_handlers = [_RemoteProxy(FakeTrainerActor())]
    group.cache_eval_samples = mock.MagicMock()
    group.async_save_eval_cache = mock.MagicMock()

    state = eval_utils.EvalSetupState(
        eval_interval=0,
        eval_enabled=True,
        eval_cache_loaded=False,
        eval_cache_path=None,
        best_eval_score=0.0,
        eval_dispatch_bs=2,
        eval_dataset_size=2,
        dp_size=4,
        initial_eval_submit_count=2,
    )

    def _release_deferred_puts_after_poll():
        if saw_missing_poll.wait(timeout=2.0):
            allow_put.set()

    unblock_thread = threading.Thread(target=_release_deferred_puts_after_poll, daemon=True)
    unblock_thread.start()

    try:
        with (
            mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x),
            mock.patch("torchspec.ray.train_group.ray.get", side_effect=lambda x: x),
        ):
            eval_utils.generate_eval_cache(_RemoteProxy(controller), group, state)
    finally:
        allow_put.set()
        unblock_thread.join(timeout=2.0)
        put_manager.shutdown()

    expected_all_keys = {
        "eval_0_layer2_hs",
        "eval_0_layer2_ids",
        "eval_0_layer4_hs",
        "eval_0_layer4_ids",
        "eval_1_layer2_hs",
        "eval_1_layer2_ids",
        "eval_1_layer4_hs",
        "eval_1_layer4_ids",
    }
    assert saw_missing_poll.is_set()
    assert raw_store.wait_polls >= 2
    assert raw_store.not_found_removes == []
    assert set(raw_store.removed) == expected_all_keys
    assert raw_store.stored == set()
    assert pool_size_during_remove == [2, 2, 2, 2]
    assert controller.get_pool_size() == 0
    group.cache_eval_samples.assert_not_called()
    group.async_save_eval_cache.assert_not_called()


def test_generate_eval_cache_fails_closed_when_remainder_keys_never_appear():
    from torchspec.config.mooncake_config import MooncakeConfig

    EagleMooncakeStore = _load_eagle_mooncake_store_cls()
    controller = _create_local_controller(dp_size=4)
    controller._stored_eval_dataset = [{"data_id": "0", "prompt": "p0"}]
    controller.submit_eval_chunk(0, 1)
    controller.push_inference_results(
        [
            InferenceOutput(
                data_id="eval_0",
                mooncake_key="eval_0",
                tensor_shapes={"hidden_states": (1, 4, 8), "input_ids": (4,)},
                metadata={
                    "vllm_pp_complete": True,
                    "vllm_pp_layer_manifest": [
                        {
                            "layer_id": 2,
                            "mooncake_key": "eval_0_layer2",
                            "role": "hidden_states",
                        }
                    ],
                },
            )
        ]
    )

    raw_store = mock.MagicMock(spec=["batch_is_exist", "batch_remove"])
    raw_store.batch_is_exist.return_value = [1, 0]
    store = EagleMooncakeStore(
        MooncakeConfig(get_retry_wait_seconds=0.005, get_retry_max_wait_seconds=0.02)
    )
    store._store = raw_store
    store._initialized = True
    store._init_event.set()

    class FakeTrainerActor:
        def release_eval_samples(self, samples: list) -> int:
            return release_mooncake_samples(store, samples, sp_size=1)

    group = object.__new__(RayTrainGroup)
    group._actor_handlers = [_RemoteProxy(FakeTrainerActor())]
    group.cache_eval_samples = mock.MagicMock()
    group.async_save_eval_cache = mock.MagicMock()

    state = eval_utils.EvalSetupState(
        eval_interval=0,
        eval_enabled=True,
        eval_cache_loaded=False,
        eval_cache_path=None,
        best_eval_score=0.0,
        eval_dispatch_bs=1,
        eval_dataset_size=1,
        dp_size=4,
        initial_eval_submit_count=1,
    )

    with (
        mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda x: x),
        mock.patch("torchspec.ray.train_group.ray.get", side_effect=lambda x: x),
        pytest.raises(TimeoutError, match=r"missing: eval_0_layer2_ids"),
    ):
        eval_utils.generate_eval_cache(_RemoteProxy(controller), group, state)

    raw_store.batch_remove.assert_not_called()
    assert controller.get_pool_size() == 1


def test_release_mooncake_samples_handles_standard_pp_and_usp_layouts():
    events: list[tuple] = []
    store = mock.MagicMock()
    store.wait_for_keys.side_effect = lambda keys: events.append(("wait", list(keys)))
    store.remove_eagle3_tensors.side_effect = lambda key, **kwargs: events.append(
        ("remove", key, kwargs["has_last_hidden_states"], kwargs["has_target"])
    )

    samples = [
        InferenceOutput(
            data_id="eval_std",
            mooncake_key="mc_std",
            tensor_shapes={"hidden_states": (1, 4, 8), "target": (1, 4, 16)},
        ),
        InferenceOutput(
            data_id="eval_pp",
            mooncake_key="mc_pp",
            tensor_shapes={"hidden_states": (1, 4, 8), "last_hidden_states": (1, 4, 8)},
            metadata={
                "vllm_pp_layer_manifest": [
                    {"mooncake_key": "mc_pp_layer0", "role": "hidden_states"},
                    {"mooncake_key": "mc_pp_last", "role": "last_hidden_states"},
                ]
            },
        ),
        InferenceOutput(
            data_id="eval_usp",
            mooncake_key="mc_usp",
            tensor_shapes={"hidden_states": (1, 4, 8), "last_hidden_states": (1, 4, 8)},
            metadata={"usp_sharded": True},
        ),
    ]

    assert release_mooncake_samples(store, samples, sp_size=4) == 3
    assert events == [
        ("wait", ["mc_std_hs", "mc_std_ids", "mc_std_tgt"]),
        ("remove", "mc_std", False, True),
        ("wait", ["mc_pp_layer0_hs", "mc_pp_layer0_ids", "mc_pp_last_hs", "mc_pp_last_ids"]),
        ("remove", "mc_pp_layer0", False, False),
        ("remove", "mc_pp_last", False, False),
        (
            "wait",
            [
                "mc_usp_usp0_hs",
                "mc_usp_usp0_ids",
                "mc_usp_usp0_lhs",
                "mc_usp_usp1_hs",
                "mc_usp_usp1_ids",
                "mc_usp_usp1_lhs",
                "mc_usp_usp2_hs",
                "mc_usp_usp2_ids",
                "mc_usp_usp2_lhs",
                "mc_usp_usp3_hs",
                "mc_usp_usp3_ids",
                "mc_usp_usp3_lhs",
            ],
        ),
        ("remove", "mc_usp_usp0", True, False),
        ("remove", "mc_usp_usp1", True, False),
        ("remove", "mc_usp_usp2", True, False),
        ("remove", "mc_usp_usp3", True, False),
    ]

    empty_store = mock.MagicMock()
    empty_samples = [
        InferenceOutput(data_id="empty_key", mooncake_key="", tensor_shapes={}),
        InferenceOutput(
            data_id="empty_pp",
            mooncake_key="mc_unused",
            tensor_shapes={},
            metadata={"vllm_pp_layer_manifest": []},
        ),
    ]
    assert release_mooncake_samples(empty_store, empty_samples, sp_size=4) == 0
    empty_store.wait_for_keys.assert_not_called()
    empty_store.remove_eagle3_tensors.assert_not_called()

    assert release_mooncake_samples(None, samples, sp_size=4) == 0
