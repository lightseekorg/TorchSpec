# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from torchspec.controller import eval as eval_utils
from torchspec.controller import health, loop
from torchspec.training import checkpoint
from torchspec.training.optimizer import BF16Optimizer

NAN = float("nan")
SMOKE_SCRIPT = Path(__file__).parents[1] / "tools" / "ci" / "run_2gpu_training_smoke.sh"


def _metrics(**changes):
    values = {
        "avg_loss": 2.5,
        "grad_norm": 0.75,
        "step_lr": 1e-4,
        "supervised_tokens": 128,
        "supervised_anchors": 32,
        **changes,
    }
    return {f"train/{name}": value for name, value in values.items() if value is not None}


BAD = {
    "tokens": (
        _metrics(supervised_tokens=0, avg_loss=0.0, grad_norm=0.0),
        "supervised_tokens is 0",
    ),
    "anchors": (_metrics(supervised_anchors=0), "supervised_anchors is 0"),
    "nan loss": (_metrics(avg_loss=NAN), "avg_loss is nan"),
    "inf gradient": (_metrics(grad_norm=float("inf")), "grad_norm is inf"),
    "zero gradient": (_metrics(grad_norm=0.0), "grad_norm is 0"),
}


@pytest.mark.parametrize("metrics, problem", BAD.values(), ids=BAD)
@pytest.mark.parametrize("after_warmup_step", [False, True])
def test_a_bad_step_stops_a_run_that_has_not_trained_yet(metrics, problem, after_warmup_step):
    gate = health.StepGate(lambda: "none")
    if after_warmup_step:
        gate.check(1, _metrics(step_lr=0.0))
    with pytest.raises(health.TrainingUnhealthy, match=f"before any step.*{problem}"):
        gate.check(2, metrics)


@pytest.mark.parametrize("metrics, problem", BAD.values(), ids=BAD)
def test_only_bad_steps_in_a_row_stop_a_run_that_trained(metrics, problem):
    gate = health.StepGate(lambda: "none")
    for step, values in enumerate([_metrics(), metrics, metrics, _metrics(), metrics, metrics], 1):
        gate.check(step, values)
    with pytest.raises(health.TrainingUnhealthy, match=f"after 3 bad steps in a row: {problem}"):
        gate.check(7, metrics)


def test_the_first_step_that_trains_is_reported_once_with_the_checkpoint():
    source = mock.Mock(return_value="/ckpt/iter_0000007 (model, optimizer)")
    gate = health.StepGate(source)
    with mock.patch.object(health.logger, "info") as info:
        gate.check(8, _metrics(step_lr=0.0))
        assert gate.effective_step is None
        gate.check(9, _metrics(supervised_anchors=None))
        gate.check(10, _metrics())
    lines = [call.args[0] % call.args[1:] for call in info.call_args_list]
    assert gate.effective_step == 9
    assert [line for line in lines if line.startswith("FIRST_STEP_HEALTH")] == [
        "FIRST_STEP_HEALTH step=9 loss=2.500000 grad_norm=0.75 lr=0.0001 supervised_tokens=128 "
        "checkpoint=/ckpt/iter_0000007 (model, optimizer)"
    ]
    source.assert_called_once_with()


def test_a_run_whose_learning_rate_stays_zero_warns_at_the_end():
    gate = health.StepGate(lambda: "none")
    with mock.patch.object(health.logger, "warning") as warning:
        gate.finish()  # A finished run that is resumed has no steps.
        warning.assert_not_called()
        gate.check(1, _metrics(step_lr=0.0))
        gate.finish()
    warning.assert_called_once()


@pytest.mark.parametrize(
    "changes, status",
    [({}, "applied"), ({"step_lr": 0.0}, "zero_lr"), ({"grad_norm": NAN}, "skipped")],
)
def test_train_step_reports_the_learning_rate_and_the_update(changes, status):
    with (
        mock.patch.object(loop.logger, "info") as info,
        mock.patch.object(loop, "get_tb_writer", return_value=None),
    ):
        loop._write_training_metrics(_metrics(**changes), 1, 1)
    line = info.call_args.args[0] % info.call_args.args[1:]
    assert f" update={status} " in line
    assert f" lr={changes.get('step_lr', 1e-4):.3g} " in line


@pytest.mark.parametrize("warmup", [0.0, 0.5])
def test_the_optimizer_agrees_with_the_reported_update(warmup):
    model = torch.nn.Linear(4, 4).to(torch.bfloat16)
    optimizer = BF16Optimizer(model, lr=1e-2, warmup_ratio=warmup, total_steps=10)
    for value in (1.0, NAN, 1.0):
        before = [p.detach().clone() for p in optimizer.fp32_params]
        for p in model.parameters():
            p.grad = torch.full_like(p, value)
        step_lr = optimizer.get_learning_rate()
        grad_norm = optimizer.step().item()
        changed = any(
            not torch.equal(a, b) for a, b in zip(before, optimizer.fp32_params, strict=True)
        )
        status = health.update_status(_metrics(grad_norm=grad_norm, step_lr=step_lr))
        assert changed == (status == "applied")


def _train(steps, *, delayed=False, save_error=None, save_interval=0, save_per_epoch=False):
    """Run the real loop with trainers that return ``steps``, and give the saved steps."""
    args = SimpleNamespace(
        training_num_nodes=1,
        training_num_gpus_per_node=1,
        num_train_steps=len(steps),
        draft_accumulation_steps=1,
        steps_per_epoch=len(steps),
        num_epochs=1,
        global_batch_size=1,
        per_dp_rank_batch_size=1,
        prefetch_depth=0,
        enable_perf_metrics=False,
        save_interval=save_interval,
        checkpoint_dir="/out",
        save_per_epoch=save_per_epoch,
        max_checkpoints=1,
    )
    saved = []
    reported = [{**metrics, "_metrics_step": n} for n, metrics in enumerate(steps, 1)]
    results = iter(reported)
    pending = [{}]

    def flush():
        metrics, pending[0] = pending[0], {}
        return metrics

    def train(**_):
        if not delayed:
            return next(results)
        metrics, pending[0] = pending[0], next(results)
        return metrics

    def save(step, force_sync=False):
        saved.append(step)
        if save_error:
            raise save_error

    actor = mock.MagicMock()
    actor.get_global_step.remote.return_value = 0
    actor.train_from_queue.remote.side_effect = train
    group = mock.MagicMock(_actor_handlers=[actor])
    group.flush_pending_train_metrics.side_effect = lambda: [flush()]
    group.save_model.side_effect = save
    controller = mock.MagicMock()
    controller.get_full_status.remote.return_value = {
        "inference_speed": 0.0,
        "sample_pool_size": 0,
        "elapsed_seconds": 0.0,
        "avg_inference_speed": 0.0,
        "avg_training_speed": 0.0,
    }
    manager = mock.MagicMock()
    manager.flush_metrics.remote.return_value = {}
    state = eval_utils.EvalSetupState(
        eval_interval=0,
        eval_enabled=False,
        eval_cache_loaded=True,
        eval_cache_path=None,
        best_eval_score=0.0,
        eval_dispatch_bs=0,
        eval_dataset_size=0,
        dp_size=1,
    )
    error = None
    with (
        mock.patch.object(loop, "setup_eval", return_value=state),
        mock.patch.object(loop.ray, "get", side_effect=lambda value: value),
        mock.patch.object(loop, "tqdm"),
        mock.patch.object(loop, "get_tb_writer", return_value=None),
        mock.patch.object(loop, "update_checkpoint_eval_meta", return_value=0.0),
        mock.patch.object(loop, "_cleanup_old_checkpoints", return_value=0.0) as rotate,
    ):
        try:
            loop.training_loop(
                args, controller, manager, group, dataset_size=len(steps), eval_dataset_size=0
            )
        except health.TrainingUnhealthy as exc:
            error = exc
    return SimpleNamespace(
        error=error,
        saved=saved,
        rotations=rotate.call_count,
        trained=actor.train_from_queue.remote.call_count,
    )


@pytest.mark.parametrize("delayed", [False, True])
def test_the_loop_stops_at_the_first_bad_step_without_a_checkpoint(delayed):
    run = _train([_metrics(grad_norm=NAN)] * 5, delayed=delayed)
    assert "before any step" in str(run.error)
    # Eagle3 reports each step one step later.
    assert run.trained == (2 if delayed else 1)
    assert run.saved == []


@pytest.mark.parametrize("delayed", [False, True])
def test_the_loop_saves_without_rotation_before_it_stops_later(delayed):
    run = _train([_metrics()] + [_metrics(grad_norm=NAN)] * 5, delayed=delayed)
    assert "Stopped at step 4, after 3 bad steps" in str(run.error)
    assert run.saved == [5 if delayed else 4]
    assert run.rotations == 0


def test_the_last_delayed_step_is_checked_before_the_final_checkpoint():
    run = _train([_metrics(supervised_tokens=0)], delayed=True)
    assert "supervised_tokens is 0" in str(run.error)
    assert run.saved == []


@pytest.mark.parametrize("when", [{"save_interval": 1}, {"save_per_epoch": True}])
def test_a_delayed_step_is_checked_before_a_save_rotates_checkpoints(when):
    run = _train([_metrics(grad_norm=NAN)], delayed=True, **when)
    assert "before any step" in str(run.error)
    assert run.saved == [] and run.rotations == 0


def test_a_flush_before_each_save_checks_every_delayed_step():
    steps = [_metrics(), _metrics(), *[_metrics(grad_norm=NAN)] * 3]
    run = _train(steps, delayed=True, save_interval=2)
    assert "Stopped at step 5, after 3 bad steps" in str(run.error)
    assert run.saved == [2, 4, 5]


def test_a_failed_save_does_not_hide_why_the_run_stopped():
    run = _train([_metrics()] + [_metrics(grad_norm=NAN)] * 3, save_error=OSError("disk full"))
    assert "after 3 bad steps" in str(run.error)


def test_a_healthy_run_with_warmup_finishes():
    run = _train([_metrics(step_lr=0.0), _metrics(), _metrics()])
    assert run.error is None and run.trained == 3 and run.saved == [3]


def test_a_node_that_cannot_see_the_checkpoint_does_not_start_from_scratch(tmp_path):
    actor = SimpleNamespace(args=SimpleNamespace(load_path=str(tmp_path / "missing")))
    with pytest.raises(RuntimeError, match="No checkpoint to load at training.load_path"):
        checkpoint.load(actor)
    actor.args.load_path = None
    assert checkpoint.load(actor) is None


def _check_smoke_log(tmp_path, lines):
    script = re.search(
        r"\"\$\{lane_dir\}/step-losses.json\" <<'PY'\n(.*?)\nPY\n", SMOKE_SCRIPT.read_text(), re.S
    )[1]
    log = tmp_path / "train.log"
    log.write_text("\n".join(["num_train_steps=1", *lines]))
    command = [sys.executable, "-c", script, "dspark", str(log), str(tmp_path / "losses.json")]
    return subprocess.run(command, capture_output=True, text=True)


def _logged_lines(metrics):
    gate = health.StepGate(lambda: "none")
    with (
        mock.patch.object(loop.logger, "info") as info,
        mock.patch.object(loop, "get_tb_writer", return_value=None),
    ):
        loop._write_training_metrics(metrics, 1, 1)
        gate.check(1, metrics)
    return ["INFO " + call.args[0] % call.args[1:] for call in info.call_args_list]


def test_the_gpu_smoke_test_accepts_what_the_loop_logs(tmp_path):
    result = _check_smoke_log(tmp_path, _logged_lines(_metrics()))
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "old, new",
    [
        ("update=applied", "update=zero_lr"),
        ("grad_norm=0.75", "grad_norm=0"),
        ("supervised_tokens=128", "supervised_tokens=0"),
        ("anchors=32", "anchors=0"),
        (" lr=0.0001", ""),
        ("FIRST_STEP_HEALTH", "OTHER"),
    ],
)
def test_the_gpu_smoke_test_refuses_steps_that_do_not_train(tmp_path, old, new):
    lines = [line.replace(old, new) for line in _logged_lines(_metrics())]
    assert _check_smoke_log(tmp_path, lines).returncode != 0
