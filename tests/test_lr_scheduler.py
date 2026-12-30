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

"""CPU unit tests for LRSchedulerWithWarmup and WSD schedule resolution."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from torchspec.config.train_config import Config, TrainingConfig, config_to_flat_args, load_config
from torchspec.training import lr_scheduler as lr_mod
from torchspec.training.checkpoint import LRSchedulerState
from torchspec.training.lr_scheduler import (
    CosineAnnealingWarmupLR,
    LRSchedulerWithWarmup,
    get_lr_scheduler,
    get_lr_scheduler_from_args,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_optimizer(lr: float = 1e-3) -> torch.optim.SGD:
    param = torch.nn.Parameter(torch.zeros(1))
    return torch.optim.SGD([param], lr=lr)


def _step_to(scheduler: LRSchedulerWithWarmup, target_step: int) -> float:
    while scheduler.last_epoch < target_step:
        scheduler.optimizer.step()
        scheduler.step()
    return scheduler.get_last_lr()[0]


def test_warmup_and_cosine_decay_curve():
    opt = _make_optimizer(lr=1e-3)
    sched = LRSchedulerWithWarmup(
        opt,
        max_lr=1e-3,
        total_steps=100,
        warmup_steps=10,
        min_lr=1e-4,
        init_lr=0.0,
        decay_style="cosine",
    )

    assert opt.param_groups[0]["initial_lr"] == pytest.approx(1e-3)
    assert sched.base_lrs == [pytest.approx(1e-3)]
    assert sched.get_last_lr()[0] == pytest.approx(0.0)
    assert _step_to(sched, 5) == pytest.approx(5e-4)
    assert _step_to(sched, 10) == pytest.approx(1e-3)
    assert _step_to(sched, 55) == pytest.approx(5.5e-4)
    assert _step_to(sched, 100) == pytest.approx(1e-4)
    assert _step_to(sched, 120) == pytest.approx(1e-4)


@pytest.mark.parametrize("wsd_style", ["linear", "cosine", "exponential", "minus_sqrt"])
def test_wsd_schedule_warmup_stable_and_decay_phases(wsd_style: str):
    opt = _make_optimizer(lr=1e-3)
    sched = LRSchedulerWithWarmup(
        opt,
        max_lr=1e-3,
        total_steps=100,
        warmup_steps=10,
        min_lr=1e-4,
        decay_style="WSD",
        wsd_decay_steps=20,
        wsd_decay_style=wsd_style,
    )

    assert _step_to(sched, 10) == pytest.approx(1e-3)
    assert _step_to(sched, 80) == pytest.approx(1e-3)
    mid_lr = _step_to(sched, 90)
    assert 1e-4 < mid_lr < 1e-3
    assert _step_to(sched, 100) == pytest.approx(1e-4)
    assert _step_to(sched, 105) == pytest.approx(1e-4)


def test_invalid_decay_style_rejected_at_init_even_with_warmup():
    opt = _make_optimizer(lr=1e-3)
    with pytest.raises(ValueError, match="Unknown decay style"):
        LRSchedulerWithWarmup(
            opt,
            max_lr=1e-3,
            total_steps=100,
            warmup_steps=10,
            decay_style="cos",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_wsd_style", [None, "", "quadratic"])
def test_wsd_invalid_or_missing_style_rejected_at_init(bad_wsd_style):
    opt = _make_optimizer(lr=1e-3)
    with pytest.raises(ValueError, match="Unknown WSD decay style"):
        LRSchedulerWithWarmup(
            opt,
            max_lr=1e-3,
            total_steps=100,
            warmup_steps=10,
            decay_style="WSD",
            wsd_decay_steps=20,
            wsd_decay_style=bad_wsd_style,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("bad_wsd_steps", [0, -5, 91])
def test_wsd_invalid_decay_steps_rejected_at_init(bad_wsd_steps: int):
    opt = _make_optimizer(lr=1e-3)
    with pytest.raises(ValueError, match="wsd_decay_steps"):
        LRSchedulerWithWarmup(
            opt,
            max_lr=1e-3,
            total_steps=100,
            warmup_steps=10,
            decay_style="WSD",
            wsd_decay_steps=bad_wsd_steps,
            wsd_decay_style="cosine",
        )


def test_wsd_allows_zero_stable_steps_when_warmup_plus_decay_equals_total():
    opt = _make_optimizer(lr=1e-3)
    sched = LRSchedulerWithWarmup(
        opt,
        max_lr=1e-3,
        total_steps=100,
        warmup_steps=20,
        min_lr=0.0,
        decay_style="WSD",
        wsd_decay_steps=80,
        wsd_decay_style="linear",
    )

    assert _step_to(sched, 20) == pytest.approx(1e-3)
    assert _step_to(sched, 60) == pytest.approx(5e-4)
    assert _step_to(sched, 100) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"warmup_steps": -1}, "warmup_steps"),
        ({"init_lr": -1e-4}, "init_lr"),
        ({"max_lr": float("nan")}, "max_lr"),
        ({"min_lr": math.inf}, "min_lr"),
    ],
)
def test_invalid_numeric_schedule_bounds_rejected_at_init(kwargs: dict, pattern: str):
    opt = _make_optimizer(lr=1e-3)
    params = dict(max_lr=1e-3, total_steps=100, warmup_steps=10)
    params.update(kwargs)
    with pytest.raises(ValueError, match=pattern):
        LRSchedulerWithWarmup(opt, **params)


def test_resolve_wsd_decay_params_handles_default_training_config_for_dflash_and_eagle3():
    cfg = TrainingConfig(lr_decay_style="WSD")
    assert cfg.wsd_decay_ratio is None
    assert cfg.wsd_decay_style is None
    assert cfg.lr_wsd_decay_ratio == 0.2
    assert cfg.lr_wsd_decay_style == "cosine"

    dflash_steps, dflash_style = lr_mod.resolve_wsd_decay_params(
        cfg, total_steps=100, prefer_dflash_keys=True
    )
    assert (dflash_steps, dflash_style) == (20, "cosine")

    # End-to-end: the resolved DFlash params must survive the entire schedule through decay.
    opt = _make_optimizer(lr=cfg.learning_rate)
    sched = get_lr_scheduler(
        opt,
        max_lr=cfg.learning_rate,
        total_steps=100,
        warmup_steps=10,
        decay_style="WSD",
        wsd_decay_steps=dflash_steps,
        wsd_decay_style=dflash_style,
    )
    assert _step_to(sched, 100) == pytest.approx(0.0)

    # When DFlash wsd_decay_* keys are left unset (None), DFlash honors lr_wsd_decay_*.
    cfg_lr_keys = TrainingConfig(
        lr_decay_style="WSD",
        lr_wsd_decay_ratio=0.4,
        lr_wsd_decay_style="linear",
    )
    assert lr_mod.resolve_wsd_decay_params(
        cfg_lr_keys, total_steps=100, prefer_dflash_keys=True
    ) == (40, "linear")

    # Verify the same fallback through OmegaConf load_config + config_to_flat_args.
    loaded_cfg = load_config(
        cli_args=[
            "training.lr_decay_style=WSD",
            "training.lr_wsd_decay_ratio=0.4",
            "training.lr_wsd_decay_style=linear",
        ]
    )
    flat_args = config_to_flat_args(loaded_cfg)
    assert flat_args.wsd_decay_ratio is None
    assert flat_args.wsd_decay_style is None
    assert lr_mod.resolve_wsd_decay_params(flat_args, total_steps=100, prefer_dflash_keys=True) == (
        40,
        "linear",
    )

    # Explicit DFlash wsd_decay_* takes precedence over lr_wsd_decay_*.
    cfg_explicit = TrainingConfig(
        lr_decay_style="WSD",
        wsd_decay_ratio=0.3,
        wsd_decay_style="exponential",
        lr_wsd_decay_ratio=0.4,
        lr_wsd_decay_style="linear",
    )
    assert lr_mod.resolve_wsd_decay_params(
        cfg_explicit, total_steps=100, prefer_dflash_keys=True
    ) == (30, "exponential")

    # Zero ratio is not silently masked by default 0.2.
    cfg_zero_ratio = TrainingConfig(lr_decay_style="WSD", wsd_decay_ratio=0.0)
    assert lr_mod.resolve_wsd_decay_params(
        cfg_zero_ratio, total_steps=100, prefer_dflash_keys=True
    ) == (0, "cosine")

    # EAGLE3 path falls back cleanly even if lr_wsd_decay_style is explicitly None.
    ns = SimpleNamespace(lr_decay_style="WSD", lr_wsd_decay_ratio=0.25, lr_wsd_decay_style=None)
    assert lr_mod.resolve_wsd_decay_params(ns, total_steps=80, prefer_dflash_keys=False) == (
        20,
        "cosine",
    )

    # Schema default remains compatible with OmegaConf structured Config.
    from omegaconf import OmegaConf

    schema = OmegaConf.structured(Config)
    assert schema.training.wsd_decay_ratio is None
    assert schema.training.lr_wsd_decay_ratio == 0.2


@pytest.mark.parametrize("configured_style", ["cosine", "linear"])
def test_load_state_dict_preserves_valid_wsd_style_for_legacy_none_checkpoint(
    configured_style: str,
):
    """Resuming a pre-fix DFlash WSD checkpoint with saved wsd_decay_style=None
    must preserve the scheduler's valid configured style instead of crashing at decay."""
    ref_opt = _make_optimizer(lr=1e-3)
    ref_sched = LRSchedulerWithWarmup(
        ref_opt,
        max_lr=1e-3,
        total_steps=100,
        warmup_steps=10,
        min_lr=1e-4,
        decay_style="WSD",
        wsd_decay_steps=20,
        wsd_decay_style=configured_style,
    )
    assert _step_to(ref_sched, 50) == pytest.approx(1e-3)

    # Simulate a legacy pre-fix DFlash checkpoint serialized during the stable phase.
    legacy_state = dict(ref_sched.state_dict())
    legacy_state["wsd_decay_style"] = None

    resumed_opt = _make_optimizer(lr=1e-3)
    resumed_sched = LRSchedulerWithWarmup(
        resumed_opt,
        max_lr=1e-3,
        total_steps=100,
        warmup_steps=10,
        min_lr=1e-4,
        decay_style="WSD",
        wsd_decay_steps=20,
        wsd_decay_style=configured_style,
    )
    LRSchedulerState(resumed_sched).load_state_dict({"lr_scheduler": legacy_state})

    assert legacy_state["wsd_decay_style"] is None
    assert resumed_sched.last_epoch == 50
    assert resumed_sched.wsd_decay_style == configured_style

    for step in (80, 85, 90, 100, 105):
        assert _step_to(resumed_sched, step) == pytest.approx(_step_to(ref_sched, step))


def test_load_state_dict_restores_saved_valid_wsd_style_and_keeps_non_wsd_none():
    saved_opt = _make_optimizer(lr=1e-3)
    saved_sched = LRSchedulerWithWarmup(
        saved_opt,
        max_lr=1e-3,
        total_steps=100,
        warmup_steps=10,
        min_lr=1e-4,
        decay_style="WSD",
        wsd_decay_steps=20,
        wsd_decay_style="linear",
    )
    _step_to(saved_sched, 50)
    saved_state = saved_sched.state_dict()

    # A valid saved style in the checkpoint should still be restored normally.
    resumed_opt = _make_optimizer(lr=1e-3)
    resumed_sched = LRSchedulerWithWarmup(
        resumed_opt,
        max_lr=1e-3,
        total_steps=100,
        warmup_steps=10,
        min_lr=1e-4,
        decay_style="WSD",
        wsd_decay_steps=20,
        wsd_decay_style="cosine",
    )
    resumed_sched.load_state_dict(saved_state)
    assert resumed_sched.wsd_decay_style == "linear"
    assert _step_to(resumed_sched, 90) == pytest.approx(_step_to(saved_sched, 90))

    # Non-WSD checkpoints retain wsd_decay_style=None untouched.
    cos_opt = _make_optimizer(lr=1e-3)
    cos_sched = LRSchedulerWithWarmup(
        cos_opt, max_lr=1e-3, total_steps=100, warmup_steps=10, decay_style="cosine"
    )
    _step_to(cos_sched, 25)
    cos_resumed = LRSchedulerWithWarmup(
        _make_optimizer(lr=1e-3),
        max_lr=1e-3,
        total_steps=100,
        warmup_steps=10,
        decay_style="cosine",
    )
    cos_resumed.load_state_dict(cos_sched.state_dict())
    assert cos_resumed.decay_style == "cosine"
    assert cos_resumed.wsd_decay_style is None

    # Loading a legacy WSD checkpoint into a non-WSD-initialized instance still falls back to cosine.
    legacy_state = dict(saved_state)
    legacy_state["wsd_decay_style"] = None
    fallback_sched = LRSchedulerWithWarmup(
        _make_optimizer(lr=1e-3),
        max_lr=1e-3,
        total_steps=100,
        warmup_steps=10,
        decay_style="cosine",
    )
    fallback_sched.load_state_dict(legacy_state)
    assert fallback_sched.decay_style == "WSD"
    assert fallback_sched.wsd_decay_style == "cosine"
    assert _step_to(fallback_sched, 100) == pytest.approx(1e-4)


@pytest.mark.parametrize("num_train_steps", [1, 2, 3, 4])
@pytest.mark.parametrize("prefer_dflash_keys", [True, False])
def test_short_wsd_runs_with_positive_default_ratio_clamp_to_one_decay_step(
    num_train_steps: int, prefer_dflash_keys: bool
):
    from torchspec.controller.setup import auto_calculate_training_steps

    cfg = TrainingConfig(lr_decay_style="WSD", num_train_steps=num_train_steps)
    args = SimpleNamespace(
        global_batch_size=2,
        per_dp_rank_batch_size=2,
        dp_size=1,
        draft_accumulation_steps=1,
        num_train_steps=cfg.num_train_steps,
        lr_total_steps=cfg.lr_total_steps,
        num_epochs=cfg.num_epochs,
        lr_decay_style=cfg.lr_decay_style,
        wsd_decay_ratio=cfg.wsd_decay_ratio,
        wsd_decay_style=cfg.wsd_decay_style,
        lr_wsd_decay_ratio=cfg.lr_wsd_decay_ratio,
        lr_wsd_decay_style=cfg.lr_wsd_decay_style,
        warmup_ratio=cfg.warmup_ratio,
    )
    auto_calculate_training_steps(args, dataset_size=8)
    assert args.lr_total_steps == num_train_steps

    wsd_steps, wsd_style = lr_mod.resolve_wsd_decay_params(
        args, total_steps=args.lr_total_steps, prefer_dflash_keys=prefer_dflash_keys
    )
    assert (wsd_steps, wsd_style) == (1, "cosine")

    opt = _make_optimizer(lr=cfg.learning_rate)
    sched = LRSchedulerWithWarmup(
        opt,
        max_lr=cfg.learning_rate,
        total_steps=args.lr_total_steps,
        warmup_steps=int(args.warmup_ratio * args.lr_total_steps),
        min_lr=0.0,
        decay_style="WSD",
        wsd_decay_steps=wsd_steps,
        wsd_decay_style=wsd_style,
    )
    assert _step_to(sched, num_train_steps) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("ratio", "total_steps"),
    [(0.0, 4), (0.0, 100), (-0.05, 4), (-0.2, 100)],
)
def test_wsd_zero_or_negative_ratio_still_rejected(ratio: float, total_steps: int):
    cfg = TrainingConfig(
        lr_decay_style="WSD",
        wsd_decay_ratio=ratio,
        lr_wsd_decay_ratio=ratio,
    )
    for prefer_dflash_keys in (True, False):
        wsd_steps, wsd_style = lr_mod.resolve_wsd_decay_params(
            cfg, total_steps=total_steps, prefer_dflash_keys=prefer_dflash_keys
        )
        opt = _make_optimizer(lr=cfg.learning_rate)
        with pytest.raises(ValueError, match="wsd_decay_steps"):
            LRSchedulerWithWarmup(
                opt,
                max_lr=cfg.learning_rate,
                total_steps=total_steps,
                warmup_steps=0,
                decay_style="WSD",
                wsd_decay_steps=wsd_steps,
                wsd_decay_style=wsd_style,
            )


def test_wsd_can_decay_for_the_entire_run():
    cfg = TrainingConfig(lr_decay_style="WSD", lr_wsd_decay_ratio=1.0)
    assert lr_mod.resolve_wsd_decay_params(cfg, total_steps=4) == (4, "cosine")


@pytest.mark.parametrize(
    ("prefer_dflash_keys", "ratio_key"),
    [(False, "lr_wsd_decay_ratio"), (True, "lr_wsd_decay_ratio"), (True, "wsd_decay_ratio")],
)
@pytest.mark.parametrize(
    ("ratio", "requirement"),
    [
        (math.nextafter(1.0, math.inf), "<= 1"),
        (1.1, "<= 1"),
        (1.5, "<= 1"),
        (math.nan, "a finite number"),
        (math.inf, "a finite number"),
        (-math.inf, "a finite number"),
        (True, "a finite number"),
        (False, "a finite number"),
    ],
)
def test_wsd_ratio_error_names_effective_key(prefer_dflash_keys, ratio_key, ratio, requirement):
    # EAGLE3 ignores the DFlash override. DFlash falls back only when it is unset.
    cfg = TrainingConfig(lr_decay_style="WSD", wsd_decay_ratio=None if prefer_dflash_keys else 0.25)
    setattr(cfg, ratio_key, ratio)
    with pytest.raises(ValueError) as exc:
        lr_mod.resolve_wsd_decay_params(cfg, total_steps=4, prefer_dflash_keys=prefer_dflash_keys)
    assert str(exc.value) == f"{ratio_key} must be {requirement}, got {ratio!r}"


def test_get_lr_scheduler_from_args_wsd_defaults_style_and_cosine_helper():
    opt = _make_optimizer(lr=2e-3)
    args = SimpleNamespace(
        num_inference=10,
        inference_batch_size=4,
        n_samples_per_prompt=1,
        per_dp_rank_batch_size=2,
        dp_size=1,
        learning_rate=2e-3,
        lr_warmup_iters=2,
        lr_decay_style="WSD",
        lr_wsd_decay_iters=5,
        lr_wsd_decay_style=None,
    )
    sched = get_lr_scheduler_from_args(args, opt)
    assert sched.wsd_decay_style == "cosine"
    assert _step_to(sched, 20) == pytest.approx(0.0)

    opt2 = _make_optimizer(lr=5e-4)
    cos = CosineAnnealingWarmupLR(opt2, total_steps=10, warmup_steps=2, eta_min=1e-4)
    assert _step_to(cos, 10) == pytest.approx(1e-4)


def test_trainers_pass_wsd_params_directly_to_bf16_optimizer():
    """DFlash and EAGLE3 trainers pass WSD params into BF16Optimizer directly
    instead of replacing self.optimizer.scheduler after init (which zeroed initial_lr)."""
    for rel_path in (
        "torchspec/training/dflash_trainer.py",
        "torchspec/training/eagle3_trainer.py",
    ):
        source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)

        bf16_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "BF16Optimizer"
        ]
        assert len(bf16_calls) == 1, rel_path
        kw_names = {kw.arg for kw in bf16_calls[0].keywords}
        assert {"wsd_decay_steps", "wsd_decay_style"}.issubset(kw_names), rel_path

        # Neither trainer should mutate self.optimizer.scheduler after BF16Optimizer init.
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and target.attr == "scheduler"
                        and isinstance(target.value, ast.Attribute)
                        and target.value.attr == "optimizer"
                    ):
                        pytest.fail(f"{rel_path} reassigns self.optimizer.scheduler after init")
