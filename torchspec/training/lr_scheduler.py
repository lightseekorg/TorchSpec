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

"""Unified learning rate schedulers for torchspec training."""

from __future__ import annotations

import math
from typing import Literal, NamedTuple, Optional

import torch
from torch.optim.lr_scheduler import LRScheduler

from torchspec.utils.logging import logger

DecayStyle = Literal["constant", "linear", "cosine", "inverse-square-root", "WSD"]
WSDDecayStyle = Literal["linear", "cosine", "exponential", "minus_sqrt"]

VALID_DECAY_STYLES: tuple[str, ...] = (
    "constant",
    "linear",
    "cosine",
    "inverse-square-root",
    "WSD",
)
VALID_WSD_DECAY_STYLES: tuple[str, ...] = (
    "linear",
    "cosine",
    "exponential",
    "minus_sqrt",
)


class LRSchedulerWithWarmup(LRScheduler):
    """Learning rate scheduler with warmup and multiple decay styles.

    Supports: constant, linear, cosine, inverse-square-root, and WSD (Warmup-Stable-Decay).

    Args:
        optimizer: The optimizer to schedule.
        max_lr: Maximum (peak) learning rate after warmup.
        total_steps: Total number of training steps.
        warmup_steps: Number of warmup steps (linear warmup from init_lr to max_lr).
        min_lr: Minimum learning rate after decay. Defaults to 0.0.
        init_lr: Initial learning rate at step 0. Defaults to 0.0.
        decay_style: Decay style after warmup. One of: constant, linear, cosine,
            inverse-square-root, WSD. Defaults to "cosine".
        wsd_decay_steps: For WSD style, number of steps for final decay phase.
        wsd_decay_style: For WSD style, decay curve in final phase.
        last_epoch: The index of last epoch. Defaults to -1.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_lr: float,
        total_steps: int,
        warmup_steps: int = 0,
        min_lr: float = 0.0,
        init_lr: float = 0.0,
        decay_style: DecayStyle = "cosine",
        wsd_decay_steps: Optional[int] = None,
        wsd_decay_style: Optional[WSDDecayStyle] = None,
        last_epoch: int = -1,
    ) -> None:
        self.max_lr = float(max_lr)
        self.min_lr = float(min_lr)
        self.init_lr = float(init_lr)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.decay_style = decay_style
        self.wsd_decay_steps = wsd_decay_steps
        self.wsd_decay_style = wsd_decay_style

        if self.decay_style not in VALID_DECAY_STYLES:
            raise ValueError(
                f"Unknown decay style: {self.decay_style!r}; "
                f"expected one of {', '.join(VALID_DECAY_STYLES)}"
            )
        if not math.isfinite(self.min_lr) or self.min_lr < 0.0:
            raise ValueError(f"min_lr must be finite and >= 0, got {self.min_lr}")
        if not math.isfinite(self.max_lr) or self.max_lr < self.min_lr:
            raise ValueError(
                f"max_lr must be finite and >= min_lr ({self.min_lr}), got {self.max_lr}"
            )
        if not math.isfinite(self.init_lr) or self.init_lr < 0.0 or self.init_lr > self.max_lr:
            raise ValueError(
                f"init_lr must be finite and in [0, max_lr] ([0, {self.max_lr}]), got {self.init_lr}"
            )
        if self.total_steps <= 0:
            raise ValueError(f"total_steps must be positive, got {self.total_steps}")
        if self.warmup_steps < 0 or self.warmup_steps >= self.total_steps:
            raise ValueError(
                f"warmup_steps must be in [0, total_steps) ([0, {self.total_steps})), "
                f"got {self.warmup_steps}"
            )

        if self.decay_style == "WSD":
            if self.wsd_decay_steps is None:
                raise ValueError("WSD decay requires wsd_decay_steps")
            self.wsd_decay_steps = int(self.wsd_decay_steps)
            max_wsd_steps = self.total_steps - self.warmup_steps
            if self.wsd_decay_steps <= 0 or self.wsd_decay_steps > max_wsd_steps:
                raise ValueError(
                    f"wsd_decay_steps must be in [1, total_steps - warmup_steps] "
                    f"([1, {max_wsd_steps}]), got {self.wsd_decay_steps}"
                )
            if self.wsd_decay_style not in VALID_WSD_DECAY_STYLES:
                raise ValueError(
                    f"Unknown WSD decay style: {self.wsd_decay_style!r}; "
                    f"expected one of {', '.join(VALID_WSD_DECAY_STYLES)}"
                )

        super().__init__(optimizer, last_epoch)

        logger.debug(
            f"LR scheduler: decay_style={decay_style}, warmup={warmup_steps}, total={total_steps}"
        )

    def _get_lr_for_group(self, param_group: dict) -> float:
        """Compute learning rate for a specific parameter group."""
        max_lr = param_group.get("max_lr", self.max_lr)
        min_lr = param_group.get("min_lr", self.min_lr)
        step = self.last_epoch

        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return self.init_lr + (max_lr - self.init_lr) * step / self.warmup_steps

        if self.decay_style == "constant":
            return max_lr

        if step > self.total_steps:
            return min_lr

        if self.decay_style == "inverse-square-root":
            warmup_steps = max(self.warmup_steps, 1)
            num_steps = max(step, 1)
            lr = max_lr * warmup_steps**0.5 / (num_steps**0.5)
            return max(min_lr, lr)

        num_steps_ = step - self.warmup_steps
        decay_steps_ = self.total_steps - self.warmup_steps
        decay_ratio = float(num_steps_) / float(decay_steps_)
        decay_ratio = max(0.0, min(1.0, decay_ratio))

        delta_lr = max_lr - min_lr

        if self.decay_style == "linear":
            coeff = 1.0 - decay_ratio
        elif self.decay_style == "cosine":
            coeff = 0.5 * (math.cos(math.pi * decay_ratio) + 1.0)
        elif self.decay_style == "WSD":
            coeff = self._compute_wsd_coeff(step, decay_ratio)
        else:
            raise ValueError(f"Unknown decay style: {self.decay_style}")

        return min_lr + coeff * delta_lr

    def _compute_wsd_coeff(self, step: int, decay_ratio: float) -> float:
        """Compute coefficient for WSD (Warmup-Stable-Decay) schedule."""
        wsd_anneal_start = self.total_steps - self.wsd_decay_steps
        if step <= wsd_anneal_start:
            return 1.0

        wsd_steps = step - wsd_anneal_start
        wsd_ratio = float(wsd_steps) / float(self.wsd_decay_steps)

        if self.wsd_decay_style == "linear":
            return 1.0 - wsd_ratio
        elif self.wsd_decay_style == "cosine":
            return 0.5 * (math.cos(math.pi * wsd_ratio) + 1.0)
        elif self.wsd_decay_style == "exponential":
            return (2.0 * math.pow(0.5, wsd_ratio)) - 1.0
        elif self.wsd_decay_style == "minus_sqrt":
            return 1.0 - math.sqrt(wsd_ratio)
        else:
            raise ValueError(f"Unknown WSD decay style: {self.wsd_decay_style}")

    def get_lr(self) -> list[float]:
        return [self._get_lr_for_group(group) for group in self.optimizer.param_groups]

    def load_state_dict(self, state_dict: dict) -> None:
        """Restore scheduler state while preserving a valid WSD style across legacy checkpoints.

        Pre-fix DFlash WSD checkpoints serialized ``wsd_decay_style=None`` during the warmup
        and stable phases. Keep the scheduler's configured valid ``wsd_decay_style`` (or
        ``"cosine"`` if none was configured) when a loaded WSD checkpoint carries ``None`` so
        resuming into the decay phase does not raise ``ValueError``.
        """
        prior_wsd_style = self.wsd_decay_style
        super().load_state_dict(state_dict)
        if self.decay_style == "WSD" and self.wsd_decay_style is None:
            fallback_style = (
                prior_wsd_style if prior_wsd_style in VALID_WSD_DECAY_STYLES else "cosine"
            )
            logger.warning(
                "Checkpoint LR scheduler state has wsd_decay_style=None for WSD schedule; "
                f"preserving wsd_decay_style={fallback_style!r}."
            )
            self.wsd_decay_style = fallback_style


def CosineAnnealingWarmupLR(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 0,
    eta_min: float = 0.0,
    last_epoch: int = -1,
) -> LRSchedulerWithWarmup:
    """Convenience constructor for cosine annealing with linear warmup.

    This is equivalent to LRSchedulerWithWarmup with decay_style="cosine".
    """
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    max_lr = max(base_lrs)

    return LRSchedulerWithWarmup(
        optimizer,
        max_lr=max_lr,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr=eta_min,
        init_lr=0.0,
        decay_style="cosine",
        last_epoch=last_epoch,
    )


def get_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    max_lr: float,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr: float = 0.0,
    init_lr: float = 0.0,
    decay_style: DecayStyle = "cosine",
    wsd_decay_steps: Optional[int] = None,
    wsd_decay_style: Optional[WSDDecayStyle] = None,
    last_epoch: int = -1,
) -> LRSchedulerWithWarmup:
    """Factory function to create a learning rate scheduler.

    Args:
        optimizer: The optimizer to schedule.
        max_lr: Maximum (peak) learning rate after warmup.
        total_steps: Total number of training steps.
        warmup_steps: Number of warmup steps.
        min_lr: Minimum learning rate after decay.
        init_lr: Initial learning rate at step 0.
        decay_style: One of: constant, linear, cosine, inverse-square-root, WSD.
        wsd_decay_steps: For WSD style, number of steps for final decay.
        wsd_decay_style: For WSD style, decay curve type.
        last_epoch: The index of last epoch.

    Returns:
        Configured LRSchedulerWithWarmup instance.
    """
    return LRSchedulerWithWarmup(
        optimizer,
        max_lr=max_lr,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr=min_lr,
        init_lr=init_lr,
        decay_style=decay_style,
        wsd_decay_steps=wsd_decay_steps,
        wsd_decay_style=wsd_decay_style,
        last_epoch=last_epoch,
    )


class _WSDDecaySettings(NamedTuple):
    ratio_key: str
    ratio: float
    style_key: str
    style: str


def _wsd_decay_settings(args, prefer_dflash_keys: bool) -> _WSDDecaySettings:
    """Resolve each WSD setting separately, retaining the key that supplied it."""

    def setting(name, default):
        if prefer_dflash_keys:
            value = getattr(args, name, None)
            if value is not None:
                return name, value
        key = f"lr_{name}"
        value = getattr(args, key, None)
        return key, default if value is None else value

    ratio_key, wsd_ratio = setting("wsd_decay_ratio", 0.2)
    style_key, wsd_style = setting("wsd_decay_style", "cosine")
    if isinstance(wsd_ratio, bool) or not math.isfinite(float(wsd_ratio)):
        raise ValueError(f"{ratio_key} must be a finite number, got {wsd_ratio!r}")
    wsd_ratio_f = float(wsd_ratio)
    # Truncating first can hide an oversized ratio (e.g. int(4 * 1.1) == 4).
    if wsd_ratio_f > 1.0:
        raise ValueError(f"{ratio_key} must be <= 1, got {wsd_ratio!r}")
    return _WSDDecaySettings(
        ratio_key=ratio_key, ratio=wsd_ratio_f, style_key=style_key, style=wsd_style
    )


def validate_wsd_decay_config(args, *, prefer_dflash_keys: bool) -> None:
    """Check the selected WSD fields before dataset-dependent step counts are available."""
    settings = _wsd_decay_settings(args, prefer_dflash_keys)
    if settings.ratio <= 0:
        raise ValueError(f"{settings.ratio_key} must be > 0, got {settings.ratio!r}")
    if settings.style not in VALID_WSD_DECAY_STYLES:
        raise ValueError(
            f"{settings.style_key} must be one of {', '.join(VALID_WSD_DECAY_STYLES)}, "
            f"got {settings.style!r}"
        )


def validate_lr_config(args, *, prefer_dflash_keys: bool) -> None:
    """Check the learning rate settings that the scheduler would refuse after startup."""
    if args.lr_decay_style not in VALID_DECAY_STYLES:
        raise ValueError(
            f"training.lr_decay_style must be one of {', '.join(VALID_DECAY_STYLES)}, "
            f"got {args.lr_decay_style!r}"
        )
    if not 0.0 <= args.min_lr <= args.learning_rate:
        raise ValueError(
            f"training.min_lr must be in [0, training.learning_rate] ([0, {args.learning_rate}]), "
            f"got {args.min_lr}"
        )
    warmup = args.warmup_ratio
    if not 0.0 <= warmup < 1.0:
        raise ValueError(f"training.warmup_ratio must be in [0, 1), got {warmup}")

    # num_epochs decides the length of a run without num_train_steps.
    length_key = "num_epochs" if args.num_train_steps is None else "num_train_steps"
    for key in ("lr_total_steps", length_key):
        value = getattr(args, key)
        if value is not None and value <= 0:
            raise ValueError(f"training.{key} must be positive, got {value}")
    if args.lr_decay_style != "WSD":
        return
    validate_wsd_decay_config(args, prefer_dflash_keys=prefer_dflash_keys)
    settings = _wsd_decay_settings(args, prefer_dflash_keys)
    total_steps = args.num_train_steps if args.lr_total_steps is None else args.lr_total_steps
    if total_steps is not None:
        decay_steps, _ = resolve_wsd_decay_params(
            args, total_steps, prefer_dflash_keys=prefer_dflash_keys
        )
        fits = int(warmup * total_steps) + decay_steps <= total_steps
    else:  # The dataset size decides the steps.
        fits = warmup + settings.ratio <= 1.0
    if not fits:
        raise ValueError(
            f"training.warmup_ratio ({warmup}) and training.{settings.ratio_key} "
            f"({settings.ratio}) must not sum to more than 1"
        )


def resolve_wsd_decay_params(
    args,
    total_steps: Optional[int],
    *,
    prefer_dflash_keys: bool = False,
) -> tuple[Optional[int], Optional[str]]:
    """Resolve ``(wsd_decay_steps, wsd_decay_style)`` for WSD schedules.

    ``TrainingConfig`` exposes both ``lr_wsd_decay_*`` (default ``0.2`` / ``"cosine"``)
    and DFlash-specific ``wsd_decay_*`` (both ``None`` by default). Using explicit
    ``None`` fallbacks lets DFlash honor ``lr_wsd_decay_*`` when ``wsd_decay_*`` is
    unset and prevents ``wsd_decay_style=None`` from crashing late in training.
    """
    if getattr(args, "lr_decay_style", "cosine") != "WSD" or not total_steps or total_steps <= 0:
        return None, None

    settings = _wsd_decay_settings(args, prefer_dflash_keys)
    wsd_decay_steps = int(settings.ratio * total_steps)
    if settings.ratio > 0.0:
        # Short runs (e.g. 1-4 steps with default 0.2 ratio) floor to 0; keep positive ratios valid
        # while still letting zero or negative steps fail scheduler validation.
        wsd_decay_steps = max(1, wsd_decay_steps)
    return wsd_decay_steps, settings.style


def get_lr_scheduler_from_args(args, optimizer: torch.optim.Optimizer) -> LRSchedulerWithWarmup:
    """Create scheduler from training args namespace (for FSDP actor compatibility).

    Args:
        args: Training arguments with lr scheduling config.
        optimizer: Optimizer bound to the model.

    Returns:
        Configured LRSchedulerWithWarmup instance.
    """
    train_iters = (
        args.num_inference
        * args.inference_batch_size
        * args.n_samples_per_prompt
        // (args.per_dp_rank_batch_size * args.dp_size)
    )
    args.train_iters = train_iters

    lr_decay_iters = getattr(args, "lr_decay_iters", None) or train_iters
    args.lr_decay_iters = lr_decay_iters

    if getattr(args, "lr_warmup_fraction", None) is not None:
        warmup_steps = int(args.lr_warmup_fraction * lr_decay_iters)
    else:
        warmup_steps = getattr(args, "lr_warmup_iters", 0)

    decay_style = getattr(args, "lr_decay_style", "cosine")
    wsd_decay_steps = getattr(args, "lr_wsd_decay_iters", None)
    wsd_decay_style = getattr(args, "lr_wsd_decay_style", None)
    if decay_style == "WSD" and wsd_decay_style is None:
        wsd_decay_style = "cosine"

    return LRSchedulerWithWarmup(
        optimizer,
        max_lr=args.learning_rate,
        total_steps=lr_decay_iters,
        warmup_steps=warmup_steps,
        min_lr=getattr(args, "min_lr", 0.0),
        init_lr=getattr(args, "lr_warmup_init", 0.0),
        decay_style=decay_style,
        wsd_decay_steps=wsd_decay_steps,
        wsd_decay_style=wsd_decay_style,
    )
