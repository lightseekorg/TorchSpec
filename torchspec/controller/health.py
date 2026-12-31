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


"""Stops a run whose optimizer steps do not train the draft."""

import math
from typing import Callable

from torchspec.utils.logging import logger

# A few bad batches can recover, but the LR schedule advances while the updates are skipped.
MAX_BAD_STEPS = 10
# With deferred tokenization, a small batch can have no supervision by chance. If half of all steps
# had none, 20 in a row would stop about 1 in 200 runs of 10,000 steps.
MAX_UNSUPERVISED_STEPS = 20

SUPERVISION = ("supervised_tokens", "supervised_anchors")


class TrainingUnhealthy(RuntimeError):
    """The optimizer steps do not train the draft, so the run stopped."""


def update_status(metrics: dict) -> str:
    """What the optimizer did with the weights in this step."""
    if not math.isfinite(metrics.get("train/grad_norm", 0.0)):
        return "skipped"
    return "applied" if metrics["train/step_lr"] > 0 else "zero_lr"


class StepGate:
    """Checks every optimizer step, and reports the first one that trains the draft.

    ``MAX_BAD_STEPS`` bad steps in a row stop the run. In a new run, one is enough until a step has
    trained the draft, because the setup is wrong. Steps that only lack supervision have their own
    limits: ``MAX_BAD_STEPS`` until then, and ``MAX_UNSUPERVISED_STEPS`` later.
    """

    def __init__(self, checkpoint_source: Callable[[], str], *, resumed: bool = False):
        self._checkpoint_source = checkpoint_source
        self._resumed = resumed
        self._broken_steps = 0
        self._unsupervised_steps = 0
        self._last_step: int | None = None
        self.effective_step: int | None = None

    @property
    def bad_steps(self) -> int:
        """Bad steps since the last good one."""
        return self._broken_steps + self._unsupervised_steps

    def check(self, step: int, metrics: dict) -> None:
        if "train/step_lr" not in metrics:
            return
        self._last_step = step
        problem = self._problem(metrics)
        if problem is None:
            self._broken_steps = self._unsupervised_steps = 0
            if self.effective_step is None:
                self._report_healthy(step, metrics)
            return

        untrained = self.effective_step is None and not self._resumed
        if self._lacks_supervision(metrics):
            self._unsupervised_steps += 1
            count = self._unsupervised_steps
            limit = MAX_BAD_STEPS if untrained else MAX_UNSUPERVISED_STEPS
        else:
            self._broken_steps += 1
            count, limit = self._broken_steps, MAX_BAD_STEPS
        if untrained and self._broken_steps:
            raise TrainingUnhealthy(
                f"Stopped at step {step}, before any step trained the draft: {problem}"
            )
        if count >= limit:
            raise TrainingUnhealthy(
                f"Stopped at step {step}, after {count} bad steps in a row: {problem}"
            )
        logger.warning(
            "Step %d did not train the draft (%d in a row, the run stops at %d): %s",
            step,
            count,
            limit,
            problem,
        )

    def finish(self) -> None:
        if self._last_step is not None and self.effective_step is None:
            logger.warning(
                "No step of this run trained the draft, up to the last one, %d",
                self._last_step,
            )

    @staticmethod
    def _lacks_supervision(metrics: dict) -> bool:
        return any(metrics.get(f"train/{name}", 1) <= 0 for name in SUPERVISION)

    @staticmethod
    def _problem(metrics: dict) -> str | None:
        # Without supervision the loss and gradients are also 0 or NaN, so name the cause first.
        for name in SUPERVISION:
            if metrics.get(f"train/{name}", 1) <= 0:
                return f"{name} is 0. Check the loss mask, the chat template and min_loss_tokens"
        for name in ("avg_loss", "grad_norm"):
            value = metrics[f"train/{name}"]
            if not math.isfinite(value):
                return f"{name} is {value}"
        if metrics["train/grad_norm"] == 0:
            return "grad_norm is 0. Check the loss weights and the frozen parameters"
        return None

    def _report_healthy(self, step: int, metrics: dict) -> None:
        if metrics["train/step_lr"] <= 0:
            logger.info("Step %d had learning rate 0, so it did not change the draft", step)
            return
        self.effective_step = step
        anchors = metrics.get("train/supervised_anchors")
        logger.info(
            "FIRST_STEP_HEALTH step=%d loss=%.6f grad_norm=%.6g lr=%.3g supervised_tokens=%d%s "
            "checkpoint=%s",
            step,
            metrics["train/avg_loss"],
            metrics["train/grad_norm"],
            metrics["train/step_lr"],
            round(metrics["train/supervised_tokens"]),
            "" if anchors is None else f" anchors={round(anchors)}",
            self._checkpoint_source(),
        )
