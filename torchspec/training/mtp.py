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

"""Hard-label cross entropy for an MTP layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint


@dataclass(frozen=True)
class MTPObjective:
    loss: torch.Tensor
    num_targets: int
    logits: Optional[torch.Tensor] = None
    targets: Optional[torch.Tensor] = None


def compute_mtp_objective(
    model,
    hidden_states: torch.Tensor,
    *,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    normalizer: Optional[float] = None,
    keep_logits: bool = False,
    logits_chunk_size: Optional[int] = None,
) -> MTPObjective:
    """Score MTP row ``t`` (inputs ``h_t`` and ``x[t+1]``) against the hard label ``x[t+2]``.

    Only targets with ``loss_mask`` set count; the last two rows have no target.
    The loss is the mean CE over valid targets, or the summed CE divided by
    ``normalizer`` (e.g. the global batch's valid-target count when
    accumulating gradients over micro-batches).

    With ``logits_chunk_size``, project that many valid rows at a time and
    recompute the projection and CE during backward. Requires ``keep_logits=False``.
    """
    if logits_chunk_size is not None:
        if logits_chunk_size <= 0:
            raise ValueError("logits_chunk_size must be positive")
        if keep_logits:
            raise ValueError("logits_chunk_size requires keep_logits=False")

    valid = loss_mask[:, 2:].bool()
    targets = input_ids[:, 2:][valid]
    if targets.numel() == 0:
        return MTPObjective(loss=hidden_states.sum() * 0.0, num_targets=0)
    rows = hidden_states[:, :-2][valid]
    if logits_chunk_size is not None and targets.numel() > logits_chunk_size:

        def score(chunk, labels):
            return F.cross_entropy(model.compute_logits(chunk).float(), labels, reduction="sum")

        # Forward-only chunking still saves the whole token-by-vocabulary
        # activation across pieces. Recompute just the head and CE per chunk.
        pieces = [
            torch_checkpoint(score, chunk, labels, use_reentrant=False)
            if torch.is_grad_enabled()
            else score(chunk, labels)
            for chunk, labels in zip(
                rows.split(logits_chunk_size), targets.split(logits_chunk_size), strict=True
            )
        ]
        # Match cross_entropy's default ignore_index for mean reduction.
        divisor = targets.ne(-100).sum() if normalizer is None else normalizer
        return MTPObjective(loss=torch.stack(pieces).sum() / divisor, num_targets=targets.numel())

    logits = model.compute_logits(rows)
    if normalizer is None:
        loss = F.cross_entropy(logits.float(), targets)
    else:
        loss = F.cross_entropy(logits.float(), targets, reduction="sum") / normalizer
    if not keep_logits:
        return MTPObjective(loss=loss, num_targets=targets.numel())
    return MTPObjective(
        loss=loss, num_targets=targets.numel(), logits=logits.detach().float(), targets=targets
    )
