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

"""Choose the anchors of a conversation, in packs that fit into one forward."""

from __future__ import annotations

import torch


def kept_positions(loss_mask: torch.Tensor, window: int) -> torch.Tensor:
    """Every supervised position, and the ``window`` positions before each one.

    The draft reads no other position, so the rest of a conversation can be left out.
    """
    length = loss_mask.numel()
    before = torch.nn.functional.pad((loss_mask > 0).long().cumsum(0), (1, 0))
    stop = (torch.arange(length, device=loss_mask.device) + window + 1).clamp(max=length)
    return torch.nonzero(before[stop] > before[:length]).flatten()


def anchor_candidates(loss_mask: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Indices of supervised tokens that a supervised token follows directly."""
    supervised = loss_mask > 0
    adjacent = positions[1:] == positions[:-1] + 1
    return torch.nonzero(supervised[:-1] & supervised[1:] & adjacent).flatten()


def plan_anchors(
    loss_mask: torch.Tensor,
    positions: torch.Tensor,
    *,
    block_size: int,
    max_anchors: int,
    offset: int,
) -> list[torch.Tensor]:
    """Packs of anchors that together predict each supervised token about once.

    Every ``block_size``-th candidate is an anchor. ``offset`` picks the first one. More than
    ``max_anchors`` become several packs of about the same size.
    """
    candidates = anchor_candidates(loss_mask, positions)
    if not candidates.numel():
        return []
    chosen = candidates[offset % min(block_size, candidates.numel()) :: block_size]
    return list(torch.tensor_split(chosen, -(-chosen.numel() // max_anchors)))
