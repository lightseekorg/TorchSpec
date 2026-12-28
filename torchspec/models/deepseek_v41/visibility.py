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

"""Which kept context positions each anchor of the DSpark draft sees.

A block at absolute position ``a`` sees the kept positions ``p`` with ``max(0, a - window) <= p <
a``, and its own positions in both directions. It sees no other block. Kept positions increase, so
what an anchor sees is one run of indices, and no dense mask is needed.
"""

from __future__ import annotations

import torch


def anchor_positions(
    positions: torch.Tensor, anchors: torch.Tensor, keep: torch.Tensor
) -> torch.Tensor:
    """Absolute position of each anchor ``[B, A]`` (0 where ``keep`` is False)."""
    a = torch.gather(positions, 1, anchors.clamp(min=0))
    return torch.where(keep, a, torch.zeros_like(a))


def history_index(
    positions: torch.Tensor,
    anchors: torch.Tensor,
    keep: torch.Tensor,
    window: int = 128,
) -> torch.Tensor:
    """Index of every visible context position, int64 ``[B, A, window]``. ``-1`` is an empty slot.

    ``positions [B, K]`` are absolute, strictly increasing, and ``-1`` for padding at the end.
    ``anchors [B, A]`` index into them. An anchor with ``keep [B, A]`` False sees nothing.
    """
    bsz, K = positions.shape
    big = torch.iinfo(torch.int64).max // 4
    # Padding (-1) sorts after every real position, so no window reaches it.
    pos = torch.where(positions >= 0, positions, torch.full_like(positions, big))
    a = anchor_positions(pos, anchors, keep)  # [B, A]
    lo = torch.searchsorted(pos.contiguous(), (a - window).clamp(min=0).contiguous(), right=False)
    hi = torch.searchsorted(pos.contiguous(), a.contiguous(), right=False)
    slot = torch.arange(window, device=positions.device).view(1, 1, -1)
    idx = lo.unsqueeze(-1) + slot
    valid = (idx < hi.unsqueeze(-1)) & keep.unsqueeze(-1)
    return torch.where(valid, idx, torch.full_like(idx, -1))
