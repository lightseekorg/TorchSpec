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

"""Cross entropy and L1 over the full vocabulary, without keeping logits for the backward pass.

The draft logits are ``z = h W^T + e M^T``, with the frozen target head ``W``, the Markov head
``M`` and the Markov embedding ``e`` of the previous token. The teacher logits are ``t W^T``. For
every token this gives ``ce = logsumexp(z) - z[y]``, ``l1 = sum |softmax(z) - softmax(t W^T)|`` and
the argmax of ``z``.

Logits exist for at most ``chunk`` tokens at a time. The backward pass computes them again, with

    dz = g_ce (p - 1_y) + g_l1 p (s - <p, s>),   s = sign(p - q).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _mm_f32(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``a @ w.T`` in FP32. BF16 inputs on a GPU stay in BF16 if this PyTorch can sum in FP32."""
    if a.dtype == w.dtype and a.dtype in (torch.bfloat16, torch.float16) and a.is_cuda:
        try:
            return torch.mm(a, w.t(), out_dtype=torch.float32)
        except (RuntimeError, TypeError):
            pass
    return F.linear(a.float(), w.float())


def _logits(h, e, M, W):
    return _mm_f32(h, W) + F.linear(e.float(), M.float())


class _ChunkedVocabLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, e, M, W, t, labels, chunk):
        ce = torch.empty(len(h), dtype=torch.float32, device=h.device)
        l1 = torch.empty_like(ce)
        predicted = torch.empty_like(labels)
        for start in range(0, len(h), chunk):
            part = slice(start, start + chunk)
            z = _logits(h[part], e[part], M, W)
            log_sum = torch.logsumexp(z, dim=-1, keepdim=True)
            ce[part] = (log_sum - z.gather(1, labels[part].unsqueeze(1))).squeeze(1)
            predicted[part] = z.argmax(-1)
            q = torch.softmax(_mm_f32(t[part], W), dim=-1)
            l1[part] = (torch.exp(z - log_sum) - q).abs().sum(-1)
        ctx.save_for_backward(h, e, M, W, t, labels)
        ctx.chunk = chunk
        ctx.mark_non_differentiable(predicted)
        return ce, l1, predicted

    @staticmethod
    def backward(ctx, g_ce, g_l1, _):
        h, e, M, W, t, labels = ctx.saved_tensors
        dh, de = torch.empty_like(h), torch.empty_like(e)
        dM = torch.zeros_like(M, dtype=torch.float32)
        for start in range(0, len(h), ctx.chunk):
            part = slice(start, start + ctx.chunk)
            p = torch.softmax(_logits(h[part], e[part], M, W), dim=-1)
            q = torch.softmax(_mm_f32(t[part], W), dim=-1)
            sign = torch.sign(p - q)
            ce_part = g_ce[part].unsqueeze(1)
            dz = p * ce_part
            dz.scatter_add_(1, labels[part].unsqueeze(1), -ce_part)
            dz += g_l1[part].unsqueeze(1) * p * (sign - (p * sign).sum(-1, keepdim=True))
            dh[part] = _mm_f32(dz.to(W.dtype), W.t()).to(h.dtype)
            de[part] = (dz @ M.float()).to(e.dtype)
            dM += dz.t() @ e[part].float()
        return dh, de, dM.to(M.dtype), None, None, None, None


def vocab_loss(
    h: torch.Tensor,
    e: torch.Tensor,
    M: torch.Tensor,
    W: torch.Tensor,
    t: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(ce, l1, argmax)`` of each token. ``chunk=None`` uses plain autograd."""
    W, t = W.to(h.dtype), t.to(h.dtype)
    if chunk is not None:
        return _ChunkedVocabLoss.apply(h, e, M, W, t, labels, chunk)
    z = F.linear(h.float(), W.float()) + F.linear(e.float(), M.float())
    q = torch.softmax(F.linear(t.float(), W.float()), dim=-1)
    ce = F.cross_entropy(z, labels, reduction="none")
    return ce, (torch.softmax(z, dim=-1) - q).abs().sum(-1), z.argmax(-1)
