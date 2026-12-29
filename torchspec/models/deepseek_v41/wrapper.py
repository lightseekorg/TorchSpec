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

"""Training objective of the DSpark draft.

The slot ``j`` of an anchor at position ``a`` predicts the token at ``a + j + 1``. A slot counts if
its label and the labels of all slots before it are supervised and follow each other without a gap.
Its weight is ``exp(-j / decay_gamma)``. The loss adds up three terms:

* cross entropy with the token in the data;
* L1 distance to the target distribution, ``head(norm(h))`` of the recorded target hidden state;
* binary cross entropy of the confidence head with the acceptance probability, ``1 - L1 / 2``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchspec.models.deepseek_v41.loader import FrozenAssets
from torchspec.models.deepseek_v41.loss import vocab_loss
from torchspec.models.deepseek_v41.model import V41DSparkDraft
from torchspec.models.deepseek_v41.visibility import anchor_positions
from torchspec.models.dflash import block_accept_counts


def target_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The final RMS norm of the target."""
    scale = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (weight.float() * (x.float() * scale)).to(x.dtype)


class V41DSparkWrapper(nn.Module):
    """``forward`` returns the same values as ``DSparkModel.forward``.

    The trainer divides the summed loss by the total weight of an update, over all of its
    micro-batches and ranks.
    """

    def __init__(
        self,
        draft_model: V41DSparkDraft,
        *,
        ce_alpha: float = 0.1,
        l1_alpha: float = 0.9,
        confidence_alpha: float = 1.0,
        decay_gamma: float = 4.0,
        loss_chunk_anchors: int | None = 256,
    ):
        super().__init__()
        self.draft_model = draft_model
        self.alphas = (ce_alpha, l1_alpha, confidence_alpha)
        self.decay_gamma = decay_gamma
        self.loss_chunk_anchors = loss_chunk_anchors

    def slot_targets(self, batch: dict[str, torch.Tensor]):
        """Of every slot ``[B, A, S]``: label, previous token, teacher index, and if it counts."""
        slots = self.draft_model.config.block_size
        ids, positions, anchors = batch["input_ids"], batch["positions"], batch["anchors"]
        kept = ids.shape[1]
        slot = torch.arange(slots, device=ids.device)
        label_index = anchors.unsqueeze(-1) + slot + 1
        flat = label_index.clamp(max=kept - 1).flatten(1)

        def at_labels(values):
            return torch.gather(values, 1, flat).view_as(label_index)

        labels = at_labels(ids)
        anchor_position = anchor_positions(positions, anchors, batch["keep"])
        counts = (
            batch["keep"].unsqueeze(-1)
            & (label_index < kept)
            & (at_labels(batch["loss_mask"]) > 0)
            & (at_labels(positions) == anchor_position.unsqueeze(-1) + slot + 1)
        )
        counts = counts.int().cumprod(-1).bool()
        anchor_token = torch.gather(ids, 1, anchors).unsqueeze(-1)
        previous = torch.cat([anchor_token, labels[..., :-1]], dim=-1)
        teacher_index = flat.view_as(label_index) - 1
        return labels, previous, teacher_index.clamp(min=0), counts

    def forward(self, batch: dict[str, torch.Tensor], frozen: FrozenAssets):
        draft, last = self.draft_model, self.draft_model.last
        slots = draft.config.block_size
        hidden = draft(
            batch["hidden_states"],
            batch["positions"],
            batch["input_ids"],
            batch["anchors"],
            batch["keep"],
            frozen.embed,
        )
        labels, previous, teacher_index, counts = self.slot_targets(batch)
        row, anchor, slot = torch.nonzero(counts, as_tuple=True)
        at = (row, anchor, slot)
        hidden, labels = hidden[at], labels[at]
        weight = torch.ones_like(slot, dtype=torch.float32)
        if self.decay_gamma is not None and self.decay_gamma > 0:
            weight = torch.exp(-slot.float() / self.decay_gamma)

        normed = last.norm(hidden)
        markov = draft.markov(previous[at])
        teacher = batch["last_hidden_states"][row, teacher_index[at]]
        teacher = target_norm(teacher, frozen.norm, draft.config.norm_eps).to(normed.dtype)
        chunk = self.loss_chunk_anchors and self.loss_chunk_anchors * slots
        ce, l1, predicted = vocab_loss(
            normed, markov, last.markov_head.head.weight, frozen.head, teacher, labels, chunk=chunk
        )
        acceptance = (1 - 0.5 * l1.detach()).clamp(0, 1)
        confidence = F.binary_cross_entropy_with_logits(
            draft.confidence(hidden, markov), acceptance, reduction="none"
        )
        terms = [(weight * term).sum() for term in (ce, l1, confidence)]
        loss = sum(alpha * term for alpha, term in zip(self.alphas, terms, strict=True))

        with torch.no_grad():
            hits = torch.zeros_like(counts)
            hits[at] = predicted == labels
            total = weight.sum()
            count = counts.sum(dim=(0, 1)).float()
            safe = count.clamp(min=1.0)
            correct = hits.sum(dim=(0, 1)).float()
            ce_sum = torch.zeros(slots, device=ce.device).index_add_(0, slot, ce.float())
            components = {
                name: (term.detach(), total)
                for name, term in zip(("ce_loss", "l1_loss", "confidence_loss"), terms, strict=True)
            }
            components["accept_counts"] = block_accept_counts(hits, counts)
        return (
            loss.detach() / total.clamp(min=1e-6),
            correct.sum() / count.sum().clamp(min=1.0),
            ce_sum / safe,
            correct / safe,
            count,
            components,
            (loss, total),
        )
