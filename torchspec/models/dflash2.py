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

"""DFlash2 training wrapper."""

import math

import torch
import torch.nn.functional as F

from torchspec.models.dflash import DFlashModel


class DFlash2Model(DFlashModel):
    def __init__(self, *args, selector_loss_alpha: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        selector_loss_alpha = float(selector_loss_alpha)
        if not math.isfinite(selector_loss_alpha) or selector_loss_alpha <= 0:
            raise ValueError(
                f"dflash2_selector_loss_alpha must be positive, got {selector_loss_alpha}"
            )
        self.selector_loss_alpha = selector_loss_alpha

        self._configure_layer_block_masks("DFlash2")
        # Retain the uniform-policy attributes for callers that inspect them.
        options = self._block_mask_options_for_layer(0)
        self.attention_is_causal = options["is_causal"]
        self.sliding_window = options["sliding_window"]

    def _compute_logits(
        self,
        draft_hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
    ) -> torch.Tensor:
        logits = super()._compute_logits(draft_hidden, lm_head_weight)
        logits = logits * self.draft_model.config.output_multiplier
        softcap = self.draft_model.config.final_logit_softcapping
        if softcap is not None and softcap > 0:
            logits = torch.tanh(logits / softcap) * softcap
        return logits

    def _drafted_token_ids(
        self,
        draft_hidden: torch.Tensor,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        greedy_ids: torch.Tensor,
    ) -> torch.Tensor:
        """The selector's pick per slot, as serving drafts it."""
        # Inside an accepted prefix serving's predecessor is the label, so teacher
        # forcing the predecessor reproduces its lattice walk exactly.
        batch, num_blocks, block_size = target_ids.shape
        hidden = draft_hidden.reshape(batch, num_blocks, block_size, -1)[..., 1:, :]
        unary_logits = logits.reshape(batch, num_blocks, block_size, -1)[..., 1:, :]
        scores, candidate_ids = self.draft_model.candidate_selector.score_candidates(
            hidden, unary_logits, target_ids[..., :-1]
        )
        picked = candidate_ids.gather(-1, scores.argmax(dim=-1, keepdim=True)).squeeze(-1)
        return torch.cat([greedy_ids[..., :1], picked], dim=-1)

    def _extra_training_loss(
        self,
        draft_hidden: torch.Tensor,
        logits: torch.Tensor,
        target_ids: torch.Tensor,
        objective_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        batch, num_blocks, block_size = target_ids.shape
        hidden = draft_hidden.reshape(batch, num_blocks, block_size, -1)[..., 1:, :]
        unary_logits = logits.reshape(batch, num_blocks, block_size, -1)[..., 1:, :]
        predecessor_ids = target_ids[..., :-1]
        successor_ids = target_ids[..., 1:]

        scores, candidate_ids = self.draft_model.candidate_selector.score_candidates(
            hidden,
            unary_logits,
            predecessor_ids,
            training_successor_ids=successor_ids,
        )
        matches = candidate_ids == successor_ids.unsqueeze(-1)
        eligible_weights = objective_weights[..., 1:]
        eligible_weights = eligible_weights * (eligible_weights > 0).cumprod(dim=-1)
        target_indices = matches.to(torch.int64).argmax(dim=-1)
        selector_ce = F.cross_entropy(
            scores.reshape(-1, scores.shape[-1]),
            target_indices.reshape(-1),
            reduction="none",
        ).reshape_as(eligible_weights)
        selector_num = (selector_ce * eligible_weights).sum()
        selector_den = eligible_weights.sum().detach()
        return self.selector_loss_alpha * selector_num, {
            "selector_loss": (selector_num.detach(), selector_den),
        }
