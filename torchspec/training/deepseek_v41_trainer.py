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


"""DSpark trainer for the draft that ships inside DeepSeek V4.1 Flash.

It differs from the other DSpark drafts in four ways:

* The weights are too large to load on one rank, so each rank reads its own shards from the
  checkpoint of the target.
* The forward uses the weights as the export will store them, and each update keeps them in the
  range of the released scales.
* Anchors are not a random sample. Together they predict every supervised token about once, and a
  long conversation takes several forwards of at most ``training.dspark_num_anchors`` anchors.
* The evaluation also reports how evenly the routers use the experts.
"""

import random
from argparse import Namespace

import torch
import torch.distributed as dist

from torchspec.models.deepseek_v41.anchors import kept_positions, plan_anchors
from torchspec.models.deepseek_v41.loader import (
    attach_quant_scales,
    load_draft_weights,
    load_frozen_assets,
)
from torchspec.models.deepseek_v41.model import V41DSparkDraft, V41Linear, V41RoutedExperts
from torchspec.models.deepseek_v41.wrapper import V41DSparkWrapper
from torchspec.models.draft.deepseek_v41 import DeepseekV41DraftConfig
from torchspec.training.dspark_trainer import DSparkTrainer
from torchspec.training.fsdp import apply_fsdp2


class DeepseekV41DSparkTrainer(DSparkTrainer):
    _draft_config_class = DeepseekV41DraftConfig
    _sync_every_micro_batch = True

    def __init__(self, args: Namespace):
        super().__init__(args)
        self._expert_choices: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------

    def _build_training_wrapper(self, draft_model):
        return V41DSparkWrapper(
            draft_model,
            ce_alpha=self.ce_loss_alpha,
            l1_alpha=self.l1_loss_alpha,
            confidence_alpha=self.confidence_head_alpha,
            decay_gamma=self.loss_decay_gamma,
        )

    def _build_sharded_model(self, draft_model_config, target_model_path: str) -> torch.nn.Module:
        shape = draft_model_config.shape
        shape.check_snapshot(target_model_path)
        with torch.device("meta"):
            draft = V41DSparkDraft(shape)
        wrapper = self._build_training_wrapper(draft)
        # The inputs have the dtypes that the reference uses.
        apply_fsdp2(
            wrapper,
            mesh=self.dp_mesh,
            args=self.args,
            modules_to_shard=draft.fsdp_units(),
            fp32_modules=[*draft.fp32_units(), wrapper],
            cast_forward_inputs=False,
        )
        device = torch.cuda.current_device()
        wrapper.to_empty(device=device)
        load_draft_weights(draft, target_model_path)
        self.checkpoint_source = f"{target_model_path} (weights only)"
        attach_quant_scales(draft, target_model_path, device)
        draft.set_fake_quant(True)
        return wrapper

    def _init_target_weights(self, target_model_path: str) -> None:
        self.frozen = load_frozen_assets(
            self.draft_model.config, target_model_path, torch.cuda.current_device()
        )

    def _constrain_weights(self) -> None:
        for module in self.draft_model.modules():
            if isinstance(module, (V41Linear, V41RoutedExperts)):
                module.clamp_to_scales_()

    # ------------------------------------------------------------------
    # Forward / backward
    # ------------------------------------------------------------------

    def _packs(self, batch: dict, offset: int) -> list[dict[str, torch.Tensor]]:
        """The inputs of each forward for a batch of one conversation.

        All ranks get as many as the one that needs the most, since FSDP gathers the weights
        together, and at least one, so that every update has gradients. The added ones have no loss.
        """
        config = self.draft_model.config
        mask = batch["loss_mask"].reshape(1, -1)
        positions = kept_positions(mask[0], config.window_size)
        plan = plan_anchors(
            mask[0, positions],
            positions,
            block_size=config.block_size,
            max_anchors=self.num_anchors,
            offset=offset,
        )
        packs = []
        for anchors in plan:
            first = torch.searchsorted(positions, positions[anchors[0]] - config.window_size)
            stop = anchors[-1] + config.block_size + 1
            packs.append(self._pack(batch, mask, positions[first:stop], anchors - first))
        count = torch.tensor(len(packs), device=mask.device)
        dist.all_reduce(count, op=dist.ReduceOp.MAX, group=self.dp_group)
        while len(packs) < max(1, int(count)):
            nothing = torch.arange(config.block_size + 1, device=mask.device) % mask.shape[1]
            packs.append(self._pack(batch, mask, nothing, None))
        return packs

    @staticmethod
    def _pack(batch, mask, positions, anchors) -> dict[str, torch.Tensor]:
        has_anchors = anchors is not None
        if not has_anchors:
            anchors = positions.new_zeros(1)
        return {
            "input_ids": batch["input_ids"][:, positions],
            "hidden_states": batch["hidden_states"][:, positions],
            "last_hidden_states": batch["last_hidden_states"][:, positions],
            "loss_mask": mask[:, positions],
            "positions": positions[None] if has_anchors else torch.full_like(positions, -1)[None],
            "anchors": anchors[None],
            "keep": torch.full((1, anchors.numel()), has_anchors, device=mask.device),
        }

    def _forward(self, pack: dict):
        return self.model(pack, self.frozen)

    def _train_step(
        self, batch: dict, accumulation_steps: int, step: int, batch_idx: int, num_batches: int
    ) -> dict:
        # A resumed run chooses the same anchors, because nothing else decides them.
        seed = (getattr(self.args, "seed", 0), step, batch_idx, self.dp_rank)
        offset = random.Random(repr(seed)).randrange(self.draft_model.config.block_size)
        results = []
        for pack in self._packs(batch, offset):
            result = self._forward(pack)
            self._backward(result[-1][0], accumulation_steps=accumulation_steps)
            results.append(result)
        merged = self._merge(results, batch["loss_mask"].device)
        denominator = merged.pop("denominator")
        if batch_idx == 0:
            self._accumulated_loss_denominator = denominator
        else:
            self._accumulated_loss_denominator += denominator
        if batch_idx == num_batches - 1:
            self._normalize_accumulated_gradients(
                self._accumulated_loss_denominator, accumulation_steps
            )
        return merged

    def _merge(self, results: list[tuple], device) -> dict:
        """Metrics of one batch from those of its forwards. There are none if no rank has anchors."""
        slots = torch.zeros(self.draft_model.config.block_size, device=device)
        loss_sum, correct, count = slots, slots, slots
        denominator = torch.zeros((), device=device)
        components: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for _, _, loss_pp, acc_pp, count_pp, parts, (_, weight) in results:
            loss_sum = loss_sum + loss_pp * count_pp
            correct = correct + acc_pp * count_pp
            count = count + count_pp
            denominator = denominator + weight
            for name, pair in parts.items():
                so_far = components.get(name, (0, 0))
                components[name] = tuple(a + b for a, b in zip(so_far, pair, strict=True))
        safe = count.clamp(min=1.0)
        return {
            "loss_per_position": loss_sum / safe,
            "acc_per_position": correct / safe,
            "count_per_position": count,
            "denominator": denominator,
            **components,
        }

    # ------------------------------------------------------------------
    # Eval
    # ------------------------------------------------------------------

    def eval_from_cache(self) -> dict:
        config = self.draft_model.config
        self._expert_choices = torch.zeros(
            config.num_layers, config.n_routed_experts, device=torch.cuda.current_device()
        )
        metrics = super().eval_from_cache()
        choices, self._expert_choices = self._expert_choices, None
        if metrics:
            dist.all_reduce(choices)
            total = choices.sum(-1).clamp(min=1.0)
            shares = (choices.amax(-1) / total).tolist()
            unused = (choices == 0).sum(-1).tolist()
            for layer, (share, count) in enumerate(zip(shares, unused, strict=True)):
                metrics[f"eval/max_expert_share_{layer}"] = share
                metrics[f"eval/unused_experts_{layer}"] = count
        return metrics

    @torch.no_grad()
    def eval_forward(self, batch: dict) -> dict:
        results = []
        for pack in self._packs(batch, offset=0):
            results.append(self._forward(pack))
            if pack["keep"].any():
                for row, layer in zip(self._expert_choices, self.draft_model.layers, strict=True):
                    row += torch.bincount(layer.ffn.last_indices.flatten(), minlength=len(row))
        merged = self._merge(results, batch["loss_mask"].device)
        del merged["denominator"]
        return {
            "loss_pp": merged.pop("loss_per_position"),
            "acc_pp": merged.pop("acc_per_position"),
            "count_pp": merged.pop("count_per_position"),
            **merged,
        }
