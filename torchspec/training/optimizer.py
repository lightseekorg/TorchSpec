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

import math

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from torchspec.training.lr_scheduler import LRSchedulerWithWarmup
from torchspec.utils.logging import print_on_rank0


def _copy_tensors_(destinations, sources):
    has_dtensor = any(isinstance(tensor, DTensor) for tensor in destinations) or any(
        isinstance(tensor, DTensor) for tensor in sources
    )
    if has_dtensor:
        for destination, source in zip(destinations, sources, strict=True):
            destination.copy_(source)
        return
    torch._foreach_copy_(destinations, sources)


class BF16Optimizer:
    def __init__(
        self,
        model,
        lr,
        weight_decay=0.0,
        max_grad_norm=0.5,
        total_steps=800_000,
        warmup_ratio=0.015,
        decay_style="cosine",
        min_lr=0.0,
        wsd_decay_steps=None,
        wsd_decay_style=None,
        expert_params=(),
        expert_lr_multiplier=1.0,
    ):
        self.model = model
        self.model_params = [p for p in model.parameters() if p.requires_grad]
        self.max_grad_norm = max_grad_norm
        # An FP32 weight is its own master copy, so it needs no second one, nor a copy of its
        # gradient.
        self.fp32_params = [
            p if p.dtype == torch.float32 else p.detach().clone().to(torch.float32)
            for p in self.model_params
        ]
        self.fp32_grads = [
            None if mp is p else torch.zeros_like(mp)
            for p, mp in zip(self.model_params, self.fp32_params, strict=True)
        ]
        for mp in self.fp32_params:
            mp.requires_grad = True
        self.optimizer = torch.optim.AdamW(
            self._param_groups(lr, min_lr, expert_params, expert_lr_multiplier),
            lr=lr,
            weight_decay=weight_decay,
            fused=True,
        )
        if not getattr(self.optimizer, "_step_supports_amp_scaling", False):
            raise RuntimeError(
                "BF16Optimizer requires fused AdamW with device-side found_inf support"
            )
        self.scheduler = LRSchedulerWithWarmup(
            self.optimizer,
            max_lr=lr,
            total_steps=total_steps,
            warmup_steps=int(warmup_ratio * total_steps),
            decay_style=decay_style,
            min_lr=min_lr,
            wsd_decay_steps=wsd_decay_steps,
            wsd_decay_style=wsd_decay_style,
        )

    def _param_groups(self, lr, min_lr, expert_params, expert_lr_multiplier):
        """One group, or a second one for experts that train at another learning rate."""
        if expert_lr_multiplier == 1.0:
            return self.fp32_params
        if not 0 < expert_lr_multiplier < math.inf:
            raise ValueError(
                f"The expert LR multiplier must be positive and finite, got {expert_lr_multiplier}"
            )
        expert_ids = {id(p) for p in expert_params}
        groups = ([], [])
        for p, mp in zip(self.model_params, self.fp32_params, strict=True):
            groups[id(p) in expert_ids].append(mp)
        if not groups[1]:
            raise ValueError(
                "training.moe_expert_lr_multiplier is set, but the draft has no routed experts"
            )
        # The scheduler takes ``max_lr`` and ``min_lr`` of a group instead of the common ones.
        return [
            {"params": groups[0]},
            {
                "params": groups[1],
                "max_lr": lr * expert_lr_multiplier,
                "min_lr": min_lr * expert_lr_multiplier,
            },
        ]

    def step(self, closure=None):
        """Perform optimizer step with gradient clipping.

        Args:
            closure: Ignored, for compatibility with PyTorch optimizer interface.

        Returns:
            grad_norm: The gradient norm before clipping (for logging).
        """
        with torch.no_grad():
            grad_destinations = []
            grad_sources = []
            for p, mp, g in zip(self.model_params, self.fp32_params, self.fp32_grads):
                if mp is p:
                    continue
                if p.grad is not None:
                    grad_destinations.append(g)
                    grad_sources.append(p.grad)
                    mp.grad = g
                else:
                    mp.grad = None
            if grad_destinations:
                _copy_tensors_(grad_destinations, grad_sources)

        grad_norm = torch.nn.utils.clip_grad_norm_(self.fp32_params, self.max_grad_norm)

        # Fused AdamW consumes this device scalar through the same path used by
        # GradScaler. A nonzero value skips parameter, moment, weight-decay, and
        # optimizer-step updates without synchronizing the CUDA scalar to Python.
        found_inf = (~torch.isfinite(grad_norm)).to(dtype=torch.float32)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            # A sharded rank may be the only one that observes a nonfinite
            # gradient. All training ranks must make the same update decision.
            collective_found_inf = (
                found_inf.to_local() if isinstance(found_inf, DTensor) else found_inf
            )
            dist.all_reduce(collective_found_inf, op=dist.ReduceOp.MAX)
        self.optimizer.found_inf = found_inf
        self.optimizer.step()

        self.optimizer.zero_grad()
        self.scheduler.step()
        with torch.no_grad():
            self._copy_weights(to_model=True)
            for p in self.model_params:
                p.grad = None

        return grad_norm

    def zero_grad(self, set_to_none=True):
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for p in self.model_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)
        print_on_rank0("Successfully loaded optimizer state_dict.")

    def sync_fp32_params_from_model(self):
        """Reinitialize fp32_params from model params. Call after loading model checkpoint."""
        with torch.no_grad():
            self._copy_weights(to_model=False)

    def _copy_weights(self, *, to_model):
        pairs = [
            (p, mp)
            for p, mp in zip(self.model_params, self.fp32_params, strict=True)
            if mp is not p
        ]
        if pairs:
            model_params, masters = zip(*pairs, strict=True)
            destinations, sources = (model_params, masters) if to_model else (masters, model_params)
            _copy_tensors_(destinations, sources)

    def state_dict(self):
        return self.optimizer.state_dict()

    def get_learning_rate(self):
        return self.optimizer.param_groups[0]["lr"]

    @property
    def state(self):
        return self.optimizer.state

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    @property
    def lr_scheduler(self):
        return self.scheduler
