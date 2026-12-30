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

"""The learning rate of routed experts, and weights that are already FP32."""

import copy

import pytest
import torch

from torchspec.models.draft.dspark import DSparkConfig, DSparkDraftModel
from torchspec.models.draft.moe import routed_expert_parameters
from torchspec.training.optimizer import BF16Optimizer


def _optimizer(model, **settings):
    return BF16Optimizer(model, lr=0.01, total_steps=10, warmup_ratio=0, **settings)


def _step(model, optimizer, seed=0):
    g = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        # Not close to zero, where AdamW moves a weight by less than its rate.
        grad = torch.randn(p.shape, generator=g)
        p.grad = (grad + grad.sign()).to(p.dtype)
    optimizer.step()


def test_routed_experts_train_at_their_own_rate():
    config = DSparkConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=64,
        num_target_layers=2,
        target_hidden_size=32,
        target_num_hidden_layers=8,
        markov_rank=4,
        enable_moe=True,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        n_shared_experts=1,
    )
    draft = DSparkDraftModel(config).bfloat16()
    experts = routed_expert_parameters(draft)
    names = {n for n, p in draft.named_parameters() if any(p is e for e in experts)}
    assert len(names) == 4 and all(n.endswith("_weight") for n in names)

    optimizer = _optimizer(draft, expert_params=experts, expert_lr_multiplier=10)
    before = {n: p.detach().float().clone() for n, p in draft.named_parameters()}
    masters = dict(zip(before, optimizer.fp32_params, strict=True))
    _step(draft, optimizer)
    for name, master in masters.items():  # The first AdamW step moves every weight by the rate.
        rate = 0.1 if name in names else 0.01
        moved = (master - before[name]).abs()
        torch.testing.assert_close(moved, torch.full_like(moved, rate), rtol=0.02, atol=0)
    rates = [group["lr"] for group in optimizer.optimizer.param_groups]
    assert rates[1] == pytest.approx(10 * rates[0])


def test_the_minimum_rate_of_experts_is_scaled_too():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    experts = list(model[1].parameters())
    settings = dict(min_lr=0.005, decay_style="linear")
    optimizer = _optimizer(model, expert_params=experts, expert_lr_multiplier=0.1, **settings)
    for step in range(12):
        _step(model, optimizer, seed=step)
        common, expert = (group["lr"] for group in optimizer.optimizer.param_groups)
        assert expert == pytest.approx(0.1 * common)
    assert common == pytest.approx(0.005)


def test_a_multiplier_needs_routed_experts():
    with pytest.raises(ValueError, match="has no routed experts"):
        _optimizer(torch.nn.Linear(4, 4), expert_lr_multiplier=10)
    with pytest.raises(ValueError, match="must be positive"):
        _optimizer(torch.nn.Linear(4, 4), expert_lr_multiplier=0)
    with pytest.raises(ValueError, match="positive and finite"):
        _optimizer(torch.nn.Linear(4, 4), expert_lr_multiplier=float("inf"))


def test_fp32_weights_have_no_second_copy_and_train_the_same():
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8).bfloat16())
    optimizer = _optimizer(model)
    shared = [p is m for p, m in zip(model.parameters(), optimizer.fp32_params, strict=True)]
    assert shared == [True, True, False, False]

    plain = copy.deepcopy(model)
    reference = torch.optim.AdamW(
        [p.detach().float().requires_grad_() for p in plain.parameters()], lr=0.01, weight_decay=0
    )
    masters = reference.param_groups[0]["params"]
    g = torch.Generator().manual_seed(0)
    for p, master in zip(plain.parameters(), masters, strict=True):
        grad = torch.randn(p.shape, generator=g)
        master.grad = (grad + grad.sign()).to(p.dtype).float()
    torch.nn.utils.clip_grad_norm_(masters, 0.5)
    reference.step()
    _step(model, optimizer)
    for p, master in zip(model.parameters(), masters, strict=True):
        torch.testing.assert_close(p.detach(), master.detach().to(p.dtype))


def test_the_norm_of_all_gradients_is_clipped():
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8).bfloat16())
    optimizer = _optimizer(model, max_grad_norm=0.5)
    _step(model, optimizer)
    # After one step the first moment is 0.1 times the gradient that AdamW got.
    moments = [optimizer.optimizer.state[p]["exp_avg"] for p in optimizer.fp32_params]
    norm = torch.stack([(10 * m).norm() for m in moments]).norm()
    assert norm == pytest.approx(0.5, rel=1e-3)


def test_a_non_finite_gradient_changes_no_weight():
    model = torch.nn.Linear(4, 4)
    optimizer = _optimizer(model)
    before = copy.deepcopy(model.state_dict())
    for p in model.parameters():
        p.grad = torch.full_like(p, float("nan"))
    optimizer.step()
    assert all(torch.equal(before[n], p) for n, p in model.state_dict().items())
