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

import pytest
import torch
import torch.nn.functional as F

from tests.deepseek_v41.fixtures import random_batch, random_draft, random_frozen, tiny_config
from torchspec.models.deepseek_v41.anchors import kept_positions, plan_anchors
from torchspec.models.deepseek_v41.wrapper import V41DSparkWrapper, target_norm

ALPHAS = [(0.1, "ce_loss"), (0.9, "l1_loss"), (1.0, "confidence_loss")]
ANCHORS = [12, 30, 56, 57, 100, 116]


def _batch(config):
    batch = random_batch(config, ANCHORS)
    batch["loss_mask"][0, :10] = 0
    batch["loss_mask"][0, 60:70] = 0  # A user turn.
    return batch


def test_a_block_ends_at_the_first_label_that_does_not_count():
    config = tiny_config()
    wrapper, batch = V41DSparkWrapper(random_draft(config)), _batch(config)
    labels, previous, teacher, counts = wrapper.slot_targets(batch)
    ids = batch["input_ids"][0]
    assert counts[0].sum(-1).tolist() == [5, 5, 3, 2, 5, 3]  # 56 and 57 meet the user turn at 60.
    assert labels[0, 1].tolist() == ids[31:36].tolist()
    assert previous[0, 1].tolist() == ids[30:35].tolist()
    assert teacher[0, 1].tolist() == list(range(30, 35))

    batch["positions"][0, 33:] += 500  # A gap after position 32.
    assert wrapper.slot_targets(batch)[3][0, 1].tolist() == [True, True, False, False, False]
    batch["keep"][0, 1] = False
    assert not wrapper.slot_targets(batch)[3][0, 1].any()


def _plain_loss(draft, frozen, batch, wrapper):
    """The objective, written with full logits and autograd."""
    labels, previous, teacher, counts = wrapper.slot_targets(batch)
    hidden = draft(
        batch["hidden_states"],
        batch["positions"],
        batch["input_ids"],
        batch["anchors"],
        batch["keep"],
        frozen.embed,
    )
    markov = draft.markov(previous)
    logits = F.linear(draft.last.norm(hidden), frozen.head.float())
    logits = logits + F.linear(markov, draft.last.markov_head.head.weight)
    target = target_norm(batch["last_hidden_states"][0, teacher], frozen.norm, 1e-20)
    q = F.linear(target, frozen.head.float()).softmax(-1)
    l1 = (logits.softmax(-1) - q).abs().sum(-1)
    ce = F.cross_entropy(logits.flatten(0, 2), labels.flatten(), reduction="none").view_as(l1)
    confidence = F.binary_cross_entropy_with_logits(
        draft.confidence(hidden, markov), 1 - l1.detach() / 2, reduction="none"
    )
    weight = counts * torch.exp(-torch.arange(5) / 4)
    return (weight * (0.1 * ce + 0.9 * l1 + confidence)).sum(), weight.sum()


@pytest.mark.parametrize("chunk", [None, 1, 256])
def test_loss_and_gradients_match_full_logits(chunk):
    config = tiny_config()
    draft, frozen, batch = random_draft(config), random_frozen(config), _batch(config)
    wrapper = V41DSparkWrapper(draft, loss_chunk_anchors=chunk)
    *_, count, components, (loss, denominator) = wrapper(batch, frozen)
    loss.backward()
    grads = {name: p.grad.clone() for name, p in draft.named_parameters()}
    draft.zero_grad()

    expected, weight = _plain_loss(draft, frozen, batch, wrapper)
    expected.backward()
    torch.testing.assert_close(loss, expected, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(denominator, weight)
    assert count.tolist() == wrapper.slot_targets(batch)[3].sum(dim=(0, 1)).tolist()
    total = sum(alpha * components[name][0] for alpha, name in ALPHAS)
    torch.testing.assert_close(total, expected, atol=1e-4, rtol=1e-5)
    for name, p in draft.named_parameters():
        torch.testing.assert_close(
            grads[name], p.grad, atol=1e-5, rtol=1e-4, msg=lambda m: f"{name}: {m}"
        )


def test_no_supervised_slot_gives_a_zero_loss_that_can_backward():
    config = tiny_config()
    draft, batch = random_draft(config), _batch(config)
    batch["loss_mask"].zero_()
    loss, denominator = V41DSparkWrapper(draft)(batch, random_frozen(config))[-1]
    assert loss.item() == 0 and denominator.item() == 0
    loss.backward()
    # Every rank of FSDP must reduce the same gradients, so none may be missing.
    assert all(p.grad is not None and not p.grad.any() for p in draft.parameters())


def test_kept_positions():
    mask = torch.zeros(100)
    mask[[5, 60, 61, 90]] = 1
    expected = [*range(0, 6), *range(44, 62), *range(74, 91)]
    assert kept_positions(mask, 16).tolist() == expected


def _plan(mask, positions=None, **overrides):
    settings = dict(block_size=5, max_anchors=2048, offset=0) | overrides
    positions = torch.arange(len(mask)) if positions is None else positions
    return plan_anchors(mask, positions, **settings)


def test_anchors_cover_each_supervised_token_once():
    mask = torch.zeros(3000)
    mask[100:1100] = 1
    for offset in range(5):
        (pack,) = _plan(mask, offset=offset)
        assert (pack.diff() == 5).all()
        assert pack[0] == 100 + offset and pack[-1] >= 1094 and pack[-1] + 1 < 1100


def test_a_short_answer_has_an_anchor_for_every_offset():
    mask = torch.zeros(20)
    mask[10:13] = 1  # Two candidates.
    assert [_plan(mask, offset=offset)[0].tolist() for offset in range(3)] == [[10], [11], [10]]


def test_long_conversations_split_into_even_packs():
    packs = _plan(torch.ones(1001), max_anchors=64)
    assert len(packs) == 4 and max(map(len, packs)) - min(map(len, packs)) <= 1
    assert (torch.cat(packs).diff() == 5).all()


def test_an_anchor_needs_a_supervised_token_right_after_it():
    assert _plan(torch.tensor([1, 0, 1, 0, 1])) == []
    # The context has a gap between indices 1 and 2.
    (pack,) = _plan(torch.ones(4), torch.tensor([0, 1, 9, 10]), block_size=1)
    assert pack.tolist() == [0, 2]
