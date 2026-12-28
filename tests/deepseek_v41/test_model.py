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

import json

import pytest
import torch
import torch.nn.functional as F

from tests.deepseek_v41.fixtures import (
    OfficialDSpark,
    load_official,
    random_batch,
    random_draft,
    random_frozen,
    tiny_config,
)
from torchspec.models.deepseek_v41 import MODEL_ID, DeepseekV41DSparkConfig
from torchspec.models.deepseek_v41.config import _HF_NAMES
from torchspec.models.deepseek_v41.keymap import V41KeyMap
from torchspec.models.deepseek_v41.model import V41DSparkDraft


@pytest.fixture(scope="module")
def official():
    return load_official()


def _outputs(draft, frozen, batch):
    """Hidden states, logits and confidence logits of every block."""
    with torch.no_grad():
        hidden = draft(
            batch["hidden_states"],
            batch["positions"],
            batch["input_ids"],
            batch["anchors"],
            batch["keep"],
            frozen.embed,
        )[0]
        slots = batch["anchors"][0, :, None] + torch.arange(draft.config.block_size)
        markov = draft.markov(batch["input_ids"][0, slots])
        logits = F.linear(draft.last.norm(hidden), frozen.head.float())
        logits += F.linear(markov, draft.last.markov_head.head.weight)
        return hidden, logits, draft.confidence(hidden, markov)


@pytest.mark.parametrize(
    "window, anchors",
    [(16, [2, 3, 15, 16, 17, 40, 41, 110]), (128, [16, 127, 128, 129, 256, 290])],
)
def test_matches_the_official_decode_step(official, window, anchors):
    config = tiny_config(window_size=window)
    draft, frozen = random_draft(config), random_frozen(config)
    batch = random_batch(config, anchors, length=anchors[-1] + 10)
    outputs = _outputs(draft, frozen, batch)
    reference = OfficialDSpark(official, draft, frozen)
    for i, anchor in enumerate(anchors):
        expected = reference.decode(batch, anchor)
        for name, got, want in zip(("hidden", "logits", "confidence"), outputs, expected):
            torch.testing.assert_close(
                got[i], want, atol=1e-4, rtol=1e-4, msg=lambda m: f"{name} at {anchor}: {m}"
            )


def test_sparse_context_equals_dense_context():
    """A record keeps only the positions that its anchors see. The outputs must not change."""
    config = tiny_config()
    draft, frozen = random_draft(config), random_frozen(config)
    dense = random_batch(config, [50, 90])
    kept = torch.cat([torch.arange(34, 56), torch.arange(74, 96)])
    sparse = {name: dense[name][:, kept] for name in ("input_ids", "positions", "hidden_states")}
    sparse |= {"anchors": torch.searchsorted(kept, dense["anchors"]), "keep": dense["keep"]}
    for got, want in zip(_outputs(draft, frozen, sparse), _outputs(draft, frozen, dense)):
        torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)

    sparse["hidden_states"] = sparse["hidden_states"].clone()
    sparse["hidden_states"][0, 0] += 1  # Position 34 is the first one that anchor 50 sees.
    assert not torch.equal(
        _outputs(draft, frozen, sparse)[0][0], _outputs(draft, frozen, dense)[0][0]
    )


def test_blocks_do_not_see_each_other_or_the_future():
    config = tiny_config()
    draft, frozen = random_draft(config), random_frozen(config)
    batch = random_batch(config, [40, 42])
    alone = random_batch(config, [40])
    alone["hidden_states"][0, 40:] = 0
    torch.testing.assert_close(
        _outputs(draft, frozen, batch)[0][0], _outputs(draft, frozen, alone)[0][0]
    )


def test_every_parameter_gets_a_gradient():
    config = tiny_config(n_routed_experts=4)
    draft, frozen = random_draft(config), random_frozen(config)
    batch = random_batch(config, list(range(20, 100, 3)))
    hidden = draft(
        batch["hidden_states"],
        batch["positions"],
        batch["input_ids"],
        batch["anchors"],
        batch["keep"],
        frozen.embed,
    )
    hidden.square().sum().backward()
    missing = {n for n, p in draft.named_parameters() if p.grad is None or not p.grad.any()}
    assert missing == {  # The heads are not part of the hidden states.
        "layers.2.norm.weight",
        "layers.2.markov_head.embed.weight",
        "layers.2.markov_head.head.weight",
        "layers.2.confidence_head.proj.weight",
    }


def test_released_shape():
    """The config defaults give the tensors of the released checkpoint."""
    keymap = V41KeyMap(DeepseekV41DSparkConfig())
    assert len(keymap.header) == 2401
    with torch.device("meta"):
        draft = V41DSparkDraft(DeepseekV41DSparkConfig())
    tensors = dict(draft.named_parameters()) | dict(draft.named_buffers())
    assert {n: tuple(t.shape) for n, t in tensors.items()} == {
        n: t.shape for n, t in keymap.targets.items()
    }
    assert sum(p.numel() for p in draft.parameters()) == 14_225_361_762


def test_config_is_checked_against_the_snapshot(tmp_path):
    config = DeepseekV41DSparkConfig()
    text = {name: getattr(config, field) for field, name in _HF_NAMES.items()}
    text |= {"scoring_func": "sqrtsoftplus", "n_shared_experts": 1}
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"text_config": text, "vision_config": {}}))
    config.check_snapshot(tmp_path)

    text["dspark_block_size"] = 7
    path.write_text(json.dumps({"text_config": text, "vision_config": {}}))
    with pytest.raises(ValueError, match=f"{MODEL_ID}.*dspark_block_size=7"):
        config.check_snapshot(tmp_path)
