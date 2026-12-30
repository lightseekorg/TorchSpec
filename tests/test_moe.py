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

"""The shared draft MoE against a per-token reference, and its config checks."""

import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from transformers import LlamaConfig

from torchspec.models.draft.auto import AutoDraftModelConfig, AutoEagle3DraftModel
from torchspec.models.draft.dflash import DFlashDraftModel
from torchspec.models.draft.moe import (
    LATENT_MOE,
    DraftMoE,
    build_mlp,
    split_latent_experts,
    stack_latent_experts,
    update_router_biases,
)

_MOE = dict(
    hidden_size=32,
    initializer_range=0.5,
    enable_moe=True,
    n_routed_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=16,
    n_shared_experts=1,
    n_group=4,
    topk_group=2,
    routed_scaling_factor=2.5,
    hidden_act="silu",
)
_LATENT = {
    **_MOE,
    "moe_architecture": LATENT_MOE,
    "hidden_act": "relu2",
    "moe_latent_size": 24,
    "moe_shared_expert_intermediate_size": 40,
}


def _moe(**overrides):
    torch.manual_seed(0)
    moe = DraftMoE(LlamaConfig(**{**_MOE, **overrides}))
    with torch.no_grad():
        for p in moe.experts.parameters():
            p.normal_()
        moe.gate.e_score_correction_bias.normal_(std=0.3)
    return moe


def _reference(moe, x):
    up, down = (getattr(moe.experts, name) for name in moe.experts.weight_names)
    out = []
    for t in x:
        scores = (moe.gate.weight @ t).sigmoid()
        biased = (scores + moe.gate.e_score_correction_bias).view(moe.gate.n_group, -1)
        groups = biased.topk(2).values.sum(-1).topk(moe.gate.topk_group).indices
        allowed = torch.full_like(biased, float("-inf"))
        allowed[groups] = biased[groups]
        idx = allowed.flatten().topk(moe.gate.top_k).indices
        weights = scores[idx] / scores[idx].sum() * moe.gate.routed_scaling_factor
        h = moe.fc1_latent_proj(t) if moe.latent else t
        y = 0
        for e, w in zip(idx, weights):
            inner = up[e] @ h
            if moe.latent:
                inner = F.relu(inner) ** 2
            else:
                gate, value = inner.chunk(2)
                inner = F.silu(gate) * value
            y = y + w * (down[e] @ inner)
        y = moe.fc2_latent_proj(y) if moe.latent else y
        out.append(y + moe.shared_experts(t))
    return torch.stack(out)


class TestDraftMoE(unittest.TestCase):
    def test_matches_reference(self):
        for config in (_MOE, _LATENT):
            with self.subTest(architecture=config.get("moe_architecture", "sparse_swiglu")):
                moe = _moe(**config)
                x = torch.randn(3, 5, 32)
                torch.testing.assert_close(
                    moe(x), _reference(moe, x.view(-1, 32)).view_as(x), rtol=1e-4, atol=1e-4
                )

    def test_gradients_match_reference(self):
        for config in (_MOE, _LATENT):
            with self.subTest(architecture=config.get("moe_architecture", "sparse_swiglu")):
                moe = _moe(**config)
                x = torch.randn(3, 5, 32, requires_grad=True)
                upstream = torch.randn(3, 5, 32)
                grads = []
                for forward in (moe, lambda x: _reference(moe, x.view(-1, 32)).view_as(x)):
                    moe.zero_grad()
                    x.grad = None
                    (forward(x) * upstream).sum().backward()
                    grads.append(
                        {"input": x.grad, **{n: p.grad for n, p in moe.named_parameters()}}
                    )
                for name, grad in grads[0].items():
                    self.assertGreater(grad.abs().sum().item(), 0, name)
                    # ReLU^2 gradients are large; fp32 sums them in a different order.
                    torch.testing.assert_close(grad, grads[1][name], rtol=1e-3, atol=1e-3)

    def test_serving_layout(self):
        swiglu, latent = _moe(), _moe(**_LATENT)
        self.assertEqual(swiglu.experts.w13_weight.shape, (8, 32, 32))
        self.assertEqual(swiglu.experts.w2_weight.shape, (8, 32, 16))
        state = {f"layers.0.mlp.{k}": v for k, v in latent.state_dict().items()}
        served = split_latent_experts(state)
        self.assertEqual(served["layers.0.mlp.experts.7.up_proj.weight"].shape, (16, 24))
        self.assertEqual(served["layers.0.mlp.experts.0.down_proj.weight"].shape, (24, 16))
        self.assertNotIn("layers.0.mlp.experts.up_proj", served)
        restored = stack_latent_experts(served)
        self.assertEqual(restored.keys(), state.keys())
        for key, value in state.items():
            self.assertTrue(torch.equal(restored[key], value), key)

    def test_bias_steps_towards_balanced_load(self):
        moe = _moe(n_group=1, topk_group=1).to(torch.bfloat16)
        self.assertEqual(moe.gate.e_score_correction_bias.dtype, torch.float32)
        bias = moe.gate.e_score_correction_bias.clone()
        x = torch.randn(64, 32, dtype=torch.bfloat16)
        moe.eval()(x)
        self.assertEqual(int(moe.gate.load.sum()), 0)
        moe.train()(x)
        load = moe.gate.load.clone()
        self.assertEqual(int(load.sum()), 64 * 2)
        imbalance = update_router_biases(moe)
        self.assertAlmostEqual(imbalance.item(), (load.max() / load.float().mean()).item(), 5)
        step = moe.gate.e_score_correction_bias - bias
        self.assertTrue(torch.equal(step.sign(), (load.float().mean() - load).sign()))
        self.assertEqual(int(moe.gate.load.sum()), 0)

    def test_masked_tokens_are_routed_but_not_counted(self):
        moe = _moe(n_group=1, topk_group=1).train()
        x, mask = torch.randn(2, 6, 32), torch.tensor([[True] * 4 + [False] * 2, [False] * 6])
        moe(x[:1, :4])
        expected = moe.gate.load.clone()
        moe.gate.load.zero_()
        out = moe(x, mask)
        self.assertTrue(torch.equal(moe.gate.load, expected))
        torch.testing.assert_close(out, moe.eval()(x))

    def test_routers_step_together_with_one_all_reduce(self):
        # Two ranks whose summed loads tip the balance the other way from the local ones.
        layers = torch.nn.ModuleList([_moe(), _moe()])
        local = torch.tensor([[9, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1, 9]])
        remote = torch.tensor([[0, 20, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 20, 0]])
        for moe, load in zip(layers, local):
            moe.gate.load.copy_(load)
        before = [moe.gate.e_score_correction_bias.clone() for moe in layers]
        with (
            mock.patch("torchspec.models.draft.moe.dist.is_initialized", return_value=True),
            mock.patch(
                "torchspec.models.draft.moe.dist.all_reduce",
                side_effect=lambda load: load.add_(remote),
            ) as all_reduce,
        ):
            imbalance = update_router_biases(layers)
        all_reduce.assert_called_once()
        total = (local + remote).float()
        torch.testing.assert_close(imbalance, total.amax(-1) / total.mean(-1))
        for moe, bias, load in zip(layers, before, total):
            expected = bias + 1e-3 * (load.mean() - load).sign()
            self.assertTrue(torch.equal(moe.gate.e_score_correction_bias, expected))

    def test_a_dense_draft_has_no_router_to_step(self):
        self.assertIsNone(update_router_biases(torch.nn.Linear(2, 2)))

    def test_parameter_names_and_order(self):
        # Published checkpoints pin the names; saved optimizer state pins the order.
        shared = ["shared_experts.up_proj.weight", "shared_experts.down_proj.weight"]
        self.assertEqual(
            [name for name, _ in _moe().named_parameters()],
            ["gate.weight", "experts.w13_weight", "experts.w2_weight"]
            + ["shared_experts.gate_proj.weight", *shared],
        )
        self.assertEqual(
            [name for name, _ in _moe(**_LATENT).named_parameters()],
            ["gate.weight", "experts.down_proj", "experts.up_proj"]
            + ["fc1_latent_proj.weight", "fc2_latent_proj.weight", *shared],
        )
        self.assertIn("gate.e_score_correction_bias", _moe().state_dict())
        self.assertNotIn("gate.load", _moe().state_dict())


_DRAFT = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=4,
    vocab_size=128,
    rms_norm_eps=1e-6,
    max_position_embeddings=128,
    hidden_act="silu",
    pad_token_id=0,
    mask_token_id=1,
)
_MLA = dict(q_lora_rank=16, kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=16)
_BLOCK_DRAFTS = {
    "DFlashDraftModel": {},
    "DFlash2DraftModel": dict(block_size=4, selector_rank=8),
    "Qwen3DSparkModel": dict(markov_rank=8),
    "K3DSparkModel": dict(markov_rank=8, **_MLA),
}


class TestMoEConfig(unittest.TestCase):
    def _load(self, architecture, **overrides):
        return AutoDraftModelConfig.from_dict(
            {"architectures": [architecture], **_DRAFT, **overrides}
        )

    def test_mla_eagle_refuses_enable_moe(self):
        architecture = "Eagle3DeepseekV2ForCausalLM"
        moe = {k: v for k, v in _MOE.items() if k != "hidden_size"}
        with self.assertRaisesRegex(ValueError, "enable_moe is not supported"):
            self._load(architecture, **_MLA, **moe)
        # A config object that skipped AutoDraftModelConfig is caught by the layer.
        config = self._load(architecture, **_MLA)
        AutoEagle3DraftModel.from_config(config)
        config.enable_moe = True
        with self.assertRaisesRegex(ValueError, "enable_moe is not supported"):
            AutoEagle3DraftModel.from_config(config)

    def test_a_layer_that_did_not_opt_in_refuses_enable_moe(self):
        with self.assertRaisesRegex(ValueError, "Identity layers built from a LlamaConfig"):
            build_mlp(LlamaConfig(**_MOE), torch.nn.Identity)

    def test_a_dflash_draft_built_from_a_llama_config_refuses_enable_moe(self):
        """It would skip the checks, and the export refusal, that go by config class."""
        config = dict(vocab_size=64, intermediate_size=64, num_hidden_layers=1, num_target_layers=1)
        config.update(num_attention_heads=4, num_key_value_heads=2)
        DFlashDraftModel(LlamaConfig(**config, hidden_size=32))
        with self.assertRaisesRegex(ValueError, "DFlashMLP layers built from a LlamaConfig"):
            DFlashDraftModel(LlamaConfig(**config, **_MOE))

    def test_block_drafts_refuse_settings_they_would_ignore(self):
        moe = {k: v for k, v in _MOE.items() if k != "hidden_size"}
        latent = {k: v for k, v in _LATENT.items() if k not in ("hidden_size", "hidden_act")}
        for architecture, extra in _BLOCK_DRAFTS.items():
            self._load(architecture, **extra, **moe, first_k_dense_replace=0, moe_layer_freq=1)
            for overrides, message in (
                ({"hidden_act": "gelu"}, "hidden_act"),
                (latent, "only supported for EAGLE drafts"),
                ({"first_k_dense_replace": 1}, "every draft layer gets a MoE"),
                ({"moe_layer_freq": 2}, "every draft layer gets a MoE"),
            ):
                with self.subTest(architecture=architecture, **overrides):
                    with self.assertRaisesRegex(ValueError, message):
                        self._load(architecture, **{**extra, **moe, **overrides})

    def test_invalid_settings_are_refused(self):
        self._load("LlamaForCausalLMEagle4", **_MOE)
        self._load("LlamaForCausalLMEagle4", **_LATENT)
        self._load("LlamaForCausalLMEagle4", **_MOE, expert_bias_update_rate=0)
        for overrides, message in (
            ({"n_routed_experts": None}, "n_routed_experts"),
            ({"num_experts_per_tok": 0}, "num_experts_per_tok"),
            ({"moe_intermediate_size": None}, "moe_intermediate_size"),
            ({"moe_architecture": "latent"}, "moe_architecture"),
            ({"scoring_func": "softmax"}, "scoring_func"),
            ({"topk_method": "greedy"}, "topk_method"),
            ({"expert_bias_update_rate": None}, "expert_bias_update_rate"),
            ({"expert_bias_update_rate": "1e-3"}, "expert_bias_update_rate"),
            ({"expert_bias_update_rate": True}, "expert_bias_update_rate"),
            ({"expert_bias_update_rate": False}, "expert_bias_update_rate"),
            ({"moe_router_bias_update_rate": -1e-3}, "expert_bias_update_rate"),
            ({"n_group": 3}, "cannot be routed"),
            ({"n_group": 8}, "cannot be routed"),
            ({"topk_group": 5}, "cannot be routed"),
            ({"topk_group": 1, "num_experts_per_tok": 3}, "can reach"),
            ({**_LATENT, "moe_latent_size": None}, "moe_latent_size"),
            (
                {**_LATENT, "moe_shared_expert_intermediate_size": None},
                "moe_shared_expert_intermediate_size",
            ),
        ):
            with self.subTest(**overrides), self.assertRaisesRegex(ValueError, message):
                self._load("LlamaForCausalLMEagle4", **{**_MOE, **overrides})

    def test_expert_sizes_without_the_switch_stay_dense(self):
        moe = {k: v for k, v in _MOE.items() if k not in ("hidden_size", "enable_moe")}
        for architecture in ("LlamaForCausalLMEagle3", "Eagle3DeepseekV2ForCausalLM"):
            extra = _MLA if "Deepseek" in architecture else {}
            draft = AutoEagle3DraftModel.from_config(self._load(architecture, **extra, **moe))
            self.assertNotIsInstance(draft.midlayer.mlp, DraftMoE)


if __name__ == "__main__":
    unittest.main()
