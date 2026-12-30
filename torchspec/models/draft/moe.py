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

"""Mixture-of-experts MLP shared by the draft models.

``build_mlp`` is the only entry point a decoder layer needs: it returns the draft's dense MLP,
or a ``DraftMoE`` when the config sets ``enable_moe``. The config names are those of published
EAGLE-4 drafts. EAGLE-4 loaders read the latent layout, one key per expert, which
``split_latent_experts`` writes; the packed ``sparse_swiglu`` weights are exported as trained.

DFlash, DFlash2 and DSpark drafts use the ``sparse_swiglu`` layout, for training only: no
inference engine loads them with a MoE yet, so ``refuse_moe_serving`` stops every serving export.

A new router score is an entry in ``SCORE_FUNCTIONS``; a new expert nonlinearity goes in
``ExpertBank.activate``. ``expert_bias_update_rate: 0`` freezes the selection bias.
"""

import re
from collections import defaultdict

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers import DeepseekV3Config, LlamaConfig
from transformers.activations import ACT2FN

from torchspec.utils.logging import logger

SPARSE_MOE = "sparse_swiglu"
LATENT_MOE = "nemotron_latent_relu2"
SCORE_FUNCTIONS = {"sigmoid": torch.sigmoid}

_PACKED_LATENT = re.compile(r"(.*\.experts)\.(up_proj|down_proj)")
_PER_EXPERT_LATENT = re.compile(r"(.*\.experts)\.(\d+)\.(up_proj|down_proj)\.weight")


def _unsupported(what: str) -> ValueError:
    return ValueError(
        f"enable_moe is not supported for {what}, only for Llama-style EAGLE, DFlash, DFlash2 and "
        "DSpark drafts. Earlier versions ignored it and trained a dense MLP; remove enable_moe to "
        "keep that."
    )


def _bias_update_rate(config):
    fallback = getattr(config, "moe_router_bias_update_rate", 1e-3)
    return getattr(config, "expert_bias_update_rate", fallback)


def validate_moe_config(config) -> None:
    """Reject MoE settings the draft would otherwise ignore or misread.

    ``enable_moe`` is the only switch. Expert counts and sizes without it are not an error,
    because ``DeepseekV3Config`` fills them in for every draft.
    """
    if not getattr(config, "enable_moe", False):
        return
    if isinstance(config, DeepseekV3Config):
        raise _unsupported(f"{type(config).__name__} drafts")
    if not isinstance(config, LlamaConfig):
        if getattr(config, "moe_architecture", None) == LATENT_MOE:
            raise ValueError(f"moe_architecture={LATENT_MOE!r} is only supported for EAGLE drafts")
        # Their dense MLP is always SiLU, and a warm start must keep its output.
        if getattr(config, "hidden_act", None) not in (None, "silu"):
            raise ValueError(f"enable_moe needs hidden_act='silu', got {config.hidden_act!r}")
        # These drafts have several layers, and all of them get a MoE.
        for name, every_layer in (("first_k_dense_replace", 0), ("moe_layer_freq", 1)):
            if getattr(config, name, None) not in (None, every_layer):
                raise ValueError(f"{name} is not supported: every draft layer gets a MoE")

    def positive(name):
        value = getattr(config, name, None)
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"enable_moe needs a positive integer {name}, got {value!r}")
        return value

    def one_of(name, default, choices):
        value = getattr(config, name, None) or default
        if value not in choices:
            raise ValueError(f"Unsupported {name}={value!r}, expected one of {sorted(choices)}")
        return value

    n, top_k = positive("n_routed_experts"), positive("num_experts_per_tok")
    positive("moe_intermediate_size")
    one_of("scoring_func", "sigmoid", SCORE_FUNCTIONS)
    one_of("topk_method", "noaux_tc", ("noaux_tc",))
    rate = _bias_update_rate(config)
    if type(rate) not in (int, float) or not 0 <= rate < float("inf"):  # bool is an int.
        raise ValueError(f"expert_bias_update_rate must be a number of at least 0, got {rate!r}")
    if one_of("moe_architecture", SPARSE_MOE, (SPARSE_MOE, LATENT_MOE)) == LATENT_MOE:
        positive("moe_latent_size")
        if getattr(config, "n_shared_experts", None):
            positive("moe_shared_expert_intermediate_size")

    n_group = getattr(config, "n_group", None) or 1
    topk_group = getattr(config, "topk_group", None) or n_group
    # Groups are ranked by their two best experts, so each needs at least two.
    if n % n_group or topk_group > n_group or (n_group > 1 and n // n_group < 2):
        raise ValueError(
            f"n_routed_experts={n} cannot be routed as topk_group={topk_group} of n_group={n_group}"
        )
    if top_k > n // n_group * topk_group:
        raise ValueError(
            f"num_experts_per_tok={top_k} exceeds the {n // n_group * topk_group} experts a token "
            "can reach"
        )


def refuse_moe_serving(config) -> None:
    """Raise for a MoE draft that no inference engine loads. Call before writing one to serve.

    An engine that skips unknown weights would serve such a draft with an uninitialized MLP.
    """
    if getattr(config, "enable_moe", False) and not isinstance(config, LlamaConfig):
        raise ValueError(
            f"No inference engine loads a {type(config).__name__} draft with enable_moe yet, so it "
            "cannot be exported or served. It can be trained, evaluated and resumed in TorchSpec"
        )


def build_mlp(config, dense_cls, *, supports_moe: bool = False) -> nn.Module:
    """The MLP of one draft decoder layer: ``dense_cls``, or a MoE when the config enables it.

    A decoder layer opts in with ``supports_moe``. The config class cannot decide this, since a
    draft can be built directly from another draft's config.
    """
    validate_moe_config(config)
    if not getattr(config, "enable_moe", False):
        return dense_cls(config)
    if not supports_moe:
        raise _unsupported(f"{dense_cls.__name__} layers built from a {type(config).__name__}")
    return DraftMoE(config)


# DFlashConfig declares neither field.
def _init_std(config) -> float:
    return getattr(config, "initializer_range", 0.02)


def _activation(config) -> nn.Module:
    return ACT2FN[getattr(config, "hidden_act", None) or "silu"]


class ExpertRouter(nn.Module):
    """DeepSeek-V3 router whose expert-selection bias balances load without a loss."""

    def __init__(self, config):
        super().__init__()
        n = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.n_group = getattr(config, "n_group", None) or 1
        self.topk_group = getattr(config, "topk_group", None) or self.n_group
        self.norm_topk_prob = getattr(config, "norm_topk_prob", True)
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.score = SCORE_FUNCTIONS[getattr(config, "scoring_func", None) or "sigmoid"]
        self.weight = nn.Parameter(
            nn.init.normal_(torch.empty(n, config.hidden_size), std=_init_std(config))
        )
        self.register_buffer("e_score_correction_bias", torch.zeros(n))
        self.register_buffer("load", torch.zeros(n, dtype=torch.long), persistent=False)
        self.update_rate = _bias_update_rate(config)

    def _apply(self, fn, recurse=True):
        # The bias stays fp32 through model.to(bf16): bf16 cannot take 1e-3 steps past |0.25|.
        super()._apply(fn, recurse)
        self.e_score_correction_bias = self.e_score_correction_bias.float()
        return self

    def forward(self, x):
        """Top-k experts per token and their fp32 combine weights."""
        scores = self.score(F.linear(x.float(), self.weight.float()))
        biased = scores + self.e_score_correction_bias

        # Group-limited routing keeps the topk_group groups with the best top-2 biased scores.
        if self.n_group > 1:
            groups = biased.unflatten(-1, (self.n_group, -1))
            best = groups.topk(2, dim=-1).values.sum(-1).topk(self.topk_group, dim=-1).indices
            dropped = torch.ones_like(groups[..., 0], dtype=torch.bool).scatter_(1, best, False)
            biased = groups.masked_fill(dropped[..., None], float("-inf")).flatten(1)

        # The bias only selects experts; the unbiased scores weight them.
        idx = biased.topk(self.top_k, dim=-1).indices
        weights = scores.gather(1, idx)
        if self.norm_topk_prob:
            weights = weights / weights.sum(-1, keepdim=True)
        return idx, weights * self.routed_scaling_factor


@torch.no_grad()
def update_router_biases(model: nn.Module) -> torch.Tensor | None:
    """Step every router's bias towards balanced load; call once per optimizer step.

    Returns each router's max / mean expert load since the last call, or None without a router.
    All ranks must call it, since the loads are summed over them.
    """
    routers = [m for m in model.modules() if isinstance(m, ExpertRouter)]
    if not routers:
        return None
    load = torch.stack([router.load for router in routers]).float()
    if dist.is_initialized():
        dist.all_reduce(load)
    mean = load.mean(-1, keepdim=True)

    # Under-loaded experts step up, over-loaded ones down.
    for router, step in zip(routers, (mean - load).sign()):
        router.e_score_correction_bias += router.update_rate * step
        router.load.zero_()
    return load.amax(-1) / mean.squeeze(-1)


def routed_expert_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Parameters of the routed experts of a draft. Routers and shared experts are not included."""
    banks = [m for m in model.modules() if getattr(m, "holds_routed_experts", False)]
    return [parameter for bank in banks for parameter in bank.parameters()]


class ExpertBank(nn.Module):
    """All routed experts packed into two weights, run as one grouped GEMM per projection.

    SwiGLU experts are stored as w13 (gate | up) and w2, latent ReLU^2 ones as up and down.
    """

    holds_routed_experts = True

    def __init__(self, config, width, latent):
        super().__init__()
        self.gated = not latent
        self.act_fn = _activation(config)
        self.weight_names = ("up_proj", "down_proj") if latent else ("w13_weight", "w2_weight")
        n, inter = config.n_routed_experts, config.moe_intermediate_size
        up = torch.empty(n, inter if latent else 2 * inter, width)
        up = nn.Parameter(nn.init.normal_(up, std=_init_std(config)))
        # Zero down projections make a new routed bank a no-op, so an upcycled draft starts
        # from its dense output.
        down = nn.Parameter(torch.zeros(n, width, inter))
        # Sorted by name: saved optimizer state and gradient clipping follow parameter order.
        for name, weight in sorted(zip(self.weight_names, (up, down)), key=lambda item: item[0]):
            self.register_parameter(name, weight)

    def activate(self, inner):
        if not self.gated:
            return self.act_fn(inner)
        gate, value = inner.chunk(2, dim=-1)
        return self.act_fn(gate) * value

    def forward(self, x, idx, weights, counts):
        """Sum over each token's experts ``idx`` [T, k], weighted by ``weights`` [T, k].

        ``counts`` is the number of (token, slot) pairs per expert.
        """
        # Pairs sorted by expert feed the grouped GEMMs.
        order = idx.flatten().argsort()
        tokens = order // idx.shape[1]
        offs = counts.cumsum(0).int()
        up, down = (getattr(self, name) for name in self.weight_names)
        inner = self.activate(F.grouped_mm(x[tokens], up.transpose(1, 2), offs=offs))
        out = F.grouped_mm(inner, down.transpose(1, 2), offs=offs)

        # Weight each expert output and sum it back onto its token.
        out = out * weights.flatten()[order, None].to(out.dtype)
        return x.new_zeros(x.shape).index_add_(0, tokens, out)


class SharedExpert(nn.Module):
    def __init__(self, hidden_size, intermediate_size, act_fn, gated):
        super().__init__()
        if gated:
            self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = act_fn

    def forward(self, x):
        h = self.up_proj(x)
        gated = hasattr(self, "gate_proj")
        return self.down_proj(self.act_fn(self.gate_proj(x)) * h if gated else self.act_fn(h))


class DraftMoE(nn.Module):
    """``sparse_swiglu`` (default) or ``nemotron_latent_relu2`` MoE replacing the dense MLP."""

    def __init__(self, config):
        super().__init__()
        self.latent = getattr(config, "moe_architecture", None) == LATENT_MOE
        hidden, inter = config.hidden_size, config.moe_intermediate_size
        width = config.moe_latent_size if self.latent else hidden

        self.gate = ExpertRouter(config)
        self.experts = ExpertBank(config, width, self.latent)

        # Latent experts run between these projections.
        if self.latent:
            self.fc1_latent_proj = nn.Linear(hidden, width, bias=False)
            self.fc2_latent_proj = nn.Linear(width, hidden, bias=False)

        # n_shared_experts are folded into one full-width expert.
        n_shared = getattr(config, "n_shared_experts", None) or 0
        shared_inter = (
            config.moe_shared_expert_intermediate_size if self.latent and n_shared else inter
        )
        self.shared_experts = (
            SharedExpert(
                hidden, shared_inter * n_shared, _activation(config), gated=not self.latent
            )
            if n_shared
            else None
        )

    def forward(self, hidden_states, token_mask=None):
        """``token_mask`` [B, T] is False for padding, which does not count towards the load."""
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        idx, weights = self.gate(x)
        # Not bincount: its output shape is dynamic, which breaks the torch.compile graph.
        flat = idx.flatten()
        counts = torch.zeros_like(self.gate.load).scatter_add_(0, flat, torch.ones_like(flat))
        if self.training:
            load = counts
            if token_mask is not None:
                real = token_mask.reshape(-1, 1).expand_as(idx).flatten().long()
                load = torch.zeros_like(counts).scatter_add_(0, flat, real)
            self.gate.load += load

        h = self.fc1_latent_proj(x) if self.latent else x
        out = self.experts(h, idx, weights, counts)
        if self.latent:
            out = self.fc2_latent_proj(out)
        if self.shared_experts is not None:
            out = out + self.shared_experts(x)
        return out.view_as(hidden_states)


def split_latent_experts(tensors: dict) -> dict:
    """Packed latent experts to the one-key-per-expert layout EAGLE-4 loaders read."""
    out = {}
    for key, value in tensors.items():
        m = _PACKED_LATENT.fullmatch(key)
        out.update(
            {f"{m[1]}.{i}.{m[2]}.weight": w.clone() for i, w in enumerate(value)}
            if m
            else {key: value}
        )
    return out


def stack_latent_experts(tensors: dict) -> dict:
    """Inverse of ``split_latent_experts``."""
    out, groups = {}, defaultdict(dict)
    for key, value in tensors.items():
        m = _PER_EXPERT_LATENT.fullmatch(key)
        if m:
            groups[f"{m[1]}.{m[3]}"][int(m[2])] = value
        else:
            out[key] = value
    out.update({k: torch.stack([g[i] for i in sorted(g)]) for k, g in groups.items()})
    return out


def upcycle_dense_mlps(tensors: dict, expected: dict) -> dict:
    """Start the MoE layers of the state dict ``expected`` from a checkpoint's dense MLPs.

    Routed experts keep their no-op init (zero down projections) and a shared expert as wide as
    the dense MLP takes it over, so the draft first computes what the dense one did.
    """
    out, suffix = dict(tensors), ".gate.e_score_correction_bias"
    for prefix in [k.removesuffix(suffix) for k in expected if k.endswith(suffix)]:
        # A dense EAGLE MLP keeps its serving name, since the MoE draft has no such key.
        for source in (prefix, prefix.replace("midlayer.", "layers.0.")):
            names = [f"{p}_proj.weight" for p in ("gate", "up", "down")]
            if any(f"{source}.{name}" not in out for name in names):
                continue
            dense = {f"{prefix}.shared_experts.{n}": out.pop(f"{source}.{n}") for n in names}
            out.update({k: v for k, v in expected.items() if k.startswith(f"{prefix}.")})
            if all(k in expected and expected[k].shape == v.shape for k, v in dense.items()):
                out.update(dense)
            else:
                logger.warning(
                    f"{prefix}: the checkpoint's dense MLP is dropped and the MoE starts from "
                    "random weights. Keeping it needs SwiGLU shared experts as wide as that MLP: "
                    "n_shared_experts * moe_intermediate_size == intermediate_size"
                )
            break
    return out
