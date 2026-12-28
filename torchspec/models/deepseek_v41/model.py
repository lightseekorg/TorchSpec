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

"""Trainable DSpark draft of DeepSeek V4.1 Flash (the three ``mtp.*`` layers).

It computes the decode step of the released ``inference/model.py`` (``DSparkBlock``,
``DSparkAttention``, ``MoE`` and ``Block.hc_*``) for many anchors at once:

* Hyper-connections (HC) keep four residual streams. The pre-mix is shifted by one sublayer:
  attention uses the pre-mix of the previous FFN, and the FFN that of the attention. The first
  layer starts from stream 0.
* Attention has one shared head for keys and values, RoPE on the last 64 dims at absolute
  positions, a learned sink logit per head, and an inverse RoPE on the output.
* The MoE router picks the top-k experts with a bias that only affects the choice. The routed
  experts of a layer are stacked and run with ``F.grouped_mm``.

Parameters hold FP32 values. Matrix products run in ``config.compute_dtype``. The router, HC
mixes, sinks, softmax and norm statistics run in FP32, as in the reference.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from torchspec.models.deepseek_v41.config import DeepseekV41DSparkConfig
from torchspec.models.deepseek_v41.quant import clamp_to_range_, fake_quantize
from torchspec.models.deepseek_v41.visibility import anchor_positions, history_index


# ---- small pieces -------------------------------------------------------------------------
class V41Linear(nn.Module):
    """A linear layer without bias. The checkpoint stores its weight as FP8.

    ``scales`` holds the checkpoint's scales. With ``fake_quant`` on, the forward uses the weight
    as the export will store it.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fake_quant = False
        self.scales: torch.Tensor | None = None
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))

    def effective_weight(self, dtype: torch.dtype) -> torch.Tensor:
        # The export rounds in the same two steps.
        weight = self.weight.to(dtype)
        if self.fake_quant:
            return fake_quantize(weight, self.scales, "deepseek_fp8", dtype)
        return weight

    @torch.no_grad()
    def clamp_to_scales_(self) -> None:
        """Clamp the rows of this rank to the range of their scales."""
        _, offset = local_region(self.weight)
        local = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        clamp_to_range_(local, self.scales, "deepseek_fp8", first_row=offset[0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(x.dtype))


class V41RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        # The checkpoint stores the weight in the dtype of the matrix products.
        return (self.weight.to(dtype).float() * xf).to(dtype)


class _Weight(nn.Module):
    """Holds one ``weight``, to give it the same name as in the checkpoint."""

    def __init__(self, *shape: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(*shape, dtype=torch.float32))


def rope_angles(positions: torch.Tensor, rope_dim: int, theta: float) -> torch.Tensor:
    """Complex rotations ``[..., rope_dim/2]`` at absolute ``positions``."""
    inv = 1.0 / (
        theta
        ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=positions.device) / rope_dim)
    )
    ang = positions.clamp(min=0).to(torch.float32).unsqueeze(-1) * inv
    return torch.polar(torch.ones_like(ang), ang)


def apply_rope(
    x: torch.Tensor, freqs: torch.Tensor, rope_dim: int, inverse: bool = False
) -> torch.Tensor:
    """Rotate the last ``rope_dim`` dims of ``x`` as complex pairs. ``freqs`` must broadcast."""
    nope, rot = x[..., :-rope_dim], x[..., -rope_dim:]
    c = torch.view_as_complex(rot.float().unflatten(-1, (-1, 2)).contiguous())
    f = freqs.conj() if inverse else freqs
    rot = torch.view_as_real(c * f).flatten(-2).to(x.dtype)
    return torch.cat([nope, rot], dim=-1)


def sinkhorn_split(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc: int,
    iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The reference ``hc_split_sinkhorn`` kernel. ``mixes`` is ``[..., (2+hc)*hc]`` in FP32."""
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
    comb = mixes[..., 2 * hc :] * hc_scale[2] + hc_base[2 * hc :]
    comb = comb.unflatten(-1, (hc, hc))  # [j, k] = mixes[2hc + j*hc + k]
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


# ---- attention ----------------------------------------------------------------------------
class V41DSparkAttention(nn.Module):
    def __init__(self, c: DeepseekV41DSparkConfig):
        super().__init__()
        self.c = c
        self.n_heads, self.head_dim, self.rope_dim = c.num_heads, c.head_dim, c.rope_head_dim
        self.attn_sink = nn.Parameter(torch.zeros(c.num_heads, dtype=torch.float32))
        self.wq_a = V41Linear(c.hidden_size, c.q_lora_rank)
        self.q_norm = V41RMSNorm(c.q_lora_rank, c.norm_eps)
        self.wq_b = V41Linear(c.q_lora_rank, c.num_heads * c.head_dim)
        self.wkv = V41Linear(c.hidden_size, c.head_dim)
        self.kv_norm = V41RMSNorm(c.head_dim, c.norm_eps)
        self.wo_a = V41Linear(c.num_heads * c.head_dim // c.o_groups, c.o_groups * c.o_lora_rank)
        self.wo_b = V41Linear(c.o_groups * c.o_lora_rank, c.hidden_size)
        self.softmax_scale = c.head_dim**-0.5

    def kv(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Shared K=V ``[..., head_dim]`` with RoPE at ``positions``."""
        kv = self.kv_norm(self.wkv(x))
        return apply_rope(
            kv, rope_angles(positions, self.rope_dim, self.c.rope_theta), self.rope_dim
        )

    def forward(
        self,
        x: torch.Tensor,  # [N, S, d]
        blk_pos: torch.Tensor,  # [N, S]
        main_x: torch.Tensor,  # [B, K, d] projected target features
        positions: torch.Tensor,  # [B, K]
        hist_idx: torch.Tensor,  # [B, A, W] from history_index
        keep: torch.Tensor,  # [B, A]
    ) -> torch.Tensor:
        N, S, _ = x.shape
        B, A, W = hist_idx.shape
        H, D, rd = self.n_heads, self.head_dim, self.rope_dim
        freqs = rope_angles(blk_pos, rd, self.c.rope_theta)  # [N, S, rd/2]
        # Computed here and not by the caller, so that FSDP has gathered wkv and kv_norm.
        ctx_kv = self.kv(main_x, positions)  # [B, K, D]

        q = self.wq_b(self.q_norm(self.wq_a(x))).unflatten(-1, (H, D))
        q = apply_rope(q, freqs.unsqueeze(-2), rd)
        kv_blk = self.kv(x, blk_pos)  # [N, S, D]

        gidx = hist_idx.clamp(min=0).reshape(B, A * W, 1).expand(-1, -1, D)
        kv_hist = torch.gather(ctx_kv, 1, gidx).view(N, W, D)
        kv_all = torch.cat([kv_hist, kv_blk.to(kv_hist.dtype)], dim=1)  # [N, W+S, D]
        keep_n = keep.reshape(N)
        valid = torch.cat(
            [hist_idx.reshape(N, W) >= 0, keep_n.unsqueeze(-1).expand(N, S)], dim=1
        )  # [N, W+S]

        scores = torch.einsum("nqhd,ntd->nqht", q.float(), kv_all.float()) * self.softmax_scale
        scores = scores.masked_fill(~valid.view(N, 1, 1, W + S), float("-inf"))
        sink = self.attn_sink.float().view(1, 1, H, 1).expand(N, S, H, 1)
        probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
        # The serving kernel rounds the probabilities and the values to BF16 before this product.
        # Here both stay in FP32, so serving differs by that rounding.
        o = torch.einsum("nqht,ntd->nqhd", probs, kv_all.float())
        o = o * keep_n.view(N, 1, 1, 1).to(o.dtype)
        o = apply_rope(o, freqs.unsqueeze(-2), rd, inverse=True).to(x.dtype)

        G = self.c.o_groups
        o = o.reshape(N, S, G, -1)
        wo_a = self.wo_a.effective_weight(o.dtype).view(G, self.c.o_lora_rank, -1)
        o = torch.einsum("nsgd,grd->nsgr", o, wo_a)
        return self.wo_b(o.flatten(2))


# ---- MoE ----------------------------------------------------------------------------------
class V41Gate(nn.Module):
    def __init__(self, c: DeepseekV41DSparkConfig):
        super().__init__()
        self.topk = c.n_activated_experts
        self.route_scale = c.route_scale
        self.weight = nn.Parameter(
            torch.empty(c.n_routed_experts, c.hidden_size, dtype=torch.float32)
        )
        self.register_buffer("bias", torch.zeros(c.n_routed_experts, dtype=torch.float32))
        if c.vision_enabled:
            self.register_buffer("bias_vl", torch.zeros(c.n_routed_experts, dtype=torch.float32))
        else:
            self.bias_vl = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.linear(x.float(), self.weight.float())
        scores = F.softplus(scores).sqrt()
        indices = (scores + self.bias.float()).topk(self.topk, dim=-1)[1]
        weights = scores.gather(1, indices)
        if self.topk > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.route_scale, indices


def _swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = gate.float(), up.float()
    if limit > 0:
        up = up.clamp(min=-limit, max=limit)
        gate = gate.clamp(max=limit)
    return F.silu(gate) * up


class _ContiguousGrad(torch.autograd.Function):
    """Identity with a contiguous gradient, which ``grouped_mm`` needs on CPU."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g.contiguous()


class V41SharedExpert(nn.Module):
    def __init__(self, c: DeepseekV41DSparkConfig):
        super().__init__()
        self.limit = c.swiglu_limit
        self.w1 = V41Linear(c.hidden_size, c.moe_inter_dim)
        self.w2 = V41Linear(c.moe_inter_dim, c.hidden_size)
        self.w3 = V41Linear(c.hidden_size, c.moe_inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = _swiglu(self.w1(x), self.w3(x), self.limit)
        return self.w2(h.to(x.dtype))


class V41RoutedExperts(nn.Module):
    """Routed experts, stacked as ``w1/w3 [E, inter, d]`` and ``w2 [E, d, inter]``.

    The checkpoint stores them as MXFP4. ``scales`` holds its scales, in the same stacks.
    """

    holds_routed_experts = True

    def __init__(self, c: DeepseekV41DSparkConfig):
        super().__init__()
        self.c = c
        E, d, inter = c.n_routed_experts, c.hidden_size, c.moe_inter_dim
        self.w1 = nn.Parameter(torch.empty(E, inter, d, dtype=torch.float32))
        self.w2 = nn.Parameter(torch.empty(E, d, inter, dtype=torch.float32))
        self.w3 = nn.Parameter(torch.empty(E, inter, d, dtype=torch.float32))
        self.fake_quant = False
        self.scales: dict[str, torch.Tensor] = {}

    def effective_weight(self, name: str, dtype: torch.dtype) -> torch.Tensor:
        weight = getattr(self, name).to(dtype)
        if self.fake_quant:
            return fake_quantize(weight, self.scales[name], "mxfp4", dtype)
        return weight

    @torch.no_grad()
    def clamp_to_scales_(self) -> None:
        """Clamp this rank's experts to the range of their scales.

        Outside of it the fake quantization passes no gradient, so a weight could not come back.
        """
        for name in ("w1", "w2", "w3"):
            param, scales = getattr(self, name), self.scales[name]
            shape, offset = local_region(param)
            scales = scales[offset[0] : offset[0] + shape[0]]
            local = param.to_local() if isinstance(param, DTensor) else param
            if local.numel():
                clamp_to_range_(local, scales, "mxfp4")

    def forward(
        self, x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        dtype = x.dtype
        T, k = indices.shape
        w1, w2, w3 = (self.effective_weight(n, dtype) for n in ("w1", "w2", "w3"))
        flat = indices.flatten()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.c.n_routed_experts)
        offs = torch.cumsum(counts, 0).to(torch.int32)
        xs = x[order // k]
        h1 = _ContiguousGrad.apply(F.grouped_mm(xs, w1.transpose(-2, -1), offs=offs))
        h3 = _ContiguousGrad.apply(F.grouped_mm(xs, w3.transpose(-2, -1), offs=offs))
        h = _swiglu(h1, h3, self.c.swiglu_limit) * weights.flatten()[order].unsqueeze(-1)
        out = _ContiguousGrad.apply(F.grouped_mm(h.to(dtype), w2.transpose(-2, -1), offs=offs))
        # Undo the sort, then add the k outputs of a token by ascending expert, as the reference
        # does. Another order would round differently.
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device)
        per_token = out[inverse].view(T, k, -1).float()
        by_expert = torch.argsort(indices, dim=1, stable=True).unsqueeze(-1)
        per_token = torch.gather(per_token, 1, by_expert.expand_as(per_token))
        y = per_token[:, 0]
        for j in range(1, k):
            y = y + per_token[:, j]
        return y


class V41MoE(nn.Module):
    def __init__(self, c: DeepseekV41DSparkConfig):
        super().__init__()
        self.c = c
        self.gate = V41Gate(c)
        self.experts = V41RoutedExperts(c)
        self.shared_experts = V41SharedExpert(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        weights, indices = self.gate(flat)
        self.last_indices = indices.detach()  # Read by the trainer to watch the routing.
        y = self.experts(flat, weights, indices)
        y = y + self.shared_experts(flat).float()
        return y.view(shape).to(x.dtype)


# ---- block --------------------------------------------------------------------------------
class V41DSparkBlock(nn.Module):
    def __init__(self, c: DeepseekV41DSparkConfig, stage: int):
        super().__init__()
        self.c = c
        d, hc = c.hidden_size, c.hc_mult
        self.attn = V41DSparkAttention(c)
        self.ffn = V41MoE(c)
        self.attn_norm = V41RMSNorm(d, c.norm_eps)
        self.ffn_norm = V41RMSNorm(d, c.norm_eps)
        self.hc_attn_fn = nn.Parameter(torch.empty(c.mix_hc, hc * d, dtype=torch.float32))
        self.hc_ffn_fn = nn.Parameter(torch.empty(c.mix_hc, hc * d, dtype=torch.float32))
        self.hc_attn_base = nn.Parameter(torch.empty(c.mix_hc, dtype=torch.float32))
        self.hc_ffn_base = nn.Parameter(torch.empty(c.mix_hc, dtype=torch.float32))
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32))
        if stage == 0:
            self.main_proj = V41Linear(d * c.n_target_features, d)
            self.main_norm = V41RMSNorm(d, c.norm_eps)
        if stage == c.num_layers - 1:
            self.norm = V41RMSNorm(d, c.norm_eps)
            self.markov_head = nn.Module()
            self.markov_head.embed = _Weight(c.vocab_size, c.markov_rank)
            self.markov_head.head = _Weight(c.vocab_size, c.markov_rank)
            self.confidence_head = nn.Module()
            self.confidence_head.proj = _Weight(1, d + c.markov_rank)

    def hc_mixes(self, x, fn, scale, base):
        xf = x.flatten(-2).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.c.norm_eps)
        mixes = F.linear(xf, fn.float()) * rsqrt
        return sinkhorn_split(
            mixes,
            scale.float(),
            base.float(),
            self.c.hc_mult,
            self.c.hc_sinkhorn_iters,
            self.c.hc_eps,
        )

    @staticmethod
    def hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        return torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=-2).to(x.dtype)

    @staticmethod
    def hc_post(x, residual, post, comb):
        # mixed[k] = sum over j of comb[j, k] * residual[j]
        mixed = torch.matmul(comb.transpose(-1, -2), residual.float())
        return (post.unsqueeze(-1) * x.float().unsqueeze(-2) + mixed).to(x.dtype)

    def forward(self, x, pre_mix, blk_pos, main_x, positions, hist_idx, keep):
        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base
        )
        h = self.attn_norm(self.hc_pre(x, pre_mix))
        h = self.attn(h, blk_pos, main_x, positions, hist_idx, keep)
        x = self.hc_post(h, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base
        )
        h = self.ffn_norm(self.hc_pre(x, attn_pre))
        h = self.ffn(h)
        x = self.hc_post(h, residual, ffn_post, ffn_comb)
        return x, ffn_pre


# ---- draft --------------------------------------------------------------------------------
class V41DSparkDraft(nn.Module):
    """The draft. ``forward`` returns the hidden states before the final norm, ``[B, A, S, d]``."""

    def __init__(self, config: DeepseekV41DSparkConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([V41DSparkBlock(config, i) for i in range(config.num_layers)])

    @property
    def first(self) -> V41DSparkBlock:
        return self.layers[0]

    @property
    def last(self) -> V41DSparkBlock:
        return self.layers[-1]

    def main_x(self, hidden_states: torch.Tensor) -> torch.Tensor:
        cd = self.config.torch_compute_dtype
        return self.first.main_norm(self.first.main_proj(hidden_states.to(cd)))

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, K, n_feat * d]
        positions: torch.Tensor,  # [B, K]
        input_ids: torch.Tensor,  # [B, K]
        anchors: torch.Tensor,  # [B, A] kept index
        keep: torch.Tensor,  # [B, A] bool
        embed_weight: torch.Tensor,  # [V, d] frozen target embedding
    ) -> torch.Tensor:
        c = self.config
        cd = c.torch_compute_dtype
        B, A = anchors.shape
        S = c.block_size
        N = B * A
        keep = keep.bool()
        main_x = self.main_x(hidden_states)
        hist_idx = history_index(positions, anchors, keep, c.window_size)
        a = anchor_positions(positions, anchors, keep)
        blk_pos = (a.unsqueeze(-1) + torch.arange(S, device=a.device)).reshape(N, S)

        anchor_tok = torch.gather(input_ids, 1, anchors.clamp(min=0))
        blk_ids = torch.full(
            (B, A, S), c.noise_token_id, dtype=input_ids.dtype, device=input_ids.device
        )
        blk_ids[..., 0] = anchor_tok
        x = F.embedding(blk_ids.reshape(N, S), embed_weight).to(cd)
        x = x.unsqueeze(2).repeat(1, 1, c.hc_mult, 1)  # [N, S, hc, d]
        pre_mix = torch.zeros(N, S, c.hc_mult, dtype=torch.float32, device=x.device)
        pre_mix[..., 0] = 1.0
        for layer in self.layers:
            x, pre_mix = layer(x, pre_mix, blk_pos, main_x, positions, hist_idx, keep)
        h_pre = self.last.hc_pre(x, pre_mix)
        return h_pre.view(B, A, S, -1)

    def markov(self, prev_ids: torch.Tensor) -> torch.Tensor:
        """Markov embedding ``[..., rank]`` of the previous token ids."""
        weight = self.last.markov_head.embed.weight
        return F.embedding(prev_ids, weight).to(self.config.torch_compute_dtype)

    def confidence(self, h_pre: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([h_pre.float(), markov_embed.float()], dim=-1)
        return F.linear(feats, self.last.confidence_head.proj.weight.float()).squeeze(-1)

    def fsdp_units(self) -> list[nn.Module]:
        """Modules to shard on their own. Each uses its parameters only in its own ``forward``."""
        return [m for layer in self.layers for m in (layer.attn, layer.ffn.gate, layer.ffn)]

    def fp32_units(self) -> list[nn.Module]:
        """The units to gather in FP32, because the reference computes with some of their weights
        in FP32. The same holds for the weights outside of all units. The modules round the others.
        """
        return [m for layer in self.layers for m in (layer.attn, layer.ffn.gate)]

    def set_fake_quant(self, enabled: bool) -> None:
        """Compute with the weights as the export stores them. Needs ``attach_quant_scales``."""
        modules = [m for m in self.modules() if isinstance(m, (V41Linear, V41RoutedExperts))]
        if enabled and any(m.scales is None or len(m.scales) == 0 for m in modules):
            raise RuntimeError("Fake quantization needs the checkpoint scales: attach them first")
        for module in modules:
            module.fake_quant = enabled


def local_region(t: torch.Tensor) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Shape and global offset of the part of ``t`` that this rank holds."""
    if isinstance(t, DTensor):
        return compute_local_shape_and_global_offset(t.shape, t.device_mesh, t.placements)
    return tuple(t.shape), (0,) * t.dim()
