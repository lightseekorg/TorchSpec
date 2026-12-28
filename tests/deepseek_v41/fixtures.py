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

"""A small draft, an official-format snapshot for it, and the official model as a reference."""

import hashlib
import importlib.util
import json
import struct
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

from torchspec.models.deepseek_v41 import DeepseekV41DSparkConfig
from torchspec.models.deepseek_v41.keymap import V41KeyMap
from torchspec.models.deepseek_v41.loader import FrozenAssets, load_draft_weights
from torchspec.models.deepseek_v41.model import V41DSparkDraft

OFFICIAL_MODEL = Path(__file__).parent / "official_1214" / "model.py"
OFFICIAL_SHA256 = "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d"
DRAFT_SHARDS = [f"model-0000{i}-of-00006.safetensors" for i in (4, 5, 6)]


def tiny_config(**overrides) -> DeepseekV41DSparkConfig:
    settings = dict(
        hidden_size=64,
        num_heads=4,
        head_dim=32,
        rope_head_dim=8,
        q_lora_rank=32,
        o_lora_rank=16,
        o_groups=2,
        moe_inter_dim=64,
        n_routed_experts=8,
        vocab_size=97,
        markov_rank=8,
        noise_token_id=96,
        target_layer_ids=(3, 4, 5),
        target_num_layers=6,
        window_size=16,
        compute_dtype="float32",
    )
    return DeepseekV41DSparkConfig(**settings | overrides)


def random_draft(config: DeepseekV41DSparkConfig, seed: int = 0) -> V41DSparkDraft:
    draft, g = V41DSparkDraft(config), torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in [*draft.named_parameters(), *draft.named_buffers()]:
            noise = torch.randn(p.shape, generator=g)
            if name.endswith("norm.weight"):
                p.copy_(1 + 0.1 * noise)
            elif "hc_" in name and name.endswith("scale"):
                p.copy_(0.5 + 0.5 * torch.rand(p.shape, generator=g))
            else:
                p.copy_(0.05 * noise)
    return draft


def random_frozen(config: DeepseekV41DSparkConfig, seed: int = 1) -> FrozenAssets:
    g = torch.Generator().manual_seed(seed)
    matrix = (config.vocab_size, config.hidden_size)
    return FrozenAssets(
        embed=torch.randn(matrix, generator=g).bfloat16(),
        head=(0.2 * torch.randn(matrix, generator=g)).bfloat16(),
        norm=(1 + 0.1 * torch.randn(config.hidden_size, generator=g)).bfloat16(),
    )


def random_batch(config: DeepseekV41DSparkConfig, anchors: list[int], length=120, seed=0) -> dict:
    g = torch.Generator().manual_seed(seed)
    dim, features = config.hidden_size, config.n_target_features
    return {
        "input_ids": torch.randint(0, config.vocab_size, (1, length), generator=g),
        "positions": torch.arange(length)[None],
        "hidden_states": torch.randn(1, length, features * dim, generator=g),
        "last_hidden_states": torch.randn(1, length, dim, generator=g),
        "loss_mask": torch.ones(1, length),
        "anchors": torch.tensor([anchors]),
        "keep": torch.ones(1, len(anchors), dtype=torch.bool),
    }


# ---- snapshot -----------------------------------------------------------------------------
def _random_tensor(name: str, dtype: str, shape: tuple, g: torch.Generator) -> torch.Tensor:
    if dtype == "F8_E8M0":
        return torch.randint(110, 124, shape, generator=g, dtype=torch.uint8)
    if dtype in ("I8", "F8_E4M3"):
        codes = torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)
        if dtype == "I8":
            return codes.view(torch.int8)
        return torch.where((codes & 0x7F) == 0x7F, 0x80, codes).to(torch.uint8)  # No NaN.
    values = 0.05 * torch.randn(shape, generator=g)
    if name.endswith("norm.weight") or name.endswith(("attn_scale", "ffn_scale")):
        values += 1
    return values if dtype == "F32" else values.bfloat16()


def _write_shard(path: Path, tensors: dict[str, tuple[str, torch.Tensor]]) -> None:
    header, data = {}, b""
    for name, (dtype, tensor) in tensors.items():
        raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
        offsets = [len(data), len(data) + len(raw)]
        header[name] = {"dtype": dtype, "shape": list(tensor.shape), "data_offsets": offsets}
        data += raw
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


def write_snapshot(config: DeepseekV41DSparkConfig, root: Path) -> dict[str, torch.Tensor]:
    """Write a checkpoint in the official format. The shard headers are in no particular order."""
    root.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    header = V41KeyMap(config).header
    names = sorted(header, key=lambda name: hashlib.sha256(name.encode()).digest())
    shards = {
        shard: {n: (header[n][0], _random_tensor(n, *header[n], g)) for n in names[i::3]}
        for i, shard in enumerate(DRAFT_SHARDS)
    }
    frozen = random_frozen(config)
    shards["model-00001-of-00006.safetensors"] = {"embed.weight": ("BF16", frozen.embed)}
    shards["model-00003-of-00006.safetensors"] = {
        "head.weight": ("BF16", frozen.head),
        "norm.weight": ("BF16", frozen.norm),
    }
    for shard, tensors in shards.items():
        _write_shard(root / shard, tensors)
    weight_map = {name: shard for shard, tensors in shards.items() for name in tensors}
    index = {"metadata": {}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    (root / "tokenizer.json").write_text("{}")
    return {name: t for tensors in shards.values() for name, (_, t) in tensors.items()}


def full(tensor):
    """All of a tensor that FSDP may have sharded."""
    return tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor


def load_draft(config: DeepseekV41DSparkConfig, root: Path) -> V41DSparkDraft:
    draft = V41DSparkDraft(config)
    load_draft_weights(draft, str(root))
    return draft


# ---- the official model -------------------------------------------------------------------
def _sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """Attention over the selected slots, with a sink per head in the denominator only."""
    index = topk_idxs.long()
    values = kv[torch.arange(len(kv)).view(-1, 1, 1), index.clamp(min=0)].float()
    scores = torch.einsum("bmhd,bmtd->bmht", q.float(), values) * softmax_scale
    scores = scores.masked_fill((index < 0).unsqueeze(2), float("-inf"))
    top = scores.amax(-1).clamp(min=-1e30)
    weights = torch.exp(scores - top.unsqueeze(-1))
    total = weights.sum(-1) + torch.exp(attn_sink.float() - top)
    return (torch.einsum("bmht,bmtd->bmhd", weights, values) / total.unsqueeze(-1)).to(q.dtype)


def _hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    pre, post, comb = (mixes.float()).split([hc_mult, hc_mult, hc_mult**2], dim=-1)
    base = hc_base.split([hc_mult, hc_mult, hc_mult**2])
    pre = torch.sigmoid(pre * hc_scale[0] + base[0]) + eps
    post = 2 * torch.sigmoid(post * hc_scale[1] + base[1])
    comb = (comb * hc_scale[2] + base[2]).unflatten(-1, (hc_mult, hc_mult))
    comb = torch.exp(comb - comb.amax(-1, keepdim=True))
    comb = comb / comb.sum(-1, keepdim=True) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def _unused(*args, **kwargs):
    raise NotImplementedError("The DSpark path with dequantized weights does not use this kernel")


def load_official():
    """Import the official model.py, with PyTorch versions of the GPU kernels that it needs."""
    assert hashlib.sha256(OFFICIAL_MODEL.read_bytes()).hexdigest() == OFFICIAL_SHA256
    stubs = {
        "kernel": dict(
            act_quant=lambda x, *args, **kwargs: x,
            fp4_act_quant=_unused,
            fp4_gemm=_unused,
            fp8_gemm=_unused,
            sparse_attn=_sparse_attn,
            hc_split_sinkhorn=_hc_split_sinkhorn,
        ),
        "engram": dict(
            EngramLayout=type("EngramLayout", (), {"from_args": staticmethod(lambda args: None)}),
            NgramHashState=object,
        ),
        "image_processor": dict(IMAGE=0, IMAGE_END=1, IMAGE_NEW_LINE=2, IMAGE_START=3),
        "vision": dict(Aligner=object, ViT=object),
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    try:
        for name, attributes in stubs.items():
            sys.modules[name] = types.ModuleType(name)
            vars(sys.modules[name]).update(attributes)
        spec = importlib.util.spec_from_file_location("deepseek_v41_official", OFFICIAL_MODEL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module


class OfficialDSpark:
    """The official DSpark blocks in FP32, with the weights of a training draft."""

    def __init__(self, official, draft: V41DSparkDraft, frozen: FrozenAssets, max_seq_len=512):
        c, layers = draft.config, draft.config.target_num_layers
        self.config, self.official = c, official
        args = official.ModelArgs(
            max_batch_size=1,
            max_seq_len=max_seq_len,
            temperature=0.0,
            dtype="bf16",
            expert_dtype=None,
            vocab_size=c.vocab_size,
            dim=c.hidden_size,
            moe_inter_dim=c.moe_inter_dim,
            n_layers=layers,
            n_mtp_layers=c.num_layers,
            n_heads=c.num_heads,
            n_routed_experts=c.n_routed_experts,
            n_shared_experts=1,
            n_activated_experts=c.n_activated_experts,
            score_func="sqrtsoftplus",
            route_scale=c.route_scale,
            swiglu_limit=c.swiglu_limit,
            q_lora_rank=c.q_lora_rank,
            head_dim=c.head_dim,
            rope_head_dim=c.rope_head_dim,
            norm_eps=c.norm_eps,
            o_groups=c.o_groups,
            o_lora_rank=c.o_lora_rank,
            window_size=c.window_size,
            compress_ratios=(0,) * (layers + c.num_layers),
            kv_source_layers=(),
            index_source_layers=(),
            rope_theta=c.rope_theta,
            original_seq_len=0,
            hc_mult=c.hc_mult,
            hc_sinkhorn_iters=c.hc_sinkhorn_iters,
            hc_eps=c.hc_eps,
            vision_n_layers=0,
            dspark_block_size=c.block_size,
            dspark_noise_token_id=c.noise_token_id,
            dspark_target_layer_ids=c.target_layer_ids,
            dspark_markov_rank=c.markov_rank,
            dspark_n_routed_experts=c.n_routed_experts,
            dspark_n_activated_experts=c.n_activated_experts,
        )
        official.world_size, official.rank = 1, 0
        official.default_dtype = torch.float32
        self.blocks = [official.DSparkBlock(layers + i, args) for i in range(c.num_layers)]
        embed = official.ParallelEmbedding(c.vocab_size, c.hidden_size)
        self.head = official.ParallelHead(c.vocab_size, c.hidden_size)
        embed.weight = nn.Parameter(frozen.embed.float())
        self.head.weight = nn.Parameter(frozen.head.float())
        ours = dict(draft.named_parameters()) | dict(draft.named_buffers())
        for i, block in enumerate(self.blocks):
            for name, _ in list(block.named_parameters()):
                if ".experts." in name:
                    _, _, expert, weight, _ = name.split(".")
                    value = ours[f"layers.{i}.ffn.experts.{weight}"][int(expert)]
                else:
                    value = ours[f"layers.{i}.{name}"]
                parent, _, leaf = name.rpartition(".")
                parameter = nn.Parameter(value.detach().clone(), requires_grad=False)
                setattr(block.get_submodule(parent), leaf, parameter)
            block.embed, block.head = embed, self.head
            block.eval()

    @torch.no_grad()
    def decode(self, batch: dict, anchor: int):
        """Decode the block at ``anchor``. Returns hidden states, logits and confidence logits."""
        hidden, ids = batch["hidden_states"], batch["input_ids"][0]
        # A prefill puts the features before the last one into the window of each layer.
        self._step(hidden[:, : anchor - 1], ids[anchor : anchor + 1], 0)
        x, pre_mix = self._step(
            hidden[:, anchor - 1 : anchor], ids[anchor : anchor + 1], anchor - 1
        )
        last = self.blocks[-1]
        x = last.hc_pre(x, pre_mix)
        logits, embeds = last.head(last.norm(x), full_logits=True), []
        for slot in range(self.config.block_size):
            bias, embed = last.markov_head(ids[anchor + slot : anchor + slot + 1])
            logits[:, slot] += bias
            embeds.append(embed)
        confidence = last.confidence_head(x, torch.stack(embeds, dim=1))
        return x[0], logits[0], confidence[0]

    def _step(self, hidden, token, start):
        x, context = self.blocks[0].forward_embed(hidden, token)
        pre_mix = self.official.make_identity_pre_mix(x, self.config.hc_mult)
        for block in self.blocks:
            x, pre_mix = block(x, start, pre_mix, context)
        return x, pre_mix
