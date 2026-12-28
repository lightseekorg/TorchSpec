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

"""The ``mtp.*`` tensors of the released checkpoint, and the draft tensor that each one fills.

A quantized weight and its ``.scale`` fill the same draft tensor. The routed experts of a layer
fill one stack per weight, ``layers.{i}.ffn.experts.w{1,2,3}`` of shape ``[E, out, in]``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from torchspec.models.deepseek_v41.config import DeepseekV41DSparkConfig
from torchspec.models.ops.mx import get_mx_format

# The first two are formats of torchspec.models.ops.mx. The others are stored as they are.
MXFP4 = "mxfp4"
FP8 = "deepseek_fp8"
BF16 = "bf16"
F32 = "f32"
_DTYPES = {MXFP4: "I8", FP8: "F8_E4M3", BF16: "BF16", F32: "F32"}


@dataclass(frozen=True)
class Target:
    """A draft tensor, with the names of its checkpoint tensors.

    A stack of experts has one weight and one scale per expert, and any other tensor has one
    weight, plus one scale if it is quantized.
    """

    shape: tuple[int, ...]
    codec: str
    weights: tuple[str, ...]
    scales: tuple[str, ...] = ()


class V41KeyMap:
    """``targets`` by draft tensor name, and ``header``, the dtype and shape of each ``mtp.*``."""

    def __init__(self, config: DeepseekV41DSparkConfig):
        self.config = config
        self.targets: dict[str, Target] = {}
        self.header: dict[str, tuple[str, tuple[int, ...]]] = {}
        for layer in range(config.num_layers):
            self._add_layer(layer)

    def _add(self, name: str, shape: tuple[int, ...], codec: str) -> None:
        """A tensor that is stored under its own name, and its scales next to it."""
        self.header[name] = (_DTYPES[codec], shape)
        scales = ()
        if codec == FP8:
            scales = (name.removesuffix("weight") + "scale",)
            self.header[scales[0]] = ("F8_E8M0", get_mx_format(FP8).scales_shape(shape))
        target = "layers." + name.removeprefix("mtp.")
        self.targets[target] = Target(shape, codec, (name,), scales)

    def _add_experts(self, layer: int, weight: str, shape: tuple[int, int]) -> None:
        prefixes = [
            f"mtp.{layer}.ffn.experts.{expert}.{weight}"
            for expert in range(self.config.n_routed_experts)
        ]
        for prefix in prefixes:
            self.header[f"{prefix}.weight"] = (_DTYPES[MXFP4], (shape[0], shape[1] // 2))
            scales_shape = get_mx_format(MXFP4).scales_shape(shape)
            self.header[f"{prefix}.scale"] = ("F8_E8M0", scales_shape)
        self.targets[f"layers.{layer}.ffn.experts.{weight}"] = Target(
            (len(prefixes), *shape),
            MXFP4,
            tuple(f"{prefix}.weight" for prefix in prefixes),
            tuple(f"{prefix}.scale" for prefix in prefixes),
        )

    def _add_layer(self, layer: int) -> None:
        c, p = self.config, f"mtp.{layer}"
        dim, experts, inter = c.hidden_size, c.n_routed_experts, c.moe_inter_dim
        head_dims, o_rank = c.num_heads * c.head_dim, c.o_groups * c.o_lora_rank

        self._add(f"{p}.attn.attn_sink", (c.num_heads,), F32)
        self._add(f"{p}.attn.wq_a.weight", (c.q_lora_rank, dim), FP8)
        self._add(f"{p}.attn.q_norm.weight", (c.q_lora_rank,), BF16)
        self._add(f"{p}.attn.wq_b.weight", (head_dims, c.q_lora_rank), FP8)
        self._add(f"{p}.attn.wkv.weight", (c.head_dim, dim), FP8)
        self._add(f"{p}.attn.kv_norm.weight", (c.head_dim,), BF16)
        self._add(f"{p}.attn.wo_a.weight", (o_rank, head_dims // c.o_groups), FP8)
        self._add(f"{p}.attn.wo_b.weight", (dim, o_rank), FP8)
        self._add(f"{p}.attn_norm.weight", (dim,), BF16)
        self._add(f"{p}.ffn_norm.weight", (dim,), BF16)
        for sublayer in ("attn", "ffn"):
            self._add(f"{p}.hc_{sublayer}_fn", (c.mix_hc, c.hc_mult * dim), F32)
            self._add(f"{p}.hc_{sublayer}_base", (c.mix_hc,), F32)
            self._add(f"{p}.hc_{sublayer}_scale", (3,), F32)

        self._add(f"{p}.ffn.gate.weight", (experts, dim), BF16)
        self._add(f"{p}.ffn.gate.bias", (experts,), F32)
        if c.vision_enabled:
            self._add(f"{p}.ffn.gate.bias_vl", (experts,), F32)
        for weight, shape in (("w1", (inter, dim)), ("w2", (dim, inter)), ("w3", (inter, dim))):
            self._add(f"{p}.ffn.shared_experts.{weight}.weight", shape, FP8)
            self._add_experts(layer, weight, shape)

        if layer == 0:
            self._add(f"{p}.main_proj.weight", (dim, dim * c.n_target_features), FP8)
            self._add(f"{p}.main_norm.weight", (dim,), BF16)
        if layer == c.num_layers - 1:
            self._add(f"{p}.norm.weight", (dim,), BF16)
            self._add(f"{p}.markov_head.embed.weight", (c.vocab_size, c.markov_rank), BF16)
            self._add(f"{p}.markov_head.head.weight", (c.vocab_size, c.markov_rank), BF16)
            self._add(f"{p}.confidence_head.proj.weight", (1, dim + c.markov_rank), BF16)

    def check_names(self, names: Iterable[str]) -> None:
        """Refuse a checkpoint whose ``mtp.*`` tensors are not exactly these."""
        names = set(names)
        missing, unknown = sorted(self.header.keys() - names), sorted(names - self.header.keys())
        if missing or unknown:
            raise KeyError(
                f"The checkpoint is not the DSpark draft of this config: {len(missing)} tensors "
                f"missing {missing[:3]}, {len(unknown)} unknown {unknown[:3]}"
            )

    def check_tensor(self, name: str, dtype: str, shape: tuple[int, ...]) -> None:
        if (dtype, tuple(shape)) != self.header[name]:
            raise ValueError(
                f"{name} is {dtype} {tuple(shape)}, expected {' '.join(map(str, self.header[name]))}"
            )
