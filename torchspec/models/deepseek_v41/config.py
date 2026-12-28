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

"""Shape of the DSpark draft that DeepSeek V4.1 Flash is released with."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
MODEL_REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"

# Names in the ``text_config`` of the released config.json.
_HF_NAMES = {
    "hidden_size": "hidden_size",
    "num_layers": "num_nextn_predict_layers",
    "target_num_layers": "num_hidden_layers",
    "num_heads": "num_attention_heads",
    "head_dim": "head_dim",
    "rope_head_dim": "qk_rope_head_dim",
    "q_lora_rank": "q_lora_rank",
    "o_lora_rank": "o_lora_rank",
    "o_groups": "o_groups",
    "moe_inter_dim": "moe_intermediate_size",
    "n_routed_experts": "dspark_n_routed_experts",
    "n_activated_experts": "dspark_num_experts_per_tok",
    "vocab_size": "vocab_size",
    "markov_rank": "dspark_markov_rank",
    "block_size": "dspark_block_size",
    "noise_token_id": "dspark_noise_token_id",
    "target_layer_ids": "dspark_target_layer_ids",
    "hc_mult": "hc_mult",
    "hc_sinkhorn_iters": "hc_sinkhorn_iters",
    "hc_eps": "hc_eps",
    "norm_eps": "rms_norm_eps",
    "swiglu_limit": "swiglu_limit",
    "route_scale": "routed_scaling_factor",
    "window_size": "sliding_window",
    "rope_theta": "rope_theta",
}


@dataclass(frozen=True)
class DeepseekV41DSparkConfig:
    """The defaults are the released draft. Tests use smaller ones."""

    hidden_size: int = 5120
    num_layers: int = 3
    target_num_layers: int = 40
    num_heads: int = 64
    head_dim: int = 512
    rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    moe_inter_dim: int = 2304
    n_routed_experts: int = 128
    n_activated_experts: int = 3
    vocab_size: int = 129280
    markov_rank: int = 256
    block_size: int = 5
    noise_token_id: int = 128799
    target_layer_ids: tuple[int, ...] = (37, 38, 39)
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    norm_eps: float = 1e-20
    swiglu_limit: float = 10.0
    route_scale: float = 1.5
    window_size: int = 128
    rope_theta: float = 10000.0
    vision_enabled: bool = True
    # Dtype of the matrix products, which is also the one that FSDP gathers most weights in.
    compute_dtype: str = "bfloat16"

    @property
    def n_target_features(self) -> int:
        return len(self.target_layer_ids)

    @property
    def mix_hc(self) -> int:
        return (2 + self.hc_mult) * self.hc_mult

    @property
    def torch_compute_dtype(self) -> torch.dtype:
        return getattr(torch, self.compute_dtype)

    def check_snapshot(self, snapshot: str | Path) -> None:
        """Raise unless the config of ``snapshot`` describes this draft."""
        path = Path(snapshot) / "config.json"
        hf_config = json.loads(path.read_text(encoding="utf-8"))
        text = hf_config.get("text_config", hf_config)
        different = [
            f"{name}={text.get(name)!r}"
            for field, name in _HF_NAMES.items()
            if _plain(text.get(name)) != _plain(getattr(self, field))
        ]
        fixed = {"scoring_func": "sqrtsoftplus", "n_shared_experts": 1}
        different += [f"{k}={text.get(k)!r}" for k, v in fixed.items() if text.get(k) != v]
        if ("vision_config" in hf_config) != self.vision_enabled:
            different.append("vision_config")
        if different:
            raise ValueError(
                f"{path} does not match the draft config, which is made for {MODEL_ID}: "
                f"{', '.join(different)}"
            )


def _plain(value):
    return list(value) if isinstance(value, (list, tuple)) else value
