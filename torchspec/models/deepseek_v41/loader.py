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

"""Load the released draft into FP32 weights, and the frozen parts of the target that it uses.

With FSDP2, each rank reads and decodes only the rows of its own shards.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

from torchspec.models.deepseek_v41.config import DeepseekV41DSparkConfig
from torchspec.models.deepseek_v41.keymap import FP8, MXFP4, Target, V41KeyMap
from torchspec.models.deepseek_v41.model import V41DSparkDraft, V41Linear, local_region
from torchspec.models.deepseek_v41.safetensors_raw import Checkpoint
from torchspec.models.ops.mx import decode_mx, get_mx_format


@dataclass
class FrozenAssets:
    """Target tensors that the draft and its loss use. They never train."""

    embed: torch.Tensor  # [V, d]
    head: torch.Tensor  # [V, d]
    norm: torch.Tensor  # [d], the final norm of the target
    sha256: dict[str, str]


def open_checkpoint(config: DeepseekV41DSparkConfig, path: str) -> tuple[Checkpoint, V41KeyMap]:
    """Open a snapshot or an export, after checking every ``mtp.*`` tensor against ``config``."""
    checkpoint, keymap = Checkpoint(path), V41KeyMap(config)
    names = [name for name in checkpoint.weight_map if name.startswith("mtp.")]
    keymap.check_names(names)
    for name in names:
        info = checkpoint.info(name)
        keymap.check_tensor(name, info.dtype, info.shape)
    return checkpoint, keymap


def _decode_rows(
    checkpoint: Checkpoint, target: Target, start: int, stop: int, device: torch.device
) -> torch.Tensor:
    """FP32 rows ``[start, stop)`` of a draft tensor. The rows of an expert stack are experts."""

    def read(name, rows=None):
        return checkpoint.get(name, rows).to(device)

    if target.codec == MXFP4:
        experts = zip(target.weights[start:stop], target.scales[start:stop], strict=True)
        return torch.stack([decode_mx(read(w), read(s), MXFP4) for w, s in experts])
    if target.codec == FP8:
        block = get_mx_format(FP8).block[0]
        first, last = start // block, -(-stop // block)
        codes = read(target.weights[0], (first * block, min(last * block, target.shape[0])))
        weight = decode_mx(codes, read(target.scales[0], (first, last)), FP8)
        return weight[start - first * block : stop - first * block]
    return read(target.weights[0], (start, stop)).float()


@torch.no_grad()
def load_draft_weights(draft: V41DSparkDraft, path: str) -> None:
    """Fill ``draft`` from a snapshot or an export. A meta-device draft needs ``to_empty`` first."""
    checkpoint, keymap = open_checkpoint(draft.config, path)
    tensors = dict(draft.named_parameters()) | dict(draft.named_buffers())
    if tensors.keys() != keymap.targets.keys():
        raise KeyError(f"Draft and checkpoint differ in {sorted(tensors.keys() ^ keymap.targets)}")
    for name, target in keymap.targets.items():
        shape, offset = local_region(tensors[name])
        if shape[1:] != target.shape[1:]:
            raise ValueError(f"{name} is sharded on another dimension than the first")
        local = getattr(tensors[name], "to_local", lambda: tensors[name])()
        if local.numel():
            start = offset[0]
            local.copy_(_decode_rows(checkpoint, target, start, start + shape[0], local.device))


def load_frozen_assets(
    config: DeepseekV41DSparkConfig, path: str, device: torch.device | str = "cpu"
) -> FrozenAssets:
    checkpoint = Checkpoint(path)
    matrix = (config.vocab_size, config.hidden_size)
    tensors, digests = {}, {}
    for name, shape in (("embed", matrix), ("head", matrix), ("norm", matrix[1:])):
        tensor = checkpoint.get(f"{name}.weight")
        if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape:
            raise ValueError(f"{name}.weight is {tensor.dtype} {tuple(tensor.shape)}")
        digests[name] = hashlib.sha256(tensor.view(torch.uint8).numpy()).hexdigest()
        tensors[name] = tensor.to(device)
    return FrozenAssets(**tensors, sha256=digests)


def attach_quant_scales(
    draft: V41DSparkDraft, path: str, device: torch.device | str = "cpu"
) -> None:
    """Give every quantized module the scales that ``set_fake_quant`` rounds under."""
    checkpoint, keymap = open_checkpoint(draft.config, path)
    for name, target in keymap.targets.items():
        if not target.scales:
            continue
        scales = torch.stack([checkpoint.get(scale) for scale in target.scales])
        if (scales == 0xFF).any():
            raise ValueError(f"The scales of {name} contain NaN")
        module_name, weight = name.rsplit(".", 1)
        module = draft.get_submodule(module_name)
        if isinstance(module, V41Linear):
            module.scales = scales[0].to(device)
        else:
            module.scales[weight] = scales.to(device)
