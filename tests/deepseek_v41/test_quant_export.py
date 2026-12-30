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
import os
from unittest import mock

import pytest
import torch

from tests.deepseek_v41.fixtures import (
    DRAFT_SHARDS,
    load_draft,
    random_batch,
    tiny_config,
    write_snapshot,
)
from torchspec.models.deepseek_v41 import export
from torchspec.models.deepseek_v41.export import export_draft
from torchspec.models.deepseek_v41.keymap import V41KeyMap
from torchspec.models.deepseek_v41.loader import attach_quant_scales, load_frozen_assets
from torchspec.models.deepseek_v41.quant import clamp_to_range_, encode_like, fake_quantize
from torchspec.models.deepseek_v41.wrapper import V41DSparkWrapper
from torchspec.models.ops.mx import MX_FORMATS, decode_mx, encode_mx

EXPERT = "mtp.0.ffn.experts.0.w1.weight"


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    root = tmp_path_factory.mktemp("snapshot")
    return root, write_snapshot(tiny_config(), root)


def _weight_and_scales(fmt, shape=(70, 96)):
    g = torch.Generator().manual_seed(0)
    scales_shape = MX_FORMATS[fmt].scales_shape(shape)
    scales = torch.randint(118, 124, scales_shape, generator=g, dtype=torch.uint8)
    rows, cols = MX_FORMATS[fmt].block
    grid = torch.exp2(scales.float() - 127).repeat_interleave(rows, 0)[: shape[0]]
    grid = grid.repeat_interleave(cols, 1)[:, : shape[1]]
    # Some weights are outside of the range of their scale, and some are ties.
    weight = torch.randn(shape, generator=g) * grid * MX_FORMATS[fmt].max_value / 2
    weight[0] = grid[0] * torch.arange(-24, 24, 0.5) / 4
    return weight, scales, grid


@pytest.mark.parametrize("fmt", ["mxfp4", "deepseek_fp8"])
@pytest.mark.parametrize("chunk_elements", [1, 1 << 24])
def test_fake_quant_equals_the_codec(fmt, chunk_elements):
    weight, scales, grid = _weight_and_scales(fmt)
    weight.requires_grad_()
    out = fake_quantize(weight, scales, fmt, torch.bfloat16, chunk_elements)
    codes, _ = encode_mx(weight.detach(), fmt, scale_policy="fixed", scales=scales)
    assert torch.equal(out.float(), decode_mx(codes, scales, fmt))
    assert not torch.equal(out.float(), weight)

    out.backward(torch.full_like(out, 3))
    inside = weight.detach().abs() <= grid * MX_FORMATS[fmt].max_value
    assert 0 < inside.sum() < inside.numel()
    assert torch.equal(weight.grad, 3.0 * inside)


@pytest.mark.parametrize("fmt", ["mxfp4", "deepseek_fp8"])
@pytest.mark.parametrize("chunk_elements", [1, 500, 1 << 20])
def test_clamp_brings_weights_back_into_range(fmt, chunk_elements):
    weight, scales, grid = _weight_and_scales(fmt)
    limit = grid * MX_FORMATS[fmt].max_value
    clamped = weight.clone()
    for first, last in ((0, 37), (37, 70)):  # Two ranks, split inside of an FP8 block.
        part = clamped[first:last]
        clamp_to_range_(part, scales, fmt, first_row=first, chunk_elements=chunk_elements)
    assert (weight.abs() > limit).any()
    assert torch.equal(clamped, torch.minimum(torch.maximum(weight, -limit), limit))


def test_a_zero_keeps_its_original_sign():
    scales = torch.tensor([[120]], dtype=torch.uint8)
    codes = torch.zeros(1, 16, dtype=torch.uint8)
    codes[0, :3] = torch.tensor([0x08, 0x80, 0x18])  # -0 in the low, the high and the low half.
    decoded = decode_mx(codes, scales, "mxfp4")
    assert torch.equal(encode_like(decoded.abs(), codes, scales, "mxfp4"), codes)
    decoded[0, 0] = 6 * 2.0**-7
    assert encode_like(decoded, codes, scales, "mxfp4")[0, :3].tolist() == [0x07, 0x80, 0x18]


def test_an_untrained_draft_exports_the_same_bytes(snapshot, tmp_path):
    root, _ = snapshot
    manifest = export_draft(load_draft(tiny_config(), root), str(root), str(tmp_path / "out"))
    assert not any(manifest["changed"].values())
    for name in os.listdir(root):
        assert (tmp_path / "out" / name).read_bytes() == (root / name).read_bytes(), name
        assert (tmp_path / "out" / name).is_symlink() == (name not in DRAFT_SHARDS)
    with pytest.raises(RuntimeError, match="already exists"):
        export_draft(load_draft(tiny_config(), root), str(root), str(tmp_path / "out"))
    with pytest.raises(RuntimeError, match="inside of the checkpoint"):
        export_draft(load_draft(tiny_config(), root), str(root), str(root / "out"))
    assert not list(root.glob(".out*")) and not list(tmp_path.glob(".out*"))


def test_an_export_names_what_a_killed_one_left_behind(snapshot, tmp_path):
    root, _ = snapshot
    stale = tmp_path / f".out.{'0a' * 16}.partial"
    stale.mkdir()
    (tmp_path / f".out.v2.{'0b' * 16}.partial").mkdir()  # Of another output.
    with mock.patch.object(export.logger, "warning") as warning:
        export_draft(load_draft(tiny_config(), root), str(root), str(tmp_path / "out"))
    assert [str(stale) in call.args[0] for call in warning.call_args_list] == [True]
    assert stale.exists() and (tmp_path / "out").exists()


def test_export_decodes_to_the_weights_of_the_trained_forward(snapshot, tmp_path):
    root, _ = snapshot
    config = tiny_config(compute_dtype="bfloat16")
    draft = load_draft(config, root)
    attach_quant_scales(draft, str(root))
    draft.set_fake_quant(True)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in draft.parameters():
            p += 0.3 * p.abs().mean() * torch.randn(p.shape, generator=g)
        # Fake quantization covers MXFP4 and FP8. The BF16 tensors train in FP32.
        for name, target in V41KeyMap(config).targets.items():
            if target.codec == "bf16":
                p = draft.get_parameter(name)
                p.copy_(p.bfloat16())
    manifest = export_draft(draft, str(root), str(tmp_path / "out"))
    assert all(manifest["changed"][name] for name, _ in draft.named_parameters())
    assert not manifest["changed"]["layers.0.ffn.gate.bias"]

    exported = load_draft(config, tmp_path / "out")
    batch, frozen = random_batch(config, [30, 60]), load_frozen_assets(config, str(root))
    trained_loss = V41DSparkWrapper(draft)(batch, frozen)[0]
    exported_loss = V41DSparkWrapper(exported)(batch, frozen)[0]
    assert torch.equal(trained_loss, exported_loss)
    draft.set_fake_quant(False)
    assert not torch.equal(V41DSparkWrapper(draft)(batch, frozen)[0], exported_loss)


def test_fake_quant_needs_the_scales(snapshot):
    with pytest.raises(RuntimeError, match="attach them first"):
        load_draft(tiny_config(), snapshot[0]).set_fake_quant(True)


def test_loader_fills_every_tensor(snapshot):
    root, tensors = snapshot
    draft = load_draft(tiny_config(), root)
    expert = decode_mx(tensors[EXPERT], tensors[EXPERT.replace("weight", "scale")], "mxfp4")
    assert torch.equal(draft.layers[0].ffn.experts.w1[0], expert)
    norm = tensors["mtp.1.attn_norm.weight"]
    assert torch.equal(draft.layers[1].attn_norm.weight, norm.float())
    assert "layers.0.ffn.gate.bias" not in dict(draft.named_parameters())  # Never trained.


def test_another_checkpoint_is_refused(snapshot, tmp_path):
    root, _ = snapshot
    for name in os.listdir(root):
        (tmp_path / name).symlink_to(root / name)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    index["weight_map"]["mtp.3.attn.attn_sink"] = DRAFT_SHARDS[0]
    (tmp_path / "model.safetensors.index.json").unlink()
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(KeyError, match="1 unknown"):
        load_draft(tiny_config(), tmp_path)
    with pytest.raises(ValueError, match="attn_sink is F32"):
        config = tiny_config(num_heads=2, head_dim=64)
        load_draft(config, root)
