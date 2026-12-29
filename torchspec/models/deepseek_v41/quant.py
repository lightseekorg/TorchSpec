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

"""Quantization-aware training against the scales of the released checkpoint.

The draft trains FP32 weights, and its forward uses the values that the export will store: the
weight rounded to MXFP4 or FP8 under the original scales. Those scales never change, so an exported
weight always decodes to exactly what the last forward used.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch

from torchspec.models.ops.mx import encode_mx, get_mx_format

# Weights are processed in groups of rows of about this many elements. One stack of experts has
# 1.5 billion, and the temporaries are several times as large as their input.
CHUNK_ELEMENTS = 1 << 24


def _scale_values(scales: torch.Tensor) -> torch.Tensor:
    """FP32 values of E8M0 bytes. Byte 0 is 2^-127, which has no normal FP32 exponent."""
    exponent = scales.to(torch.int32)
    values = (exponent << 23).view(torch.float32)
    return torch.where(exponent == 0, 2.0**-127, values)


def _chunks(
    weight: torch.Tensor, scales: torch.Tensor, fmt: str, chunk_elements: int
) -> Iterator[tuple[slice, torch.Tensor]]:
    """Row slices of ``weight [rows, cols]``, each with its scales as FP32 ``[rows, cols]``."""
    block_rows, block_cols = get_mx_format(fmt).block
    rows, cols = weight.shape
    step = max(1, chunk_elements // (cols * block_rows)) * block_rows
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        part = _scale_values(scales[start // block_rows : -(-stop // block_rows)])
        part = part.repeat_interleave(block_rows, 0)[: stop - start]
        yield slice(start, stop), part.repeat_interleave(block_cols, 1)[:, :cols]


def _as_rows(
    weight: torch.Tensor, scales: torch.Tensor, fmt: str
) -> tuple[torch.Tensor, torch.Tensor]:
    expected = get_mx_format(fmt).scales_shape(weight.shape)
    if tuple(scales.shape) != expected or scales.dtype != torch.uint8:
        raise ValueError(
            f"Expected uint8 scales of shape {expected}, got {scales.dtype} {tuple(scales.shape)}"
        )
    return weight.view(-1, weight.shape[-1]), scales.view(-1, scales.shape[-1])


def _round_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Nearest of 0, 0.5, 1, 1.5, 2, 3, 4 and 6 for ``|x| <= 6``, ties to the even code.

    Steps are 0.5 below 2, 1 below 4 and 2 above. ``torch.round`` rounds a tie to the even number
    of steps, and in each range that is also the even code.
    """
    magnitude = x.abs()
    coarse = torch.where(magnitude < 4, torch.round(x), torch.round(x * 0.5) * 2)
    return torch.where(magnitude < 2, torch.round(x * 2) * 0.5, coarse)


class _FakeQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, scales, fmt, dtype, chunk_elements):
        max_value = get_mx_format(fmt).max_value
        rows, scale_rows = _as_rows(weight, scales, fmt)
        out = torch.empty(rows.shape, dtype=dtype, device=weight.device)
        for index, scale in _chunks(rows, scale_rows, fmt, chunk_elements):
            scaled = (rows[index].float() / scale).clamp_(-max_value, max_value)
            if fmt == "mxfp4":
                scaled = _round_e2m1(scaled)
            else:
                scaled = scaled.to(torch.float8_e4m3fn).float()
            out[index] = scaled.mul_(scale).to(dtype)
        ctx.save_for_backward(weight, scales)
        ctx.settings = fmt, chunk_elements
        return out.view(weight.shape)

    @staticmethod
    def backward(ctx, grad):
        weight, scales = ctx.saved_tensors
        fmt, chunk_elements = ctx.settings
        max_value = get_mx_format(fmt).max_value
        rows, scale_rows = _as_rows(weight, scales, fmt)
        grad_rows = grad.reshape(rows.shape)
        out = torch.empty(rows.shape, dtype=weight.dtype, device=weight.device)
        # The mask is computed again, because saving it would take a byte per weight.
        for index, scale in _chunks(rows, scale_rows, fmt, chunk_elements):
            inside = rows[index].float().abs() <= scale * max_value
            out[index] = (grad_rows[index] * inside).to(weight.dtype)
        return out.view(weight.shape), None, None, None, None


def fake_quantize(
    weight: torch.Tensor,
    scales: torch.Tensor,
    fmt: str,
    dtype: torch.dtype,
    chunk_elements: int = CHUNK_ELEMENTS,
) -> torch.Tensor:
    """``weight`` rounded to ``fmt`` under fixed E8M0 ``scales``, as ``dtype``.

    BF16 holds every MXFP4 and FP8 value exactly. The gradient passes straight through, and is zero
    where the weight is outside the range of its scale.
    """
    return _FakeQuantize.apply(weight, scales, fmt, dtype, chunk_elements)


@torch.no_grad()
def clamp_to_range_(
    weight: torch.Tensor,
    scales: torch.Tensor,
    fmt: str,
    first_row: int = 0,
    chunk_elements: int = CHUNK_ELEMENTS,
) -> None:
    """Clamp ``weight`` in place to the range of its ``scales``.

    ``weight`` can be some rows of the whole matrix that ``scales`` belongs to. They start at
    ``first_row``, which may be inside a block.
    """
    max_value = get_mx_format(fmt).max_value
    block_rows, block_cols = get_mx_format(fmt).block
    rows, scale_rows = weight.view(-1, weight.shape[-1]), scales.view(-1, scales.shape[-1])
    step = max(1, chunk_elements // rows.shape[1])
    for start in range(0, rows.shape[0], step):
        part = rows[start : start + step]
        blocks = torch.arange(len(part), device=scales.device).add_(first_row + start) // block_rows
        limit = _scale_values(scale_rows[blocks]).repeat_interleave(block_cols, 1)
        limit = limit[:, : rows.shape[1]] * max_value
        part.clamp_(min=-limit, max=limit)


def encode_like(
    weight: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, fmt: str
) -> torch.Tensor:
    """Codes of ``weight`` under ``scales``, as uint8.

    A zero keeps the sign it has in the original ``codes``. Training can turn -0.0 into +0.0, and
    that would otherwise show up as a changed weight.
    """
    original = codes.view(torch.uint8)
    encoded, _ = encode_mx(weight, fmt, scale_policy="fixed", scales=scales)
    for element in (0x0F, 0xF0) if fmt == "mxfp4" else (0xFF,):
        magnitude = element & 0x77 if fmt == "mxfp4" else 0x7F
        both_zero = ((encoded | original) & magnitude) == 0
        encoded = torch.where(
            both_zero, (encoded & (0xFF ^ element)) | (original & element), encoded
        )
    return encoded
