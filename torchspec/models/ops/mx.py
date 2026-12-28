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

"""Exact codec for block-scaled weight formats: MXFP4, MXFP8 and DeepSeek FP8.

Every block of a ``[..., out, in]`` weight shares one power-of-two scale, and ``MX_FORMATS``
lists the supported layouts. A decoded value is ``element * scale``, which FP32 holds exactly, so
encoding a decoded weight under its own scales (``preserve`` or ``fixed``) gives back the same
bytes, signed zeros included. Codes and scales are returned as raw ``uint8``; a caller that needs
another label for the same bytes, such as ``int8`` or ``float8_e4m3fn``, can ``view`` them.

Weights are finite, so both directions raise ``ValueError`` on NaN and overflow. Encoding also
refuses magnitudes above 2^127, which could round to 2^128. Results below 2^-126 are subnormal and
are lost under ``torch.set_flush_denormal(True)``.
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

SCALE_POLICIES = ("preserve", "ceil_pow2", "fixed")

# E8M0: byte b is 2^(b - 127), and 0xFF is NaN.
_E8M0_BIAS = 127
_E8M0_NAN = 0xFF
_E8M0_VALUES = torch.tensor(
    [2.0 ** (b - _E8M0_BIAS) for b in range(_E8M0_NAN)] + [math.nan], dtype=torch.float32
)

# E2M1: a sign bit above three magnitude bits. It has no inf or NaN.
_E2M1_MAGNITUDES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_E2M1_VALUES = torch.tensor(_E2M1_MAGNITUDES + [-m for m in _E2M1_MAGNITUDES], dtype=torch.float32)


def _e2m1_boundaries() -> torch.Tensor:
    """Midpoints between magnitudes, for a bucketize that rounds ties to the even code."""
    grid = torch.tensor(_E2M1_MAGNITUDES, dtype=torch.float32)
    mid = (grid[:-1] + grid[1:]) / 2
    # bucketize keeps a value equal to boundary i in code i. For odd i the tie must go up instead.
    mid[1::2] = torch.nextafter(mid[1::2], torch.tensor(0.0))
    return mid


_E2M1_BOUNDARIES = _e2m1_boundaries()

_MAX_WEIGHT = 2.0**127


@dataclass(frozen=True)
class MXFormat:
    """Layout of one format. ``block`` is the ``(rows, columns)`` that share a scale."""

    element: str
    block: tuple[int, int]
    max_value: float
    # Midpoint between max_value and the next step of the grid. ``preserve`` clamps below it and
    # picks a larger scale from it on.
    rescale_from: float
    # The OCP formats define only full blocks. DeepSeek checkpoints cut the last tile short.
    partial_blocks: bool

    def scales_shape(self, weight_shape) -> tuple[int, ...]:
        if len(weight_shape) < 2:
            raise ValueError(f"Expected a [..., out, in] weight, got shape {tuple(weight_shape)}")
        *lead, rows, cols = weight_shape
        block_rows, block_cols = self.block
        if not self.partial_blocks and (rows % block_rows or cols % block_cols):
            raise ValueError(
                f"Weight shape {tuple(weight_shape)} does not divide into "
                f"{block_rows}x{block_cols} blocks"
            )
        return (*lead, math.ceil(rows / block_rows), math.ceil(cols / block_cols))


MX_FORMATS = {
    "mxfp4": MXFormat("e2m1", (1, 32), 6.0, 7.0, partial_blocks=False),
    "mxfp8": MXFormat("e4m3", (1, 32), 448.0, 464.0, partial_blocks=False),
    # DeepSeek-V3 checkpoints use another FP8 layout: 128x128 tiles with FP32 scales.
    "deepseek_fp8": MXFormat("e4m3", (32, 32), 448.0, 464.0, partial_blocks=True),
}


def get_mx_format(name: str) -> MXFormat:
    if name not in MX_FORMATS:
        raise ValueError(f"Unknown MX format {name!r}, expected one of {sorted(MX_FORMATS)}")
    return MX_FORMATS[name]


def _as_bytes(t: torch.Tensor, what: str, *labels: torch.dtype) -> torch.Tensor:
    if t.dtype not in (torch.uint8, torch.int8, *labels):
        raise TypeError(f"Unexpected dtype {t.dtype} for {what}")
    return t.view(torch.uint8)


def _scale_bytes(scales: torch.Tensor, expected_shape: tuple[int, ...]) -> torch.Tensor:
    if tuple(scales.shape) != expected_shape:
        raise ValueError(f"Expected scales of shape {expected_shape}, got {tuple(scales.shape)}")
    return _as_bytes(scales, "E8M0 scales", torch.float8_e8m0fnu)


def _scale_values(scale_bytes: torch.Tensor) -> torch.Tensor:
    values = _E8M0_VALUES.to(scale_bytes.device)
    # Byte 0 is subnormal. Read as zero, it would turn the encoder's division into NaN codes. The
    # flush mode is per thread, so test bytes, and one element, which stays on this thread.
    if (scale_bytes == 0).any() and (values[:1] == 0).item():
        raise ValueError("E8M0 scale 2^-127 is flushed to zero; turn off torch.set_flush_denormal")
    return values[scale_bytes.int()]


def _expand_scales(scale_bytes: torch.Tensor, fmt: MXFormat, weight_shape) -> torch.Tensor:
    """FP32 scales, one per element of the weight."""
    rows, cols = weight_shape[-2:]
    scales = _scale_values(scale_bytes)
    scales = scales.repeat_interleave(fmt.block[0], -2)[..., :rows, :]
    return scales.repeat_interleave(fmt.block[1], -1)[..., :cols]


def _block_amax(magnitude: torch.Tensor, fmt: MXFormat, scales_shape) -> torch.Tensor:
    rows, cols = magnitude.shape[-2:]
    (block_rows, block_cols), (n_rows, n_cols) = fmt.block, scales_shape[-2:]
    if fmt.partial_blocks:
        magnitude = F.pad(magnitude, (0, n_cols * block_cols - cols, 0, n_rows * block_rows - rows))
    blocks = magnitude.reshape(*scales_shape[:-1], block_rows, n_cols, block_cols)
    return blocks.amax(dim=(-3, -1))


def _ceil_pow2_scales(amax: torch.Tensor, max_value: float) -> torch.Tensor:
    """E8M0 bytes of the smallest scale that reaches ``amax`` without clamping.

    Scales stop at 2^-126, the smallest normal FP32 value, so they survive flush-to-zero. An
    all-zero block gets that one too.
    """
    # Comparing mantissas is exact, unlike log2(amax / max_value).
    amax_mantissa, amax_exponent = torch.frexp(amax)
    max_mantissa, max_exponent = math.frexp(max_value)
    exponent = amax_exponent - max_exponent + (amax_mantissa > max_mantissa).int()
    exponent = torch.where(amax == 0, -126, exponent).clamp(min=-126)
    return (exponent + _E8M0_BIAS).to(torch.uint8)


@torch.no_grad()
def decode_mx(codes: torch.Tensor, scales: torch.Tensor, fmt: str) -> torch.Tensor:
    """Exact FP32 weight of ``codes`` and their E8M0 ``scales``."""
    layout = get_mx_format(fmt)
    if layout.element == "e2m1":
        packed = _as_bytes(codes, f"{fmt} codes")
        # The low nibble holds the even column.
        nibbles = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2)
        values = _E2M1_VALUES.to(codes.device)[nibbles.int()]
    else:
        raw = _as_bytes(codes, f"{fmt} codes", torch.float8_e4m3fn)
        values = raw.view(torch.float8_e4m3fn).to(torch.float32)

    scale_bytes = _scale_bytes(scales, layout.scales_shape(values.shape))
    weight = values * _expand_scales(scale_bytes, layout, values.shape)
    if not weight.isfinite().all():
        raise ValueError(f"{fmt} weight has a NaN code, a NaN scale or a value beyond FP32")
    return weight


@torch.no_grad()
def encode_mx(
    weight: torch.Tensor,
    fmt: str,
    *,
    scale_policy: str,
    scales: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Round ``weight`` to the nearest codes, ties to even, and return ``(codes, scales)``.

    ``scale_policy`` picks the scale of each block:

    - ``ceil_pow2``: the smallest power of two that needs no clamping. Takes no ``scales``.
    - ``fixed``: the given ``scales``. Larger values clamp to the largest code.
    - ``preserve``: the given ``scales``, except that a block whose largest value reaches
      ``rescale_from`` gets its ``ceil_pow2`` scale. Scales never shrink.
    """
    layout = get_mx_format(fmt)
    if scale_policy not in SCALE_POLICIES:
        raise ValueError(f"Unknown scale_policy {scale_policy!r}, expected one of {SCALE_POLICIES}")
    if (scales is None) != (scale_policy == "ceil_pow2"):
        verb = "computes its own" if scale_policy == "ceil_pow2" else "needs the original"
        raise ValueError(f"scale_policy={scale_policy!r} {verb} scales")
    # FP64 would be rounded twice.
    if weight.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(f"Expected an FP32, BF16 or FP16 weight, got {weight.dtype}")
    scales_shape = layout.scales_shape(weight.shape)
    weight = weight.to(torch.float32)
    magnitude = weight.abs()
    if not (magnitude <= _MAX_WEIGHT).all():
        raise ValueError(f"Cannot encode NaN, inf or a magnitude above 2^127 as {fmt}")

    if scale_policy == "ceil_pow2":
        amax = _block_amax(magnitude, layout, scales_shape)
        scale_bytes = _ceil_pow2_scales(amax, layout.max_value)
    else:
        scale_bytes = _scale_bytes(scales, scales_shape)
        if (scale_bytes == _E8M0_NAN).any():
            raise ValueError("E8M0 scales contain NaN (0xFF)")
        if scale_policy == "preserve":
            amax = _block_amax(magnitude, layout, scales_shape)
            saturated = amax / _scale_values(scale_bytes) >= layout.rescale_from
            grown = _ceil_pow2_scales(amax, layout.max_value)
            scale_bytes = torch.where(saturated, grown, scale_bytes)
        else:
            scale_bytes = scale_bytes.clone()  # Never hand back the caller's own tensor.

    scaled = weight / _expand_scales(scale_bytes, layout, weight.shape)
    # Clamping first keeps E4M3 from rounding an overflow to NaN.
    scaled = scaled.clamp(-layout.max_value, layout.max_value)
    if layout.element == "e4m3":
        return scaled.to(torch.float8_e4m3fn).view(torch.uint8), scale_bytes
    codes = torch.bucketize(
        scaled.abs().contiguous(), _E2M1_BOUNDARIES.to(weight.device), out_int32=True
    )
    codes = codes.to(torch.uint8) | (scaled.signbit().to(torch.uint8) << 3)
    return codes[..., 0::2] | (codes[..., 1::2] << 4), scale_bytes
