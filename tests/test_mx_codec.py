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

"""The MX weight codec against a reference written from the format definitions.

The reference reads sign, exponent and mantissa bits with exact fractions and shares no table or
rounding code with the codec.
"""

import math
from fractions import Fraction

import pytest
import torch

from torchspec.models.ops.mx import MX_FORMATS, decode_mx, encode_mx, get_mx_format

FORMATS = ("mxfp4", "mxfp8", "deepseek_fp8")
MAX_VALUE = {"mxfp4": 6.0, "mxfp8": 448.0, "deepseek_fp8": 448.0}
ONE = 127  # E8M0 byte of 2^0


# ---- Reference ----


def ref_element(code, exponent_bits, mantissa_bits, bias):
    """Value of a sign / exponent / mantissa code, without special values."""
    mantissa = code & ((1 << mantissa_bits) - 1)
    exponent = (code >> mantissa_bits) & ((1 << exponent_bits) - 1)
    sign = -1 if code >> (mantissa_bits + exponent_bits) else 1
    fraction = Fraction(mantissa, 1 << mantissa_bits)
    if exponent == 0:
        return sign * fraction * Fraction(2) ** (1 - bias)
    return sign * (1 + fraction) * Fraction(2) ** (exponent - bias)


def ref_e2m1(code):
    return ref_element(code, 2, 1, bias=1)


def ref_e4m3(code):
    return None if code & 0x7F == 0x7F else ref_element(code, 4, 3, bias=7)


def ref_scale(byte):
    return Fraction(2) ** (byte - 127)


REF_VALUES = {
    "mxfp4": [ref_e2m1(c) for c in range(8)],
    "mxfp8": [ref_e4m3(c) for c in range(127)],
    "deepseek_fp8": [ref_e4m3(c) for c in range(127)],
}


def ref_round(x, fmt):
    """Magnitude code nearest to ``x``, by search over all of them; a tie takes the even code."""
    values = REF_VALUES[fmt]
    return min(range(len(values)), key=lambda c: (abs(values[c] - abs(x)), c & 1))


# ---- Fixtures ----


def u8(values):
    return torch.tensor(values, dtype=torch.uint8)


def random_encoded(fmt, shape, seed=0, scale_range=(1, 246)):
    """Random valid bytes; the default scales keep every value within 2^127."""
    g = torch.Generator().manual_seed(seed)
    cols = shape[-1] // 2 if fmt == "mxfp4" else shape[-1]
    codes = torch.randint(0, 256, (*shape[:-1], cols), generator=g).to(torch.uint8)
    if fmt != "mxfp4":
        codes[(codes & 0x7F) == 0x7F] = 0x80  # The NaN codes become -0.
    scales = torch.randint(*scale_range, MX_FORMATS[fmt].scales_shape(shape), generator=g)
    return codes, scales.to(torch.uint8)


def one_block(fmt, values):
    """A single 1x32 or 32x32 block that starts with ``values`` and is zero elsewhere."""
    weight = torch.zeros(MX_FORMATS[fmt].block)
    weight[0, : len(values)] = torch.tensor(values)
    return weight


def one_scale(byte=ONE):
    return u8([[byte]])


def same_bits(a, b):
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


# ---- Decode ----


def test_mxfp4_decodes_every_byte_low_nibble_first():
    codes = torch.arange(256).to(torch.uint8).view(1, 256)
    expected = [float(ref_e2m1(n)) for byte in range(256) for n in (byte & 0xF, byte >> 4)]
    decoded = decode_mx(codes, torch.full((1, 16), ONE, dtype=torch.uint8), "mxfp4")
    assert decoded.dtype == torch.float32
    assert decoded.tolist() == [expected]
    signs = [bool(n & 8) for byte in range(256) for n in (byte & 0xF, byte >> 4)]
    assert decoded.signbit().tolist() == [signs]


@pytest.mark.parametrize("fmt", ["mxfp8", "deepseek_fp8"])
def test_fp8_decodes_every_code(fmt):
    for code in range(256):
        codes = torch.zeros(MX_FORMATS[fmt].block, dtype=torch.uint8)
        codes[0, 5] = code
        value = ref_e4m3(code)
        if value is None:
            with pytest.raises(ValueError, match="NaN"):
                decode_mx(codes, one_scale(), fmt)
            continue
        decoded = decode_mx(codes, one_scale(), fmt)
        assert decoded[0, 5].item() == float(value)
        assert decoded[0, 5].signbit().item() == bool(code & 0x80)
        assert decoded.count_nonzero() == (value != 0)


@pytest.mark.parametrize("fmt", FORMATS)
def test_decodes_every_scale(fmt):
    one = encode_mx(one_block(fmt, [1.0]), fmt, scale_policy="fixed", scales=one_scale())[0]
    for byte in range(255):
        assert decode_mx(one, one_scale(byte), fmt)[0, 0].item() == float(ref_scale(byte))
    with pytest.raises(ValueError, match="NaN"):
        decode_mx(torch.zeros_like(one), one_scale(255), fmt)


@pytest.mark.parametrize("fmt", FORMATS)
def test_decode_refuses_overflow(fmt):
    codes, _ = encode_mx(one_block(fmt, [2.0]), fmt, scale_policy="fixed", scales=one_scale())
    with pytest.raises(ValueError, match="beyond FP32"):
        decode_mx(codes, one_scale(254), fmt)


@pytest.mark.parametrize(
    "fmt, shape, block_of",
    [
        ("mxfp4", (2, 3, 64), lambda e, r, c: (e, r, c // 32)),
        ("mxfp8", (2, 3, 64), lambda e, r, c: (e, r, c // 32)),
        ("deepseek_fp8", (2, 33, 70), lambda e, r, c: (e, r // 32, c // 32)),
    ],
)
def test_each_element_uses_the_scale_of_its_block(fmt, shape, block_of):
    codes, scales = random_encoded(fmt, shape)
    decoded = decode_mx(codes, scales, fmt)
    assert decoded.shape == shape
    for e, r, c in torch.cartesian_prod(*map(torch.arange, shape)).tolist():
        if fmt == "mxfp4":
            byte = codes[e, r, c // 2].item()
            element = ref_e2m1(byte >> 4 if c % 2 else byte & 0xF)
        else:
            element = ref_e4m3(codes[e, r, c].item())
        expected = element * ref_scale(scales[block_of(e, r, c)].item())
        assert Fraction(decoded[e, r, c].item()) == expected


def test_accepts_the_labelled_dtypes():
    codes, scales = random_encoded("mxfp4", (2, 64))
    expected = decode_mx(codes, scales, "mxfp4")
    labelled = decode_mx(codes.view(torch.int8), scales.view(torch.float8_e8m0fnu), "mxfp4")
    assert same_bits(labelled, expected)
    codes, scales = random_encoded("mxfp8", (2, 64))
    expected = decode_mx(codes, scales, "mxfp8")
    assert same_bits(decode_mx(codes.view(torch.float8_e4m3fn), scales, "mxfp8"), expected)


# ---- Encode ----


@pytest.mark.parametrize("policy", ["preserve", "fixed"])
@pytest.mark.parametrize(
    "fmt, shape",
    [
        ("mxfp4", (2, 16, 128)),
        ("mxfp8", (2, 16, 128)),
        ("deepseek_fp8", (64, 96)),
        ("deepseek_fp8", (2, 45, 70)),
        ("deepseek_fp8", (1, 1)),
    ],
)
def test_round_trip_is_byte_exact(fmt, shape, policy):
    # Scale byte 0 is subnormal in FP32.
    for seed, scale_range in enumerate([(1, 246), (0, 3), (110, 125)]):
        codes, scales = random_encoded(fmt, shape, seed, scale_range)
        weight = decode_mx(codes, scales, fmt)
        new_codes, new_scales = encode_mx(weight, fmt, scale_policy=policy, scales=scales)
        assert torch.equal(new_codes, codes)
        assert torch.equal(new_scales, scales)


@pytest.mark.parametrize("fmt", FORMATS)
def test_ceil_pow2_keeps_representable_values(fmt):
    # Bytes may change, since a block with only small codes gets a smaller scale.
    codes, scales = random_encoded(fmt, (32, 128), scale_range=(20, 200))
    weight = decode_mx(codes, scales, fmt)
    weight[:, :32] = weight[:, :32] / 1024
    again = encode_mx(weight, fmt, scale_policy="ceil_pow2")
    assert same_bits(decode_mx(*again, fmt), weight)


@pytest.mark.parametrize("fmt", FORMATS)
def test_rounds_to_the_nearest_code_with_ties_to_even(fmt):
    values = REF_VALUES[fmt]
    points = [float((a + b) / 2) for a, b in zip(values[:-1], values[1:])]
    points += [float(v) for v in values]
    points = torch.tensor(points)
    points = torch.cat(
        [
            points,
            torch.nextafter(points, torch.tensor(0.0)),
            torch.nextafter(points, torch.tensor(math.inf)),
            torch.rand(200, generator=torch.Generator().manual_seed(0)) * MAX_VALUE[fmt],
        ]
    )
    points = torch.cat([points, -points])
    weight = torch.zeros(1, math.ceil(points.numel() / 32) * 32)
    weight[0, : points.numel()] = points
    scales = torch.full(MX_FORMATS[fmt].scales_shape(weight.shape), ONE, dtype=torch.uint8)

    codes, _ = encode_mx(weight, fmt, scale_policy="fixed", scales=scales)
    if fmt == "mxfp4":
        codes, sign_bit = torch.stack((codes & 0xF, codes >> 4), -1).flatten(-2), 0x8
    else:
        sign_bit = 0x80
    for x, code in zip(weight[0], codes[0].tolist()):
        # The sign survives when a value rounds to zero.
        expected = ref_round(Fraction(x.item()), fmt) | (sign_bit if x.signbit() else 0)
        assert code == expected, x.item()


@pytest.mark.parametrize("fmt", FORMATS)
def test_ceil_pow2_picks_the_smallest_scale_that_fits(fmt):
    limit = MAX_VALUE[fmt]
    above = torch.nextafter(torch.tensor(limit), torch.tensor(math.inf)).item()
    below = torch.nextafter(torch.tensor(limit), torch.tensor(0.0)).item()
    for exponent in (-100, -1, 0, 1, 100):
        for amax, expected in ((below, 0), (limit, 0), (above, 1), (limit / 2, -1)):
            weight = one_block(fmt, [0.0, -amax * 2.0**exponent])
            _, scales = encode_mx(weight, fmt, scale_policy="ceil_pow2")
            assert scales.item() == ONE + exponent + expected


@pytest.mark.parametrize("fmt", FORMATS)
def test_zero_and_tiny_blocks(fmt):
    zero = one_block(fmt, [0.0, -0.0])
    codes, scales = encode_mx(zero, fmt, scale_policy="ceil_pow2")
    assert scales.item() == 1  # 2^-126
    assert same_bits(decode_mx(codes, scales, fmt), zero)
    for policy in ("preserve", "fixed"):
        codes, scales = encode_mx(zero, fmt, scale_policy=policy, scales=one_scale(90))
        assert scales.item() == 90
        assert same_bits(decode_mx(codes, scales, fmt), zero)

    _, scales = encode_mx(one_block(fmt, [2.0**-149]), fmt, scale_policy="ceil_pow2")
    assert scales.item() == 1


@pytest.mark.parametrize("fmt", FORMATS)
def test_saturation(fmt):
    limit = MAX_VALUE[fmt]
    midpoint = {6.0: 7.0, 448.0: 464.0}[limit]
    below = torch.nextafter(torch.tensor(midpoint), torch.tensor(0.0)).item()

    def encode(value, policy):
        weight = one_block(fmt, [value, -value, 1.0])
        codes, scales = encode_mx(weight, fmt, scale_policy=policy, scales=one_scale())
        return decode_mx(codes, scales, fmt)[0, :3].tolist(), scales.item()

    assert encode(1e30, "fixed") == ([limit, -limit, 1.0], ONE)
    assert encode(below, "preserve") == ([limit, -limit, 1.0], ONE)
    assert encode(midpoint, "preserve")[1] == ONE + 1
    values, scale = encode(limit * 4, "preserve")
    assert values[:2] == [limit * 4, -limit * 4] and scale == ONE + 2


@pytest.mark.parametrize("fmt", FORMATS)
def test_preserve_rescales_only_the_saturated_block(fmt):
    codes, scales = random_encoded(fmt, (64, 128), scale_range=(100, 120))
    weight = decode_mx(codes, scales, fmt)
    weight[40, 70] = 1e6
    new_codes, new_scales = encode_mx(weight, fmt, scale_policy="preserve", scales=scales)
    block = (1, 2) if fmt == "deepseek_fp8" else (40, 2)
    assert (new_scales != scales).nonzero().tolist() == [list(block)]
    changed = decode_mx(new_codes, new_scales, fmt) != weight
    rows = slice(32, 64) if fmt == "deepseek_fp8" else slice(40, 41)
    changed[rows, 64:96] = False
    assert not changed.any()


def test_partial_tiles_ignore_what_lies_outside():
    weight = torch.ones(33, 34)
    weight[32, 33] = 448.0 * 8
    codes, scales = encode_mx(weight, "deepseek_fp8", scale_policy="ceil_pow2")
    assert codes.shape == (33, 34)
    assert scales.tolist() == [[ONE - 8, ONE - 8], [ONE - 8, ONE + 3]]
    assert torch.equal(decode_mx(codes, scales, "deepseek_fp8"), weight)


@pytest.mark.parametrize("fmt", FORMATS)
def test_largest_weight_stays_finite(fmt):
    weight = one_block(fmt, [2.0**127, -(2.0**127)])
    codes, scales = encode_mx(weight, fmt, scale_policy="ceil_pow2")
    assert torch.equal(decode_mx(codes, scales, fmt), weight)


@pytest.mark.parametrize("fmt", FORMATS)
def test_low_precision_and_non_contiguous_weights(fmt):
    weight = torch.randn(96, 64, generator=torch.Generator().manual_seed(0))
    for dtype in (torch.bfloat16, torch.float16):
        expected = encode_mx(weight.to(dtype).float(), fmt, scale_policy="ceil_pow2")
        actual = encode_mx(weight.to(dtype), fmt, scale_policy="ceil_pow2")
        assert all(map(torch.equal, actual, expected))
    expected = encode_mx(weight.T.contiguous(), fmt, scale_policy="ceil_pow2")
    actual = encode_mx(weight.T, fmt, scale_policy="ceil_pow2")
    assert all(map(torch.equal, actual, expected))


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("policy", ["preserve", "fixed"])
def test_inputs_are_left_alone(fmt, policy):
    weight = torch.nn.Parameter(torch.randn(32, 32) * 1e4)
    before, scales = weight.detach().clone(), torch.full_like(weight, ONE, dtype=torch.uint8)
    scales = scales[tuple(slice(n) for n in MX_FORMATS[fmt].scales_shape((32, 32)))].clone()
    codes, new_scales = encode_mx(weight, fmt, scale_policy=policy, scales=scales)
    new_scales.zero_()
    assert (scales == ONE).all() and torch.equal(weight.detach(), before)
    assert not codes.requires_grad


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("shape", [(0, 32), (32, 0), (0, 4, 32)])
def test_empty_weights(fmt, shape):
    codes, scales = encode_mx(torch.zeros(shape), fmt, scale_policy="ceil_pow2")
    assert scales.shape == MX_FORMATS[fmt].scales_shape(shape)
    assert decode_mx(codes, scales, fmt).shape == shape


# ---- Bad input ----


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 3e38])
@pytest.mark.parametrize("policy", ["preserve", "ceil_pow2", "fixed"])
def test_encode_refuses_values_it_cannot_hold(fmt, bad, policy):
    scales = None if policy == "ceil_pow2" else one_scale()
    with pytest.raises(ValueError, match="Cannot encode"):
        encode_mx(one_block(fmt, [bad]), fmt, scale_policy=policy, scales=scales)


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8"])
def test_row_formats_refuse_partial_blocks(fmt):
    with pytest.raises(ValueError, match="does not divide"):
        encode_mx(torch.zeros(4, 48), fmt, scale_policy="ceil_pow2")
    codes = torch.zeros(4, 24 if fmt == "mxfp4" else 48, dtype=torch.uint8)
    with pytest.raises(ValueError, match="does not divide"):
        decode_mx(codes, torch.zeros(4, 2, dtype=torch.uint8), fmt)


@pytest.mark.parametrize("fmt", FORMATS)
def test_refuses_mismatched_arguments(fmt):
    weight = one_block(fmt, [1.0])
    codes, scales = encode_mx(weight, fmt, scale_policy="ceil_pow2")

    def encode(weight=weight, policy="fixed", scales=scales):
        encode_mx(weight, fmt, scale_policy=policy, scales=scales)

    with pytest.raises(ValueError, match="needs the original scales"):
        encode(scales=None)
    with pytest.raises(ValueError, match="needs the original scales"):
        encode(policy="preserve", scales=None)
    with pytest.raises(ValueError, match="computes its own scales"):
        encode(policy="ceil_pow2")
    with pytest.raises(ValueError, match="Unknown scale_policy"):
        encode(policy="nearest")
    with pytest.raises(ValueError, match="0xFF"):
        encode(scales=one_scale(255))
    with pytest.raises(ValueError, match="scales of shape"):
        encode(scales=scales[0])
    with pytest.raises(ValueError, match="scales of shape"):
        decode_mx(codes, scales.repeat(1, 2), fmt)
    with pytest.raises(ValueError, match="out, in"):
        encode(weight=torch.zeros(32))
    for dtype in (torch.float64, torch.int32):
        with pytest.raises(TypeError, match="weight"):
            encode(weight=weight.to(dtype))
    with pytest.raises(TypeError, match="codes"):
        decode_mx(codes.float(), scales, fmt)
    with pytest.raises(TypeError, match="codes"):
        decode_mx(codes.view(torch.float8_e5m2), scales, fmt)
    with pytest.raises(TypeError, match="E8M0"):
        decode_mx(codes, scales.float(), fmt)


@pytest.mark.parametrize("fmt", FORMATS)
def test_refuses_a_scale_that_is_flushed_to_zero(fmt):
    weight = one_block(fmt, [1.0])
    codes, scales = encode_mx(weight, fmt, scale_policy="ceil_pow2")
    if not torch.set_flush_denormal(True):
        pytest.skip("This CPU cannot flush subnormals")
    try:
        assert torch.equal(decode_mx(codes, scales, fmt), weight)
        with pytest.raises(ValueError, match="flushed to zero"):
            decode_mx(codes, one_scale(0), fmt)
        for policy in ("preserve", "fixed"):
            with pytest.raises(ValueError, match="flushed to zero"):
                encode_mx(weight, fmt, scale_policy=policy, scales=one_scale(0))
    finally:
        torch.set_flush_denormal(False)


@pytest.mark.parametrize("policy", ["preserve", "fixed"])
def test_flushed_scale_is_found_by_every_thread(policy):
    # The flush mode is set per thread, and this many scales are split between threads.
    weight = torch.zeros(80000, 32)
    scales = torch.full((80000, 1), ONE, dtype=torch.uint8)
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        encode_mx(weight, "mxfp8", scale_policy=policy, scales=scales)  # Starts the workers.
        if not torch.set_flush_denormal(True):
            pytest.skip("This CPU cannot flush subnormals")
        for row in (0, 79999):
            flushed = scales.clone()
            flushed[row] = 0
            with pytest.raises(ValueError, match="flushed to zero"):
                encode_mx(weight, "mxfp8", scale_policy=policy, scales=flushed)
    finally:
        torch.set_flush_denormal(False)
        torch.set_num_threads(threads)


def test_unknown_format():
    for call in (
        lambda: get_mx_format("mxfp6"),
        lambda: decode_mx(u8([[0] * 32]), one_scale(), "mxfp6"),
        lambda: encode_mx(torch.zeros(1, 32), "mxfp6", scale_policy="ceil_pow2"),
    ):
        with pytest.raises(ValueError, match="mxfp6.*deepseek_fp8"):
            call()
