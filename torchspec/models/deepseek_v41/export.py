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

"""Export a trained draft as a copy of the released snapshot with new ``mtp.*`` weights.

The released checkpoint keeps the ``mtp.*`` tensors in shards of their own. The export writes those
shards again with the same header and scales, and links every other file of the snapshot. A serving
engine loads the result like the original, and an untrained draft gives the same bytes.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

import torch
import torch.distributed as dist

from torchspec.models.deepseek_v41.keymap import FP8, MXFP4, Target
from torchspec.models.deepseek_v41.loader import open_checkpoint
from torchspec.models.deepseek_v41.model import V41DSparkDraft
from torchspec.models.deepseek_v41.quant import encode_like, fake_quantize
from torchspec.models.deepseek_v41.safetensors_raw import (
    Checkpoint,
    tensor_bytes,
    write_safetensors_raw,
)
from torchspec.models.ops.mx import decode_mx
from torchspec.utils.logging import logger

MANIFEST = "dspark_export.json"


def _count_changed(new: torch.Tensor, old: torch.Tensor) -> int:
    """Changed elements. A byte of MXFP4 codes, the only int8 tensors, holds two."""
    if old.dtype == torch.int8:
        difference = new ^ old.view(torch.uint8)
        return int(((difference & 0x0F) != 0).sum() + ((difference & 0xF0) != 0).sum())
    same_size = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[old.element_size()]
    return int((new.view(same_size) != old.view(same_size)).sum())


def _encode(
    checkpoint: Checkpoint, target: Target, weight: torch.Tensor, forward_dtype: torch.dtype
) -> tuple[dict[str, bytes], int]:
    """Bytes of the checkpoint tensors of one draft tensor, and how many elements changed."""
    out, changed = {}, 0
    if target.codec not in (MXFP4, FP8):
        name = target.weights[0]
        old = checkpoint.get(name).to(weight.device)
        # Equal values keep the bits of the original, including the sign of a zero.
        new = torch.where(weight == old.float(), old, weight.to(old.dtype))
        return {name: tensor_bytes(new)}, _count_changed(new, old)
    parts = weight if target.codec == MXFP4 else [weight]
    for part, name, scale_name in zip(parts, target.weights, target.scales, strict=True):
        old = checkpoint.get(name).to(weight.device)
        scales = checkpoint.get(scale_name).to(weight.device)
        # The forward rounds the gathered weight, and FSDP gathers it in forward_dtype.
        part = part.to(forward_dtype)
        new = encode_like(part, old, scales, target.codec)
        used = fake_quantize(part, scales, target.codec, torch.float32)
        if not torch.equal(decode_mx(new, scales, target.codec), used):
            raise RuntimeError(f"The export of {name} differs from the weight used in training")
        out[name], out[scale_name] = tensor_bytes(new), tensor_bytes(scales)
        changed += _count_changed(new, old)
    return out, changed


def _file_sha256(path: Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.no_grad()
def export_draft(draft: V41DSparkDraft, snapshot: str, output: str) -> dict:
    """Write ``draft`` to the new directory ``output`` and return its manifest.

    Every rank must call this, because it gathers sharded weights. Rank 0 encodes and writes, and
    an error there raises on all ranks.
    """
    rank = dist.get_rank() if dist.is_initialized() else 0
    checkpoint, keymap = open_checkpoint(draft.config, snapshot)
    shards = sorted({checkpoint.weight_map[name] for name in keymap.header})
    data: dict[str, bytes] = {}
    changed: dict[str, int] = {}
    error: Exception | None = None
    tensors = dict(draft.named_parameters()) | dict(draft.named_buffers())
    for name, tensor in tensors.items():
        weight = tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor
        if rank != 0 or error is not None:
            continue  # The other ranks are still gathering.
        try:
            encoded, changed[name] = _encode(
                checkpoint, keymap.targets[name], weight, draft.config.torch_compute_dtype
            )
            data.update(encoded)
        except Exception as exc:
            error = exc
    manifest = None
    if rank == 0 and error is None:
        try:
            manifest = _write(checkpoint, shards, data, changed, Path(output))
        except Exception as exc:
            error = exc
    result = [manifest, None if error is None else f"{type(error).__name__}: {error}"]
    if dist.is_initialized():
        dist.broadcast_object_list(result, src=0)
    if result[1] is not None:
        raise RuntimeError(f"Export to {output} failed: {result[1]}") from error
    return result[0]


def _write(
    checkpoint: Checkpoint,
    shards: list[str],
    data: dict[str, bytes],
    changed: dict[str, int],
    output: Path,
) -> dict:
    snapshot = Path(checkpoint.path)
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    if snapshot.resolve() in output.resolve().parents:
        raise ValueError(f"{output} is inside of the checkpoint that it would link to")
    # Not removed here, because another export may still be writing one.
    run_id = "[0-9a-f]" * 32  # Not "*", which also matches those of an output called name.v2.
    for stale in sorted(output.parent.glob(f".{glob.escape(output.name)}.{run_id}.partial")):
        logger.warning(f"{stale} is from another export. Delete it if that one is not running")
    # Complete or absent: nobody can load half an export, or one that two runs wrote.
    partial = output.with_name(f".{output.name}.{uuid.uuid4().hex}.partial")
    partial.mkdir(parents=True)
    try:
        return _fill(partial, checkpoint, shards, data, changed, output)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


def _fill(
    partial: Path,
    checkpoint: Checkpoint,
    shards: list[str],
    data: dict[str, bytes],
    changed: dict[str, int],
    output: Path,
) -> dict:
    snapshot = Path(checkpoint.path)
    digests = {}
    for shard in shards:
        source = checkpoint.file(shard)
        foreign = source.tensors.keys() - data.keys()
        if foreign:
            raise ValueError(f"{shard} also holds tensors outside of the draft: {min(foreign)}")
        write_safetensors_raw(partial / shard, source, data)
        digests[shard] = _file_sha256(partial / shard)
    for entry in snapshot.iterdir():
        if entry.name not in shards:
            os.symlink(entry.resolve(), partial / entry.name)
    manifest = {"snapshot": str(snapshot.resolve()), "sha256": digests, "changed": changed}
    (partial / MANIFEST).unlink(missing_ok=True)  # A link, if the snapshot is an export itself.
    (partial / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    partial.rename(output)
    return manifest
