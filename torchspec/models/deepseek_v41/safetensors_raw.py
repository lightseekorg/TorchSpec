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

"""Read and rewrite safetensors files as raw bytes.

The export has to keep the headers of the released shards byte for byte, including the order of
their keys, which the safetensors writer does not. A file is an 8-byte little-endian header length,
the JSON header, and the data.
"""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch

# The FP8 types stay raw bytes, which the codec decodes.
_DTYPES = {
    "I8": torch.int8,
    "F8_E8M0": torch.uint8,
    "F8_E4M3": torch.uint8,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
}


@dataclass(frozen=True)
class TensorInfo:
    dtype: str
    shape: tuple[int, ...]
    start: int  # Byte offsets in the data.
    stop: int


class SafetensorsFile:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = path
        with open(path, "rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            self.header = stream.read(length)
        self._data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + length)
        self.tensors = {
            name: TensorInfo(info["dtype"], tuple(info["shape"]), *info["data_offsets"])
            for name, info in json.loads(self.header).items()
            if name != "__metadata__"
        }

    def get(self, name: str, rows: tuple[int, int] | None = None) -> torch.Tensor:
        """A copy of a tensor, or of its rows ``[start, stop)``."""
        info = self.tensors[name]
        first, last = rows if rows is not None else (0, info.shape[0])
        row_bytes = (info.stop - info.start) // info.shape[0]
        data = self._data[info.start + first * row_bytes : info.start + last * row_bytes]
        tensor = torch.from_numpy(np.array(data)).view(_DTYPES[info.dtype])
        return tensor.view(last - first, *info.shape[1:])


class Checkpoint:
    """A snapshot directory with ``model.safetensors.index.json``. Opens its shards when needed."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        with open(os.path.join(self.path, "model.safetensors.index.json")) as stream:
            self.weight_map: dict[str, str] = json.load(stream)["weight_map"]
        self._files: dict[str, SafetensorsFile] = {}

    def file(self, shard: str) -> SafetensorsFile:
        if shard not in self._files:
            self._files[shard] = SafetensorsFile(os.path.join(self.path, shard))
        return self._files[shard]

    def info(self, name: str) -> TensorInfo:
        return self.file(self.weight_map[name]).tensors[name]

    def get(self, name: str, rows: tuple[int, int] | None = None) -> torch.Tensor:
        return self.file(self.weight_map[name]).get(name, rows)


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.contiguous().cpu().view(torch.uint8).numpy().tobytes()


def write_safetensors_raw(
    path: str | os.PathLike[str], like: SafetensorsFile, data: Mapping[str, bytes]
) -> None:
    """Write ``data`` with the header of ``like``."""
    with open(path, "wb") as stream:
        stream.write(struct.pack("<Q", len(like.header)))
        stream.write(like.header)
        position = 0
        for name, info in sorted(like.tensors.items(), key=lambda item: item[1].start):
            if info.start != position or info.stop - info.start != len(data[name]):
                raise ValueError(f"{name} does not fit the header of {like.path}")
            stream.write(data[name])
            position = info.stop
