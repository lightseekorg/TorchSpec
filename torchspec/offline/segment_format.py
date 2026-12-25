"""On-disk formats of the segment storage backend: sample records and journal frames.

Record, stored as one aligned extent of a segment file::

    [header, 64 B][descriptor JSON, padded to 64 B][tensor data][padding to the extent alignment]

The header holds the descriptor and data lengths, a crc32 of both regions, and a crc32 of
itself. The descriptor names the sample and gives each tensor's dtype, shape and position.

Journal frame, appended to the journal once per commit::

    [header, 24 B][JSON body listing the committed records][marker with a sha256 of header + body]

A frame counts only if its marker matches, so a commit cut short is never mistaken for a
complete one.
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from dataclasses import dataclass
from typing import Any

import torch

RECORD_MAGIC = b"TSSEGREC"
RECORD_VERSION = 1
# magic, version, checksum id, descriptor length, data length, checksum, reserved, header crc32
RECORD_HEADER = struct.Struct(">8sHHIQ32sII")
CHECKSUM = "crc32"
_CHECKSUM_ID = 1
_TENSOR_ALIGN = 64

FRAME_MAGIC = b"TSJB"
MARKER_MAGIC = b"TSJC"
FRAME_VERSION = 1
# magic, version, reserved, sequence number, body length
FRAME_HEADER = struct.Struct(">4sHHQQ")
# magic, sequence number, sha256
FRAME_MARKER = struct.Struct(">4sQ32s")


class SegmentFormatError(ValueError):
    """Segment data failed validation."""


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class EncodedRecord:
    chunks: list[Any]  # buffers to write back to back, padding included
    length: int  # bytes before the extent padding
    checksum: str


def _tensor_bytes(tensor: torch.Tensor) -> memoryview:
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    return memoryview(flat.view(torch.uint8).numpy())


def encode_record(
    *,
    data_id: str,
    split: str,
    tensors: dict[str, torch.Tensor],
    packed_loss_mask: str | None,
    metadata: dict[str, Any],
    alignment: int,
) -> EncodedRecord:
    """Lay out one sample; the chunks reference the tensors' memory instead of copying it."""
    specs = []
    data: list[Any] = []
    data_len = 0
    for name, tensor in tensors.items():
        view = _tensor_bytes(tensor)
        offset = align_up(data_len, _TENSOR_ALIGN)
        specs.append(
            {
                "name": name,
                "dtype": str(tensor.dtype).removeprefix("torch."),
                "shape": list(tensor.shape),
                "offset": offset,
                "nbytes": view.nbytes,
            }
        )
        data += [bytes(offset - data_len), view]
        data_len = offset + view.nbytes

    try:
        descriptor = json.dumps(
            {
                "data_id": data_id,
                "split": split,
                "packed_loss_mask": packed_loss_mask,
                "metadata": metadata,
                "tensors": specs,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    except TypeError as exc:
        raise ValueError(f"Metadata of sample {data_id!r} is not JSON-serializable: {exc}") from exc

    crc = zlib.crc32(descriptor)
    for chunk in data:
        crc = zlib.crc32(chunk, crc)
    checksum = crc.to_bytes(4, "big")
    header = RECORD_HEADER.pack(
        RECORD_MAGIC, RECORD_VERSION, _CHECKSUM_ID, len(descriptor), data_len, checksum, 0, 0
    )[:-4]
    header += zlib.crc32(header).to_bytes(4, "big")
    padded_descriptor = descriptor.ljust(align_up(len(descriptor), _TENSOR_ALIGN), b"\0")
    length = len(header) + len(padded_descriptor) + data_len
    padding = bytes(align_up(length, alignment) - length)
    return EncodedRecord([header, padded_descriptor, *data, padding], length, checksum.hex())


def decode_record(buffer: bytearray, *, expected_checksum: str) -> dict[str, Any]:
    """Validate a record and return the sample; its tensors are views of ``buffer``."""
    view = memoryview(buffer)
    if len(view) < RECORD_HEADER.size:
        raise SegmentFormatError("record is shorter than its header")
    magic, version, checksum_id, desc_len, data_len, checksum, _, header_crc = (
        RECORD_HEADER.unpack_from(view)
    )
    if magic != RECORD_MAGIC or zlib.crc32(view[: RECORD_HEADER.size - 4]) != header_crc:
        raise SegmentFormatError("record header is damaged")
    if version != RECORD_VERSION or checksum_id != _CHECKSUM_ID:
        raise SegmentFormatError(
            f"unsupported record version {version} or checksum type {checksum_id}"
        )
    data_start = RECORD_HEADER.size + align_up(desc_len, _TENSOR_ALIGN)
    if data_start + data_len != len(view):
        raise SegmentFormatError("record length does not match the journal")
    descriptor = view[RECORD_HEADER.size : RECORD_HEADER.size + desc_len]
    crc = zlib.crc32(view[data_start:], zlib.crc32(descriptor)).to_bytes(4, "big")
    if crc != checksum[:4] or crc.hex() != expected_checksum:
        raise SegmentFormatError("record checksum mismatch")

    info = json.loads(bytes(descriptor))
    record: dict[str, Any] = {}
    for spec in info.pop("tensors"):
        dtype = getattr(torch, spec["dtype"])
        if spec["nbytes"]:
            tensor = torch.frombuffer(
                buffer,
                dtype=dtype,
                count=spec["nbytes"] // dtype.itemsize,
                offset=data_start + spec["offset"],
            ).reshape(spec["shape"])
        else:  # frombuffer rejects an empty range
            tensor = torch.empty(spec["shape"], dtype=dtype)
        record[spec["name"]] = tensor
    return {**record, **info}


def encode_frame(seq: int, entries: list[dict[str, Any]]) -> bytes:
    body = json.dumps(
        {"seq": seq, "entries": entries}, sort_keys=True, separators=(",", ":")
    ).encode()
    payload = FRAME_HEADER.pack(FRAME_MAGIC, FRAME_VERSION, 0, seq, len(body)) + body
    return payload + FRAME_MARKER.pack(MARKER_MAGIC, seq, hashlib.sha256(payload).digest())


def _parse_frame(data: bytes, offset: int) -> tuple[int, list[dict[str, Any]], int] | None:
    """Return the sequence number, entries and end of the frame at ``offset``, if it is complete."""
    body_start = offset + FRAME_HEADER.size
    if body_start > len(data):
        return None
    magic, version, _, seq, body_len = FRAME_HEADER.unpack_from(data, offset)
    body_end = body_start + body_len
    end = body_end + FRAME_MARKER.size
    if magic != FRAME_MAGIC or version != FRAME_VERSION or end > len(data):
        return None
    marker = FRAME_MARKER.pack(MARKER_MAGIC, seq, hashlib.sha256(data[offset:body_end]).digest())
    if data[body_end:end] != marker:
        return None
    return seq, json.loads(data[body_start:body_end])["entries"], end


def scan_journal(data: bytes) -> tuple[list[list[dict[str, Any]]], int]:
    """Return the entries of every committed frame and where the committed prefix ends.

    Bytes after that are a commit that never finished. Damage to a finished commit raises.
    """
    commits: list[list[dict[str, Any]]] = []
    offset = 0
    while (frame := _parse_frame(data, offset)) is not None and frame[0] == len(commits):
        commits.append(frame[1])
        offset = frame[2]
    probe = data.find(FRAME_MAGIC, offset)
    while probe != -1:
        if _parse_frame(data, probe) is not None:
            raise SegmentFormatError(
                f"journal is damaged at byte {offset}: a complete commit follows the damage"
            )
        probe = data.find(FRAME_MAGIC, probe + 1)
    if _reaches_frame_end(data, offset):
        raise SegmentFormatError(f"journal is damaged at byte {offset}, in its last commit")
    return commits, offset


def _reaches_frame_end(data: bytes, offset: int) -> bool:
    """Whether the invalid bytes from ``offset`` are a whole frame, not the start of one.

    An interrupted append is shorter than its header says and has no end marker. Checking
    both still detects damage when it hit the header or the marker itself.
    """
    if len(data) - offset < FRAME_HEADER.size + FRAME_MARKER.size:
        return False
    body_len = FRAME_HEADER.unpack_from(data, offset)[-1]
    has_full_length = offset + FRAME_HEADER.size + body_len + FRAME_MARKER.size <= len(data)
    return has_full_length or data.startswith(MARKER_MAGIC, len(data) - FRAME_MARKER.size)
