"""On-disk formats of the segment storage backend: sample records and journal frames.

Record, stored as one aligned extent of a segment file::

    [header, 64 B][descriptor JSON, padded to 64 B][tensor data][padding to the extent alignment]

The header holds the descriptor and data lengths, the checksums, and a crc32 of itself. The
descriptor names the sample and gives each tensor's dtype, shape and position. Its own crc32 is
checked on every load. The record checksum also covers the tensor data, but only if the dataset
asks for it: hashing every tensor byte slows down both capture and replay.

Journal frame, appended to the journal once per commit::

    [header, 24 B][JSON body listing the committed records][marker with a sha256 of header + body]

A frame counts only if its marker matches, so a commit cut short is never mistaken for a
complete one.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import zlib
from dataclasses import dataclass
from typing import Any

import torch

SEGMENT_NAME = re.compile(r"seg-(\d{6,})\.dat")

RECORD_MAGIC = b"TSSEGREC"
RECORD_VERSION = 1
# magic, version, checksum id, descriptor length, data length, record checksum,
# descriptor crc32, header crc32
RECORD_HEADER = struct.Struct(">8sHHIQ32sII")
# What protects the tensor data, as named in ``dataset.json`` and stored in the record header.
CHECKSUM_IDS = {"crc32": 1, "none": 2}
_TENSOR_ALIGN = 64

FRAME_MAGIC = b"TSJB"
MARKER_MAGIC = b"TSJC"
FRAME_VERSION = 1
# magic, version, reserved, sequence number, body length
FRAME_HEADER = struct.Struct(">4sHHQQ")
# How ``encode_frame`` ends every body.
_FRAME_BODY_END = re.compile(rb'\],"seq":\d+\}$')
_PAGE_SIZE = 4096
# magic, sequence number, sha256
FRAME_MARKER = struct.Struct(">4sQ32s")


class SegmentFormatError(ValueError):
    """Segment data failed validation, or a sample of any storage backend cannot be read."""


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


def _lay_out(
    data_id: str,
    split: str,
    tensors: dict[str, torch.Tensor],
    packed_loss_mask: str | None,
    metadata: dict[str, Any],
) -> tuple[bytes, list[Any], int]:
    """Return the descriptor of a sample, the chunks of its tensor data, and their total size."""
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
    return descriptor, data, data_len


def record_extent(
    *,
    data_id: str,
    split: str,
    tensors: dict[str, torch.Tensor],
    packed_loss_mask: str | None,
    metadata: dict[str, Any],
    alignment: int,
) -> int:
    """Bytes that :func:`encode_record` would take in a segment, padding included."""
    descriptor, _data, data_len = _lay_out(data_id, split, tensors, packed_loss_mask, metadata)
    length = RECORD_HEADER.size + align_up(len(descriptor), _TENSOR_ALIGN) + data_len
    return align_up(length, alignment)


def encode_record(
    *,
    data_id: str,
    split: str,
    tensors: dict[str, torch.Tensor],
    packed_loss_mask: str | None,
    metadata: dict[str, Any],
    alignment: int,
    checksum: str,
) -> EncodedRecord:
    """Lay out one sample; the chunks reference the tensors' memory instead of copying it."""
    descriptor, data, data_len = _lay_out(data_id, split, tensors, packed_loss_mask, metadata)
    descriptor_crc = crc = zlib.crc32(descriptor)
    if checksum == "crc32":
        for chunk in data:
            crc = zlib.crc32(chunk, crc)
    digest = crc.to_bytes(4, "big")
    checksum_id = CHECKSUM_IDS[checksum]
    header = RECORD_HEADER.pack(
        RECORD_MAGIC,
        RECORD_VERSION,
        checksum_id,
        len(descriptor),
        data_len,
        digest,
        descriptor_crc,
        0,
    )[:-4]
    header += zlib.crc32(header).to_bytes(4, "big")
    padded_descriptor = descriptor.ljust(align_up(len(descriptor), _TENSOR_ALIGN), b"\0")
    length = len(header) + len(padded_descriptor) + data_len
    padding = bytes(align_up(length, alignment) - length)
    return EncodedRecord([header, padded_descriptor, *data, padding], length, digest.hex())


def decode_record(
    buffer: torch.Tensor, *, expected_checksum: str, verify_data: bool
) -> dict[str, Any]:
    """Return the sample in ``buffer``, a uint8 tensor; its tensors are views of ``buffer``.

    The tensor data is checked only with ``verify_data``.
    """
    view = memoryview(buffer.numpy())
    if len(view) < RECORD_HEADER.size:
        raise SegmentFormatError("record is shorter than its header")
    magic, version, checksum_id, desc_len, data_len, checksum, descriptor_crc, header_crc = (
        RECORD_HEADER.unpack_from(view)
    )
    if magic != RECORD_MAGIC or zlib.crc32(view[: RECORD_HEADER.size - 4]) != header_crc:
        raise SegmentFormatError("record header is damaged")
    if version != RECORD_VERSION or checksum_id not in CHECKSUM_IDS.values():
        raise SegmentFormatError(
            f"unsupported record version {version} or checksum type {checksum_id}"
        )
    data_start = RECORD_HEADER.size + align_up(desc_len, _TENSOR_ALIGN)
    if data_start + data_len != len(view):
        raise SegmentFormatError("record length does not match the journal")
    descriptor = view[RECORD_HEADER.size : RECORD_HEADER.size + desc_len]
    if checksum[:4].hex() != expected_checksum:
        raise SegmentFormatError("record checksum differs from the journal")
    crc = zlib.crc32(descriptor)
    if crc != descriptor_crc:
        raise SegmentFormatError("record descriptor is damaged")
    if verify_data:
        if checksum_id != CHECKSUM_IDS["crc32"]:
            raise SegmentFormatError("record has no checksum of its tensor data")
        if zlib.crc32(view[data_start:], crc).to_bytes(4, "big") != checksum[:4]:
            raise SegmentFormatError("record checksum mismatch")

    info = json.loads(bytes(descriptor))
    record: dict[str, Any] = {}
    for spec in info.pop("tensors"):
        start = data_start + spec["offset"]
        data = buffer[start : start + spec["nbytes"]]
        record[spec["name"]] = data.view(getattr(torch, spec["dtype"])).reshape(spec["shape"])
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
    lost_pages = _find_zero_pages(data, offset)
    if _reaches_frame_end(data, offset, lost_pages) and not _lost_in_crash(
        data, offset, len(commits), lost_pages
    ):
        raise SegmentFormatError(f"journal is damaged at byte {offset}, in its last commit")
    return commits, offset


def _find_zero_pages(data: bytes, offset: int) -> list[int]:
    """Return where each page of ``data`` from ``offset`` that is all zeros starts."""
    zero_pages = []
    start = offset
    while start < len(data):
        end = min(align_up(start + 1, _PAGE_SIZE), len(data))
        if not any(data[start:end]):
            zero_pages.append(start)
        start = end
    return zero_pages


def _find_magic(data: bytes, magic: bytes, offset: int, lost_pages: list[int]) -> int:
    """Return where a frame header or end marker starts at or after ``offset``, or -1.

    A sample's name can contain the magic, but JSON never has the zero byte that follows it in
    a frame. A zero from a lost page proves nothing, so such a match counts only after the end of
    a frame body, whose unescaped quotes cannot be part of a name.
    """
    found = data.find(magic + b"\0", offset)
    while found != -1:
        zero = found + len(magic)
        is_lost = max(offset, zero // _PAGE_SIZE * _PAGE_SIZE) in lost_pages
        if not is_lost or _FRAME_BODY_END.search(data[max(offset, found - 40) : found]):
            return found
        found = data.find(magic + b"\0", found + 1)
    return -1


def _lost_in_crash(data: bytes, offset: int, seq: int, lost_pages: list[int]) -> bool:
    """Whether the bytes from ``offset`` are commit ``seq`` with pages that were never synced.

    After a host crash, a file can have its new size but zeros for data that was not synced.
    Only the last frame can be unsynced, so traces of a second frame mean damage. So does any
    mismatch in what is left of the header or the end marker.
    """
    if not lost_pages:
        return False
    first_lost = lost_pages[0]

    # The length is left out: it is unknown when the header is damaged.
    header = FRAME_HEADER.pack(FRAME_MAGIC, FRAME_VERSION, 0, seq, 0)[:-8]
    if not header.startswith(data[offset : min(first_lost, offset + len(header))]):
        return False
    if _find_magic(data, FRAME_MAGIC, offset + len(FRAME_MAGIC), lost_pages) != -1:
        return False
    marker_start = len(data) - FRAME_MARKER.size
    found = _find_magic(data, MARKER_MAGIC, offset, lost_pages)
    if found != -1 and found < marker_start:
        return False
    if found == marker_start:
        marker = FRAME_MARKER.pack(MARKER_MAGIC, seq, b"")[:-32]
        marker_end = marker_start + len(marker)
        if lost_pages[-1] > marker_start:
            marker_end = min(marker_end, lost_pages[-1])
        if not marker.startswith(data[marker_start:marker_end]):
            return False

    body_start = offset + FRAME_HEADER.size
    if first_lost < body_start:
        return True
    body_end = body_start + FRAME_HEADER.unpack_from(data, offset)[-1]
    if body_end + FRAME_MARKER.size != len(data):
        return False
    if first_lost < body_end:
        return True
    # The whole body is there. The last page may hold only the end of the digest, which can be
    # zero by chance, so check the rest of the marker.
    digest = hashlib.sha256(data[offset:body_end]).digest()
    return FRAME_MARKER.pack(MARKER_MAGIC, seq, digest).startswith(data[body_end:first_lost])


def _reaches_frame_end(data: bytes, offset: int, lost_pages: list[int]) -> bool:
    """Whether the invalid bytes from ``offset`` are a whole frame, not the start of one.

    An interrupted append is shorter than its header says and has no complete end marker.
    Checking both still detects damage when it hit the header or the marker itself.
    """
    if len(data) - offset < FRAME_HEADER.size + FRAME_MARKER.size:
        return False
    body_len = FRAME_HEADER.unpack_from(data, offset)[-1]
    has_full_length = offset + FRAME_HEADER.size + body_len + FRAME_MARKER.size <= len(data)
    marker = _find_magic(data, MARKER_MAGIC, offset, lost_pages)
    return has_full_length or (marker != -1 and marker + FRAME_MARKER.size <= len(data))
