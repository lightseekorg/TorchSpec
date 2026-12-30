"""Segment storage backend: many checksummed samples per file, committed through a journal.

A record becomes part of the dataset when a journal frame naming it is on disk, and that frame
is written only after the record itself has been synced. A capture killed at any point therefore
reopens to its last commit.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import shutil
import stat
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch

from torchspec.offline.disk_budget import DiskBudget, disk_full_errors
from torchspec.offline.segment_format import (
    CHECKSUM_IDS,
    SEGMENT_NAME,
    SegmentFormatError,
    align_up,
    decode_record,
    encode_frame,
    encode_record,
    scan_journal,
)
from torchspec.utils.logging import logger

SEGMENT_FORMAT_VERSION = 1
JOURNAL_FILE = "journal.log"
SEGMENTS_DIR = "segments"

# A commit costs a sync of the data and one of the journal, so samples share it. One commit runs in
# the background while the next one fills up. The limits also bound what a killed capture has to
# infer again: two commits.
COMMIT_RECORDS = 16
COMMIT_BYTES = 1 << 30


def segment_layout(*, checksum: bool) -> dict[str, Any]:
    """Layout recorded in ``dataset.json`` when a dataset is created."""
    return {
        "format": SEGMENT_FORMAT_VERSION,
        "alignment": 4096,
        "segment_bytes": 1 << 30,
        "checksum": "crc32" if checksum else "none",
    }


def _write_all(fd: int, chunk: Any, offset: int) -> None:
    view = memoryview(chunk)
    while view:
        written = os.pwrite(fd, view, offset)
        view = view[written:]
        offset += written


def _sync_dir(path: Path) -> bool:
    """Make new and deleted names in ``path`` durable; False if the filesystem cannot do that."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as exc:
        # Some network mounts can only sync files.
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
        return False
    finally:
        os.close(fd)
    return True


def _lock_journal(fd: int, root: Path) -> None:
    """Take the writer lock of the dataset, which lasts until ``fd`` is closed."""
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"Another process is writing to {root}") from exc
    except OSError as exc:
        if exc.errno not in (errno.ENOLCK, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS):
            raise
        logger.warning(
            "The filesystem of %s has no file locks; make sure only one process writes to it", root
        )


def is_current_file(fd: int, path: Path) -> bool:
    """Whether ``path`` is still the open file ``fd``, and not deleted or replaced."""
    try:
        return os.path.samestat(os.fstat(fd), os.stat(path))
    except FileNotFoundError:
        return False


def _open_locked_journal(root: Path, *, create: bool) -> int:
    """Open the journal and take the writer lock, which lasts until the descriptor is closed."""
    path = root / JOURNAL_FILE
    if path.is_symlink():
        raise RuntimeError(f"{path} is a link; refusing to write through it")
    flags = os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT if create else 0)
    fd = os.open(path, flags, 0o644)
    try:
        info = os.fstat(fd)
        # A hard-linked copy of a dataset shares its journal, so writing would change both.
        if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
            raise RuntimeError(f"{path} has another hard link or is not a regular file")
        _lock_journal(fd, root)
        if not is_current_file(fd, path):
            raise RuntimeError(f"{root} changed after it was opened; reopen it")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _delete_manifest(root: Path) -> None:
    """Delete the sample list of ``pt`` storage before anything else.

    If ``dataset.json`` went first, an interrupted delete would let the next capture take over
    the old samples as its own.
    """
    (root / "manifest.jsonl").unlink(missing_ok=True)
    _sync_dir(root)


def lock_dataset(root: Path) -> int:
    """Take the writer lock of a directory until the returned descriptor is closed.

    Creates the journal if there is none yet, or a capture that is about to do so would not
    notice the lock. An empty journal means nothing on its own, so it may stay.
    """
    return _open_locked_journal(root, create=True)


@contextlib.contextmanager
def not_locked_by_others(root: Path, *, is_locked: bool = False) -> Iterator[None]:
    """Refuse a directory whose writer lock another process has, for example for an overwrite.

    For the first files of a capture, which would stop that overwrite as well. ``is_locked`` says
    that this run has the lock itself. This creates no journal, so without one there is no check.
    """
    fd = None if is_locked or not (root / JOURNAL_FILE).exists() else lock_dataset(root)
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)


def clear_dataset(root: Path, fd: int | None = None, last: tuple[str, ...] = ()) -> None:
    """Delete the contents of a dataset unless another process is writing segments to it.

    ``fd`` is the result of an earlier :func:`lock_dataset`, and stays open. The files named in
    ``last`` go after all others, so an interrupted delete leaves them if it leaves anything.

    The journal is emptied but stays: it carries the writer lock, and with a new file, two
    processes could each hold a lock on the same dataset.
    """
    own_fd = None
    if fd is None:
        try:
            fd = own_fd = _open_locked_journal(root, create=False)
        except FileNotFoundError:
            _delete_manifest(root)
            shutil.rmtree(root)
            return
    try:
        # First, so an interrupted delete does not leave a dataset that lists missing samples.
        os.ftruncate(fd, 0)
        os.fsync(fd)
        _delete_manifest(root)
        for path in root.iterdir():
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            elif path.name != JOURNAL_FILE and path.name not in last:
                path.unlink()
        for name in last:
            (root / name).unlink(missing_ok=True)
    finally:
        if own_fd is not None:
            os.close(own_fd)


class OldDataset:
    """What an overwrite replaces. It stays locked and complete until :meth:`clear`.

    Any storage backend, and any other content of the directory. Call :meth:`check` right before
    :meth:`clear`: a lot can happen while the engines start, and not every filesystem has locks.
    ``disk`` is the budget of the new capture, or None if that has no limits.
    """

    # Every capture that adds samples changes one of these.
    _FILES = ("dataset.json", "manifest.jsonl", JOURNAL_FILE, "shard_plan.json")

    def __init__(
        self, root: Path, *, disk: DiskBudget | None = None, segment_bytes: int = 0
    ) -> None:
        self.root = root
        self.disk = disk
        self.segment_bytes = segment_bytes
        self.deleting = self.cleared = False
        self._check_disk()
        self._had_journal = os.path.lexists(root / JOURNAL_FILE)
        self._fd: int | None = lock_dataset(root)
        self._state = self._read_state()

    def _read_state(self) -> dict[str, tuple[int, int, int]]:
        state = {}
        for name in self._FILES:
            with contextlib.suppress(FileNotFoundError):
                info = os.stat(self.root / name)
                state[name] = (info.st_ino, info.st_size, info.st_mtime_ns)
        return state

    def _check_disk(self, new_bytes: int = 0) -> None:
        if self.disk is not None:
            self.disk.check_overwrite(self.root, max(new_bytes, self.segment_bytes))

    def check(self, new_bytes: int = 0) -> None:
        """Raise an error if something else changed the data, or a new sample would not fit."""
        if self._read_state() != self._state:
            raise RuntimeError(
                f"Another process changed {self.root} after this run started. This run has not "
                "deleted anything there. Check that no other capture is running."
            )
        self._check_disk(new_bytes)

    def clear(self, last: tuple[str, ...] = ()) -> None:
        """Delete the old data; ``last`` as for :func:`clear_dataset`."""
        self.deleting = True
        clear_dataset(self.root, self._fd, last)
        self.cleared = True

    def check_empty(self) -> None:
        """Raise an error if another capture has created files since :meth:`clear`.

        A capture can look for the lock before there is one, or write a shard plan without a look.
        """
        names = ("dataset.json", "manifest.jsonl", "shard.json", "shards.json", "shard_plan.json")
        if any(os.path.lexists(self.root / name) for name in names):
            raise RuntimeError(
                f"Another capture has just started in {self.root}. This run has deleted the old "
                "data and saved nothing there. Check that no other capture is running."
            )

    def close(self) -> None:
        """Release the lock. Keep it after :meth:`clear` until the new dataset is there. Without :meth:`clear`, the directory is as it was before."""
        if self._fd is None:
            return
        try:
            # Safe while it is locked: whoever opened this file notices that it is gone.
            if not self._had_journal and not self.deleting and self._read_state() == self._state:
                (self.root / JOURNAL_FILE).unlink()
        finally:
            os.close(self._fd)
            self._fd = None


class SegmentStore:
    """Committed records of one dataset, plus the single writer that may add to them."""

    def __init__(
        self,
        root: Path,
        layout: dict[str, Any],
        *,
        verify_data: bool = False,
        disk: DiskBudget | None = None,
    ) -> None:
        self.checksum = layout.get("checksum")
        if layout.get("format") != SEGMENT_FORMAT_VERSION or self.checksum not in CHECKSUM_IDS:
            raise ValueError(f"Unsupported segment layout {layout!r}")
        if verify_data and self.checksum == "none":
            raise ValueError(
                f"Offline dataset {root} was captured without checksums. Unset "
                "inference.offline.checksum, or capture again with it set."
            )
        self.verify_data = verify_data
        self.disk = disk or DiskBudget()
        self.alignment = int(layout["alignment"])
        self.segment_bytes = int(layout["segment_bytes"])
        self.root = root
        self.segments_dir = root / SEGMENTS_DIR
        self.journal_path = root / JOURNAL_FILE

        data = self.journal_path.read_bytes() if self.journal_path.exists() else b""
        try:
            commits, self._journal_end = scan_journal(data)
        except SegmentFormatError as exc:
            raise SegmentFormatError(f"{self.journal_path}: {exc}") from exc
        self._journal_size = len(data)
        self._next_seq = len(commits)
        self.entries = [entry for commit in commits for entry in commit]
        if self._journal_end < len(data):
            logger.warning(
                "%s ends in an unfinished commit; using the %d samples committed before it",
                self.journal_path,
                len(self.entries),
            )
        self._check_segments()

        self._journal_fd: int | None = None  # open only while writing
        self._segments_dir_fd: int | None = None
        self._segment_fd: int | None = None
        self._segment_name = ""
        self._segment_end = 0
        self._pending: list[dict[str, Any]] = []
        self._pending_bytes = 0
        self._failed = False
        self._committer: ThreadPoolExecutor | None = None
        # The commit in the background. Until it is done, only its thread uses the journal.
        self._running: Future | None = None

    def _check_segments(self) -> None:
        """Catch missing or truncated segment files on open instead of mid-training."""
        ends: dict[str, int] = {}
        for entry in self.entries:
            name = entry["segment"]
            if SEGMENT_NAME.fullmatch(name) is None:
                raise SegmentFormatError(f"Invalid segment name {name!r} in {self.journal_path}")
            ends[name] = max(ends.get(name, 0), entry["offset"] + entry["length"])
        for name, end in ends.items():
            path = self.segments_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"Offline segment not found: {path}")
            if path.stat().st_size < end:
                raise SegmentFormatError(f"Offline segment is truncated: {path}")

    def _check_not_failed(self) -> None:
        if self._failed:
            raise RuntimeError(f"An earlier write to {self.root} failed; reopen it to continue")

    def open_writer(self) -> None:
        """Take the writer lock, which :meth:`close` releases."""
        self._check_not_failed()
        if self._journal_fd is not None:
            return
        self.segments_dir.mkdir(exist_ok=True)
        fd = _open_locked_journal(self.root, create=True)
        try:
            if os.fstat(fd).st_size != self._journal_size:
                raise RuntimeError(f"{self.root} changed after it was opened; reopen it")
            if self._journal_end < self._journal_size:
                os.ftruncate(fd, self._journal_end)
            os.fsync(fd)
            if not _sync_dir(self.root):
                logger.warning(
                    "The filesystem of %s cannot sync directories; if its server crashes, new "
                    "files may be lost",
                    self.root,
                )
            self._segments_dir_fd = os.open(self.segments_dir, os.O_RDONLY)
        except BaseException:
            os.close(fd)
            raise
        self._journal_fd = fd
        self._journal_size = self._journal_end
        self._committer = ThreadPoolExecutor(1, thread_name_prefix="segment-commit")

    def check_disk(self, new_bytes: int = 0) -> None:
        """Raise ``DiskFullError`` unless a new segment, or a larger record, still fits."""
        self.disk.check(self.segments_dir, max(new_bytes, self.segment_bytes))

    def _start_segment(self) -> None:
        # A resumed capture also starts a new file, so committed segments are never modified.
        numbers = [
            int(match[1])
            for name in os.listdir(self.segments_dir)
            if (match := SEGMENT_NAME.fullmatch(name))
        ]
        name = f"seg-{max(numbers, default=-1) + 1:06d}.dat"
        if self._segment_fd is not None:
            # After its last commit, which can still be running.
            self._committer.submit(os.close, self._segment_fd)
            self._segment_fd = None
        self._segment_fd = os.open(
            self.segments_dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644
        )
        _sync_dir(self.segments_dir)
        self._segment_name = name
        self._segment_end = 0

    def append(
        self,
        split: str,
        *,
        data_id: str,
        tensors: dict[str, torch.Tensor],
        packed_loss_mask: str | None,
        metadata: dict[str, Any],
        input_digest: str | None = None,
    ) -> dict[str, Any]:
        """Write one record and return its entry; it is durable after the next :meth:`commit`.

        The tensors may be reused once this returns. An error of an earlier commit in the
        background is raised here or by :meth:`commit`.
        """
        self.open_writer()
        if self._running is not None and self._running.done():
            self._finish_commit()
        record = encode_record(
            data_id=data_id,
            split=split,
            tensors=tensors,
            packed_loss_mask=packed_loss_mask,
            metadata=metadata,
            alignment=self.alignment,
            checksum=self.checksum,
        )
        extent = align_up(record.length, self.alignment)
        # A record larger than a segment gets a file of its own.
        new_segment = self._segment_fd is None or (
            self._segment_end and self._segment_end + extent > self.segment_bytes
        )
        if new_segment:
            self._start_commit()  # A commit covers one segment.
            try:
                self.check_disk(extent)
            except BaseException:
                self._finish_commit()  # A capture that stops here has saved all earlier samples.
                raise
        try:
            with disk_full_errors(self.root):
                if new_segment:
                    self._start_segment()
                offset = self._segment_end
                for chunk in record.chunks:
                    _write_all(self._segment_fd, chunk, self._segment_end)
                    self._segment_end += len(chunk)
            entry = {
                "split": split,
                "data_id": data_id,
                "segment": self._segment_name,
                "offset": offset,
                "length": record.length,
                "checksum": record.checksum,
                "seq_len": int(tensors["input_ids"].numel()),
            }
            if input_digest is not None:
                entry["input_digest"] = input_digest
            self._pending.append(entry)
            self._pending_bytes += extent
        except BaseException:
            self._failed = True
            raise
        if len(self._pending) >= COMMIT_RECORDS or self._pending_bytes >= COMMIT_BYTES:
            self._start_commit()
        return entry

    def commit(self) -> None:
        """Make every appended record durable."""
        self._check_not_failed()  # Records of a failed commit are no longer pending.
        self._start_commit()
        self._finish_commit()

    def _start_commit(self) -> None:
        """Commit the appended records in the background, after the commit before them."""
        if not self._pending:
            return
        self._finish_commit()
        self.open_writer()
        entries, self._pending, self._pending_bytes = self._pending, [], 0
        try:
            self._running = self._committer.submit(
                self._write_commit, entries, self._segment_fd, self._segment_name
            )
        except BaseException:  # For example when the thread cannot start.
            self._failed = True
            raise

    def _finish_commit(self) -> None:
        """Wait for the commit in the background, if there is one, and raise its error."""
        if self._running is None:
            return
        future, self._running = self._running, None
        try:
            self.entries += future.result()
        except BaseException:
            self._failed = True
            raise

    def _write_commit(
        self, entries: list[dict[str, Any]], segment_fd: int, segment_name: str
    ) -> list[dict[str, Any]]:
        """Make ``entries``, which are all in one segment, durable and return them."""
        frame = encode_frame(self._next_seq, entries)
        with disk_full_errors(self.root):
            # Records that are appended meanwhile may be synced too. Only a later commit lists them.
            os.fsync(segment_fd)
            self._check_journal_unchanged(segment_fd, segment_name)
            try:
                _write_all(self._journal_fd, frame, self._journal_end)
                os.fsync(self._journal_fd)
            except BaseException:
                # Else a complete frame that never reached the disk counts as a commit.
                self._drop_unsynced_frame(len(entries))
                raise
        self._journal_end += len(frame)
        self._journal_size = self._journal_end
        self._next_seq += 1
        return entries

    def _drop_unsynced_frame(self, count: int) -> None:
        try:
            os.ftruncate(self._journal_fd, self._journal_end)
        except OSError as exc:
            raise RuntimeError(
                f"Saving samples to {self.root} failed, and so did removing them from "
                f"{JOURNAL_FILE}. The last {count} samples may be listed as saved without being "
                "on the disk."
            ) from exc

    def _check_journal_unchanged(self, segment_fd: int, segment_name: str) -> None:
        """Catch a second writer or an overwrite where the filesystem has no locks."""
        if (
            os.fstat(self._journal_fd).st_size != self._journal_end
            or not is_current_file(self._journal_fd, self.journal_path)
            # An overwrite keeps the journal but replaces this directory.
            or not is_current_file(self._segments_dir_fd, self.segments_dir)
            or not is_current_file(segment_fd, self.segments_dir / segment_name)
        ):
            raise RuntimeError(f"Another process changed {self.root} during this capture")

    def load(self, entry: dict[str, Any]) -> dict[str, Any]:
        return self.read_into(entry, torch.empty(entry["length"], dtype=torch.uint8))

    def read_into(self, entry: dict[str, Any], buffer: torch.Tensor) -> dict[str, Any]:
        """Read a record into ``buffer``, ``entry["length"]`` bytes, and return views of it."""
        path = self.segments_dir / entry["segment"]
        view = memoryview(buffer.numpy())
        try:
            # Unbuffered, so the kernel copies straight into ``buffer``.
            with path.open("rb", buffering=0) as stream:
                stream.seek(entry["offset"])
                while view and (size := stream.readinto(view)):
                    view = view[size:]
            if view:
                raise SegmentFormatError("segment file is truncated")
            record = decode_record(
                buffer, expected_checksum=entry["checksum"], verify_data=self.verify_data
            )
            if (record.pop("split"), record["data_id"]) != (entry["split"], entry["data_id"]):
                raise SegmentFormatError("record belongs to another sample")
        except (OSError, SegmentFormatError) as exc:
            raise SegmentFormatError(
                f"Offline sample {entry['data_id']!r} at {path}+{entry['offset']}: {exc}"
            ) from exc
        return record

    def close(self) -> None:
        """Commit what is pending, unless a write failed, and release the files."""
        try:
            self._finish_commit()  # Also after a failed write: it holds earlier records.
            if not self._failed:
                self.commit()
        finally:
            if self._committer is not None:
                self._committer.shutdown()  # Before the files it uses are closed.
                self._committer = None
            for fd in (self._segment_fd, self._segments_dir_fd, self._journal_fd):
                if fd is not None:
                    os.close(fd)
            self._segment_fd = self._segments_dir_fd = self._journal_fd = None
