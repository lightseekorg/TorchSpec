"""Stop an offline capture before it fills the disk it writes to."""

from __future__ import annotations

import contextlib
import errno
import math
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from torchspec.offline.segment_format import SEGMENT_NAME

GIB = 1 << 30


class DiskFullError(RuntimeError):
    """There is no room for more samples. The committed ones stay valid."""


class NoRoomError(DiskFullError):
    """A budget check refused the next file before anything was written to it.

    The dataset can still be written and closed, so a sharded capture saves the sample elsewhere.
    """


def free_disk_bytes(path: Path) -> int:
    """Bytes an unprivileged process can still write to the filesystem of ``path``."""
    stat = os.statvfs(path)
    return stat.f_bavail * stat.f_frsize


def _list(directory: Path) -> list[Path]:
    """The entries of ``directory``, or none if there is no such directory.

    ``Path.glob`` is not used here, as it also takes a directory it failed to read for an empty one.
    """
    try:
        return list(directory.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return []


def _reclaimable_bytes(root: Path) -> int:
    """Bytes that deleting the saved samples in ``root`` frees.

    Blocks shared with a snapshot or a reflinked copy are counted too, as there is no portable
    way to tell; those copies still hold the samples.
    """
    # The files directly in ``root`` are left out, because the new capture writes them again.
    # Deleting a linked directory only removes the link.
    directories = [path for path in _list(root) if not path.is_symlink()]
    files = [path.lstat() for directory in directories for path in _list(directory)]
    # Counts allocated blocks, as a file may have holes. One with another hard link frees nothing.
    return sum(info.st_blocks * 512 for info in files if info.st_nlink == 1)


@contextlib.contextmanager
def disk_full_errors(path: Path) -> Iterator[None]:
    """Turn the filesystem's own out-of-space errors into :class:`DiskFullError`."""
    try:
        yield
    except OSError as exc:
        if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
            raise
        raise DiskFullError(f"Writing to {path} failed: {exc.strerror}.") from exc


@dataclass(frozen=True)
class DiskBudget:
    """How much one dataset may write, checked before each new segment file, for its full size.

    Nothing is remembered between checks: another process may fill the same disk, so each one
    reads the free space and the size of the dataset again. The journal is not counted: it takes
    a few hundred bytes per sample.
    """

    limit_gb: float | None = None  # size of the dataset's segment files; None for no limit
    reserve_gb: float = 0.0  # free space to leave on the disk

    def __post_init__(self) -> None:
        if self.limit_gb is not None and not (self.limit_gb > 0 and math.isfinite(self.limit_gb)):
            raise ValueError(f"inference.offline.disk_limit_gb must be > 0, got {self.limit_gb}")
        if not (self.reserve_gb >= 0 and math.isfinite(self.reserve_gb)):
            raise ValueError(
                f"inference.offline.disk_reserve_gb must be >= 0, got {self.reserve_gb}"
            )

    def check(self, directory: Path, new_bytes: int) -> None:
        """Raise :class:`DiskFullError` unless ``directory`` may take a file of ``new_bytes``."""
        used = 0
        if self.limit_gb is not None:  # else skip reading the size of every file
            files = [path for path in directory.iterdir() if SEGMENT_NAME.fullmatch(path.name)]
            used = sum(path.stat().st_size for path in files)
        self._check(free_disk_bytes(directory), used, new_bytes)

    def check_overwrite(self, root: Path, new_bytes: int) -> None:
        """Like :meth:`check`, for the state after everything in ``root`` is deleted."""
        # A larger file holds one sample, and the new samples may be as large as the old ones.
        # The margin covers the padding that the same sample gets in a segment file.
        segments = [path for path in _list(root / "segments") if SEGMENT_NAME.fullmatch(path.name)]
        samples = [path for path in _list(root / "samples") if path.suffix == ".pt"]
        largest = 0
        for files, margin in ((segments, 0), (samples, 1 << 20)):
            # A linked sample counts with the size of its target.
            sizes = [path.stat().st_size for path in files if path.is_file()]
            largest = max([largest, *(size + margin for size in sizes)])
        free = free_disk_bytes(root)
        if not free:
            # Space reserved for root also reads as 0, and deleted files would refill it first.
            raise DiskFullError(
                f"Not overwriting {root}. The disk has no free space, so there is no telling how "
                "much deleting the dataset would free. Free some space first."
            )
        try:
            self._check(free + _reclaimable_bytes(root), 0, max(new_bytes, largest))
        except DiskFullError as exc:
            message = (
                f"Not overwriting {root}, because a new capture may not fit. With the old files "
                f"deleted: {exc}"
            )
            if largest > new_bytes:
                message += (
                    " That size is the largest old sample's. If the new samples are smaller, "
                    "delete the dataset yourself or capture to a new path."
                )
            raise DiskFullError(message) from None

    def _check(self, free: int, used: int, new_bytes: int) -> None:
        if free < new_bytes + self.reserve_gb * GIB:
            raise NoRoomError(
                f"There are {free / GIB:.1f} GiB free. The next file needs up to "
                f"{new_bytes / GIB:.1f} GiB, and inference.offline.disk_reserve_gb keeps "
                f"{self.reserve_gb:g} GiB free."
            )
        if self.limit_gb is not None and used + new_bytes > self.limit_gb * GIB:
            raise NoRoomError(
                f"The dataset's segment files use {used / GIB:.1f} GiB. The next file needs up to "
                f"{new_bytes / GIB:.1f} GiB, and inference.offline.disk_limit_gb allows "
                f"{self.limit_gb:g} GiB in total."
            )
