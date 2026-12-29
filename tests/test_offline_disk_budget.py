"""Tests for stopping an offline capture before its disk is full, and resuming it."""

import errno
import os
import stat
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf

from torchspec.config.train_config import Config, _validate_offline_config
from torchspec.offline import disk_budget, segment_store
from torchspec.offline.dataset import OfflineDataset
from torchspec.offline.disk_budget import GIB, DiskBudget, DiskFullError, NoRoomError

SEGMENT = 8192  # holds two of the records below
COUNT = 7


@pytest.fixture(autouse=True)
def small_segments(monkeypatch):
    layout = segment_store.segment_layout(checksum=True) | {"segment_bytes": SEGMENT}
    monkeypatch.setattr("torchspec.offline.dataset.segment_layout", lambda **_: layout)


def _open(root, disk=None, **kwargs):
    return OfflineDataset(
        root, create=True, last_hidden_states_prenorm=False, storage="segment", disk=disk, **kwargs
    )


def _tensors(index, seq_len=5):
    generator = torch.Generator().manual_seed(index)
    return {
        "input_ids": torch.arange(index, index + seq_len).unsqueeze(0),
        "hidden_states": torch.randn(1, seq_len, 6, generator=generator),
    }


def _append(dataset, index, **kwargs):
    return dataset.append(
        "train",
        data_id=str(index),
        tensors=_tensors(index, **kwargs),
        packed_loss_mask="2,3",
        metadata={},
    )


def _capture(dataset):
    """Append samples until the disk is full; return the error, or None if all fit."""
    try:
        for index in range(COUNT):
            _append(dataset, index)
        dataset.flush()
    except DiskFullError as exc:
        return exc
    finally:
        dataset.close()


def _saved(root):
    """Number of committed samples, after reading back every one of them."""
    dataset = OfflineDataset(root, checksum=True)
    for index, row in enumerate(dataset.rows("train")):
        assert torch.equal(dataset.load(row)["hidden_states"], _tensors(index)["hidden_states"])
    return dataset.count("train")


def _used(root):
    return sum(path.stat().st_size for path in (root / "segments").iterdir())


class _Disk:
    """A disk of ``size`` bytes that holds the dataset and ``other`` bytes of other files."""

    def __init__(self, root, size):
        self.root, self.size, self.other = root, size, 0

    def free(self, _path):
        return self.size - self.other - _used(self.root)


def test_a_full_disk_stops_before_the_next_file_and_the_capture_resumes(tmp_path, monkeypatch):
    disk = _Disk(tmp_path, size=6 * SEGMENT)
    monkeypatch.setattr(disk_budget, "free_disk_bytes", disk.free)
    budget = DiskBudget(reserve_gb=4 * SEGMENT / GIB)

    assert "disk_reserve_gb" in str(_capture(_open(tmp_path, budget)))
    assert _saved(tmp_path) == 4  # nothing that was captured is lost
    assert len(list((tmp_path / "segments").iterdir())) == 2
    assert disk.free(None) >= 4 * SEGMENT

    assert _capture(_open(tmp_path, budget)) is not None
    assert _saved(tmp_path) == 4

    disk.size = 100 * SEGMENT
    assert _capture(_open(tmp_path, budget)) is None
    assert _saved(tmp_path) == COUNT


def test_another_process_filling_the_disk_stops_the_capture(tmp_path, monkeypatch):
    disk = _Disk(tmp_path, size=100 * SEGMENT)
    monkeypatch.setattr(disk_budget, "free_disk_bytes", disk.free)
    dataset = _open(tmp_path)
    _append(dataset, 0)
    disk.other = disk.size - SEGMENT
    _append(dataset, 1)  # still fits in the file that was already accounted for
    with pytest.raises(DiskFullError):
        _append(dataset, 2)

    assert _saved(tmp_path) == 2  # committed already, not only when the writer closes
    # The refusal wrote nothing, so the same writer can go on.
    disk.other = 0
    _append(dataset, 2)
    dataset.close()
    assert _saved(tmp_path) == 3


@pytest.mark.parametrize("name", [".DS_Store", "seg-backup.dat"])
def test_the_limit_ignores_other_files(tmp_path, name):
    dataset = _open(tmp_path, DiskBudget(limit_gb=SEGMENT / GIB))
    (tmp_path / "segments" / name).write_bytes(b"other")
    _append(dataset, 0)
    dataset.close()
    assert _saved(tmp_path) == 1


def test_the_limit_counts_the_files_of_earlier_runs(tmp_path):
    limit = DiskBudget(limit_gb=2 * SEGMENT / GIB)
    for _ in range(2):
        assert "disk_limit_gb" in str(_capture(_open(tmp_path, limit)))
        assert _saved(tmp_path) == 4
        assert _used(tmp_path) <= 2 * SEGMENT
    assert _capture(_open(tmp_path, DiskBudget(limit_gb=4 * SEGMENT / GIB))) is None
    assert _saved(tmp_path) == COUNT


def _fail_to_list(monkeypatch, directory):
    """Make listing ``directory`` fail, for every function that pathlib may use."""
    for function in ("listdir", "scandir"):

        def fail(path=".", real=getattr(os, function)):
            if os.fspath(path) == str(directory):
                raise OSError(errno.EIO, "I/O error")
            return real(path)

        monkeypatch.setattr(os, function, fail)


def test_a_directory_that_can_not_be_listed_does_not_read_as_empty(tmp_path, monkeypatch):
    assert _capture(_open(tmp_path)) is None
    budget = DiskBudget(limit_gb=100 * SEGMENT / GIB)
    with monkeypatch.context() as patched:
        _fail_to_list(patched, tmp_path / "segments")
        with pytest.raises(OSError, match="I/O error"):
            budget.check(tmp_path / "segments", SEGMENT)
        with pytest.raises(OSError, match="I/O error"):
            _open(tmp_path, budget, overwrite=True)
    assert _saved(tmp_path) == COUNT


def test_without_a_limit_the_segment_files_are_not_read(tmp_path):
    with patch.object(type(tmp_path), "iterdir", side_effect=AssertionError("listed the files")):
        assert _capture(_open(tmp_path)) is None


def test_a_record_larger_than_a_segment_needs_room_for_all_of_it(tmp_path):
    dataset = _open(tmp_path, DiskBudget(limit_gb=2 * SEGMENT / GIB))
    with pytest.raises(DiskFullError):
        _append(dataset, 0, seq_len=2000)
    dataset.close()
    assert _used(tmp_path) == 0


@pytest.mark.parametrize(
    "budget",
    [DiskBudget(limit_gb=SEGMENT / 2 / GIB), DiskBudget(reserve_gb=4 * SEGMENT / GIB)],
)
def test_an_overwrite_that_can_not_fit_keeps_the_old_dataset(tmp_path, monkeypatch, budget):
    assert _capture(_open(tmp_path)) is None
    files = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: 1)
    with pytest.raises(DiskFullError, match="Not overwriting"):
        _open(tmp_path, budget, overwrite=True)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == files


def test_an_overwrite_may_use_the_space_of_the_old_dataset(tmp_path, monkeypatch):
    assert _capture(_open(tmp_path)) is None
    disk = _Disk(tmp_path, size=_used(tmp_path) + 1)
    monkeypatch.setattr(disk_budget, "free_disk_bytes", disk.free)
    budget = DiskBudget(limit_gb=2 * SEGMENT / GIB)

    # Files that a backup still links to, or that are mostly holes, free too little.
    files = sorted((tmp_path / "segments").iterdir())
    for index, path in enumerate(files):
        os.link(path, tmp_path.parent / f"{tmp_path.name}-backup-{index}")
    (tmp_path / "samples").mkdir()
    with (tmp_path / "samples" / "sparse").open("wb") as stream:
        stream.truncate(SEGMENT)
    with pytest.raises(DiskFullError, match="Not overwriting"):
        _open(tmp_path, budget, overwrite=True)
    assert _saved(tmp_path) == COUNT

    for index in range(len(files)):
        (tmp_path.parent / f"{tmp_path.name}-backup-{index}").unlink()
    dataset = _open(tmp_path, budget, overwrite=True)
    _append(dataset, 0)
    dataset.close()
    assert _saved(tmp_path) == 1


def test_an_overwrite_does_not_count_the_files_of_a_linked_directory(tmp_path, monkeypatch):
    root, other = tmp_path / "data", tmp_path / "other"
    assert _capture(_open(root)) is None
    (root / "segments").rename(other)
    (root / "segments").symlink_to(other)
    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: 1)
    with pytest.raises(DiskFullError, match="Not overwriting"):
        _open(root, DiskBudget(), overwrite=True)
    assert _saved(root) == COUNT


@pytest.mark.parametrize("linked", [False, True])
def test_an_overwrite_needs_room_for_samples_as_large_as_the_old_ones(tmp_path, linked):
    dataset = _open(tmp_path)
    _append(dataset, 0, seq_len=2000)
    dataset.close()
    size = _used(tmp_path)
    assert size > 2 * SEGMENT
    if linked:
        path = next((tmp_path / "segments").iterdir())
        path.rename(tmp_path / "target")
        path.symlink_to(tmp_path / "target")
    with pytest.raises(DiskFullError, match="files deleted: .* the largest old sample's"):
        _open(tmp_path, DiskBudget(limit_gb=2 * SEGMENT / GIB), overwrite=True)
    assert OfflineDataset(tmp_path).count("train") == 1
    # A large file that is no sample does not matter.
    (tmp_path / "checkpoints").mkdir()
    for name in ("checkpoints/model.pt", "segments/copy.dat"):
        (tmp_path / name).write_bytes(bytes(2 * size))
    _open(tmp_path, DiskBudget(limit_gb=size / GIB), overwrite=True).close()
    assert OfflineDataset(tmp_path).count("train") == 0


def test_an_overwrite_of_pt_samples_allows_for_the_padding_of_a_segment(tmp_path):
    dataset = OfflineDataset(tmp_path, create=True, last_hidden_states_prenorm=False, storage="pt")
    _append(dataset, 0, seq_len=2000)
    size = next((tmp_path / "samples").iterdir()).stat().st_size
    with pytest.raises(DiskFullError, match="Not overwriting"):
        _open(tmp_path, DiskBudget(limit_gb=size / GIB), overwrite=True)
    assert OfflineDataset(tmp_path).count("train") == 1


def test_an_overwrite_on_a_disk_without_free_space_is_refused(tmp_path, monkeypatch):
    assert _capture(_open(tmp_path)) is None
    monkeypatch.setattr(disk_budget, "free_disk_bytes", lambda _path: 0)
    with pytest.raises(DiskFullError, match="Not overwriting.*Free some space first"):
        _open(tmp_path, DiskBudget(), overwrite=True)
    assert _saved(tmp_path) == COUNT


@pytest.mark.parametrize("budget", ["reserve", "limit"])
def test_a_refused_file_leaves_the_dataset_usable(tmp_path, monkeypatch, budget):
    """A sharded capture keeps a refused sample for another disk, and saves later ones here."""
    disk = _Disk(tmp_path, size=6 * SEGMENT)
    monkeypatch.setattr(disk_budget, "free_disk_bytes", disk.free)
    if budget == "reserve":
        budget = DiskBudget(reserve_gb=4 * SEGMENT / GIB)
    else:
        budget = DiskBudget(limit_gb=2 * SEGMENT / GIB)
    dataset = _open(tmp_path, budget)
    for index in range(4):
        _append(dataset, index)
    for _ in range(2):  # Asked again, it refuses again, and writes nothing.
        with pytest.raises(NoRoomError):
            _append(dataset, 4)
    assert _used(tmp_path) == 2 * SEGMENT
    assert dataset.ids("train") == {"0", "1", "2", "3"}

    dataset.flush()
    dataset.close()
    assert _saved(tmp_path) == 4


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT])
@pytest.mark.parametrize(
    ("function", "target"),
    [
        ("pwrite", "segment"),
        ("fsync", "segment"),
        ("fsync", "directory"),
        ("pwrite", "journal"),
        ("fsync", "journal"),
    ],
)
def test_a_disk_that_fills_during_a_write_keeps_the_commits(
    tmp_path, monkeypatch, code, function, target
):
    dataset = _open(tmp_path)
    for index in range(2):
        _append(dataset, index)
    dataset.flush()

    journal = (tmp_path / "journal.log").stat().st_ino
    real = getattr(os, function)

    def kind(fd):
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            return "directory"
        return "journal" if info.st_ino == journal else "segment"

    def full(fd, *args):
        if kind(fd) == target:
            if function == "pwrite":
                real(fd, bytes(args[0])[:10], args[1])  # the disk fills part way
            raise OSError(code, os.strerror(code))
        return real(fd, *args)

    monkeypatch.setattr(segment_store.os, function, full)
    with pytest.raises(DiskFullError, match=os.strerror(code)) as error:
        _append(dataset, 2)
        dataset.flush()
    # Part of the sample may be on the disk, so no other disk may take it in its place.
    assert not isinstance(error.value, NoRoomError)
    dataset.close()
    monkeypatch.setattr(segment_store.os, function, real)

    assert _saved(tmp_path) == 2
    assert _capture(_open(tmp_path)) is None
    assert _saved(tmp_path) == COUNT


def test_a_journal_that_can_not_be_cut_back_is_not_reported_as_a_full_disk(tmp_path):
    dataset = _open(tmp_path)
    _append(dataset, 0)
    full = OSError(errno.ENOSPC, "No space left")
    with (
        patch.object(segment_store, "_write_all", side_effect=full),
        patch.object(segment_store.os, "ftruncate", side_effect=full),
        pytest.raises(RuntimeError, match="last 1 samples may be listed") as error,
    ):
        dataset.flush()
    assert not isinstance(error.value, DiskFullError)
    dataset.close()


def test_other_write_errors_are_not_reported_as_a_full_disk(tmp_path):
    dataset = _open(tmp_path)
    error = OSError(errno.EIO, "I/O error")
    with patch.object(segment_store.os, "pwrite", side_effect=error):
        with pytest.raises(OSError, match="I/O error"):
            _append(dataset, 0)
    dataset.close()


@pytest.mark.parametrize("values", [(0, 0), (-1, 0), (None, -1), (None, float("nan"))])
def test_invalid_settings_are_rejected(values):
    with pytest.raises(ValueError, match="inference.offline.disk_"):
        DiskBudget(*values)


def test_a_limit_needs_segment_storage():
    config = OmegaConf.structured(Config)
    config.inference.offline.disk_limit_gb = 100.0
    config.inference.offline.storage_backend = "pt"
    with pytest.raises(ValueError, match="requires inference.offline.storage_backend=segment"):
        _validate_offline_config(config)
    config.inference.offline.storage_backend = "segment"
    _validate_offline_config(config)
