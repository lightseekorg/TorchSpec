"""Tests for the segment storage backend of offline datasets."""

import concurrent.futures
import errno
import json
import os
import subprocess
import sys
import textwrap
import threading
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from omegaconf import OmegaConf

from torchspec.config.train_config import Config, _validate_offline_config
from torchspec.offline import segment_store
from torchspec.offline.dataset import OfflineDataset
from torchspec.offline.disk_budget import DiskFullError
from torchspec.offline.segment_format import (
    FRAME_HEADER,
    FRAME_MARKER,
    SegmentFormatError,
    encode_frame,
    encode_record,
    record_extent,
    scan_journal,
)


def _tensors(index, seq_len=5):
    generator = torch.Generator().manual_seed(index)
    return {
        "input_ids": torch.arange(index, index + seq_len).unsqueeze(0),
        "hidden_states": torch.randn(1, seq_len, 6, generator=generator).to(torch.bfloat16),
        "last_hidden_states": torch.randn(1, seq_len, 2, generator=generator).to(torch.bfloat16),
    }


def _create(root, **kwargs):
    return OfflineDataset(
        root, create=True, last_hidden_states_prenorm=False, **{"storage": "segment", **kwargs}
    )


def _append(dataset, index, split="train", **kwargs):
    return dataset.append(
        split,
        data_id=f"{split}-{index}",
        tensors=_tensors(index, **kwargs),
        packed_loss_mask="2,3",
        metadata={"index": index},
    )


def _write(root, indices):
    dataset = _create(root)
    for index in indices:
        _append(dataset, index)
    dataset.close()


def _wait_for_commit(dataset):
    """Wait for the commit in the background, without starting one."""
    dataset._segments._finish_commit()


def _assert_samples(root, indices):
    """The dataset holds exactly these train samples, in order and bit for bit."""
    dataset = OfflineDataset(root)
    assert [row["data_id"] for row in dataset.rows("train")] == [f"train-{i}" for i in indices]
    for index in indices:
        record = dataset.load(f"train-{index}")
        for name, expected in _tensors(index).items():
            assert record[name].dtype == expected.dtype
            assert torch.equal(record[name], expected)


def _segments(root):
    return sorted((root / "segments").iterdir())


def _flip(path, offset):
    data = bytearray(path.read_bytes())
    data[offset] ^= 1
    path.write_bytes(data)


def test_segment_records_equal_pt_records(tmp_path):
    datasets = {}
    for storage in ("pt", "segment"):
        writer = _create(tmp_path / storage, storage=storage)
        for index, split, seq_len in ((0, "train", 5), (1, "train", 1), (2, "eval", 33)):
            _append(writer, index, split, seq_len=seq_len)
        tensors = _tensors(3) | {"last_hidden_states": None}
        writer.append("train", data_id="no-last", tensors=tensors, packed_loss_mask=None)
        writer.close()
        datasets[storage] = OfflineDataset(tmp_path / storage)

    for split in ("train", "eval"):
        pt_rows, rows = (datasets[storage].rows(split) for storage in ("pt", "segment"))
        assert [(r["data_id"], r["seq_len"]) for r in rows] == [
            (r["data_id"], r["seq_len"]) for r in pt_rows
        ]
        for pt_row, row in zip(pt_rows, rows):
            expected, record = datasets["pt"].load(pt_row), datasets["segment"].load(row)
            assert record.keys() == expected.keys()
            for name, value in expected.items():
                if isinstance(value, torch.Tensor):
                    assert record[name].dtype == value.dtype
                    assert torch.equal(record[name], value)
                else:
                    assert record[name] == value


def test_the_layout_of_pt_is_unchanged(tmp_path):
    dataset = _create(tmp_path, storage="pt")
    _append(dataset, 0)

    assert json.loads((tmp_path / "dataset.json").read_text()) == {
        "version": 1,
        "last_hidden_states_prenorm": False,
    }
    assert {path.name for path in tmp_path.iterdir()} == {
        "dataset.json",
        "manifest.jsonl",
        "samples",
    }


@pytest.mark.parametrize(
    ("written", "verified", "region", "detected"),
    [
        (True, True, "header", True),
        (True, True, "descriptor", True),
        (True, True, "tensors", True),
        (False, False, "header", True),
        (False, False, "descriptor", True),
        # Tensor bytes are hashed only on request, for speed.
        (False, False, "tensors", False),
        (True, False, "descriptor", True),
        (True, False, "tensors", False),
    ],
)
def test_load_detects_a_damaged_record(tmp_path, written, verified, region, detected):
    writer = _create(tmp_path, checksum=written)
    for index in range(3):
        _append(writer, index)
    writer.close()
    dataset = OfflineDataset(tmp_path, checksum=verified)
    row = dataset.rows("train")[1]
    position = {"header": 34, "descriptor": 70, "tensors": row["length"] - 1}[region]
    _flip(tmp_path / "segments" / row["segment"], row["offset"] + position)

    if detected:
        with pytest.raises(SegmentFormatError, match="train-1"):
            dataset.load(row)
    else:
        dataset.load(row)
    dataset.load("train-0")
    dataset.load("train-2")


def test_checksums_are_off_unless_requested(tmp_path):
    _write(tmp_path / "plain", range(1))
    assert json.loads((tmp_path / "plain" / "dataset.json").read_text())["segment"]["checksum"] == (
        "none"
    )
    with pytest.raises(ValueError, match="captured without checksums"):
        OfflineDataset(tmp_path / "plain", checksum=True)

    _create(tmp_path / "pt", storage="pt")
    with pytest.raises(ValueError, match="has no checksums"):
        OfflineDataset(tmp_path / "pt", checksum=True)
    with pytest.raises(ValueError, match="requires"):
        _create(tmp_path / "new-pt", storage="pt", checksum=True)


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_preflight_rejects_verifying_a_dataset_without_checksums(tmp_path, storage):
    from torchspec.config.preflight import validate_offline_dataset_config

    _create(tmp_path, storage=storage).close()
    args = Namespace(
        inference_engine_type="offline", offline_data_path=str(tmp_path), offline_checksum=True
    )

    with pytest.raises(ValueError, match="inference.offline.checksum"):
        validate_offline_dataset_config(args)


def test_an_invalid_overwrite_keeps_the_existing_dataset(tmp_path):
    _write(tmp_path, range(2))

    with pytest.raises(ValueError, match="requires"):
        _create(tmp_path, storage="pt", checksum=True, overwrite=True)

    _assert_samples(tmp_path, range(2))


def test_read_into_returns_views_of_the_callers_buffer(tmp_path):
    _write(tmp_path, range(2))
    dataset = OfflineDataset(tmp_path)
    row = dataset.rows("train")[1]
    buffer = torch.empty(dataset.direct_read_size(row), dtype=torch.uint8)

    record = dataset.read_into(row, buffer)

    start, end = buffer.data_ptr(), buffer.data_ptr() + buffer.numel()
    for name, expected in _tensors(1).items():
        assert torch.equal(record[name], expected)
        assert start <= record[name].data_ptr() < end


def test_load_reports_an_unreadable_segment_as_damage(tmp_path):
    _write(tmp_path, range(1))
    dataset = OfflineDataset(tmp_path)
    _segments(tmp_path)[0].unlink()

    with pytest.raises(SegmentFormatError, match="train-0"):
        dataset.load("train-0")


def test_load_rejects_a_record_of_another_sample(tmp_path):
    _write(tmp_path, range(2))
    dataset = OfflineDataset(tmp_path)
    first, second = dataset.rows("train")

    with pytest.raises(SegmentFormatError, match="another sample"):
        dataset.load({**second, "data_id": first["data_id"]})


@pytest.mark.parametrize("damage", ["missing", "truncated"])
def test_open_rejects_lost_segment_data(tmp_path, damage):
    _write(tmp_path, range(2))
    (segment,) = _segments(tmp_path)
    if damage == "missing":
        segment.unlink()
    else:
        os.truncate(segment, OfflineDataset(tmp_path).rows("train")[1]["offset"] + 10)

    with pytest.raises((FileNotFoundError, SegmentFormatError), match="segment"):
        OfflineDataset(tmp_path)


def test_a_journal_cut_anywhere_keeps_the_commits_before_the_cut(tmp_path):
    dataset = _create(tmp_path)
    ends = [0]
    for index in range(3):
        _append(dataset, index)
        dataset.flush()
        ends.append((tmp_path / "journal.log").stat().st_size)
    dataset.close()
    journal = (tmp_path / "journal.log").read_bytes()

    for cut in range(len(journal) + 1):
        (tmp_path / "journal.log").write_bytes(journal[:cut])
        assert OfflineDataset(tmp_path).count("train") == sum(end <= cut for end in ends[1:])


def test_capture_continues_after_a_torn_commit(tmp_path):
    _write(tmp_path, range(2))
    committed = _segments(tmp_path)[0].read_bytes()
    _write(tmp_path, range(2, 6))
    journal = tmp_path / "journal.log"
    os.truncate(journal, journal.stat().st_size - 5)

    _write(tmp_path, [2])

    _assert_samples(tmp_path, range(3))
    data = journal.read_bytes()
    assert scan_journal(data)[1] == len(data)
    assert _segments(tmp_path)[0].read_bytes() == committed


def test_open_rejects_damage_before_the_last_commit(tmp_path):
    dataset = _create(tmp_path)
    for index in range(2):
        _append(dataset, index)
        dataset.flush()
    dataset.close()
    _flip(tmp_path / "journal.log", 40)

    with pytest.raises(SegmentFormatError, match="complete commit follows"):
        OfflineDataset(tmp_path)


@pytest.mark.parametrize("commits", [1, 3])
def test_damage_anywhere_in_the_last_commit_is_not_taken_for_an_unfinished_one(tmp_path, commits):
    ends = [0]
    for index in range(commits):
        _write(tmp_path, [index])
        ends.append((tmp_path / "journal.log").stat().st_size)
    journal = bytearray((tmp_path / "journal.log").read_bytes())

    for position in range(ends[-2], len(journal)):
        journal[position] ^= 1
        with pytest.raises(SegmentFormatError, match="damaged"):
            scan_journal(bytes(journal))
        journal[position] ^= 1
    assert len(scan_journal(bytes(journal))[0]) == commits


def test_a_killed_capture_keeps_its_commits_and_resumes(tmp_path):
    script = f"""
        import os, sys
        from pathlib import Path
        sys.path.insert(0, {str(Path(__file__).parent)!r})
        from test_offline_segment import _append, _create
        dataset = _create(Path({str(tmp_path)!r}))
        for index in range(5):
            _append(dataset, index)
            if index == 2:
                dataset.flush()
        os._exit(9)
    """
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(script)], capture_output=True)
    assert result.returncode == 9, result.stderr.decode()

    _assert_samples(tmp_path, range(3))
    dataset = _create(tmp_path)
    assert [_append(dataset, index) for index in range(6)] == [False] * 3 + [True] * 3
    dataset.close()
    _assert_samples(tmp_path, range(6))


def test_the_record_is_synced_before_the_journal_names_it(tmp_path):
    dataset = _create(tmp_path)
    _append(dataset, 0)
    synced = []

    def record_sync(fd):
        inode = os.fstat(fd).st_ino
        name = "segment" if inode == _segments(tmp_path)[0].stat().st_ino else "journal"
        synced.append((name, (tmp_path / "journal.log").stat().st_size > 0))

    with patch.object(segment_store.os, "fsync", side_effect=record_sync):
        dataset.flush()

    assert synced == [("segment", False), ("journal", True)]


def test_commits_happen_in_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(segment_store, "COMMIT_RECORDS", 2)
    dataset = _create(tmp_path)
    durable = []
    for index in range(5):
        _append(dataset, index)
        _wait_for_commit(dataset)
        durable.append(OfflineDataset(tmp_path).count("train"))
    assert durable == [0, 2, 2, 4, 4]

    monkeypatch.setattr(segment_store, "COMMIT_BYTES", 1)
    _append(dataset, 5)
    _wait_for_commit(dataset)
    assert OfflineDataset(tmp_path).count("train") == 6


@pytest.fixture
def slow_sync(monkeypatch):
    """Commits of one sample each, whose sync waits for ``release``. ``error`` makes it fail."""
    monkeypatch.setattr(segment_store, "COMMIT_RECORDS", 1)
    state = SimpleNamespace(release=threading.Event(), started=threading.Event(), error=None)
    real = os.fsync

    def fsync(fd):
        if threading.current_thread().name.startswith("segment-commit"):
            state.started.set()
            assert state.release.wait(10)
            if state.error is not None:
                raise state.error
        real(fd)

    monkeypatch.setattr(segment_store.os, "fsync", fsync)
    yield state
    state.release.set()


def test_the_next_sample_is_written_while_a_commit_syncs(tmp_path, slow_sync):
    dataset = _create(tmp_path)
    _append(dataset, 0)
    assert slow_sync.started.wait(10)
    with patch.object(segment_store, "COMMIT_RECORDS", 16):
        _append(dataset, 1)  # Does not wait for the sync.
    # A capture killed here would infer both again.
    assert OfflineDataset(tmp_path).count("train") == 0

    slow_sync.release.set()
    _wait_for_commit(dataset)
    _assert_samples(tmp_path, [0])  # The sync may cover the other one, but nothing lists it yet.
    dataset.close()
    _assert_samples(tmp_path, [0, 1])


def test_only_one_commit_runs_at_a_time(tmp_path, slow_sync):
    dataset = _create(tmp_path)
    _append(dataset, 0)
    assert slow_sync.started.wait(10)
    writer = threading.Thread(target=_append, args=(dataset, 1))
    writer.start()
    writer.join(0.2)
    assert writer.is_alive()

    slow_sync.release.set()
    writer.join(10)
    assert not writer.is_alive()
    dataset.close()
    _assert_samples(tmp_path, [0, 1])


@pytest.mark.parametrize("then", ["append", "flush", "close"])
def test_a_failed_commit_in_the_background_is_reported(tmp_path, slow_sync, then):
    dataset = _create(tmp_path)
    slow_sync.error = OSError(errno.EIO, "I/O error")
    _append(dataset, 0)
    slow_sync.release.set()
    concurrent.futures.wait([dataset._segments._running])
    # The next call reports it, not only the next commit.
    with (
        patch.object(segment_store, "COMMIT_RECORDS", 16),
        pytest.raises(OSError, match="I/O error"),
    ):
        _append(dataset, 1) if then == "append" else getattr(dataset, then)()

    if then != "close":
        for call in (lambda: _append(dataset, 1), dataset.flush):
            with pytest.raises(RuntimeError, match="reopen"):
                call()
        dataset.close()  # Reported already.
    slow_sync.error = None
    assert OfflineDataset(tmp_path).count("train") == 0
    _write(tmp_path, [0])  # Neither the lock nor the unfinished sample is left.
    _assert_samples(tmp_path, [0])


def test_a_failed_write_keeps_the_commit_that_still_runs(tmp_path, slow_sync):
    dataset = _create(tmp_path)
    _append(dataset, 0)
    assert slow_sync.started.wait(10)
    with patch.object(segment_store.os, "pwrite", side_effect=OSError(errno.EIO, "I/O error")):
        with pytest.raises(OSError, match="I/O error"):
            _append(dataset, 1)
    slow_sync.release.set()
    dataset.close()
    _assert_samples(tmp_path, [0])


def test_a_full_disk_is_reported_after_the_running_commit(tmp_path, slow_sync):
    layout = segment_store.segment_layout(checksum=False) | {"segment_bytes": 4096}
    with patch("torchspec.offline.dataset.segment_layout", return_value=layout):
        dataset = _create(tmp_path)
    _append(dataset, 0)
    assert slow_sync.started.wait(10)
    threading.Timer(0.2, slow_sync.release.set).start()
    with patch.object(dataset._segments, "check_disk", side_effect=DiskFullError("full")):
        with pytest.raises(DiskFullError):
            _append(dataset, 1)
    _assert_samples(tmp_path, [0])  # Before the writer closes.
    dataset.close()


def test_a_commit_thread_that_cannot_start_is_not_a_saved_batch(tmp_path):
    dataset = _create(tmp_path)
    _append(dataset, 0)
    with patch.object(threading.Thread, "start", side_effect=RuntimeError("can't start")):
        with pytest.raises(RuntimeError, match="can't start"):
            dataset.flush()
    with pytest.raises(RuntimeError, match="reopen"):
        dataset.flush()
    dataset.close()
    assert OfflineDataset(tmp_path).count("train") == 0
    _write(tmp_path, [0])


def test_a_new_segment_does_not_wait_for_the_last_commit_of_the_old_one(tmp_path, slow_sync):
    layout = segment_store.segment_layout(checksum=False) | {"segment_bytes": 4096}
    with patch("torchspec.offline.dataset.segment_layout", return_value=layout):
        dataset = _create(tmp_path)
    _append(dataset, 0)
    assert slow_sync.started.wait(10)
    with patch.object(segment_store, "COMMIT_RECORDS", 16):
        _append(dataset, 1)
    assert len(_segments(tmp_path)) == 2
    slow_sync.release.set()
    dataset.close()
    _assert_samples(tmp_path, [0, 1])


def test_records_roll_to_new_segments(tmp_path):
    layout = segment_store.segment_layout(checksum=False) | {"segment_bytes": 8192}
    with patch("torchspec.offline.dataset.segment_layout", return_value=layout):
        dataset = _create(tmp_path)
    for index, seq_len in enumerate((5, 5, 5, 2000, 5)):
        _append(dataset, index, seq_len=seq_len)
    dataset.close()

    rows = OfflineDataset(tmp_path).rows("train")
    assert [(row["segment"], row["offset"]) for row in rows] == [
        ("seg-000000.dat", 0),
        ("seg-000000.dat", 4096),
        ("seg-000001.dat", 0),
        ("seg-000002.dat", 0),
        ("seg-000003.dat", 0),
    ]
    assert torch.equal(
        OfflineDataset(tmp_path).load(rows[3])["hidden_states"],
        _tensors(3, seq_len=2000)["hidden_states"],
    )


def test_a_failed_write_stops_the_writer_and_keeps_earlier_commits(tmp_path):
    dataset = _create(tmp_path)
    _append(dataset, 0)
    dataset.flush()
    with patch.object(segment_store.os, "pwrite", side_effect=OSError(28, "No space left")):
        with pytest.raises(DiskFullError, match="No space left"):
            _append(dataset, 1)

    with pytest.raises(RuntimeError, match="reopen"):
        _append(dataset, 2)
    dataset.close()
    _write(tmp_path, [1])
    _assert_samples(tmp_path, range(2))


def test_only_one_writer_at_a_time(tmp_path):
    first, second = _create(tmp_path), OfflineDataset(tmp_path)
    _append(first, 0)
    with pytest.raises(RuntimeError, match="Another process is writing"):
        _append(second, 1)

    first.close()
    with pytest.raises(RuntimeError, match="changed after it was opened"):
        _append(second, 1)


def test_without_file_locks_a_second_writer_fails_instead_of_losing_samples(tmp_path, monkeypatch):
    def no_locks(*_args):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(segment_store.fcntl, "flock", no_locks)
    first, second = _create(tmp_path), _create(tmp_path)
    _append(first, 0)
    _append(second, 1)
    second.close()

    with pytest.raises(RuntimeError, match="Another process changed"):
        first.close()
    _assert_samples(tmp_path, [1])


def test_overwrite_refuses_a_dataset_that_is_being_written(tmp_path):
    writer = _create(tmp_path)
    _append(writer, 0)

    with pytest.raises(RuntimeError, match="Another process is writing"):
        _create(tmp_path, overwrite=True)
    _append(writer, 1)
    writer.close()
    _assert_samples(tmp_path, range(2))

    _create(tmp_path, overwrite=True)
    _assert_samples(tmp_path, [])


def test_without_file_locks_an_overwritten_writer_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(
        segment_store.fcntl, "flock", MagicMock(side_effect=OSError(errno.ENOSYS, "no locks"))
    )
    writer = _create(tmp_path)
    _append(writer, 0)
    _create(tmp_path, overwrite=True)

    with pytest.raises(RuntimeError, match="Another process changed"):
        writer.close()


@pytest.mark.parametrize("lost", ["all", "first page", "last page"])
def test_a_commit_whose_data_a_host_crash_lost_is_unfinished(lost):
    """Some filesystems keep a file's new size after a crash but leave zeros for its data."""
    entries = [{"data_id": f"sample-{index}"} for index in range(200)]
    journal = encode_frame(0, entries[:1])
    frame = encode_frame(1, entries)
    data = bytearray(journal + frame)
    assert len(data) > 4096
    start, end = {
        "all": (len(journal), len(data)),
        "first page": (len(journal), 4096),
        "last page": (4096, len(data)),
    }[lost]
    data[start:end] = bytes(end - start)

    commits, committed = scan_journal(bytes(data))

    assert commits == [entries[:1]]
    assert committed == len(journal)


@pytest.mark.parametrize("first_size", range(1, 60, 7))
@pytest.mark.parametrize("damage", ["flip", "length", "zeros", "lost commit"])
def test_lost_data_in_the_last_commit_does_not_hide_damage_before_it(first_size, damage):
    entries = [{"data_id": f"sample-{index}"} for index in range(200)]
    frames = [encode_frame(0, entries[:first_size]), *(encode_frame(i, entries) for i in (1, 2))]
    data = bytearray(b"".join(frames))
    start, last = len(frames[0]), len(frames[0]) + len(frames[1])
    if damage in ("flip", "length"):
        data[start + (100 if damage == "flip" else 16)] ^= 1
        data[last:] = bytes(len(data) - last)
    elif damage == "lost commit":
        data[start:last] = bytes(last - start)
        data[last + 100] ^= 1
    else:
        data[4096:] = bytes(len(data) - 4096)

    with pytest.raises(SegmentFormatError, match="damaged"):
        scan_journal(bytes(data))


def test_overwrite_keeps_the_journal_file_so_its_lock_stays_valid(tmp_path):
    _write(tmp_path, range(1))
    journal = tmp_path / "journal.log"
    inode = journal.stat().st_ino

    segment_store.clear_dataset(tmp_path)

    assert [path.name for path in tmp_path.iterdir()] == ["journal.log"]
    assert (journal.stat().st_ino, journal.stat().st_size) == (inode, 0)


def test_an_overwrite_deletes_the_files_named_last_after_all_others(tmp_path, monkeypatch):
    for name in ("a", "shard_plan.json", "z"):
        (tmp_path / name).write_text(name)
    (tmp_path / "part").mkdir()
    old = segment_store.OldDataset(tmp_path)
    deleted, unlink = [], Path.unlink

    def unlink_(path, *args, **kwargs):
        deleted.append(path.name)
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink_)
    old.check()
    old.clear(last=("shard_plan.json",))
    old.close()
    assert {"a", "z"} <= set(deleted) and deleted[-1] == "shard_plan.json"
    assert deleted.count("shard_plan.json") == 1
    assert [path.name for path in tmp_path.iterdir()] in ([], ["journal.log"])


@pytest.mark.parametrize("link", [os.symlink, os.link])
def test_overwrite_never_empties_a_linked_journal(tmp_path, link):
    """A hard-linked copy of a dataset shares its journal."""
    _write(tmp_path / "data", range(1))
    journal, other = tmp_path / "data" / "journal.log", tmp_path / "other"
    journal.rename(other)
    link(other, journal)
    content = other.read_bytes()

    with pytest.raises(RuntimeError, match="link"):
        _create(tmp_path / "data", overwrite=True)

    assert other.read_bytes() == content
    assert (tmp_path / "data" / "dataset.json").exists()


def test_a_writer_rejects_an_empty_dataset_replaced_since_it_was_opened(tmp_path):
    _create(tmp_path).close()
    stale = OfflineDataset(tmp_path)
    other = {"create": True, "storage": "segment", "last_hidden_states_prenorm": True}
    OfflineDataset(tmp_path, overwrite=True, **other).close()

    for _ in range(2):  # the rejected attempt must not keep the lock
        with pytest.raises(RuntimeError, match="changed after it was opened"):
            stale.open_writer()
    OfflineDataset(tmp_path, **other).close()


def test_a_writer_rejects_a_journal_replaced_while_it_was_locking(tmp_path, monkeypatch):
    _create(tmp_path).close()
    dataset = OfflineDataset(tmp_path)
    journal = tmp_path / "journal.log"
    real_flock = segment_store.fcntl.flock

    def replace_then_lock(fd, operation):
        journal.unlink()
        journal.touch()
        real_flock(fd, operation)

    monkeypatch.setattr(segment_store.fcntl, "flock", replace_then_lock)
    with pytest.raises(RuntimeError, match="changed after it was opened"):
        dataset.open_writer()


def _journal_with(last_byte=None, size_mod=None):
    """Two commits; the second ends with ``last_byte`` and the size is ``size_mod`` past a page."""
    first = encode_frame(0, [{"data_id": "a"}])
    for salt in range(20000):
        head = encode_frame(1, [{"data_id": "", "salt": f"{salt:05d}"}])
        pad = (size_mod - len(first) - len(head)) % 4096
        frame = encode_frame(1, [{"data_id": "x" * pad, "salt": f"{salt:05d}"}])
        if frame[-1] == last_byte:
            assert (len(first) + len(frame)) % 4096 == size_mod
            return first, frame
    raise AssertionError("no such frame")


def test_a_digest_that_ends_in_zero_is_not_a_lost_page():
    first, frame = _journal_with(last_byte=0, size_mod=1)
    data = bytearray(first + frame)
    data[len(first) + 100] ^= 1

    with pytest.raises(SegmentFormatError, match="damaged"):
        scan_journal(bytes(data))


def test_a_crash_that_lost_only_the_end_of_the_digest_is_unfinished():
    first, frame = _journal_with(last_byte=1, size_mod=1)

    assert scan_journal(first + frame[:-1] + b"\0")[1] == len(first)


def test_zeros_over_two_commits_are_damage_when_the_last_end_marker_survives():
    entries = [{"data_id": f"sample-{index}"} for index in range(400)]
    first, second, third = (encode_frame(i, entries) for i in range(3))
    data = bytearray(first + second + third)
    last = len(first) + len(second)
    data[len(first) : last + 4096] = bytes(len(second) + 4096)

    with pytest.raises(SegmentFormatError, match="damaged"):
        scan_journal(bytes(data))


def test_a_surviving_header_of_a_later_commit_means_damage():
    """The earlier commit and the later one's end marker are zeros; only its header is left."""
    entries = [{"data_id": f"sample-{index}"} for index in range(400)]
    first = encode_frame(0, entries[:1])
    empty = encode_frame(1, [{"data_id": ""}])
    second = encode_frame(1, [{"data_id": "x" * (8192 - len(first) - len(empty))}])
    data = bytearray(first + second + encode_frame(2, entries))
    assert data[8192:8196] == b"TSJB"
    data[len(first) : 8192] = bytes(8192 - len(first))
    data[12288:] = bytes(len(data) - 12288)

    with pytest.raises(SegmentFormatError, match="damaged"):
        scan_journal(bytes(data))


def test_a_lost_page_does_not_excuse_a_header_with_the_wrong_sequence():
    entries = [{"data_id": f"sample-{index}"} for index in range(400)]
    data = bytearray(encode_frame(0, entries[:1]) + encode_frame(5, entries))
    data[4096:] = bytes(len(data) - 4096)

    with pytest.raises(SegmentFormatError, match="damaged"):
        scan_journal(bytes(data))


def test_commit_fails_when_the_journal_was_replaced(tmp_path):
    writer = _create(tmp_path)
    _append(writer, 0)
    (tmp_path / "journal.log").unlink()
    (tmp_path / "journal.log").touch()

    with pytest.raises(RuntimeError, match="Another process changed"):
        writer.close()


@pytest.mark.parametrize("magic", ["TSJB", "TSJC"])
@pytest.mark.parametrize("size", ["full", "partial"])
def test_a_sample_name_before_a_lost_page_is_not_another_frame(magic, size):
    """The zeros of the lost page follow the name, as they would follow a frame's magic."""
    first = encode_frame(0, [{"data_id": "a"}])
    prefix = first + encode_frame(1, [{"data_id": ""}])[: FRAME_HEADER.size]
    padding = 4092 - len(prefix) - len('{"entries":[{"data_id":"')
    data = bytearray(first + encode_frame(1, [{"data_id": "x" * padding + magic + "y" * 9000}]))
    assert data[4092:4096] == magic.encode()
    data[4096:] = bytes(len(data) - 4096)
    if size == "partial":
        del data[9000:]

    assert scan_journal(bytes(data))[1] == len(first)


def test_without_file_locks_a_stale_writer_cannot_add_to_the_replacement(tmp_path, monkeypatch):
    monkeypatch.setattr(
        segment_store.fcntl, "flock", MagicMock(side_effect=OSError(errno.ENOLCK, "no locks"))
    )
    stale = _create(tmp_path)
    OfflineDataset(
        tmp_path, create=True, overwrite=True, storage="segment", last_hidden_states_prenorm=True
    ).close()

    _append(stale, 0)
    with pytest.raises(RuntimeError, match="Another process changed"):
        stale.close()
    _assert_samples(tmp_path, [])


def test_an_end_marker_before_a_lost_page_still_ends_a_frame():
    """Only the end of the first commit's body and the magic of its end marker are left."""
    empty = encode_frame(0, [{"data_id": ""}])
    padding = 8192 - (len(empty) - FRAME_MARKER.size + 4)
    data = bytearray(encode_frame(0, [{"data_id": "x" * padding}]))
    assert data[8188:8192] == b"TSJC"
    data += encode_frame(1, [{"data_id": "y" * 5000}])
    data[:4096] = bytes(4096)
    data[8192:] = bytes(len(data) - 8192)

    with pytest.raises(SegmentFormatError, match="damaged"):
        scan_journal(bytes(data))


def test_commit_fails_when_its_segment_file_was_deleted(tmp_path):
    writer = _create(tmp_path)
    _append(writer, 0)
    (segment,) = (tmp_path / "segments").iterdir()
    segment.unlink()

    with pytest.raises(RuntimeError, match="Another process changed"):
        writer.close()
    _assert_samples(tmp_path, [])


def test_a_damaged_length_that_covers_a_lost_commit_is_damage():
    entries = [{"data_id": f"sample-{index}"} for index in range(20)]
    first, second = encode_frame(0, entries), bytearray(encode_frame(1, entries))
    lost = 8192
    body_len = len(second) - 24 - 44
    second[16:24] = (body_len + lost).to_bytes(8, "big")

    with pytest.raises(SegmentFormatError, match="damaged"):
        scan_journal(first + bytes(second) + bytes(lost))


def test_a_capture_holds_the_lock_before_its_first_sample(tmp_path):
    capture = _create(tmp_path)

    with pytest.raises(RuntimeError, match="Another process is writing"):
        _create(tmp_path, overwrite=True)
    capture.close()
    _create(tmp_path, overwrite=True).close()


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_a_second_new_capture_keeps_the_settings_of_the_first(tmp_path, monkeypatch, storage):
    """Both start on an empty directory, and the first one creates the dataset in between."""
    real_mkdir = Path.mkdir
    first = []

    def mkdir(path, *args, **kwargs):
        real_mkdir(path, *args, **kwargs)
        if not first:
            first.append(None)
            first[0] = _create(tmp_path, storage=storage)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    with pytest.raises(ValueError, match="different hidden-state representation"):
        OfflineDataset(tmp_path, create=True, storage=storage, last_hidden_states_prenorm=True)

    assert json.loads((tmp_path / "dataset.json").read_text()) == first[0].metadata
    first[0].close()


def test_a_writer_rejects_a_replacement_with_the_same_settings(tmp_path):
    """The driver may have skipped samples that only the replaced dataset had."""
    _write(tmp_path, range(1))
    metadata = OfflineDataset(tmp_path).metadata

    _create(tmp_path, overwrite=True).close()

    assert OfflineDataset(tmp_path).metadata != metadata


def test_dataset_settings_are_synced_before_the_journal_exists(tmp_path, monkeypatch):
    synced = []
    real_fsync = os.fsync

    def fsync(fd):
        real_fsync(fd)
        info = os.fstat(fd)
        synced.append((info.st_ino, info.st_size, (tmp_path / "journal.log").exists()))

    monkeypatch.setattr(os, "fsync", fsync)
    _create(tmp_path).close()

    settings = (tmp_path / "dataset.json").stat()
    assert (settings.st_ino, settings.st_size, False) in synced


def test_reopening_a_complete_capture_leaves_the_journal_alone(tmp_path):
    """The eval cache is rebuilt when the journal's modification time changes."""
    _write(tmp_path, range(1))
    journal = tmp_path / "journal.log"
    os.utime(journal, ns=(1, 1))

    _create(tmp_path).close()

    assert journal.stat().st_mtime_ns == 1


def test_overwrite_syncs_the_empty_journal_before_deleting_samples(tmp_path, monkeypatch):
    _write(tmp_path, range(1))
    (segment,) = (tmp_path / "segments").iterdir()
    synced = []
    real_fsync = os.fsync

    def fsync(fd):
        real_fsync(fd)
        synced.append((os.fstat(fd).st_ino, os.fstat(fd).st_size, segment.exists()))

    monkeypatch.setattr(os, "fsync", fsync)
    segment_store.clear_dataset(tmp_path)

    assert ((tmp_path / "journal.log").stat().st_ino, 0, True) in synced


def test_storage_backend_must_match_an_existing_dataset(tmp_path):
    _write(tmp_path, range(1))

    with pytest.raises(ValueError, match="storage_backend=segment"):
        _create(tmp_path, storage="pt")
    assert _create(tmp_path, storage="pt", overwrite=True).count("train") == 0


def test_the_default_storage_does_not_mix_with_an_old_pt_capture(tmp_path):
    old = _create(tmp_path, storage="pt")
    _append(old, 0)
    old.close()
    files = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    default = OmegaConf.structured(Config).inference.offline.storage_backend
    with pytest.raises(ValueError, match="storage_backend=pt to add to it"):
        _create(tmp_path, storage=default)
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == files
    assert OfflineDataset(tmp_path).count("train") == 1


def test_config_rejects_an_unknown_storage_backend():
    config = OmegaConf.structured(Config)
    assert config.inference.offline.storage_backend == "segment"
    _validate_offline_config(config)

    config.inference.offline.storage_backend = "zip"
    with pytest.raises(ValueError, match="storage_backend"):
        _validate_offline_config(config)


def test_skip_saved_leaves_only_samples_without_a_record():
    from torchspec.controller.training_controller import AsyncTrainingController

    args = Namespace(per_dp_rank_batch_size=1, inference_engine_type="sgl")
    # Another test module may have replaced ray.remote before this class was imported.
    metadata = getattr(AsyncTrainingController, "__ray_metadata__", None)
    controller_class = metadata.modified_class if metadata else AsyncTrainingController
    with patch("torchspec.controller.training_controller.Queue", side_effect=lambda: MagicMock()):
        controller = controller_class(args, dp_size=1)
    controller._stored_dataset = [{"data_id": name} for name in "abc"]
    controller._stored_eval_dataset = [{"data_id": name} for name in "ab"]

    # Captures save eval samples under an "eval_" id, so "a" there names a train sample.
    assert controller.skip_saved({"train": {"b"}, "eval": {"eval_a"}}) == (2, 1)
    assert [sample["data_id"] for sample in controller._stored_dataset] == ["a", "c"]
    assert [sample["data_id"] for sample in controller._stored_eval_dataset] == ["b"]


def test_the_size_of_a_record_includes_its_metadata():
    record = {
        "data_id": "a",
        "split": "train",
        "tensors": {"input_ids": torch.arange(5), "hidden_states": torch.zeros(5, 7)},
        "packed_loss_mask": "1,4",
        "metadata": {"text": "x" * (2 << 20)},
        "alignment": 64,  # Small, so that no part can hide in the padding.
    }
    encoded = encode_record(**record, checksum="none")
    assert record_extent(**record) == sum(memoryview(chunk).nbytes for chunk in encoded.chunks)
    assert record_extent(**record) > 2 << 20
