"""The tokenization cache key covers the files of a directory dataset.

A directory used to be keyed by its path alone, so changing its files kept
loading the old tokenized samples. A single file's key is unchanged, so
existing caches still hit.
"""

from __future__ import annotations

import hashlib
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import torchspec.data.dataset as dataset_module


class _CachePath(Exception):
    """load_conversation_dataset reached its cache lookup; carries the path."""


def _cache_path(tmp_path, data_path):
    """The tokenization cache file load_conversation_dataset would read for ``data_path``."""
    args = SimpleNamespace(
        target_model_path="target",
        chat_template="qwen",
        train_data_path=str(data_path),
        prompt_key="conversations",
        max_seq_length=64,
        num_proc=1,
        cache_dir=str(tmp_path / "cache"),
        rendering_backend="huggingface",  # the legacy template path; no native SMG binding
    )
    real_exists = os.path.exists

    def exists(path):
        if str(path).endswith(".pt") and "tokenized_dataset" in str(path):
            raise _CachePath(str(path))
        return real_exists(path)

    with patch.object(dataset_module.os.path, "exists", exists), pytest.raises(_CachePath) as got:
        dataset_module.load_conversation_dataset(args)
    return str(got.value)


def _row(text):
    return json.dumps({"conversations": [{"role": "user", "content": text}]}) + "\n"


def test_changed_file_in_a_directory_changes_the_key(tmp_path):
    data = tmp_path / "data"
    (data / "part").mkdir(parents=True)
    (data / "a.jsonl").write_text(_row("one"))
    (data / "part" / "b.jsonl").write_text(_row("two"))
    before = _cache_path(tmp_path, data)
    assert _cache_path(tmp_path, data) == before  # stable while nothing changes
    (data / "part" / "b.jsonl").write_text(_row("two, longer"))
    assert _cache_path(tmp_path, data) != before


def test_added_file_in_a_directory_changes_the_key(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.jsonl").write_text(_row("one"))
    before = _cache_path(tmp_path, data)
    (data / "c.jsonl").write_text(_row("three"))
    assert _cache_path(tmp_path, data) != before


def test_a_single_file_keeps_its_key(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text(_row("one"))
    st = os.stat(source)
    # The key as computed before this change, written out here.
    params = (
        f"train.jsonl-{source}-{st.st_size}-{st.st_mtime}-target-64-template=qwen"
        "-renderer=None-renderer-version=None-ltlo=False-defer=False-decode=False-mlt=0"
    )
    key = hashlib.md5(params.encode()).hexdigest()
    expected = os.path.join(str(tmp_path / "cache"), "tokenized_dataset", f"{key}.pt")
    assert _cache_path(tmp_path, source) == expected
