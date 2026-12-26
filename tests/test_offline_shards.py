"""Tests for captures split over the local disks of several nodes."""

import json

import pytest
import torch

from torchspec.offline.dataset import OfflineDataset
from torchspec.offline.shards import (
    ShardIndex,
    check_local_shard,
    load_shard_index,
    open_training_dataset,
    shard_digest,
    write_shard,
    write_shard_index,
)

CAPTURE = {
    "target_model_path": "org/model",
    "aux_hidden_states_layers": [1, 3],
    "store_last_hidden_states": True,
}


def _dataset(root, data_ids, *, storage="pt", capture=CAPTURE, seq_len=3):
    """Write one node's samples; ids that start with "eval" go to the eval split."""
    dataset = OfflineDataset(
        root, create=True, last_hidden_states_prenorm=True, storage=storage, capture=capture
    )
    for data_id in data_ids:
        dataset.append(
            "eval" if data_id.startswith("eval") else "train",
            data_id=data_id,
            tensors={
                "input_ids": torch.arange(seq_len),
                "hidden_states": torch.full((seq_len, 4), float(len(data_id))),
            },
            packed_loss_mask="0,3",
            input_digest=f"digest-{data_id}",
        )
    dataset.flush()
    dataset.close()
    return OfflineDataset(root)


def _sharded(tmp_path, storage="pt"):
    """Two nodes; the first is the driver. Returns their directories."""
    nodes = [tmp_path / "node0", tmp_path / "node1"]
    shards = [
        write_shard(_dataset(nodes[0], ["b", "d", "eval_0"], storage=storage), "shard-00"),
        write_shard(_dataset(nodes[1], ["a", "c"], storage=storage), "shard-01"),
    ]
    write_shard_index(nodes[0], shards, ["a", "b", "c", "d", "eval_0"])
    return nodes


@pytest.mark.parametrize("storage", ["pt", "segment"])
def test_index_keeps_training_order_and_the_shard_of_each_sample(tmp_path, storage):
    nodes = _sharded(tmp_path, storage)

    index = open_training_dataset(nodes[0])
    assert isinstance(index, ShardIndex)
    assert index.metadata == {"last_hidden_states_prenorm": True, "capture": CAPTURE}
    assert [(row["data_id"], row["shard_id"]) for row in index.rows("train")] == [
        ("a", "shard-01"),
        ("b", "shard-00"),
        ("c", "shard-01"),
        ("d", "shard-00"),
    ]
    assert [row["data_id"] for row in index.rows("eval")] == ["eval_0"]
    assert index.rows("train")[0]["input_digest"] == "digest-a"
    for node, shard in zip(nodes, index.shards, strict=True):
        check_local_shard(OfflineDataset(node), shard)


def test_files_match_the_documented_layout(tmp_path):
    node = _sharded(tmp_path)[0]
    shard = json.loads((node / "shard.json").read_text())
    index = json.loads((node / "shards.json").read_text())

    assert shard == {
        "version": 1,
        "shard_id": "shard-00",
        "digest": index["shards"][0]["digest"],
    }
    assert index.keys() == {"version", "last_hidden_states_prenorm", "capture", "shards", "rows"}
    assert index["shards"][0].keys() == {"shard_id", "train", "eval", "digest"}
    assert index["rows"][0] == {
        "split": "train",
        "data_id": "a",
        "seq_len": 3,
        "input_digest": "digest-a",
        "shard_id": "shard-01",
    }


def test_digest_ignores_row_order_and_covers_everything_else(tmp_path):
    dataset = _dataset(tmp_path, ["a", "b"])
    metadata, rows = dataset.metadata, dataset.rows("train")
    digest = shard_digest(metadata, rows)

    assert shard_digest(metadata, rows[::-1]) == digest
    changed = [
        (metadata, rows[:1]),
        (metadata, [{**rows[0], "seq_len": 4}, rows[1]]),
        (metadata, [{**rows[0], "split": "eval"}, rows[1]]),
        (metadata, [{**rows[0], "input_digest": "other"}, rows[1]]),
        ({**metadata, "last_hidden_states_prenorm": False}, rows),
        ({**metadata, "capture": {**CAPTURE, "aux_hidden_states_layers": [1, 4]}}, rows),
    ]
    assert digest not in [shard_digest(*case) for case in changed]


def test_single_dataset_opens_as_before(tmp_path):
    _dataset(tmp_path, ["a"])
    assert load_shard_index(tmp_path) is None
    assert isinstance(open_training_dataset(tmp_path), OfflineDataset)


def test_one_piece_of_a_capture_is_refused(tmp_path):
    with pytest.raises(ValueError, match="holds only shard-01"):
        open_training_dataset(_sharded(tmp_path)[1])


def test_shard_of_another_capture_is_refused(tmp_path):
    expected = load_shard_index(_sharded(tmp_path)[0]).shards[1]
    # Same ids and lengths, but another model.
    other = _dataset(
        tmp_path / "other", ["a", "c"], capture={**CAPTURE, "target_model_path": "org/other"}
    )
    write_shard(other, "shard-01")
    with pytest.raises(ValueError, match="another capture"):
        check_local_shard(other, expected)


def test_shard_that_grew_after_the_capture_is_refused(tmp_path):
    nodes = _sharded(tmp_path)
    grown = _dataset(nodes[1], ["e"])
    with pytest.raises(ValueError, match="changed after"):
        check_local_shard(grown, load_shard_index(nodes[0]).shards[1])


def test_index_is_not_written_for_shards_that_do_not_fit(tmp_path):
    first = write_shard(_dataset(tmp_path / "0", ["a"]), "shard-00")
    same_sample = write_shard(_dataset(tmp_path / "1", ["a"]), "shard-01")
    other_model = write_shard(
        _dataset(tmp_path / "2", ["b"], capture={**CAPTURE, "target_model_path": "org/other"}),
        "shard-01",
    )
    for shards, order, message in [
        ([first, same_sample], ["a"], "Duplicate data_id"),
        ([first, other_model], ["a", "b"], "other settings"),
        ([first], ["a", "b"], "No shard holds 1 samples"),
    ]:
        with pytest.raises(ValueError, match=message):
            write_shard_index(tmp_path / "0", shards, order)
    assert not (tmp_path / "0" / "shards.json").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda index: index.update(version=2), "Unsupported shard index version"),
        (lambda index: index["rows"].pop(), "counts"),
        (lambda index: index["rows"][0].update(shard_id="shard-09"), "unknown shard"),
        (lambda index: index["rows"][0].update(seq_len=9), "Digest"),
        (lambda index: index["shards"].append(index["shards"][0]), "Duplicate shard_id"),
    ],
)
def test_damaged_index_is_refused(tmp_path, change, message):
    path = _sharded(tmp_path)[0] / "shards.json"
    index = json.loads(path.read_text())
    change(index)
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match=message):
        load_shard_index(path.parent)
