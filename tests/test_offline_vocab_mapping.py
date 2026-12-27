"""Which ``vocab_mapping.pt`` training accepts for a capture."""

import json
from argparse import Namespace

import pytest
import torch

from torchspec.config.preflight import validate_offline_dataset_config
from torchspec.offline.dataset import OfflineDataset
from torchspec.offline.shards import ShardIndex
from torchspec.offline.vocab_mapping import load_vocab_mapping, save_vocab_mapping

CAPTURE = {"target_model_path": "org/model", "aux_hidden_states_layers": [1, 2, 3]}
D2T, T2D = torch.arange(3), torch.tensor([True, True, True, False])


def _single(root, storage="pt", capture=None):
    options = {"storage": storage, "capture": capture, "last_hidden_states_prenorm": False}
    dataset = OfflineDataset(root, create=True, **options)
    dataset.close()
    return dataset.metadata.get("id")


def _sharded(root, capture_id="a"):
    root.mkdir(parents=True)
    (root / "shards.json").write_text(json.dumps({"revision": "1"}))
    plan = {"capture_id": capture_id, "revision": "1"}
    (root / "shard_plan.json").write_text(json.dumps(plan))
    # The driver's node can hold a shard, whose dataset has an id of its own.
    _single(root, "segment", CAPTURE)
    return capture_id


def _opened(root):
    """The capture as training has it: a sharded one only as its index."""
    index = root / "shards.json"
    if index.exists():
        return ShardIndex(root, json.loads(index.read_text())["revision"], {}, [], [])
    return OfflineDataset(root)


CAPTURES = {
    "pt": lambda root: _single(root, "pt", CAPTURE),
    "segment": lambda root: _single(root, "segment", CAPTURE),
    "sharded": _sharded,
}


@pytest.mark.parametrize("create", CAPTURES.values(), ids=CAPTURES)
def test_a_mapping_is_only_loaded_for_its_own_capture(tmp_path, create):
    capture_id = create(tmp_path / "capture")
    assert capture_id
    save_vocab_mapping(tmp_path / "capture", D2T, T2D, capture_id)
    d2t, t2d = load_vocab_mapping(_opened(tmp_path / "capture"))
    assert torch.equal(d2t, D2T) and torch.equal(t2d, T2D)

    save_vocab_mapping(tmp_path / "capture", D2T, T2D, "another")
    with pytest.raises(ValueError, match="vocab_mapping.pt belongs to another capture"):
        load_vocab_mapping(_opened(tmp_path / "capture"))


@pytest.mark.parametrize("create", CAPTURES.values(), ids=CAPTURES)
def test_a_mapping_from_before_it_named_a_capture_still_loads(tmp_path, create):
    create(tmp_path / "capture")
    torch.save({"d2t": D2T, "t2d": T2D}, tmp_path / "capture" / "vocab_mapping.pt")
    assert torch.equal(load_vocab_mapping(_opened(tmp_path / "capture"))[0], D2T)


def test_a_dataset_without_an_id_only_loads_a_mapping_without_a_name(tmp_path):
    """An old pt dataset stays without an id when this version adds samples to it."""
    assert _single(tmp_path) is None
    save_vocab_mapping(tmp_path, D2T, T2D, None)
    assert torch.equal(load_vocab_mapping(_opened(tmp_path))[0], D2T)
    save_vocab_mapping(tmp_path, D2T, T2D, "another")
    with pytest.raises(ValueError, match="another capture"):
        load_vocab_mapping(_opened(tmp_path))


def test_a_sharded_capture_without_a_plan_loads_any_mapping(tmp_path):
    """Without its plan, nothing says which capture it is."""
    _sharded(tmp_path / "capture")
    (tmp_path / "capture" / "shard_plan.json").unlink()
    save_vocab_mapping(tmp_path / "capture", D2T, T2D, "a")
    assert torch.equal(load_vocab_mapping(_opened(tmp_path / "capture"))[0], D2T)


def test_an_index_that_is_newer_than_the_plan_does_not_match_an_old_mapping(tmp_path):
    """Both old files are of one capture. Only the revision shows that the index is not."""
    capture_id = _sharded(tmp_path / "capture")
    save_vocab_mapping(tmp_path / "capture", D2T, T2D, capture_id)
    (tmp_path / "capture" / "shards.json").write_text(json.dumps({"revision": "2"}))
    with pytest.raises(ValueError, match="another capture"):
        load_vocab_mapping(_opened(tmp_path / "capture"))


@pytest.mark.parametrize("plan", ["[]", "null", "{"])
def test_a_damaged_plan_names_no_capture(tmp_path, plan):
    """As without a plan. A resume reports the damage."""
    root = tmp_path / "capture"
    capture_id = _sharded(root)
    save_vocab_mapping(root, D2T, T2D, capture_id)
    (root / "shard_plan.json").write_text(plan)
    assert torch.equal(load_vocab_mapping(_opened(root))[0], D2T)


def test_a_missing_mapping_is_refused(tmp_path):
    _single(tmp_path)
    with pytest.raises(FileNotFoundError, match="vocabulary mapping"):
        load_vocab_mapping(_opened(tmp_path))


def test_a_foreign_mapping_is_refused_before_training_starts(tmp_path):
    args = Namespace(inference_engine_type="offline", offline_data_path=str(tmp_path), **CAPTURE)
    draft = Namespace(vocab_size=4, draft_vocab_size=3, target_layer_ids=[1, 2, 3])
    save_vocab_mapping(tmp_path, D2T, T2D, _single(tmp_path, "pt", CAPTURE))
    validate_offline_dataset_config(args, draft)
    save_vocab_mapping(tmp_path, D2T, T2D, "another")
    with pytest.raises(ValueError, match="another capture"):
        validate_offline_dataset_config(args, draft)
