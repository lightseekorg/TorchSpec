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

"""CPU-only regression tests and recipe positive controls for training preflight (#227)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file

from torchspec.config.preflight import (
    _check_captured_last_hidden_states,
    _check_captured_loss_masks,
    resolve_and_validate_config,
    validate_and_configure_dflash,
    validate_local_paths,
)
from torchspec.config.preflight import main as preflight_main
from torchspec.controller import loop
from torchspec.data import dataset
from torchspec.data.utils import DataCollatorWithPadding
from torchspec.models.dflash import DFlashModel
from torchspec.models.draft.deepseek_v41 import DeepseekV41DraftConfig
from torchspec.models.draft.dflash import DFlashConfig, DFlashDraftModel
from torchspec.models.draft.dspark import DSparkConfig, DSparkDraftModel
from torchspec.models.dspark import DSparkModel
from torchspec.offline.dataset import OfflineDataset
from torchspec.offline.shards import ShardIndex, write_shard, write_shard_index
from torchspec.train_entry import parse_config
from torchspec.training import checkpoint
from torchspec.training.data_fetcher import MooncakeDataset
from torchspec.training.lr_scheduler import LRSchedulerWithWarmup, resolve_wsd_decay_params

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "examples" / "data" / "sample_conversations.jsonl"

# Existing training recipes in configs/ with placeholder `???` values that must
# be supplied by operators at launch time.
_PLACEHOLDER_RECIPE_OVERRIDES: dict[str, list[str]] = {
    "configs/sglang_kimi_k25_3node.yaml": [
        "dataset.train_data_path=examples/data/sample_conversations.jsonl",
    ],
    "configs/vllm_kimi_k3_dflash2_mla_swa_gb300.yaml": [
        "model.target_model_path=moonshotai/Kimi-K3",
        "dataset.train_data_path=examples/data/sample_conversations.jsonl",
        "dataset.eval_data_path=null",
        "training.training_node_ips=[10.0.0.1,10.0.0.2]",
        "inference.inference_node_ips=[10.0.0.3,10.0.0.4,10.0.0.5,10.0.0.6]",
        "mooncake.device_name=mlx5_0",
        "logging.wandb_project=preflight-test",
        "logging.wandb_team=preflight-team",
    ],
    "configs/vllm_kimi_k3_dspark_stage1.yaml": [
        "model.target_model_path=moonshotai/Kimi-K3",
        "dataset.train_data_path=examples/data/sample_conversations.jsonl",
        "dataset.eval_data_path=null",
    ],
    "configs/vllm_kimi_k3_eagle3.yaml": [
        "model.target_model_path=moonshotai/Kimi-K3",
        "model.initial_draft_model_path=null",
        "dataset.train_data_path=examples/data/sample_conversations.jsonl",
        "dataset.eval_data_path=null",
    ],
}

# Recipes that name a data file which is not in the repo.
_MISSING_DATA_RECIPE_OVERRIDES = {
    "configs/dflash_qwen3_8b_repro.yaml": [f"dataset.train_data_path={SAMPLES}"],
}

# Non-runnable template or broken-reference configs excluded from direct positive control.
_EXCLUDED_CONFIGS = {
    "configs/default.yaml",  # bare defaults template (all core paths are ???)
    "configs/tokenspeed_qwen3_8b.yaml",  # offline materialization config for offline.generate
    "configs/sglang_qwen36_35b_dflash.yaml",  # references a draft JSON not checked into the repo
}


def _training_recipes() -> list[str]:
    recipes = []
    for path in sorted((ROOT / "configs").rglob("*.yaml")):
        rel = path.relative_to(ROOT).as_posix()
        if rel not in _EXCLUDED_CONFIGS:
            recipes.append(rel)
    return recipes


def _make_dcp_checkpoint(
    root: Path,
    *,
    step: int = 10,
    with_model: bool = True,
    with_optimizer: bool = True,
    with_lr_scheduler: bool = True,
    with_rng: bool = True,
) -> Path:
    iter_dir = root / f"iter_{step:07d}"
    iter_dir.mkdir(parents=True, exist_ok=True)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    for component, enabled, key, state in (
        ("model", with_model, "model_state", checkpoint.ModelState(model)),
        ("optimizer", with_optimizer, "optim_state", checkpoint.OptimizerState(model, optimizer)),
        (
            "lr_scheduler",
            with_lr_scheduler,
            "lr_scheduler_state",
            checkpoint.LRSchedulerState(scheduler),
        ),
    ):
        if enabled:
            dcp.save({key: state}, checkpoint_id=iter_dir / component, no_dist=True)
    if with_rng:
        torch.save({"torch": torch.get_rng_state(), "cuda": []}, iter_dir / "rng.pt")
    (root / "latest_checkpointed_iteration.txt").write_text(f"{step}\n", encoding="utf-8")
    return root


def _make_serving_checkpoint(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    save_file({"weight": torch.zeros(2)}, str(root / "model.safetensors"))
    return root


def _make_small_dspark_draft(
    *,
    enable_confidence_head: bool = True,
    confidence_head_with_markov: bool = True,
    markov_rank: int = 8,
) -> DSparkDraftModel:
    cfg = DSparkConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        rms_norm_eps=1e-6,
        max_position_embeddings=256,
        rope_theta=10000.0,
        num_target_layers=2,
        target_hidden_size=32,
        target_num_hidden_layers=12,
        mask_token_id=63,
        markov_rank=markov_rank,
        enable_confidence_head=enable_confidence_head,
        confidence_head_with_markov=confidence_head_with_markov,
    )
    draft = DSparkDraftModel(cfg).to(dtype=torch.float32)
    draft.freeze_embedding()
    return draft


# ---------------------------------------------------------------------------
# Reproduced failure #1: DSpark/DFlash capture-layer mismatch (same length)
# ---------------------------------------------------------------------------


def test_dspark_rejects_mismatched_capture_layers_of_same_length(monkeypatch):
    monkeypatch.chdir(ROOT)
    with pytest.raises(ValueError, match="aux_hidden_states_layers"):
        resolve_and_validate_config(
            config_path="configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
            cli_args=["inference.aux_hidden_states_layers=[3,15,31,47,60]"],
        )


def test_dspark_rejects_reordered_capture_layers_of_same_length(monkeypatch):
    monkeypatch.chdir(ROOT)
    with pytest.raises(ValueError, match="aux_hidden_states_layers"):
        resolve_and_validate_config(
            config_path="configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
            cli_args=["inference.aux_hidden_states_layers=[59,47,31,15,3]"],
        )


def test_dspark_rejects_derived_capture_layer_mismatch_when_draft_omits_explicit_ids():
    draft_cfg = DSparkConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        num_target_layers=5,
        target_hidden_size=32,
        target_num_hidden_layers=36,
        target_layer_ids=None,
    )
    args = SimpleNamespace(
        inference_engine_type="vllm",
        defer_tokenization=False,
        dflash_block_size=7,
        dspark_num_anchors=512,
        dspark_num_target_layers=5,
        min_loss_tokens=14,
        # Same length (5), differs from build_target_layer_ids(5, 36) == [1, 9, 17, 25, 33]
        aux_hidden_states_layers=[1, 9, 17, 25, 32],
        store_last_hidden_states=True,
    )
    with pytest.raises(ValueError, match="aux_hidden_states_layers"):
        validate_and_configure_dflash(args, draft_cfg)


def test_dflash_rejects_mismatched_capture_layers_of_same_length(monkeypatch):
    monkeypatch.chdir(ROOT)
    with pytest.raises(ValueError, match="aux_hidden_states_layers"):
        resolve_and_validate_config(
            config_path="configs/vllm_qwen3_8b_dflash.yaml",
            cli_args=["inference.aux_hidden_states_layers=[1,9,17,25,34]"],
        )


def test_dspark_rejects_num_target_layers_mismatch(monkeypatch):
    monkeypatch.chdir(ROOT)
    with pytest.raises(ValueError, match="dspark_num_target_layers"):
        resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b_dspark.yaml",
            cli_args=["training.dspark_num_target_layers=4"],
        )


@pytest.mark.parametrize(
    ("recipe_rel", "draft_rel", "num_target_key", "expected_ids"),
    [
        (
            "configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
            "configs/ci/qwen3_8_27b_dspark_draft.json",
            "training.dspark_num_target_layers",
            [3, 15, 31, 47, 59],
        ),
        (
            "configs/vllm_qwen3_8b_dflash.yaml",
            "torchspec/config/dflash_draft_config.json",
            "training.dflash_num_target_layers",
            [1, 9, 17, 25, 33],
        ),
    ],
)
def test_null_draft_num_target_layers_falls_back_to_training_setting(
    tmp_path, monkeypatch, recipe_rel, draft_rel, num_target_key, expected_ids
):
    """Explicit target_layer_ids with num_target_layers: null mirrors DFlashTrainer.init_model()."""
    monkeypatch.chdir(ROOT)
    raw = json.loads((ROOT / draft_rel).read_text(encoding="utf-8"))
    raw["num_target_layers"] = None
    draft_path = tmp_path / f"null_count_{Path(draft_rel).name}"
    draft_path.write_text(json.dumps(raw), encoding="utf-8")

    # Matching training.*_num_target_layers passes and normalizes draft num_target_layers.
    _, flat_args, report = resolve_and_validate_config(
        config_path=recipe_rel,
        cli_args=[f"model.draft_model_config={draft_path}"],
    )
    assert flat_args.draft_model_config_obj.num_target_layers == len(expected_ids)
    assert list(flat_args.aux_hidden_states_layers) == expected_ids
    assert report.get("draft.target_layer_ids").value == expected_ids

    # Mismatched training.*_num_target_layers fails fast instead of passing or raising TypeError.
    with pytest.raises(ValueError, match=rf"{num_target_key}.*target_layer_ids"):
        resolve_and_validate_config(
            config_path=recipe_rel,
            cli_args=[
                f"model.draft_model_config={draft_path}",
                f"{num_target_key}={len(expected_ids) - 1}",
            ],
        )

    # Explicit non-null mismatch in draft JSON is still rejected as before.
    raw_mismatch = dict(raw, num_target_layers=len(expected_ids) - 1)
    mismatch_path = tmp_path / f"explicit_mismatch_{Path(draft_rel).name}"
    mismatch_path.write_text(json.dumps(raw_mismatch), encoding="utf-8")
    with pytest.raises(ValueError, match=r"draft config num_target_layers .* must match"):
        resolve_and_validate_config(
            config_path=recipe_rel,
            cli_args=[f"model.draft_model_config={mismatch_path}"],
        )


def test_null_draft_num_target_layers_without_explicit_ids_derives_from_training_setting(
    tmp_path, monkeypatch
):
    """When both num_target_layers and target_layer_ids are null, derive IDs from training count."""
    monkeypatch.chdir(ROOT)
    raw = json.loads(
        (ROOT / "torchspec/config/dflash_draft_config.json").read_text(encoding="utf-8")
    )
    raw["num_target_layers"] = None
    raw["target_layer_ids"] = None
    draft_path = tmp_path / "dflash_null_both.json"
    draft_path.write_text(json.dumps(raw), encoding="utf-8")

    _, flat_args, report = resolve_and_validate_config(
        config_path="configs/vllm_qwen3_8b_dflash.yaml",
        cli_args=[
            f"model.draft_model_config={draft_path}",
            "training.dflash_num_target_layers=8",
        ],
    )
    expected_8 = [1, 6, 10, 15, 19, 24, 28, 33]
    assert flat_args.draft_model_config_obj.num_target_layers == 8
    assert list(flat_args.aux_hidden_states_layers) == expected_8
    assert report.get("draft.target_layer_ids").value == expected_8


def test_offline_pool_limit_does_not_grow_with_replay_engines(tmp_path, monkeypatch):
    """The engines share the memory that pooled samples wait in."""
    monkeypatch.chdir(ROOT)
    (tmp_path / "dataset.json").write_text(
        json.dumps({"version": 1, "last_hidden_states_prenorm": False}), encoding="utf-8"
    )
    limits = set()
    for engines in (1, 4):
        _, flat_args, _ = resolve_and_validate_config(
            config_path="configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
            cli_args=[
                "inference.inference_engine_type=offline",
                f"inference.offline.data_path={tmp_path}",
                f"inference.offline.num_engines={engines}",
                "inference.max_sample_pool_size=0",
                "inference.inference_batch_size=8",
            ],
        )
        limits.add(flat_args.max_sample_pool_size)
    assert limits == {16}


DFLASH = DFlashConfig(target_layer_ids=[1])
V41 = DeepseekV41DraftConfig.__new__(DeepseekV41DraftConfig)


@pytest.mark.parametrize(
    ("recorded", "train", "evaluated", "draft", "l1_alpha", "accepted"),
    [
        (True, [False], [], DFLASH, 0.9, True),  # Not read: the engines honor the setting.
        (False, [False, False], [], DFLASH, 0.9, False),
        (False, [False, False], [], DFLASH, 0.0, True),
        (False, [True, True], [True, True], DFLASH, 0.9, True),  # An older vLLM capture.
        (False, [True, False], [], DFLASH, 0.9, False),  # The same, resumed by this version.
        (False, [True, True], [True, False], DFLASH, 0.9, False),
        (False, [True, True], [True, True, False], DFLASH, 0.9, True),  # Of 2 ranks.
        (None, [False], [], DFLASH, 0.9, False),  # Older captures recorded nothing.
        (None, [True], [], DFLASH, 0.9, True),
        (False, [False], [], None, 0.0, False),  # EAGLE3 with a generated draft config.
        (False, [False], [], V41, 0.0, False),
    ],
)
def test_training_needs_a_capture_with_the_last_hidden_states(
    tmp_path, recorded, train, evaluated, draft, l1_alpha, accepted
):
    capture = None
    if recorded is not None:
        capture = {
            "target_model_path": "target",
            "aux_hidden_states_layers": [1],
            "store_last_hidden_states": recorded,
        }
    dataset = OfflineDataset(
        tmp_path, create=True, last_hidden_states_prenorm=True, capture=capture
    )
    for split, stored in (("train", train), ("eval", evaluated)):
        for index, last in enumerate(stored):
            dataset.append(
                split,
                data_id=f"{split}-{index}",
                tensors={
                    "input_ids": torch.arange(4),
                    "hidden_states": torch.zeros(4, 2),
                    "last_hidden_states": torch.zeros(4, 2) if last else None,
                },
                packed_loss_mask="1,3",
            )
    dataset.close()
    args = SimpleNamespace(
        dp_size=2,
        dflash_l1_loss_alpha=l1_alpha,
        dspark_l1_loss_alpha=0.0,
        dspark_confidence_head_alpha=0.0,
    )

    dataset = OfflineDataset(tmp_path)
    if accepted:
        assert _check_captured_last_hidden_states(dataset, args, draft) == []
    else:
        with pytest.raises(ValueError, match="without the last hidden states") as error:
            _check_captured_last_hidden_states(dataset, args, draft)
        assert ("dflash_l1_loss_alpha=0.0" in str(error.value)) is (draft is DFLASH)


def _sharded_capture_here(tmp_path, last):
    capture = {
        "target_model_path": "t",
        "aux_hidden_states_layers": [1],
        "store_last_hidden_states": False,
    }
    shards = []
    for number in range(2):
        dataset = OfflineDataset(
            tmp_path / f"disk{number}",
            create=True,
            last_hidden_states_prenorm=True,
            capture=capture,
        )
        dataset.append(
            "train",
            data_id=f"train-{number}",
            tensors={
                "input_ids": torch.arange(4),
                "hidden_states": torch.zeros(4, 2),
                "last_hidden_states": torch.zeros(4, 2) if last else None,
            },
            packed_loss_mask="1,3",
        )
        dataset.close()
        shards.append(
            {
                **write_shard(OfflineDataset(dataset.root), f"shard-0{number}"),
                "path": str(dataset.root),
            }
        )
    return write_shard_index(tmp_path / "out", shards, ["train-0", "train-1"], revision="r")


@pytest.mark.parametrize("last", [False, True])
def test_training_checks_a_sharded_capture_whose_shards_are_all_here(tmp_path, last):
    """With inference.offline.shard_dirs alone, the shards are all on the node that trains."""
    index = _sharded_capture_here(tmp_path, last)
    args = SimpleNamespace(dflash_l1_loss_alpha=0.9)
    if last:
        assert _check_captured_last_hidden_states(index, args, DFLASH) == []
    else:
        with pytest.raises(ValueError, match="without the last hidden states"):
            _check_captured_last_hidden_states(index, args, DFLASH)


def test_training_stops_at_the_first_sample_of_a_sharded_capture_without_the_layer(
    tmp_path, monkeypatch
):
    """Samples can be large, so each is loaded and checked before the next one."""
    index, loaded, load = _sharded_capture_here(tmp_path, False), [], OfflineDataset.load
    monkeypatch.setattr(
        OfflineDataset, "load", lambda self, *a, **k: loaded.append(a) or load(self, *a, **k)
    )
    with pytest.raises(ValueError, match="without the last hidden states"):
        _check_captured_last_hidden_states(index, SimpleNamespace(dflash_l1_loss_alpha=0.9), DFLASH)
    assert len(loaded) == 1


def test_training_holds_no_sample_while_it_loads_the_next(tmp_path, monkeypatch):
    """A tensor of a segment record keeps the whole record in memory."""
    index, live, load = _sharded_capture_here(tmp_path, True), [], OfflineDataset.load

    def tracked(self, *args, **kwargs):
        assert not [ref for ref in live if ref() is not None], "an earlier sample is still held"
        sample = load(self, *args, **kwargs)
        live.append(weakref.ref(sample["last_hidden_states"]))
        return sample

    monkeypatch.setattr(OfflineDataset, "load", tracked)
    assert (
        _check_captured_last_hidden_states(index, SimpleNamespace(dflash_l1_loss_alpha=0.9), DFLASH)
        == []
    )
    assert len(live) == 2


def test_training_warns_if_a_sample_is_missing_from_its_local_shard(tmp_path, monkeypatch):
    """Replay explains it; preflight does not check what it cannot read."""
    index = _sharded_capture_here(tmp_path, True)

    def missing(self, data_id):
        raise KeyError(data_id)

    monkeypatch.setattr(OfflineDataset, "load", missing)
    warnings = _check_captured_last_hidden_states(
        index, SimpleNamespace(dflash_l1_loss_alpha=0.9), DFLASH
    )
    assert len(warnings) == 1 and "'train-0' is missing from its shard" in warnings[0]


def test_training_warns_about_a_sharded_capture_it_cannot_read(tmp_path):
    index = ShardIndex(
        root=tmp_path,
        revision="r",
        metadata={"capture": {"store_last_hidden_states": False}},
        shards=[],
        entries=[{"split": "train", "data_id": "a"}],
    )
    args = SimpleNamespace(dflash_l1_loss_alpha=0.9)
    (warning,) = _check_captured_last_hidden_states(index, args, DFLASH)
    assert "is not checked" in warning


def test_preflight_checks_the_last_hidden_states_of_a_capture(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    dataset = OfflineDataset(tmp_path, create=True, last_hidden_states_prenorm=True)
    dataset.append(
        "train",
        data_id="0",
        tensors={"input_ids": torch.arange(4), "hidden_states": torch.zeros(4, 2)},
        packed_loss_mask="1,3",
    )
    dataset.close()
    replay = ["inference.inference_engine_type=offline", f"inference.offline.data_path={tmp_path}"]
    ce_only = ["training.dflash_ce_loss_alpha=1.0", "training.dflash_l1_loss_alpha=0.0"]
    for config in ("configs/vllm_qwen3_8b_dflash.yaml", "configs/sglang_qwen3_8b.yaml"):
        with pytest.raises(ValueError, match="without the last hidden states"):
            resolve_and_validate_config(config_path=config, cli_args=replay)
    resolve_and_validate_config(
        config_path="configs/vllm_qwen3_8b_dflash.yaml", cli_args=[*replay, *ce_only]
    )


def _capture_with_masks(root, masks, evaluated=()):
    dataset = OfflineDataset(root, create=True, last_hidden_states_prenorm=True)
    for split, stored in (("train", masks), ("eval", evaluated)):
        for index, mask in enumerate(stored):
            dataset.append(
                split,
                data_id=f"{root.name}-{split}-{index}",
                tensors={
                    "input_ids": torch.arange(4),
                    "hidden_states": torch.zeros(4, 2),
                    "last_hidden_states": torch.zeros(4, 2),
                },
                packed_loss_mask=mask,
            )
    dataset.close()
    return OfflineDataset(root)


@pytest.mark.parametrize(
    ("train", "evaluated", "min_loss_tokens", "outcome"),
    [
        (["1,3", "1,3"], ["1,3"] * 2, 0, "accepted"),
        (["4", "4"], [], 0, "accepted"),  # No supervised token, but a mask.
        ([], [], 0, "accepted"),
        ([None, None], [], 0, "refused"),
        ([None, None], [], 1, "refused"),
        ([None, None], [], 2, "2 of the 2 checked"),
        (["1,3", None], [], 0, "refused"),
        (["1,3", None], [], 32, "1 of the 2 checked"),  # Text and images: the text trains.
        (["1,3"], ["1,3", None], 0, "refused"),
        (["1,3"], ["1,3", "1,3", None], 0, "accepted"),  # Replay leaves it out with 2 ranks.
    ],
)
def test_training_needs_a_capture_with_loss_masks(
    tmp_path, train, evaluated, min_loss_tokens, outcome
):
    dataset = _capture_with_masks(tmp_path, train, evaluated)
    args = SimpleNamespace(dp_size=2, min_loss_tokens=min_loss_tokens)
    if outcome == "refused":
        with pytest.raises(ValueError, match="without a loss mask.*defer_tokenization=false"):
            _check_captured_loss_masks(dataset, args)
    elif outcome == "accepted":
        assert _check_captured_loss_masks(dataset, args) == []
    else:
        (warning,) = _check_captured_loss_masks(dataset, args)
        assert outcome in warning


def _sharded_with_masks(tmp_path, mask, *, gone=()):
    """Three shards with two samples each. Those in ``gone`` are on another node."""
    shards, ids = [], []
    for number in range(3):
        dataset = _capture_with_masks(tmp_path / f"disk{number}", [mask, mask])
        ids += [row["data_id"] for row in dataset.rows("train")]
        shards.append({**write_shard(dataset, f"shard-0{number}"), "path": str(dataset.root)})
    for number in gone:
        (tmp_path / f"disk{number}").rename(tmp_path / f"gone{number}")
    return write_shard_index(tmp_path / "out", shards, ids, revision="r")


# The first and the last sample are in shards 0 and 2.
@pytest.mark.parametrize("gone", [(), (0,), (0, 2)])
def test_training_checks_the_loss_masks_of_the_shards_on_this_node(tmp_path, gone):
    args = SimpleNamespace(min_loss_tokens=0)
    good = _sharded_with_masks(tmp_path / "good", "1,3", gone=gone)
    assert _check_captured_loss_masks(good, args) == []
    bad = _sharded_with_masks(tmp_path / "bad", None, gone=gone)
    with pytest.raises(ValueError, match="without a loss mask"):
        _check_captured_loss_masks(bad, args)


def test_training_warns_if_no_shard_with_loss_masks_is_on_this_node(tmp_path):
    index = _sharded_with_masks(tmp_path, None, gone=(0, 1, 2))
    (warning,) = _check_captured_loss_masks(index, SimpleNamespace(min_loss_tokens=0))
    assert "is not checked" in warning


def test_preflight_checks_the_loss_masks_of_a_capture(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    for name, mask in (("good", "1,3"), ("bad", None)):
        _capture_with_masks(tmp_path / name, [mask])

    def resolve(name, *options):
        replay = [
            "inference.inference_engine_type=offline",
            f"inference.offline.data_path={tmp_path / name}",
        ]
        return resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b.yaml", cli_args=[*replay, *options]
        )[2].warnings

    assert not [warning for warning in resolve("good") if "loss mask" in warning]
    with pytest.raises(ValueError, match="without a loss mask"):
        resolve("bad")
    warnings = resolve("bad", "dataset.min_loss_tokens=32")
    assert len([warning for warning in warnings if "without a loss mask" in warning]) == 1


@pytest.mark.parametrize(("min_loss_tokens", "fails"), [(0, True), (1, True), (2, False)])
def test_replay_without_a_loss_mask_fails_as_the_preflight_assumes(min_loss_tokens, fails):
    fetcher = MooncakeDataset.__new__(MooncakeDataset)
    fetcher.dynamic_loss_mask = fetcher.last_turn_loss_only = False
    fetcher.assistant_header_ids = fetcher.end_token_ids = None
    fetcher.skip_after_header = 0
    fetcher._min_loss_tokens = min_loss_tokens
    sample = {"input_ids": torch.arange(4)}
    fetcher._resolve_and_neutralize_loss_mask(sample, "key", 0)
    if fails:
        with pytest.raises(KeyError, match="loss_mask not found"):
            DataCollatorWithPadding()._get_loss_mask(sample)
    else:
        assert not DataCollatorWithPadding()._get_loss_mask(sample).any()


def test_offline_replay_prenorm_source_attribution_and_cli_override(tmp_path, monkeypatch):
    """Offline replay dataset.json governs last_hidden_states_prenorm and its provenance."""
    monkeypatch.chdir(ROOT)
    dataset_dir = tmp_path / "offline_replay"
    dataset_dir.mkdir()
    metadata_path = dataset_dir / "dataset.json"
    metadata_path.write_text(
        json.dumps({"version": 1, "last_hidden_states_prenorm": False}) + "\n",
        encoding="utf-8",
    )
    expected_source = f"offline_dataset:{metadata_path.resolve()}"

    # Default null config value -> attributed to offline dataset metadata, not [default].
    _, flat_args, report = resolve_and_validate_config(
        config_path="configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
        cli_args=[
            "inference.inference_engine_type=offline",
            f"inference.offline.data_path={dataset_dir}",
        ],
    )
    entry = report.get("inference.last_hidden_states_prenorm")
    assert flat_args.last_hidden_states_prenorm is False
    assert entry is not None
    assert entry.value is False
    assert entry.source == expected_source
    assert not any("last_hidden_states_prenorm" in w for w in report.warnings)

    # Conflicting CLI override (true) loses to dataset.json (false) -> attributed to replay metadata.
    _, flat_args_cli, report_cli = resolve_and_validate_config(
        config_path="configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
        cli_args=[
            "inference.inference_engine_type=offline",
            f"inference.offline.data_path={dataset_dir}",
            "inference.last_hidden_states_prenorm=true",
        ],
    )
    entry_cli = report_cli.get("inference.last_hidden_states_prenorm")
    assert flat_args_cli.last_hidden_states_prenorm is False
    assert entry_cli is not None
    assert entry_cli.value is False
    assert entry_cli.source == expected_source
    assert any(
        "last_hidden_states_prenorm=True from cli" in w and "overridden to False" in w
        for w in report_cli.warnings
    )

    # Non-offline vLLM config still attributes derived default vs explicit CLI override accurately.
    _, _, vllm_default = resolve_and_validate_config(
        config_path="configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
    )
    assert vllm_default.get("inference.last_hidden_states_prenorm").value is True
    assert vllm_default.get("inference.last_hidden_states_prenorm").source == "derived"

    _, _, vllm_cli = resolve_and_validate_config(
        config_path="configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
        cli_args=["inference.last_hidden_states_prenorm=false"],
    )
    assert vllm_cli.get("inference.last_hidden_states_prenorm").value is False
    assert vllm_cli.get("inference.last_hidden_states_prenorm").source == "cli"


@pytest.mark.parametrize(
    ("recipe_rel", "draft_rel"),
    [
        ("configs/vllm_qwen3_8b_dflash.yaml", "torchspec/config/dflash_draft_config.json"),
        (
            "configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
            "configs/ci/qwen3_8_27b_dspark_draft.json",
        ),
    ],
)
def test_null_target_depth_resolves_from_target_model_before_deriving_capture_layers(
    tmp_path, monkeypatch, recipe_rel, draft_rel
):
    """DFlash/DSpark with null target_num_hidden_layers and no target_layer_ids resolves target depth."""
    monkeypatch.chdir(ROOT)
    target_dir = tmp_path / "target_32l"
    target_dir.mkdir()
    (target_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "num_hidden_layers": 32}),
        encoding="utf-8",
    )
    raw = json.loads((ROOT / draft_rel).read_text(encoding="utf-8"))
    raw["target_layer_ids"] = None
    raw["target_num_hidden_layers"] = None
    draft_path = tmp_path / f"null_depth_{Path(draft_rel).name}"
    draft_path.write_text(json.dumps(raw), encoding="utf-8")

    expected_32 = [1, 8, 15, 22, 29]

    # Matching 32-layer capture list passes and normalizes target_num_hidden_layers.
    _, flat_args, report = resolve_and_validate_config(
        config_path=recipe_rel,
        cli_args=[
            f"model.target_model_path={target_dir}",
            f"model.draft_model_config={draft_path}",
            "inference.aux_hidden_states_layers=[1,8,15,22,29]",
        ],
    )
    assert flat_args.draft_model_config_obj.target_num_hidden_layers == 32
    assert list(flat_args.aux_hidden_states_layers) == expected_32
    assert report.get("draft.target_layer_ids").value == expected_32

    # Unset aux_hidden_states_layers auto-derives the 32-layer IDs (not hardcoded 36-layer IDs).
    _, auto_args, _ = resolve_and_validate_config(
        config_path=recipe_rel,
        cli_args=[
            f"model.target_model_path={target_dir}",
            f"model.draft_model_config={draft_path}",
            "inference.aux_hidden_states_layers=[]",
        ],
    )
    assert list(auto_args.aux_hidden_states_layers) == expected_32

    # Hardcoded 36-layer list [1, 9, 17, 25, 33] is rejected against resolved 32-layer target.
    with pytest.raises(ValueError, match=r"\[1, 8, 15, 22, 29\]"):
        resolve_and_validate_config(
            config_path=recipe_rel,
            cli_args=[
                f"model.target_model_path={target_dir}",
                f"model.draft_model_config={draft_path}",
                "inference.aux_hidden_states_layers=[1,9,17,25,33]",
            ],
        )


@pytest.mark.parametrize("omit_depth", [False, True], ids=["null-depth", "omitted-depth"])
@pytest.mark.parametrize(
    "explicit_capture", [False, True], ids=["auto-capture", "explicit-capture"]
)
def test_unknown_target_depth_offline_uncached_defers_and_launch_resolves_remote(
    tmp_path, monkeypatch, omit_depth, explicit_capture
):
    """Offline preflight defers capture derivation until it can resolve the target depth."""
    monkeypatch.chdir(ROOT)
    raw = json.loads(
        (ROOT / "torchspec/config/dflash_draft_config.json").read_text(encoding="utf-8")
    )
    raw.pop("target_layer_ids", None)
    if omit_depth:
        raw.pop("target_num_hidden_layers", None)
    else:
        raw["target_num_hidden_layers"] = None
    draft_path = tmp_path / "draft.json"
    draft_path.write_text(json.dumps(raw), encoding="utf-8")

    overrides = [
        "model.target_model_path=example-org/nonexistent-uncached-32l-model",
        f"model.draft_model_config={draft_path}",
    ]
    capture_override = (
        "inference.aux_hidden_states_layers=[1,8,15,22,29]"
        if explicit_capture
        else "inference.aux_hidden_states_layers=[]"
    )
    _, offline_args, offline_report = resolve_and_validate_config(
        config_path="configs/vllm_qwen3_8b_dflash.yaml",
        cli_args=[*overrides, capture_override],
    )
    assert list(offline_args.aux_hidden_states_layers) == (
        [1, 8, 15, 22, 29] if explicit_capture else []
    )
    assert offline_report.get("draft.target_layer_ids").value is None
    assert offline_report.get("draft.target_layer_ids").source == "deferred(target_model_path)"
    assert any(
        "capture-layer derivation and equality check are deferred" in w
        for w in offline_report.warnings
    )

    # Count mismatches are still rejected even when target depth is deferred offline.
    with pytest.raises(ValueError, match="aux_hidden_states_layers length"):
        resolve_and_validate_config(
            config_path="configs/vllm_qwen3_8b_dflash.yaml",
            cli_args=[
                *overrides,
                "inference.aux_hidden_states_layers=[1,8,15,22]",
            ],
        )

    # Normal launch path can fetch the target configuration data.
    with mock.patch(
        "transformers.PretrainedConfig.get_config_dict",
        return_value=({"num_hidden_layers": 32}, {}),
    ):
        _, launch_args, launch_report = resolve_and_validate_config(
            config_path="configs/vllm_qwen3_8b_dflash.yaml",
            cli_args=[*overrides, capture_override],
            allow_remote_target_config=True,
        )
    assert launch_args.draft_model_config_obj.target_num_hidden_layers == 32
    assert list(launch_args.aux_hidden_states_layers) == [1, 8, 15, 22, 29]
    assert launch_report.get("draft.target_layer_ids").value == [1, 8, 15, 22, 29]


@pytest.mark.parametrize("readable", [True, False])
def test_offline_launch_derives_dflash_layers_and_checks_the_capture(
    tmp_path, monkeypatch, readable
):
    """The draft names no layers, and the target config is not cached on the driver."""
    monkeypatch.chdir(ROOT)
    raw = json.loads((ROOT / "torchspec/config/dflash_draft_config.json").read_text())
    draft = tmp_path / "draft.json"
    draft.write_text(json.dumps(dict(raw, target_num_hidden_layers=None, target_layer_ids=None)))
    model = "example-org/nonexistent-uncached-32l-model"
    capture = {"target_model_path": model, "aux_hidden_states_layers": [2, 8, 14, 20, 26]}
    data = tmp_path / "data"
    data.mkdir()
    (data / "dataset.json").write_text(
        json.dumps({"version": 1, "last_hidden_states_prenorm": False, "capture": capture})
    )

    def launch(*overrides):
        return resolve_and_validate_config(
            config_path="configs/vllm_qwen3_8b_dflash.yaml",
            cli_args=[
                f"model.target_model_path={model}",
                f"model.draft_model_config={draft}",
                "inference.inference_engine_type=offline",
                f"inference.offline.data_path={data}",
                *overrides,
            ],
            allow_remote_target_config=True,
        )

    def get_config_dict(*_args, local_files_only=False, **_kwargs):
        if local_files_only or not readable:
            raise OSError("not cached or not reachable")
        return {"num_hidden_layers": 32}, {}

    with mock.patch("transformers.PretrainedConfig.get_config_dict", side_effect=get_config_dict):
        if readable:
            with pytest.raises(
                ValueError, match=r"but training expects layers \[1, 8, 15, 22, 29\]"
            ):
                launch()
        else:
            assert any("capture are not compared" in w for w in launch()[2].warnings)
            layers = "inference.aux_hidden_states_layers=[1,8,15,22,28]"
            with pytest.raises(ValueError, match="but training expects layers"):
                launch(layers)
            layers = "inference.aux_hidden_states_layers=[2,8,14,20,26]"
            assert any("only compared with" in w for w in launch(layers)[2].warnings)


@pytest.mark.parametrize(
    ("draft_depth", "taps", "error"),
    [
        (36, None, "target_num_hidden_layers.*36.*32"),
        (32, [1, 8, 15, 22, 31], "last hidden state"),
        (32, [8, 1, 15, 22, 30], "strictly ascending"),
        (32, [1, 8, 8, 22, 30], "strictly ascending"),
    ],
)
def test_vllm_preflight_checks_capture_layout(tmp_path, monkeypatch, draft_depth, taps, error):
    monkeypatch.chdir(ROOT)
    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text(
        json.dumps(
            {
                "model_type": "multimodal-fixture",
                "num_hidden_layers": 36,
                "text_config": {"num_hidden_layers": 32},
                "auto_map": {"AutoConfig": "configuration_fixture.FixtureConfig"},
            }
        )
    )
    raw = json.loads((ROOT / "torchspec/config/dflash_draft_config.json").read_text())
    draft = tmp_path / "draft.json"
    draft.write_text(
        json.dumps(dict(raw, target_num_hidden_layers=draft_depth, target_layer_ids=taps))
    )

    with pytest.raises(ValueError, match=error):
        resolve_and_validate_config(
            config_path="configs/vllm_qwen3_8b_dflash.yaml",
            cli_args=[
                f"model.target_model_path={target}",
                f"model.draft_model_config={draft}",
                "inference.aux_hidden_states_layers=[]",
            ],
        )


def test_launch_rejects_unresolved_target_depth_instead_of_accepting_only_capture_count(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(ROOT)
    raw = json.loads((ROOT / "torchspec/config/dflash_draft_config.json").read_text())
    draft = tmp_path / "draft.json"
    draft.write_text(json.dumps(dict(raw, target_num_hidden_layers=None, target_layer_ids=None)))

    with (
        mock.patch(
            "transformers.PretrainedConfig.get_config_dict", side_effect=OSError("unavailable")
        ),
        pytest.raises(ValueError, match="Could not resolve.*target.*depth"),
    ):
        resolve_and_validate_config(
            config_path="configs/vllm_qwen3_8b_dflash.yaml",
            cli_args=[
                "model.target_model_path=example-org/uncached-target",
                f"model.draft_model_config={draft}",
                "inference.aux_hidden_states_layers=[3,7,11,15,19]",
            ],
            allow_remote_target_config=True,
        )


def test_concrete_dict_overrides_clear_same_path_placeholder_without_swallowing_nested_missing(
    tmp_path, monkeypatch
):
    """Concrete {} or {k: v} clears a same-path ??? dict placeholder, not nested missing keys."""
    monkeypatch.chdir(ROOT)
    same_path_yaml = tmp_path / "dict_placeholder.yaml"
    same_path_yaml.write_text(
        "\n".join(
            [
                "model:",
                "  target_model_path: Qwen/Qwen3-8B",
                "dataset:",
                f"  train_data_path: {SAMPLES}",
                "  smg_template_kwargs: ???",
                "output_dir: ''",
            ]
        ),
        encoding="utf-8",
    )

    # Overriding ??? with empty concrete dict {} resolves the placeholder cleanly.
    cfg_empty, _, _ = resolve_and_validate_config(
        config_path=str(same_path_yaml),
        cli_args=["dataset.smg_template_kwargs={}"],
    )
    assert dict(cfg_empty.dataset.smg_template_kwargs) == {}

    # Overriding ??? with a non-empty concrete dict resolves the placeholder cleanly.
    cfg_nonempty, _, _ = resolve_and_validate_config(
        config_path=str(same_path_yaml),
        cli_args=["dataset.smg_template_kwargs.enable_thinking=true"],
    )
    assert dict(cfg_nonempty.dataset.smg_template_kwargs) == {"enable_thinking": True}

    # Nested missing key inside a lower-layer dict must NOT be swallowed by {} or sibling keys.
    nested_yaml = tmp_path / "nested_dict_placeholder.yaml"
    nested_yaml.write_text(
        "\n".join(
            [
                "model:",
                "  target_model_path: Qwen/Qwen3-8B",
                "dataset:",
                f"  train_data_path: {SAMPLES}",
                "  smg_template_kwargs:",
                "    enable_thinking: ???",
                "output_dir: ''",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"dataset\.smg_template_kwargs\.enable_thinking"):
        resolve_and_validate_config(
            config_path=str(nested_yaml),
            cli_args=["dataset.smg_template_kwargs={}"],
        )
    with pytest.raises(ValueError, match=r"dataset\.smg_template_kwargs\.enable_thinking"):
        resolve_and_validate_config(
            config_path=str(nested_yaml),
            cli_args=["dataset.smg_template_kwargs.other_flag=true"],
        )

    # Supplying the exact nested key resolves the nested placeholder cleanly.
    cfg_resolved, _, _ = resolve_and_validate_config(
        config_path=str(nested_yaml),
        cli_args=["dataset.smg_template_kwargs.enable_thinking=true"],
    )
    assert dict(cfg_resolved.dataset.smg_template_kwargs) == {"enable_thinking": True}


# ---------------------------------------------------------------------------
# Reproduced failure #2: missing training.load_path & warm-start vs recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("continual", ["false", "true"])
def test_missing_load_path_is_rejected_for_resume_and_warm_start(tmp_path, monkeypatch, continual):
    monkeypatch.chdir(ROOT)
    missing = tmp_path / "does_not_exist"
    with pytest.raises(ValueError, match="training.load_path does not exist"):
        resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b_dspark.yaml",
            cli_args=[
                f"training.load_path={missing}",
                f"training.continual_training={continual}",
            ],
        )


def test_load_path_without_tracker_is_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    empty = tmp_path / "empty_ckpt"
    empty.mkdir()
    with pytest.raises(ValueError, match="latest_checkpointed_iteration.txt"):
        resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b_dspark.yaml",
            cli_args=[f"training.load_path={empty}"],
        )


def test_load_path_pointing_at_serving_safetensors_suggests_initial_draft_path(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(ROOT)
    serving_dir = _make_serving_checkpoint(tmp_path / "published_draft")
    with pytest.raises(ValueError, match="initial_draft_model_path"):
        resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b_dspark.yaml",
            cli_args=[f"training.load_path={serving_dir}"],
        )


def test_load_path_missing_model_dir_is_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    broken = _make_dcp_checkpoint(
        tmp_path / "broken", step=4, with_model=False, with_optimizer=True
    )
    with pytest.raises(ValueError, match="Model checkpoint directory not found"):
        resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b_dspark.yaml",
            cli_args=[f"training.load_path={broken}"],
        )


@pytest.mark.parametrize("component", ["model", "optimizer", "lr_scheduler", "rng.pt"])
def test_preflight_rejects_incomplete_checkpoint_artifacts(tmp_path, monkeypatch, component):
    monkeypatch.chdir(ROOT)
    root = _make_dcp_checkpoint(tmp_path / "checkpoint")
    path = root / "iter_0000010" / component
    if component == "rng.pt":
        path.write_bytes(b"not a torch checkpoint")
    else:
        (path / ".metadata").unlink()

    with pytest.raises(ValueError, match=component.replace(".", r"\.")):
        resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b_dspark.yaml",
            cli_args=[f"training.load_path={root}"],
        )


def test_preflight_propagates_unexpected_checkpoint_load_errors(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    root = _make_dcp_checkpoint(tmp_path / "checkpoint")
    with (
        mock.patch("torch.load", side_effect=AssertionError("unexpected reader failure")),
        pytest.raises(AssertionError, match="unexpected reader failure"),
    ):
        resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b_dspark.yaml",
            cli_args=[f"training.load_path={root}"],
        )


def test_normal_cli_warns_before_launch_for_missing_resume_rng(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    root = _make_dcp_checkpoint(tmp_path / "checkpoint", with_rng=False)
    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "num_hidden_layers": 36})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_entry",
            "--config",
            "configs/sglang_qwen3_8b_dspark.yaml",
            f"training.load_path={root}",
            f"model.target_model_path={target}",
            f"output_dir={tmp_path / 'output'}",
        ],
    )
    with mock.patch("torchspec.train_entry.logger.warning") as warning:
        parse_config()

    assert any("missing RNG state" in str(call) for call in warning.call_args_list)


def test_failure_recovery_requires_optimizer_state_while_warm_start_does_not(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    model_only = _make_dcp_checkpoint(
        tmp_path / "model_only_dcp", step=12, with_model=True, with_optimizer=False
    )

    # Failure recovery (continual_training=false) must fail when optimizer/ is absent.
    with pytest.raises(ValueError, match="optimizer checkpoint"):
        resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b_dspark.yaml",
            cli_args=[
                f"training.load_path={model_only}",
                "training.continual_training=false",
            ],
        )

    # Weights-only warm start (continual_training=true) accepts model-only DCP checkpoints.
    _, _, warm_report = resolve_and_validate_config(
        config_path="configs/sglang_qwen3_8b_dspark.yaml",
        cli_args=[
            f"training.load_path={model_only}",
            "training.continual_training=true",
        ],
    )
    assert warm_report.checkpoint.mode == "warm_start_continual"
    assert warm_report.checkpoint.restores_optimizer is False
    assert warm_report.checkpoint.iteration == 12
    assert warm_report.checkpoint.resolved_path == str(model_only / "iter_0000012" / "model")

    # Full DCP checkpoint with optimizer/ satisfies failure recovery.
    full_dcp = _make_dcp_checkpoint(
        tmp_path / "full_dcp", step=20, with_model=True, with_optimizer=True
    )
    _, _, resume_report = resolve_and_validate_config(
        config_path="configs/sglang_qwen3_8b_dspark.yaml",
        cli_args=[
            f"training.load_path={full_dcp}",
            "training.continual_training=false",
        ],
    )
    assert resume_report.checkpoint.mode == "resume"
    assert resume_report.checkpoint.restores_optimizer is True
    assert resume_report.checkpoint.iteration == 20
    assert resume_report.checkpoint.resolved_optimizer_path == str(
        full_dcp / "iter_0000020" / "optimizer"
    )
    assert "model, optimizer, lr_scheduler, and RNG state" in resume_report.checkpoint.details
    assert not any("Partial failure-recovery" in w for w in resume_report.warnings)


@pytest.mark.parametrize(
    ("with_lr_scheduler", "with_rng", "expected_missing", "expected_present"),
    [
        (False, True, ["lr_scheduler"], ["RNG state"]),
        (True, False, ["RNG state"], ["lr_scheduler"]),
        (False, False, ["lr_scheduler", "RNG state"], []),
    ],
)
def test_partial_dcp_resume_warns_when_scheduler_or_rng_state_is_absent(
    tmp_path, monkeypatch, with_lr_scheduler, with_rng, expected_missing, expected_present
):
    """Resume with missing lr_scheduler/ or rng.pt must report partial recovery and warn."""
    monkeypatch.chdir(ROOT)
    ckpt = _make_dcp_checkpoint(
        tmp_path / "partial_dcp",
        step=25,
        with_model=True,
        with_optimizer=True,
        with_lr_scheduler=with_lr_scheduler,
        with_rng=with_rng,
    )
    _, _, report = resolve_and_validate_config(
        config_path="configs/sglang_qwen3_8b_dspark.yaml",
        cli_args=[
            f"training.load_path={ckpt}",
            "training.continual_training=false",
        ],
    )
    assert report.checkpoint.mode == "resume"
    assert report.checkpoint.restores_optimizer is True
    assert report.checkpoint.details.startswith("partial failure recovery from DCP iteration 25")
    for label in expected_missing:
        assert "missing " in report.checkpoint.details and label in report.checkpoint.details
        assert any("Partial failure-recovery" in w and label in w for w in report.warnings)
    for label in expected_present:
        assert label in report.checkpoint.details
        assert not any(f"missing {label}" in w for w in report.warnings)


@pytest.mark.parametrize(
    ("recipe_rel", "draft_rel"),
    [
        (
            "configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
            "configs/ci/qwen3_8_27b_dspark_draft.json",
        ),
        (
            "configs/vllm_qwen3_8b_dflash.yaml",
            "torchspec/config/dflash_draft_config.json",
        ),
    ],
)
def test_explicit_capture_ids_with_omitted_vs_explicit_target_depth(
    tmp_path, monkeypatch, recipe_rel, draft_rel
):
    """Omitted target_num_hidden_layers must not falsely bound deeper explicit capture IDs to 36."""
    monkeypatch.chdir(ROOT)
    target_64 = tmp_path / "target_64l"
    target_64.mkdir()
    (target_64 / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "num_hidden_layers": 64}),
        encoding="utf-8",
    )

    deep_ids = [3, 15, 31, 47, 59]
    raw = json.loads((ROOT / draft_rel).read_text(encoding="utf-8"))
    raw["target_layer_ids"] = deep_ids
    raw.pop("target_num_hidden_layers", None)
    omitted_path = tmp_path / f"omitted_depth_{Path(draft_rel).name}"
    omitted_path.write_text(json.dumps(raw), encoding="utf-8")

    # 1. Local 64-layer target resolves depth=64 -> valid deep IDs pass and normalize depth.
    _, local_args, local_report = resolve_and_validate_config(
        config_path=recipe_rel,
        cli_args=[
            f"model.target_model_path={target_64}",
            f"model.draft_model_config={omitted_path}",
            "inference.aux_hidden_states_layers=[3,15,31,47,59]",
        ],
    )
    assert local_args.draft_model_config_obj.target_num_hidden_layers == 64
    assert list(local_args.aux_hidden_states_layers) == deep_ids
    assert not any("upper-bound validation" in w for w in local_report.warnings)

    # Out-of-range ID against resolved 64-layer target still fails fast.
    raw_oob = dict(raw, target_layer_ids=[3, 15, 31, 47, 64])
    oob_path = tmp_path / f"oob_depth_{Path(draft_rel).name}"
    oob_path.write_text(json.dumps(raw_oob), encoding="utf-8")
    with pytest.raises(ValueError, match=r"must be in \[0, 64\), got \[64\]"):
        resolve_and_validate_config(
            config_path=recipe_rel,
            cli_args=[
                f"model.target_model_path={target_64}",
                f"model.draft_model_config={oob_path}",
                "inference.aux_hidden_states_layers=[3,15,31,47,64]",
            ],
        )

    # 2. Offline uncached Hub ID with omitted depth defers upper bound with a warning (no false 36).
    _, offline_args, offline_report = resolve_and_validate_config(
        config_path=recipe_rel,
        cli_args=[
            "model.target_model_path=example-org/nonexistent-uncached-64l-model",
            f"model.draft_model_config={omitted_path}",
            "inference.aux_hidden_states_layers=[3,15,31,47,59]",
        ],
    )
    assert list(offline_args.aux_hidden_states_layers) == deep_ids
    assert any("upper-bound validation" in w for w in offline_report.warnings)

    # Negative capture IDs are still rejected when target depth is deferred offline.
    raw_neg = dict(raw, target_layer_ids=[-1, 15, 31, 47, 59])
    neg_path = tmp_path / f"neg_depth_{Path(draft_rel).name}"
    neg_path.write_text(json.dumps(raw_neg), encoding="utf-8")
    with pytest.raises(ValueError, match="must be non-negative"):
        resolve_and_validate_config(
            config_path=recipe_rel,
            cli_args=[
                "model.target_model_path=example-org/nonexistent-uncached-64l-model",
                f"model.draft_model_config={neg_path}",
                "inference.aux_hidden_states_layers=[-1,15,31,47,59]",
            ],
        )

    # 3. Normal launch can resolve a remote target config.
    with mock.patch(
        "transformers.PretrainedConfig.get_config_dict",
        return_value=({"num_hidden_layers": 64}, {}),
    ):
        _, launch_args, _ = resolve_and_validate_config(
            config_path=recipe_rel,
            cli_args=[
                "model.target_model_path=example-org/nonexistent-uncached-64l-model",
                f"model.draft_model_config={omitted_path}",
                "inference.aux_hidden_states_layers=[3,15,31,47,59]",
            ],
            allow_remote_target_config=True,
        )
    assert launch_args.draft_model_config_obj.target_num_hidden_layers == 64

    # 4. An explicit depth of 36 contradicts the actual 64-layer target.
    raw_explicit_36 = dict(raw, target_num_hidden_layers=36)
    explicit_36_path = tmp_path / f"explicit_36_{Path(draft_rel).name}"
    explicit_36_path.write_text(json.dumps(raw_explicit_36), encoding="utf-8")
    with pytest.raises(ValueError, match="target_num_hidden_layers=36.*depth 64"):
        resolve_and_validate_config(
            config_path=recipe_rel,
            cli_args=[
                f"model.target_model_path={target_64}",
                f"model.draft_model_config={explicit_36_path}",
                "inference.aux_hidden_states_layers=[3,15,31,47,59]",
            ],
        )


def test_serving_initial_draft_warm_start_is_distinct_from_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    serving_dir = _make_serving_checkpoint(tmp_path / "published")

    _, _, report = resolve_and_validate_config(
        config_path="configs/sglang_qwen3_8b_dspark.yaml",
        cli_args=[f"model.initial_draft_model_path={serving_dir}"],
    )
    assert report.checkpoint.mode == "warm_start_initial_draft"
    assert report.checkpoint.restores_optimizer is False
    assert report.checkpoint.resolved_path == str(serving_dir / "model.safetensors")

    with pytest.raises(ValueError, match="initial_draft_model_path"):
        resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b_dspark.yaml",
            cli_args=[f"model.initial_draft_model_path={tmp_path / 'missing_draft'}"],
        )


def test_continual_training_without_load_path_is_rejected(monkeypatch):
    monkeypatch.chdir(ROOT)
    with pytest.raises(ValueError, match="continual_training=true requires training.load_path"):
        resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b_dspark.yaml",
            cli_args=["training.continual_training=true"],
        )


# ---------------------------------------------------------------------------
# Reproduced failure #3: DSpark all-zero loss weights (preflight + CPU probe)
# ---------------------------------------------------------------------------


def test_dspark_rejects_all_zero_loss_weights_in_preflight(monkeypatch):
    monkeypatch.chdir(ROOT)
    with pytest.raises(ValueError, match="DSpark loss weight"):
        resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b_dspark.yaml",
            cli_args=[
                "training.dspark_ce_loss_alpha=0.0",
                "training.dspark_l1_loss_alpha=0.0",
                "training.dspark_confidence_head_alpha=0.0",
            ],
        )


def test_dspark_rejects_negative_loss_weight_in_preflight(monkeypatch):
    monkeypatch.chdir(ROOT)
    with pytest.raises(ValueError, match="dspark_ce_loss_alpha"):
        resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b_dspark.yaml",
            cli_args=["training.dspark_ce_loss_alpha=-0.1"],
        )


def test_dspark_moe_warns_that_no_engine_loads_it_and_refuses_live_decode(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    recipe = "configs/sglang_qwen3_8b_dspark.yaml"
    dense = json.loads(Path("torchspec/config/dspark_draft_config.json").read_text())
    moe = dict(enable_moe=True, n_routed_experts=8, num_experts_per_tok=2)
    config = {**dense, **moe, "moe_intermediate_size": 64}
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(config))
    cli_args = [f"model.draft_model_config={path}"]
    _, _, report = resolve_and_validate_config(config_path=recipe, cli_args=cli_args)
    assert any("No inference engine loads a DSpark draft" in w for w in report.warnings)
    with pytest.raises(ValueError, match="No inference engine loads"):
        resolve_and_validate_config(
            config_path=recipe, cli_args=[*cli_args, "training.train_with_decode=true"]
        )


def test_dspark_rejects_confidence_only_weight_when_confidence_head_disabled():
    draft = _make_small_dspark_draft(
        enable_confidence_head=False,
        confidence_head_with_markov=False,
    )
    with pytest.raises(ValueError, match="enable_confidence_head=False"):
        DSparkModel(
            draft_model=draft,
            block_size=4,
            num_anchors=4,
            ce_loss_alpha=0.0,
            l1_loss_alpha=0.0,
            confidence_head_alpha=1.0,
        )


def test_dspark_model_rejects_all_zero_weights_and_nonzero_produces_finite_gradients():
    draft = _make_small_dspark_draft()
    with pytest.raises(ValueError, match="DSpark loss weight"):
        DSparkModel(
            draft_model=draft,
            block_size=4,
            num_anchors=6,
            ce_loss_alpha=0.0,
            l1_loss_alpha=0.0,
            confidence_head_alpha=0.0,
        )

    # Positive CPU probe: valid weights produce finite loss and nonzero gradients.
    torch.manual_seed(0)
    model = DSparkModel(
        draft_model=draft,
        block_size=4,
        num_anchors=6,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        confidence_head_alpha=1.0,
    )
    input_ids = torch.randint(0, 64, (2, 24))
    hidden_states_list = [torch.randn(2, 24, 32), torch.randn(2, 24, 32)]
    loss_mask = torch.ones(2, 24)
    loss_mask[:, :2] = 0
    lm_head_weight = torch.randn(64, 32)
    last_hidden_states = torch.randn(2, 24, 32)

    loss, _, _, _, count_pp, _, _ = model(
        input_ids=input_ids,
        hidden_states_list=hidden_states_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head_weight,
        last_hidden_states=last_hidden_states,
    )
    assert count_pp.sum().item() > 0
    assert torch.isfinite(loss)
    loss.backward()
    grad_norms = [
        p.grad.float().norm().item()
        for p in model.draft_model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert grad_norms
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms)
    assert any(g > 0.0 for g in grad_norms)


def test_dspark_requires_store_last_hidden_states_when_l1_or_confidence_active(monkeypatch):
    monkeypatch.chdir(ROOT)
    with pytest.raises(ValueError, match="store_last_hidden_states"):
        resolve_and_validate_config(
            config_path="configs/sglang_qwen3_8b_dspark.yaml",
            cli_args=["inference.store_last_hidden_states=false"],
        )


def test_dflash_model_rejects_all_zero_loss_weights():
    cfg = DFlashConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        num_target_layers=2,
        target_hidden_size=32,
        target_num_hidden_layers=12,
        mask_token_id=63,
    )
    draft = DFlashDraftModel(cfg).to(dtype=torch.float32)
    with pytest.raises(ValueError, match="DFlash loss weight"):
        DFlashModel(
            draft_model=draft, block_size=4, num_anchors=4, ce_loss_alpha=0.0, l1_loss_alpha=0.0
        )


# ---------------------------------------------------------------------------
# Reproduced failure #4: --print-config-only & --validate-only parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", ["--print-config-only", "--validate-only"])
def test_print_and_validate_only_reject_dflash2_block_size_mismatch(monkeypatch, flag):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "torchspec.train_entry",
            "--config",
            "configs/sglang_qwen3_8b_dflash2.yaml",
            flag,
            "training.dflash_block_size=16",
        ],
    )
    with pytest.raises(ValueError, match="dflash_block_size"):
        parse_config()


@pytest.mark.parametrize(
    ("recipe", "key", "value"),
    [
        ("sglang_qwen3_8b", "lr_wsd_decay_ratio", "1.1"),
        ("sglang_qwen3_8b_dflash", "lr_wsd_decay_style", "unknown"),
        ("sglang_qwen3_8b_dflash2", "wsd_decay_ratio", "0"),
        ("sglang_qwen3_8b_dspark", "wsd_decay_style", "unknown"),
    ],
)
def test_validate_only_rejects_invalid_wsd_setting(monkeypatch, recipe, key, value):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "torchspec.train_entry",
            "--config",
            f"configs/{recipe}.yaml",
            "--validate-only",
            "training.lr_decay_style=WSD",
            f"training.{key}={value}",
        ],
    )
    with pytest.raises(ValueError, match=rf"^{key} must"):
        parse_config()


@pytest.mark.parametrize(
    ("recipe", "settings"),
    [
        ("sglang_qwen3_8b", ["lr_wsd_decay_ratio=1.1", "lr_wsd_decay_style=bad"]),
        ("sglang_qwen3_8b", ["lr_decay_style=WSD", "wsd_decay_ratio=1.1", "wsd_decay_style=bad"]),
        (
            "sglang_qwen3_8b_dflash",
            [
                "lr_decay_style=WSD",
                "lr_wsd_decay_ratio=1.1",
                "lr_wsd_decay_style=bad",
                "warmup_ratio=0",
                "wsd_decay_ratio=1",
                "wsd_decay_style=minus_sqrt",
            ],
        ),
    ],
)
def test_preflight_ignores_unused_wsd_settings(monkeypatch, recipe, settings):
    monkeypatch.chdir(ROOT)
    resolve_and_validate_config(
        config_path=f"configs/{recipe}.yaml",
        cli_args=[f"training.{setting}" for setting in settings],
    )


def _check(*overrides, recipe="sglang_qwen3_8b_dspark", launch=False):
    return resolve_and_validate_config(
        config_path=str(ROOT / "configs" / f"{recipe}.yaml"),
        cli_args=list(overrides),
        allow_target_autogenerate=launch,
        allow_remote_target_config=launch,
    )


EAGLE3_DRAFT = f"model.draft_model_config={ROOT / 'configs/draft_models/qwen3_8b_eagle3.json'}"


WSD = ("training.lr_decay_style=WSD", "training.wsd_decay_ratio=0.2")


@pytest.mark.parametrize("recipe", ["sglang_qwen3_8b", "sglang_qwen3_8b_dspark"])
@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (["training.warmup_ratio=2.0"], "warmup_ratio must be in"),
        (["training.warmup_ratio=1.0"], "warmup_ratio must be in"),
        (["training.warmup_ratio=-0.1"], "warmup_ratio must be in"),
        (["training.warmup_ratio=.nan"], "warmup_ratio must be in"),
        (["training.min_lr=1.0"], "min_lr must be in"),
        (["training.min_lr=-1e-6"], "min_lr must be in"),
        (["training.lr_decay_style=cosin"], "lr_decay_style must be one of"),
        (["training.lr_total_steps=0"], "lr_total_steps must be positive"),
        (["training.num_train_steps=0"], "num_train_steps must be positive"),
        (["training.num_train_steps=-1", WSD[0]], "num_train_steps must be positive"),
        (
            ["training.num_train_steps=0", "training.lr_total_steps=1000"],
            "num_train_steps must be positive",
        ),
        (["training.num_epochs=0"], "num_epochs must be positive"),
    ],
)
def test_preflight_rejects_learning_rates_that_the_scheduler_refuses(recipe, settings, message):
    with pytest.raises(ValueError, match=message):
        _check(*settings, recipe=recipe)


@pytest.mark.parametrize(
    ("warmup", "steps", "valid"),
    [
        (0.8, [], True),
        (0.81, [], False),
        (0.81, ["training.lr_total_steps=1000"], False),
        (0.81, ["training.num_train_steps=1000"], False),
        (0.81, ["training.lr_total_steps=2"], True),  # One step of each.
        (0.81, ["training.num_train_steps=2"], True),
        (0.81, ["training.lr_total_steps=2", "training.num_train_steps=1000"], True),
    ],
)
def test_preflight_agrees_with_the_scheduler_on_warmup_and_wsd_decay(warmup, steps, valid):
    settings = [*WSD, f"training.warmup_ratio={warmup}", *steps]
    if not valid:
        with pytest.raises(ValueError, match="wsd_decay_ratio .0.2. must not sum to more than 1"):
            _check(*settings)
        return
    _, args, _ = _check(*settings)
    total = args.lr_total_steps or args.num_train_steps or 1000
    decay_steps, decay_style = resolve_wsd_decay_params(args, total, prefer_dflash_keys=True)
    LRSchedulerWithWarmup(
        torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=args.learning_rate),
        max_lr=args.learning_rate,
        total_steps=total,
        warmup_steps=int(args.warmup_ratio * total),
        min_lr=args.min_lr,
        decay_style=args.lr_decay_style,
        wsd_decay_steps=decay_steps,
        wsd_decay_style=decay_style,
    )


@pytest.mark.parametrize("name", ["train_data_path", "eval_data_path"])
def test_preflight_rejects_missing_local_data(tmp_path, name):
    for missing in (tmp_path / "missing.jsonl", tmp_path / "missing_dir"):
        with pytest.raises(FileNotFoundError, match=f"dataset.{name} does not exist"):
            _check(f"dataset.{name}={missing}")
    with pytest.raises(ValueError, match=f"dataset.{name}: No supported dataset files"):
        _check(f"dataset.{name}={tmp_path}")
    (tmp_path / "rows.jsonl").write_text("{}\n")
    _check(f"dataset.{name}={tmp_path}")
    _check(f"dataset.{name}={tmp_path / 'rows.jsonl'}")
    _check(f"dataset.{name}=example-org/not-downloaded")


def test_preflight_requires_training_data():
    with pytest.raises(ValueError, match="dataset.train_data_path is not set"):
        _check("dataset.train_data_path=''")
    _check("dataset.eval_data_path=null")


@pytest.mark.parametrize("target", ["{tmp}/missing", "./missing", "~/missing", "a/b/missing"])
def test_preflight_rejects_a_missing_target_directory(tmp_path, target):
    with pytest.raises(FileNotFoundError, match="target_model_path is not a directory"):
        _check(f"model.target_model_path={target.format(tmp=tmp_path)}")


def test_preflight_accepts_hugging_face_targets_without_looking_them_up(tmp_path):
    for target in ("example-org/not-downloaded", "gpt2", tmp_path):
        _check(f"model.target_model_path={target}")
    with pytest.raises(ValueError, match="model.target_model_path is not set"):
        _check("model.target_model_path=''")


def test_offline_replay_does_not_need_the_dataset_paths_or_a_target_on_this_node(tmp_path):
    args = SimpleNamespace(
        target_model_path=str(tmp_path),
        inference_engine_type="offline",
        draft_model_config=str(ROOT / "torchspec/config/dspark_draft_config.json"),
        train_data_path="",
        eval_data_path="/missing/eval.jsonl",
    )
    assert validate_local_paths(args) == []
    args.target_model_path = "/missing"
    assert len(validate_local_paths(args)) == 1


@pytest.fixture
def pretokenized(tmp_path):
    path = tmp_path / "pretokenized.jsonl"
    path.write_text(json.dumps({"data_id": "a", "input_ids": [1, 2], "loss_mask": [0, 1]}) + "\n")
    return path


def test_eval_rows_with_a_conversation_under_their_own_key_need_the_target(pretokenized, tmp_path):
    rows = tmp_path / "eval.jsonl"
    row = json.loads(pretokenized.read_text()) | {"chat": [{"role": "user", "content": "hi"}]}
    rows.write_text(json.dumps(row) + "\n")
    settings = [
        "model.target_model_path=/missing",
        EAGLE3_DRAFT,
        f"dataset.train_data_path={pretokenized}",
        f"dataset.eval_data_path={rows}",
    ]
    _check(*settings, recipe="sglang_qwen3_8b")
    with pytest.raises(FileNotFoundError, match="not a directory: /missing"):
        _check(*settings, "dataset.eval_prompt_key=chat", recipe="sglang_qwen3_8b")


def test_a_missing_target_is_a_warning_if_this_node_may_not_need_it(pretokenized):
    for data in (pretokenized, "example-org/not-downloaded"):
        _, _, report = _check(
            "model.target_model_path=/missing",
            EAGLE3_DRAFT,
            f"dataset.train_data_path={data}",
            f"dataset.eval_data_path={data}",
            recipe="sglang_qwen3_8b",
            launch=True,
        )
        assert any("not a directory: /missing" in w for w in report.warnings)


@pytest.mark.parametrize(
    "settings",
    [
        ["dataset.train_data_path={rows}", "dataset.eval_data_path={samples}"],
        ["dataset.defer_tokenization=true"],  # Formatting loads the tokenizer too.
        ["dataset.rendering_backend=huggingface", "dataset.chat_template=unknown"],
        ["dataset.rendering_backend=huggingface", "dataset.chat_template=null"],
        ["dataset.renderer=unknown"],
    ],
)
def test_a_missing_target_is_an_error_if_this_node_tokenizes_any_data(pretokenized, settings):
    settings = [s.format(rows=pretokenized, samples=SAMPLES) for s in settings]
    with pytest.raises(FileNotFoundError, match="not a directory: /missing"):
        _check(
            "model.target_model_path=/missing", EAGLE3_DRAFT, *settings, recipe="sglang_qwen3_8b"
        )


@pytest.mark.parametrize(
    ("recipe", "settings"),
    [
        ("sglang_qwen3_8b_dspark", []),
        ("sglang_qwen3_8b", ["model.draft_model_config=null"]),
        (
            "sglang_qwen3_8b",
            [
                "model.draft_model_config=null",
                "inference.inference_engine_type=offline",
                "inference.offline.data_path=/capture",
            ],
        ),
    ],
)
def test_a_missing_target_is_an_error_if_this_node_reads_its_config(pretokenized, recipe, settings):
    data = [f"dataset.{split}_data_path={pretokenized}" for split in ("train", "eval")]
    with pytest.raises(FileNotFoundError, match="not a directory: /missing"):
        _check("model.target_model_path=/missing", *data, *settings, recipe=recipe)


def test_a_missing_target_is_a_warning_if_the_tokenized_data_is_cached(tmp_path, monkeypatch):
    settings = [
        "model.target_model_path=/missing",
        EAGLE3_DRAFT,
        "dataset.rendering_backend=huggingface",
        f"dataset.train_data_path={SAMPLES}",
        "dataset.eval_data_path=null",
        f"cache_dir={tmp_path}",
    ]
    recipe = "sglang_qwen3_8b"
    with pytest.raises(FileNotFoundError, match="not a directory: /missing"):
        _check(*settings, recipe=recipe)

    # The loader looks for its cache at the path that preflight checked.
    looked_for = []
    with monkeypatch.context() as patch:
        patch.setattr(validate_local_paths.__module__ + ".validate_local_paths", lambda args: [])
        _, args, _ = _check(*settings, recipe=recipe)
    real_path = dataset._tokenized_cache_path
    monkeypatch.setattr(
        dataset,
        "_tokenized_cache_path",
        lambda *a: looked_for.append(real_path(*a)) or looked_for[-1],
    )
    cached = Path(real_path(args, None))
    cached.parent.mkdir()
    torch.save([{"data_id": "a"}], cached)
    assert dataset.load_conversation_dataset(args) == [{"data_id": "a"}]
    _, _, report = _check(*settings, recipe=recipe, launch=True)
    assert looked_for == [str(cached), str(cached)]
    assert any("not a directory: /missing" in w for w in report.warnings)


def test_validate_only_reports_sources_and_avoids_snapshot_and_ray(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    out_dir = tmp_path / "preflight_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "torchspec.train_entry",
            "--config",
            "configs/sglang_qwen3_8b_dspark.yaml",
            "--validate-only",
            "--json",
            f"output_dir={out_dir}",
            "training.learning_rate=2.5e-4",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        parse_config()

    assert exc_info.value.code == 0
    assert not (out_dir / "config.yaml").exists()

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["algorithm"] == "DSpark"
    assert payload["checkpoint"]["mode"] == "scratch"
    assert payload["checkpoint"]["restores_optimizer"] is False

    entries = {item["key"]: item for item in payload["entries"]}
    assert entries["training.learning_rate"]["value"] == 2.5e-4
    assert entries["training.learning_rate"]["source"] == "cli"
    assert entries["training.dflash_block_size"]["value"] == 7
    assert (
        entries["training.dflash_block_size"]["source"]
        == "yaml:configs/sglang_qwen3_8b_dspark.yaml"
    )
    assert entries["training.placement_strategy"]["source"] == "default"
    assert entries["inference.aux_hidden_states_layers"]["value"] == [1, 9, 17, 25, 33]
    assert (
        entries["inference.aux_hidden_states_layers"]["source"]
        == "draft_config:torchspec/config/dspark_draft_config.json"
    )
    assert entries["training.global_batch_size"]["source"] == "derived"


def test_validate_only_cli_runs_on_cpu_without_ray_init_or_mooncake(tmp_path):
    """Subprocess check: --validate-only succeeds without importing mooncake or initializing Ray."""
    out_dir = tmp_path / "out"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    probe = (
        "import builtins, sys\n"
        "orig_import = builtins.__import__\n"
        "def guarded(name, *a, **kw):\n"
        "    if name == 'mooncake' or name.startswith('mooncake.'):\n"
        "        raise ImportError('mooncake blocked in CPU preflight test')\n"
        "    return orig_import(name, *a, **kw)\n"
        "builtins.__import__ = guarded\n"
        "import ray\n"
        "def forbid_ray_init(*a, **kw):\n"
        "    raise AssertionError('ray.init must not run during --validate-only')\n"
        "ray.init = forbid_ray_init\n"
        "sys.argv = [\n"
        "    'torchspec.train_entry',\n"
        "    '--config', 'configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml',\n"
        "    '--validate-only',\n"
        f"    'output_dir={out_dir}',\n"
        "]\n"
        "from torchspec.train_entry import parse_config\n"
        "parse_config()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Preflight validation PASSED." in proc.stdout
    assert not (out_dir / "config.yaml").exists()


# ---------------------------------------------------------------------------
# Unresolved `???` placeholders & positive controls for existing recipes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recipe", sorted(_PLACEHOLDER_RECIPE_OVERRIDES))
def test_placeholder_recipes_fail_until_missing_keys_are_supplied(monkeypatch, recipe):
    monkeypatch.chdir(ROOT)
    with pytest.raises(ValueError, match="Unresolved placeholder config key"):
        resolve_and_validate_config(config_path=recipe)


@pytest.mark.parametrize("recipe", _training_recipes())
def test_existing_training_recipes_pass_preflight(monkeypatch, recipe):
    """Positive controls across all runnable training recipes in configs/."""
    monkeypatch.chdir(ROOT)
    overrides = _PLACEHOLDER_RECIPE_OVERRIDES | _MISSING_DATA_RECIPE_OVERRIDES
    cli_args = overrides.get(recipe)
    _, flat_args, report = resolve_and_validate_config(config_path=recipe, cli_args=cli_args)
    assert report.algorithm in {"Eagle3", "AnchoredEagle3", "DFlash", "DFlash2", "DSpark"}
    assert report.checkpoint.mode == "scratch"
    assert flat_args.global_batch_size > 0
    assert "Preflight validation PASSED." in report.format_text()


# ---------------------------------------------------------------------------
# First-step health telemetry formatting
# ---------------------------------------------------------------------------


def test_write_training_metrics_includes_grad_norm_tokens_and_anchors():
    with (
        mock.patch("torchspec.controller.loop.logger.info") as mock_log,
        mock.patch("torchspec.controller.loop.get_tb_writer", return_value=None),
    ):
        loop._write_training_metrics(
            {
                "train/avg_loss": 2.5,
                "train/grad_norm": 0.75,
                "train/supervised_tokens": 128.0,
                "train/supervised_anchors": 32.0,
            },
            train_step=1,
            inference_step=1,
        )

    mock_log.assert_called_once()
    pattern, *args = mock_log.call_args.args
    assert pattern % tuple(args) == (
        "TRAIN_STEP step=1 loss=2.500000 grad_norm=0.75 supervised_tokens=128 anchors=32"
    )


def test_write_training_metrics_distinguishes_small_positive_grad_norm_from_zero():
    with (
        mock.patch("torchspec.controller.loop.logger.info") as mock_log,
        mock.patch("torchspec.controller.loop.get_tb_writer", return_value=None),
    ):
        loop._write_training_metrics(
            {"train/avg_loss": 2.5, "train/grad_norm": 1e-7}, train_step=1, inference_step=1
        )

    pattern, *args = mock_log.call_args.args
    value = (pattern % tuple(args)).split("grad_norm=", 1)[1].split()[0]
    assert float(value) == pytest.approx(1e-7)


def test_preflight_module_cli_exit_codes(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    assert preflight_main(["--config", "configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml"]) == 0
    assert "Preflight validation PASSED." in capsys.readouterr().out

    assert (
        preflight_main(
            [
                "--config",
                "configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
                "training.dspark_ce_loss_alpha=0",
                "training.dspark_l1_loss_alpha=0",
                "training.dspark_confidence_head_alpha=0",
            ]
        )
        == 1
    )
    assert "Preflight validation FAILED:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Review follow-up regressions (interpolations, nested list ???, no CUDA init, USP counts)
# ---------------------------------------------------------------------------


def test_cross_layer_cli_interpolation_resolves_without_error(monkeypatch):
    """CLI interpolations referencing YAML/default keys must not fail before merge."""
    monkeypatch.chdir(ROOT)
    config, flat_args, report = resolve_and_validate_config(
        config_path="configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
        cli_args=["training.min_lr=${training.learning_rate}"],
    )
    assert config.training.min_lr == pytest.approx(config.training.learning_rate)
    assert flat_args.min_lr == pytest.approx(flat_args.learning_rate)
    assert report.sources["training.min_lr"] == "cli"

    # An interpolation targeting an unresolved placeholder still raises a clean preflight error.
    with pytest.raises(ValueError, match=r"Unresolved placeholder config key\(s\).*learning_rate"):
        resolve_and_validate_config(
            config_path="configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
            cli_args=[
                "training.learning_rate=???",
                "training.min_lr=${training.learning_rate}",
            ],
        )


def test_nested_list_and_selector_dict_placeholders_are_rejected_and_overridable(
    tmp_path, monkeypatch
):
    """Unresolved `???` inside list-of-dict or list-of-scalar fields must fail preflight."""
    monkeypatch.chdir(ROOT)
    cfg_path = tmp_path / "custom_selector_missing.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "model:",
                "  target_model_path: Qwen/Qwen3-8B",
                "dataset:",
                f"  train_data_path: {SAMPLES}",
                "training:",
                "  placement_strategy: custom",
                "  training_node_selectors:",
                '    - "torchspec/node": ???',
                "inference:",
                "  inference_node_ips:",
                "    - 10.0.0.1",
                "    - ???",
                "output_dir: ''",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"training_node_selectors\[0\]\.torchspec/node") as exc:
        resolve_and_validate_config(config_path=str(cfg_path))
    assert "inference.inference_node_ips[1]" in str(exc.value)

    # Replacing the placeholder lists via CLI overrides clears those nested placeholders.
    _, flat_args, report = resolve_and_validate_config(
        config_path=str(cfg_path),
        cli_args=[
            'training.training_node_selectors=[{"torchspec/node":"trainer-0"}]',
            "inference.inference_node_ips=[10.0.0.1,10.0.0.2]",
        ],
    )
    assert list(flat_args.inference_node_ips) == ["10.0.0.1", "10.0.0.2"]
    assert report.sources["training.training_node_selectors"] == "cli"


@pytest.mark.parametrize(
    "config_rel",
    [
        "configs/ci/vllm_qwen3_8_27b_dspark_2gpu_smoke.yaml",
        "configs/ci/vllm_qwen3_8_27b_eagle3_2gpu_smoke.yaml",
    ],
)
def test_validate_only_does_not_initialize_cuda_when_gpus_are_visible(tmp_path, config_rel):
    """Subprocess check: --validate-only must never touch CUDA init even on GPU hosts."""
    out_dir = tmp_path / "out"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    probe = (
        "import runpy, sys, torch\n"
        "def forbid_cuda(*a, **kw):\n"
        "    raise AssertionError('CUDA initialization is forbidden during --validate-only')\n"
        "torch.cuda.is_available = lambda: True\n"
        "torch.cuda._lazy_init = forbid_cuda\n"
        "torch.cuda.init = forbid_cuda\n"
        "torch.cuda.get_device_capability = forbid_cuda\n"
        "torch.cuda.current_device = forbid_cuda\n"
        "sys.argv = [\n"
        "    'torchspec.train_entry',\n"
        f"    '--config', {config_rel!r},\n"
        "    '--validate-only',\n"
        f"    'output_dir={out_dir}',\n"
        "]\n"
        "try:\n"
        "    runpy.run_module('torchspec.train_entry', run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    if exc.code != 0:\n"
        "        raise SystemExit(exc.code)\n"
        "import torchspec.models.draft.llama3_eagle\n"
        "raise SystemExit(0)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Preflight validation PASSED." in proc.stdout
    assert not (out_dir / "config.yaml").exists()


@pytest.fixture
def eagle3_metric_trainer(monkeypatch):
    """Build the metrics code path with a CPU-only Mooncake import stub."""
    mooncake = ModuleType("mooncake")
    mooncake.__path__ = []
    mooncake_store = ModuleType("mooncake.store")
    mooncake_store.MooncakeDistributedStore = type("MooncakeDistributedStore", (), {})
    mooncake_store.ReplicateConfig = type("ReplicateConfig", (), {})
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "mooncake", mooncake)
        imports.setitem(sys.modules, "mooncake.store", mooncake_store)
        from torchspec.training.eagle3_trainer import Eagle3Trainer

    monkeypatch.setattr("torchspec.training.eagle3_trainer.dist.get_rank", lambda: 0)
    trainer = object.__new__(Eagle3Trainer)
    trainer.args = SimpleNamespace(attention_backend="usp", sp_size=4, eagle3_num_anchors=0)
    trainer._ploss_weights = (1.0, 1.0)
    trainer._ploss_weight_sum = 2.0
    return trainer


def _eagle3_train_metrics(trainer):
    """Compute metrics for two depths with 400 and 320 globally summed loss positions."""
    # Packed values are vloss, correct, counts, alpha, then grad norm.
    values = [1.0, 2.0, 200.0, 160.0, 400.0, 320.0, 200.0, 160.0, 0.5]
    return trainer._build_train_metrics(values, num_depths=2, metric_step=1, learning_rate=1e-4)


def test_eagle3_supervised_tokens_uses_configured_usp_size(eagle3_metric_trainer):
    metrics = _eagle3_train_metrics(eagle3_metric_trainer)

    assert metrics["train/supervised_tokens"] == pytest.approx(180.0)
    assert metrics["train/acc_0"] == pytest.approx(0.5)


def test_eagle3_supervised_tokens_prefers_live_usp_group(eagle3_metric_trainer, monkeypatch):
    eagle3_metric_trainer.eagle3 = SimpleNamespace(_usp_sp_group=object())
    monkeypatch.setattr("torchspec.training.eagle3_trainer.dist.is_initialized", lambda: True)
    monkeypatch.setattr("torchspec.training.eagle3_trainer.dist.get_world_size", lambda group: 2)

    assert _eagle3_train_metrics(eagle3_metric_trainer)["train/supervised_tokens"] == pytest.approx(
        360.0
    )


def test_eagle3_supervised_tokens_uses_full_count_without_group(eagle3_metric_trainer):
    eagle3_metric_trainer.eagle3 = SimpleNamespace(_usp_sp_group=None)

    assert _eagle3_train_metrics(eagle3_metric_trainer)["train/supervised_tokens"] == pytest.approx(
        720.0
    )


def test_eagle3_sdpa_supervised_tokens_uses_full_count(eagle3_metric_trainer):
    eagle3_metric_trainer.args = SimpleNamespace(
        attention_backend="sdpa", sp_size=1, eagle3_num_anchors=0
    )

    assert _eagle3_train_metrics(eagle3_metric_trainer)["train/supervised_tokens"] == pytest.approx(
        720.0
    )


def test_anchored_eagle3_reports_full_token_and_anchor_counts(eagle3_metric_trainer):
    eagle3_metric_trainer.args = SimpleNamespace(
        attention_backend="flex_attention", eagle3_num_anchors=64
    )
    metrics = _eagle3_train_metrics(eagle3_metric_trainer)

    assert metrics["train/supervised_tokens"] == pytest.approx(720.0)
    assert metrics["train/supervised_anchors"] == pytest.approx(400.0)
