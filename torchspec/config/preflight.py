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

"""CPU-only training config resolution, validation, and preflight reporting.

This module is intentionally free of Ray, CUDA, and Mooncake store imports so
``--validate-only`` and ``--print-config-only`` can execute the exact same
config resolution and cross-component checks as a normal training launch before
Ray initialization or GPU allocation.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.errors import InterpolationToMissingValueError, MissingMandatoryValue

from torchspec.config.train_config import (
    Config,
    _save_config_snapshot,
    config_to_flat_args,
    load_config,
)
from torchspec.config.utils import generate_draft_model_config
from torchspec.data.dataset import needs_target_tokenizer
from torchspec.data.utils import (
    is_local_data_path,
    local_directory_data_files,
)
from torchspec.models.draft.auto import AutoDraftModelConfig
from torchspec.models.draft.deepseek_v41 import DeepseekV41DraftConfig
from torchspec.models.draft.dflash import DFlashConfig, build_target_layer_ids
from torchspec.models.draft.dflash2 import DFlash2Config
from torchspec.models.draft.dspark import DSparkConfig
from torchspec.models.draft.moe import refuse_moe_serving
from torchspec.models.ops.anchors import validate_anchor_trim
from torchspec.models.ops.loss import validate_dflash_loss_weights, validate_dspark_loss_weights
from torchspec.offline.dataset import (
    OfflineDataset,
    check_training_capture,
    configure_offline_args,
)
from torchspec.offline.shards import (
    SHARD_INDEX_FILE,
    ShardIndex,
    open_training_dataset,
    read_shard,
)
from torchspec.offline.vocab_mapping import load_vocab_mapping
from torchspec.training.checkpoint import resolve_initial_draft_checkpoint
from torchspec.training.lr_scheduler import validate_lr_config
from torchspec.utils.logging import logger
from torchspec.utils.misc import resolve_target_num_hidden_layers

_VALID_DFLASH_LOSS_OBJECTIVES = frozenset({"decay", "dpace"})
_VALID_EAGLE3_LOSS_TYPES = frozenset({"forward_kl", "lk_alpha", "lk_lambda"})
_CUSTOM_PLACEMENT_FIELDS = (
    "training_node_ips",
    "inference_node_ips",
    "training_node_selectors",
    "inference_node_selectors",
)


@dataclass(frozen=True)
class PreflightEntry:
    """One resolved effective value and where it came from."""

    section: str
    key: str
    value: Any
    source: str


@dataclass(frozen=True)
class CheckpointPlan:
    """Resolved checkpoint startup mode for a training run.

    For ``resume``, optimizer state is required and scheduler and RNG state are
    optional. The plan describes available artifacts before the trainer loads them.
    """

    mode: str
    restores_optimizer: bool
    resolved_path: str | None = None
    resolved_optimizer_path: str | None = None
    iteration: int | None = None
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return the checkpoint plan as a dictionary."""
        return {
            "mode": self.mode,
            "restores_optimizer": self.restores_optimizer,
            "resolved_path": self.resolved_path,
            "resolved_optimizer_path": self.resolved_optimizer_path,
            "iteration": self.iteration,
            "details": self.details,
        }


@dataclass
class PreflightReport:
    """Structured result of CPU-only config resolution and preflight checks."""

    algorithm: str
    entries: list[PreflightEntry]
    checkpoint: CheckpointPlan
    sources: dict[str, str]
    warnings: list[str] = field(default_factory=list)

    def get(self, key: str) -> PreflightEntry | None:
        """Return the entry matching key exactly, or None if the key is absent."""
        for entry in self.entries:
            if entry.key == key:
                return entry
        return None

    def to_dict(self) -> dict[str, Any]:
        """Return the successful report as a dictionary with plain Python values."""
        return {
            "status": "ok",
            "algorithm": self.algorithm,
            "checkpoint": self.checkpoint.to_dict(),
            "entries": [
                {
                    "section": entry.section,
                    "key": entry.key,
                    "value": _to_plain(entry.value),
                    "source": entry.source,
                }
                for entry in self.entries
            ],
            "warnings": list(self.warnings),
            "sources": dict(self.sources),
        }

    def format_text(self) -> str:
        """Format the report by section with source labels, warnings, and status."""
        lines = [
            f"TorchSpec Training Preflight (algorithm={self.algorithm})",
            "=" * 68,
        ]
        section_order: list[str] = []
        grouped: dict[str, list[PreflightEntry]] = {}
        for entry in self.entries:
            if entry.section not in grouped:
                section_order.append(entry.section)
                grouped[entry.section] = []
            grouped[entry.section].append(entry)

        for section in section_order:
            lines.append(f"\n[{section}]")
            key_width = max(len(entry.key) for entry in grouped[section])
            for entry in grouped[section]:
                val_str = _format_value(entry.value)
                lines.append(f"  {entry.key:<{key_width}} = {val_str}  [{entry.source}]")

        if self.warnings:
            lines.append("\n[Warnings]")
            for warning in self.warnings:
                lines.append(f"  - {warning}")

        lines.append("\nPreflight validation PASSED.")
        return "\n".join(lines)


def _to_plain(value: Any) -> Any:
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_to_plain(v) for v in value]
    if isinstance(value, list):
        return [_to_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_plain(v) for k, v in value.items()}
    return value


def _format_value(value: Any) -> str:
    plain = _to_plain(value)
    if plain is None:
        return "null"
    if isinstance(plain, bool):
        return "true" if plain else "false"
    if isinstance(plain, (list, dict)):
        return json.dumps(plain)
    return str(plain)


def _walk_node(
    node: Any,
    prefix: str,
    *,
    present: set[str],
    exact_cleared: set[str],
    replaced: set[str],
    missing: set[str],
    resolve_interpolations: bool = False,
) -> None:
    """Traverse dicts and lists in an OmegaConf tree without eager cross-layer resolution."""
    if OmegaConf.is_dict(node):
        for key in node.keys():
            full = f"{prefix}.{key}" if prefix else str(key)
            if not resolve_interpolations and OmegaConf.is_interpolation(node, key):
                present.add(full)
                exact_cleared.add(full)
                replaced.add(full)
                continue
            if OmegaConf.is_missing(node, key):
                missing.add(full)
                continue
            if OmegaConf.is_interpolation(node, key):
                try:
                    val = node[key]
                except (MissingMandatoryValue, InterpolationToMissingValueError):
                    missing.add(full)
                    continue
                present.add(full)
                exact_cleared.add(full)
                if OmegaConf.is_dict(val) or OmegaConf.is_list(val):
                    if OmegaConf.is_list(val):
                        replaced.add(full)
                    _walk_node(
                        val,
                        full,
                        present=present,
                        exact_cleared=exact_cleared,
                        replaced=replaced,
                        missing=missing,
                        resolve_interpolations=resolve_interpolations,
                    )
                else:
                    replaced.add(full)
                continue
            val = node[key]
            if OmegaConf.is_dict(val):
                # A concrete mapping resolves a placeholder at the exact same
                # path (whether empty or non-empty) while preserving OmegaConf's
                # key-by-key dict merge semantics for nested descendants.
                exact_cleared.add(full)
                if len(val) > 0:
                    _walk_node(
                        val,
                        full,
                        present=present,
                        exact_cleared=exact_cleared,
                        replaced=replaced,
                        missing=missing,
                        resolve_interpolations=resolve_interpolations,
                    )
                else:
                    present.add(full)
            elif OmegaConf.is_list(val):
                present.add(full)
                exact_cleared.add(full)
                replaced.add(full)
                _walk_node(
                    val,
                    full,
                    present=present,
                    exact_cleared=exact_cleared,
                    replaced=replaced,
                    missing=missing,
                    resolve_interpolations=resolve_interpolations,
                )
            else:
                present.add(full)
                exact_cleared.add(full)
                replaced.add(full)
    elif OmegaConf.is_list(node):
        for idx in range(len(node)):
            full = f"{prefix}[{idx}]"
            if not resolve_interpolations and OmegaConf.is_interpolation(node, idx):
                present.add(full)
                exact_cleared.add(full)
                replaced.add(full)
                continue
            if OmegaConf.is_missing(node, idx):
                missing.add(full)
                continue
            if OmegaConf.is_interpolation(node, idx):
                try:
                    val = node[idx]
                except (MissingMandatoryValue, InterpolationToMissingValueError):
                    missing.add(full)
                    continue
                present.add(full)
                exact_cleared.add(full)
                if OmegaConf.is_dict(val) or OmegaConf.is_list(val):
                    if OmegaConf.is_list(val):
                        replaced.add(full)
                    _walk_node(
                        val,
                        full,
                        present=present,
                        exact_cleared=exact_cleared,
                        replaced=replaced,
                        missing=missing,
                        resolve_interpolations=resolve_interpolations,
                    )
                else:
                    replaced.add(full)
                continue
            val = node[idx]
            if OmegaConf.is_dict(val) or OmegaConf.is_list(val):
                exact_cleared.add(full)
                if OmegaConf.is_list(val):
                    replaced.add(full)
                _walk_node(
                    val,
                    full,
                    present=present,
                    exact_cleared=exact_cleared,
                    replaced=replaced,
                    missing=missing,
                    resolve_interpolations=resolve_interpolations,
                )
            else:
                present.add(full)
                exact_cleared.add(full)
                replaced.add(full)


def _walk_leaf_keys(
    node: Any,
    prefix: str = "",
    *,
    resolve_interpolations: bool = False,
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Return ``(present_keys, exact_cleared, replaced_subtrees, missing_keys)``."""
    present: set[str] = set()
    exact_cleared: set[str] = set()
    replaced: set[str] = set()
    missing: set[str] = set()
    _walk_node(
        node,
        prefix,
        present=present,
        exact_cleared=exact_cleared,
        replaced=replaced,
        missing=missing,
        resolve_interpolations=resolve_interpolations,
    )
    return present, exact_cleared, replaced, missing


def _clear_overridden(
    unresolved: set[str],
    exact_cleared: set[str],
    replaced_subtrees: set[str],
) -> set[str]:
    """Drop placeholders superseded at the same path or via a replaced container."""
    return {
        key
        for key in unresolved
        if key not in exact_cleared
        and key not in replaced_subtrees
        and not any(key.startswith(f"{p}.") or key.startswith(f"{p}[") for p in replaced_subtrees)
    }


def _find_unresolved_placeholders(
    *,
    config_path: str | None,
    cli_args: list[str] | None,
    base_config: DictConfig | None,
    merged_config: DictConfig,
) -> list[str]:
    """Detect ``???`` (MISSING) keys left unresolved after applying overrides.

    ``OmegaConf.merge(schema, file_config)`` silently keeps concrete dataclass
    defaults (such as ``""`` or ``None``) when a YAML file writes ``???`` over
    a typed schema field. Checking the raw layers catches those forgotten
    placeholders before launch while traversing both dicts and lists.
    """
    unresolved: set[str] = set()
    if base_config is not None:
        _, base_exact, base_replaced, base_missing = _walk_leaf_keys(
            base_config, resolve_interpolations=False
        )
        unresolved = _clear_overridden(unresolved, base_exact, base_replaced) | base_missing

    if config_path is not None:
        file_config = OmegaConf.load(config_path)
        _, file_exact, file_replaced, file_missing = _walk_leaf_keys(
            file_config, resolve_interpolations=False
        )
        unresolved = _clear_overridden(unresolved, file_exact, file_replaced) | file_missing

    if cli_args:
        cli_config = OmegaConf.from_dotlist(cli_args)
        _, cli_exact, cli_replaced, cli_missing = _walk_leaf_keys(
            cli_config, resolve_interpolations=False
        )
        unresolved = _clear_overridden(unresolved, cli_exact, cli_replaced) | cli_missing

    _, _, _, merged_missing = _walk_leaf_keys(merged_config, resolve_interpolations=True)
    unresolved |= merged_missing
    return sorted(unresolved)


def collect_config_sources(
    *,
    config_path: str | None = None,
    cli_args: list[str] | None = None,
    base_config: DictConfig | None = None,
) -> dict[str, str]:
    """Record the highest-priority provenance source for each dotted config key."""
    sources: dict[str, str] = {}

    schema_present, _, _, _ = _walk_leaf_keys(OmegaConf.structured(Config))
    for key in schema_present:
        sources[key] = "default"

    if base_config is not None:
        base_present, _, _, _ = _walk_leaf_keys(base_config)
        for key in base_present:
            sources[key] = "base_config"

    if config_path is not None:
        file_config = OmegaConf.load(config_path)
        file_present, _, _, _ = _walk_leaf_keys(file_config)
        yaml_label = f"yaml:{config_path}"
        for key in file_present:
            sources[key] = yaml_label

    if cli_args:
        cli_config = OmegaConf.from_dotlist(cli_args)
        cli_present, _, _, _ = _walk_leaf_keys(cli_config)
        for key in cli_present:
            sources[key] = "cli"

    return sources


def resolve_batch_size(args: argparse.Namespace) -> None:
    """Derive dp_size, per_dp_rank_batch_size, and global_batch_size."""
    world_size = args.training_num_nodes * args.training_num_gpus_per_node
    if getattr(args, "attention_backend", None) == "usp":
        sp_size = getattr(args, "sp_ulysses_size", 1) * getattr(args, "sp_ring_size", 1)
        if sp_size <= 0:
            raise ValueError(f"USP requires positive sp_size, got {sp_size}")
        if world_size % sp_size != 0:
            raise ValueError(
                f"world_size ({world_size}) must be divisible by USP sp_size ({sp_size})"
            )
        dp_size = getattr(args, "dp_size", None) or (world_size // sp_size)
        if dp_size * sp_size != world_size:
            raise ValueError(
                f"dp_size ({dp_size}) * sp_size ({sp_size}) must equal world_size ({world_size})"
            )
        args.dp_size = dp_size
        args.sp_size = sp_size
        args.per_dp_rank_batch_size = 1
    else:
        dp_size = getattr(args, "dp_size", None) or world_size
        args.dp_size = dp_size
        sp_size = getattr(args, "sp_size", None)
        if sp_size is not None and sp_size != 1:
            raise NotImplementedError(
                f"Sequence parallel is not yet supported (got sp_size={sp_size})"
            )
        sp_size = sp_size or 1
        args.per_dp_rank_batch_size = args.micro_batch_size * sp_size

    accumulation_steps = getattr(args, "draft_accumulation_steps", 1)
    args.global_batch_size = args.per_dp_rank_batch_size * dp_size * accumulation_steps


def validate_usp_args(args: argparse.Namespace) -> None:
    """Check supported USP launch settings and skip other attention backends.

    Args:
        args: Flattened launch settings, including the sequence-parallel size.

    Raises:
        ValueError: USP is paired with an inference engine other than SGLang.
        NotImplementedError: The sequence-parallel size is at most one, the
            FSDP strategy differs from REPLICATE, or the micro-batch size differs
            from one.
    """
    if getattr(args, "attention_backend", None) != "usp":
        return

    sp_size = getattr(args, "sp_size", None)
    if sp_size is None:
        sp_size = getattr(args, "sp_ulysses_size", 1) * getattr(args, "sp_ring_size", 1)
    if sp_size <= 1:
        raise NotImplementedError(f"USP requires sp_size > 1, got {sp_size}")

    inference_engine_type = getattr(args, "inference_engine_type", "sgl")
    if inference_engine_type != "sgl":
        raise ValueError(
            f"USP currently only supports inference_engine_type=sgl, got {inference_engine_type}"
        )

    fsdp_strategy = getattr(args, "fsdp_strategy", "REPLICATE").upper()
    if fsdp_strategy != "REPLICATE":
        raise NotImplementedError(
            f"USP currently only supports fsdp_strategy=REPLICATE, got {fsdp_strategy}"
        )

    micro_batch_size = getattr(args, "micro_batch_size", 1)
    if micro_batch_size != 1:
        raise NotImplementedError(
            f"USP currently only supports micro_batch_size=1, got {micro_batch_size}"
        )


def _has_value(value: Any) -> bool:
    return value is not None and value != [] and value != {}


def validate_placement_args(args: argparse.Namespace) -> None:
    """Validate placement_strategy consistency without initializing Ray."""
    placement_strategy = getattr(args, "placement_strategy", "training_first")
    valid_strategies = ("training_first", "inference_first", "custom")
    if placement_strategy not in valid_strategies:
        raise ValueError(
            f"Unsupported training.placement_strategy={placement_strategy!r}; "
            f"expected one of {valid_strategies}"
        )
    has_custom_fields = any(
        _has_value(getattr(args, field_name, None)) for field_name in _CUSTOM_PLACEMENT_FIELDS
    )
    if placement_strategy != "custom" and has_custom_fields:
        raise ValueError(
            "Custom placement fields require training.placement_strategy=custom. "
            f"Got placement_strategy={placement_strategy!r}."
        )
    if _has_value(getattr(args, "training_node_ips", None)) and _has_value(
        getattr(args, "training_node_selectors", None)
    ):
        raise ValueError(
            "Specify either training.training_node_ips or training.training_node_selectors, "
            "not both."
        )
    if _has_value(getattr(args, "inference_node_ips", None)) and _has_value(
        getattr(args, "inference_node_selectors", None)
    ):
        raise ValueError(
            "Specify either inference.inference_node_ips or inference.inference_node_selectors, "
            "not both."
        )


def _draft_target_depth_is_explicit(args: argparse.Namespace, draft_model_config: Any) -> bool:
    """Return whether ``target_num_hidden_layers`` was explicitly declared on the draft config.

    ``DFlashConfig.__init__`` defaults an omitted ``target_num_hidden_layers`` to ``36``,
    whereas ``DFlashDraftModel.__init__`` ignores that default whenever explicit
    ``target_layer_ids`` are supplied. Inspecting the source JSON distinguishes an
    omitted default from an explicit ``target_num_hidden_layers: 36`` without adding
    non-schema attributes to ``PretrainedConfig``.
    """

    if isinstance(draft_model_config, DFlash2Config):
        return True
    if getattr(draft_model_config, "target_num_hidden_layers", None) is None:
        return False

    draft_config_path = getattr(args, "draft_model_config", None)
    if draft_config_path and isinstance(draft_config_path, str):
        path = Path(draft_config_path).expanduser()
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return (
                        "target_num_hidden_layers" in raw
                        and raw["target_num_hidden_layers"] is not None
                    )
            except (OSError, UnicodeError, json.JSONDecodeError):
                pass
    return True


def expected_dflash_target_layer_ids(
    draft_model_config: Any,
    *,
    target_num_hidden_layers: int | None,
    default_num_target_layers: int = 5,
) -> tuple[list[int] | None, bool]:
    """Return ``(layer_ids, is_explicit)`` expected by a DFlash-family draft config.

    Use the target depth established by preflight. Return ``(None, False)``
    when the draft supplies neither explicit IDs nor a usable target depth.
    """

    explicit_ids = getattr(draft_model_config, "target_layer_ids", None)
    if explicit_ids is not None:
        return [int(layer_id) for layer_id in explicit_ids], True

    raw_num_target = getattr(draft_model_config, "num_target_layers", None)
    num_target = int(default_num_target_layers if raw_num_target is None else raw_num_target)
    if num_target <= 0:
        raise ValueError(f"num_target_layers must be positive, got {num_target}.")
    if target_num_hidden_layers is None:
        return None, False
    target_num_hidden = int(target_num_hidden_layers)
    if target_num_hidden <= 0:
        raise ValueError(f"target_num_hidden_layers must be positive, got {target_num_hidden}.")
    return build_target_layer_ids(num_target, target_num_hidden), False


def _validate_draft_attention_schedule(draft_model_config: Any, algo: str) -> None:
    """Validate draft layer_types and sliding_window without building modules."""
    num_hidden_layers = int(getattr(draft_model_config, "num_hidden_layers", 1))
    layer_types = list(getattr(draft_model_config, "layer_types", []) or [])
    if layer_types and len(layer_types) != num_hidden_layers:
        raise ValueError(
            f"{algo} layer_types must contain one entry per draft layer, got "
            f"{len(layer_types)} for {num_hidden_layers} layers"
        )
    attention_types = set(layer_types or ["full_attention"])
    if not attention_types <= {"full_attention", "sliding_attention"}:
        raise ValueError(f"Unsupported {algo} layer types: {sorted(attention_types)}")
    if "sliding_attention" in attention_types:
        sliding_window = getattr(draft_model_config, "sliding_window", None)
        if sliding_window is None:
            raise ValueError(
                f"{algo} sliding_attention layers require an explicit positive sliding_window"
            )
        if int(sliding_window) < 1:
            raise ValueError(f"sliding_window must be positive, got {sliding_window}")


def _resolve_dflash_target_depths(
    args: argparse.Namespace,
    draft_model_config: Any,
    *,
    algo: str,
    fetch_target_config: bool,
    require_target_config: bool,
) -> tuple[int | None, int | None]:
    """Return the draft-declared and target-resolved decoder depths."""
    raw_target_num_hidden = getattr(draft_model_config, "target_num_hidden_layers", None)
    depth_is_explicit = _draft_target_depth_is_explicit(args, draft_model_config)
    declared_depth = (
        int(raw_target_num_hidden)
        if depth_is_explicit and raw_target_num_hidden is not None
        else None
    )
    target_path = getattr(args, "target_model_path", None)
    resolved_target_depth = resolve_target_num_hidden_layers(
        args, local_files_only=not fetch_target_config
    )
    if resolved_target_depth is None and require_target_config and target_path:
        raise ValueError(
            f"Could not resolve {algo} target model depth from model.target_model_path="
            f"{target_path!r}. Supply a readable target config before launching training."
        )
    if (
        declared_depth is not None
        and resolved_target_depth is not None
        and declared_depth != resolved_target_depth
    ):
        raise ValueError(
            f"{algo} draft config target_num_hidden_layers={declared_depth} does not match "
            f"target model depth {resolved_target_depth} from {target_path!r}."
        )
    return declared_depth, resolved_target_depth


def _configure_dflash_capture(
    args: argparse.Namespace,
    draft_model_config: Any,
    *,
    algo: str,
    engine_type: str,
    allow_remote_target_config: bool,
    warnings: list[str] | None,
) -> dict[str, str]:
    """Validate and resolve draft capture layers and label their provenance."""
    derived_sources: dict[str, str] = {}
    num_target_attr = "dspark_num_target_layers" if algo == "DSpark" else "dflash_num_target_layers"
    raw_configured_num_target = getattr(args, num_target_attr, None)
    raw_draft_num_target = getattr(draft_model_config, "num_target_layers", None)
    draft_num_target_was_null = raw_draft_num_target is None
    if draft_num_target_was_null:
        # Mirror DFlashTrainer.init_model() (inherited by DSparkTrainer): fill a
        # missing/null draft num_target_layers from the corresponding training
        # setting (default 5) before deriving layer IDs or validating counts.
        draft_num_target_layers = (
            int(raw_configured_num_target) if raw_configured_num_target is not None else 5
        )
    else:
        draft_num_target_layers = int(raw_draft_num_target)

    if draft_num_target_layers <= 0:
        raise ValueError(
            f"{algo} draft config num_target_layers must be positive, "
            f"got {draft_num_target_layers}."
        )

    declared_depth, resolved_target_depth = _resolve_dflash_target_depths(
        args,
        draft_model_config,
        algo=algo,
        fetch_target_config=allow_remote_target_config,
        # Offline training starts no engine here, so only the trainers must be able to read it.
        require_target_config=allow_remote_target_config and engine_type != "offline",
    )
    target_path = getattr(args, "target_model_path", None)
    effective_target_num_hidden = (
        declared_depth if resolved_target_depth is None else resolved_target_depth
    )

    expected_layer_ids, is_explicit_ids = expected_dflash_target_layer_ids(
        draft_model_config,
        default_num_target_layers=draft_num_target_layers,
        target_num_hidden_layers=effective_target_num_hidden,
    )
    if resolved_target_depth is None and declared_depth is not None and warnings is not None:
        warnings.append(
            f"{algo} target model depth could not be checked locally for {target_path!r}; "
            f"using draft target_num_hidden_layers={declared_depth} for this preflight."
        )

    if expected_layer_ids is not None:
        if not expected_layer_ids:
            raise ValueError(f"{algo} draft config target_layer_ids must not be empty.")

        if effective_target_num_hidden is not None:
            invalid_ids = [
                layer_id
                for layer_id in expected_layer_ids
                if not 0 <= layer_id < effective_target_num_hidden
            ]
            if invalid_ids:
                raise ValueError(
                    f"{algo} target_layer_ids must be in [0, {effective_target_num_hidden}), "
                    f"got {invalid_ids}."
                )
            final_decoder_layer = effective_target_num_hidden - 1
            if engine_type == "vllm" and final_decoder_layer in expected_layer_ids:
                raise ValueError(
                    f"{algo} target_layer_ids cannot include the final decoder layer "
                    f"{final_decoder_layer} with vLLM, which reserves it for the last hidden state."
                )
        else:
            invalid_ids = [layer_id for layer_id in expected_layer_ids if layer_id < 0]
            if invalid_ids:
                raise ValueError(
                    f"{algo} target_layer_ids must be non-negative, got {invalid_ids}."
                )
            if warnings is not None and is_explicit_ids:
                warnings.append(
                    f"{algo} draft config omits target_num_hidden_layers (or sets it to null), "
                    f"and model.target_model_path={getattr(args, 'target_model_path', None)!r} "
                    "could not be read locally; upper-bound validation for explicit "
                    "target_layer_ids is deferred until launch."
                )

        if draft_num_target_layers != len(expected_layer_ids):
            if draft_num_target_was_null:
                raise ValueError(
                    f"training.{num_target_attr} ({draft_num_target_layers}) must match "
                    f"len(target_layer_ids) ({len(expected_layer_ids)}) when {algo} draft config "
                    "num_target_layers is null."
                )
            raise ValueError(
                f"{algo} draft config num_target_layers ({draft_num_target_layers}) must match "
                f"len(target_layer_ids) ({len(expected_layer_ids)})."
            )

    configured_num_target_layers = int(
        draft_num_target_layers if raw_configured_num_target is None else raw_configured_num_target
    )
    if algo == "DSpark":
        if configured_num_target_layers != draft_num_target_layers:
            raise ValueError(
                "training.dspark_num_target_layers must match the draft config's "
                f"num_target_layers ({configured_num_target_layers} != {draft_num_target_layers})."
            )
    else:
        if configured_num_target_layers != draft_num_target_layers:
            field_desc = (
                "dflash_config.target_layer_ids"
                if algo == "DFlash2"
                else "the draft config's num_target_layers"
            )
            raise ValueError(
                f"training.dflash_num_target_layers must match the number of {field_desc} "
                f"({configured_num_target_layers} != {draft_num_target_layers})."
            )

    aux_layers = getattr(args, "aux_hidden_states_layers", None)
    actual_layer_ids = [int(layer_id) for layer_id in aux_layers] if aux_layers else []
    capture_layer_ids = expected_layer_ids if expected_layer_ids is not None else actual_layer_ids
    if engine_type == "vllm" and any(
        previous >= current for previous, current in zip(capture_layer_ids, capture_layer_ids[1:])
    ):
        # vLLM emits taps in decoder order. The connector labels them in config order.
        raise ValueError(
            f"{algo} vLLM capture layers must be strictly ascending, got {capture_layer_ids}. "
            "Check draft target_layer_ids and inference.aux_hidden_states_layers."
        )

    if expected_layer_ids is not None:
        if not actual_layer_ids:
            args.aux_hidden_states_layers = list(expected_layer_ids)
            draft_ref = getattr(args, "draft_model_config", None) or "draft_config"
            if is_explicit_ids:
                aux_source = f"draft_config:{draft_ref}"
            elif resolved_target_depth is not None:
                aux_source = f"derived(draft_config:{draft_ref}, target_model_path)"
            else:
                aux_source = f"derived(draft_config:{draft_ref})"
            derived_sources["inference.aux_hidden_states_layers"] = aux_source
            logger.info("%s: set aux_hidden_states_layers = %s", algo, expected_layer_ids)
        else:
            if actual_layer_ids != expected_layer_ids:
                expected_label = (
                    "dflash_config.target_layer_ids"
                    if algo == "DFlash2"
                    else "draft config target_layer_ids"
                )
                raise ValueError(
                    f"inference.aux_hidden_states_layers must match {expected_label} "
                    f"({actual_layer_ids} != {expected_layer_ids})."
                )
    else:
        if actual_layer_ids:
            if len(actual_layer_ids) != draft_num_target_layers:
                raise ValueError(
                    "inference.aux_hidden_states_layers length must match "
                    f"num_target_layers ({len(actual_layer_ids)} != {draft_num_target_layers})."
                )
            invalid_ids = [layer_id for layer_id in actual_layer_ids if layer_id < 0]
            if invalid_ids:
                raise ValueError(
                    f"{algo} inference.aux_hidden_states_layers must be non-negative, "
                    f"got {invalid_ids}."
                )
        if warnings is not None:
            outcome = "exact capture-layer derivation and equality check are deferred until launch."
            if allow_remote_target_config and engine_type == "offline":
                # An offline launch has no later step that compares the layers.
                outcome = (
                    "the offline capture is only compared with inference.aux_hidden_states_layers."
                    if actual_layer_ids
                    else "the layers of the offline capture are not compared with the ones "
                    "training expects."
                )
            warnings.append(
                f"{algo} draft config provides neither target_layer_ids nor a target depth, "
                "and model.target_model_path="
                f"{getattr(args, 'target_model_path', None)!r} could not be read locally; {outcome}"
            )

    if draft_num_target_was_null:
        draft_model_config.num_target_layers = draft_num_target_layers
    draft_model_config.target_num_hidden_layers = effective_target_num_hidden

    return derived_sources


def _reads_last_hidden_states(args: argparse.Namespace, draft_model_config: Any) -> bool:
    """Whether the training objective needs the target's last hidden states."""
    if isinstance(draft_model_config, DSparkConfig):
        return float(getattr(args, "dspark_l1_loss_alpha", 0.9)) > 0.0 or (
            bool(getattr(draft_model_config, "enable_confidence_head", False))
            and float(getattr(args, "dspark_confidence_head_alpha", 1.0)) > 0.0
        )
    if isinstance(draft_model_config, DFlashConfig):
        return float(getattr(args, "dflash_l1_loss_alpha", 0.0)) > 0.0
    return True  # EAGLE3, also without a config: the launch then generates one.


def _rows_to_check(
    dataset: OfflineDataset | ShardIndex, args: argparse.Namespace, shard_id: str | None = None
) -> list[dict[str, Any]]:
    """The first and the last sample that replay uses of each split, or of one shard of it."""
    evaluated = dataset.rows("eval")
    dp_size = max(int(getattr(args, "dp_size", None) or 1), 1)
    evaluated = evaluated[: len(evaluated) // dp_size * dp_size]  # Replay leaves out the rest.
    checked = []
    for rows in (dataset.rows("train"), evaluated):
        if shard_id is not None:
            rows = [row for row in rows if row.get("shard_id") == shard_id]
        checked += rows if len(rows) < 2 else [rows[0], rows[-1]]
    return checked


def _check_captured_last_hidden_states(
    dataset: OfflineDataset | ShardIndex, args: argparse.Namespace, draft_model_config: Any
) -> list[str]:
    """Reject a capture without the last hidden states that training needs; return warnings."""
    recorded = (dataset.metadata.get("capture") or {}).get("store_last_hidden_states")
    # The V4.1 trainer reads them whatever the loss weights are.
    needed = isinstance(draft_model_config, DeepseekV41DraftConfig) or _reads_last_hidden_states(
        args, draft_model_config
    )
    if recorded or not needed:
        return []
    help_text = "Capture again with inference.store_last_hidden_states=true"
    if isinstance(draft_model_config, DFlashConfig) and not isinstance(
        draft_model_config, DSparkConfig
    ):
        help_text += (
            ", or train without distillation: "
            "training.dflash_ce_loss_alpha=1.0 training.dflash_l1_loss_alpha=0.0"
        )
    # The recorded setting is not enough: older versions captured the layer with vLLM whatever it
    # was, and did not always record it. A capture that a newer version resumed has the layer in
    # the first samples only.
    checked = _rows_to_check(dataset, args)
    unchecked = [
        f"Offline dataset {dataset.root} may lack the last hidden states that the training "
        f"objective needs. Some of its samples are on other nodes, so this is not checked. "
        f"{help_text}."
    ]
    if isinstance(dataset, ShardIndex):
        shards = _local_shards(dataset, {row.get("shard_id") for row in checked})
        if shards is None:
            return unchecked
    # One at a time: a sample can be large.
    for row in checked:
        if isinstance(dataset, ShardIndex):
            try:
                sample = shards[row["shard_id"]].load(row["data_id"])
            except KeyError:
                # Replay explains a sample that is missing from its shard.
                return [
                    f"Offline dataset {dataset.root} may lack the last hidden states that the "
                    f"training objective needs. Sample {row['data_id']!r} is missing from its "
                    f"shard, so this is not checked. {help_text}."
                ]
        else:
            sample = dataset.load(row)
        # Only the flag: a loaded tensor keeps the whole record in memory during the next load.
        has_layer = sample.get("last_hidden_states") is not None
        del sample
        if not has_layer:
            raise ValueError(
                f"Offline dataset {dataset.root} has samples without the last hidden states, "
                f"which the training objective needs. {help_text}."
            )
    return []


def _check_captured_loss_masks(
    dataset: OfflineDataset | ShardIndex, args: argparse.Namespace
) -> list[str]:
    """Reject a capture without loss masks, which replay cannot compute; return warnings."""
    rows = _rows_to_check(dataset, args)
    if not rows:
        return []
    help_text = (
        "Replay cannot compute them. Capture text data again with "
        "dataset.defer_tokenization=false, to a new path or with --overwrite, and train on images "
        "and videos online"
    )
    shards: dict[str | None, OfflineDataset] = {}
    if isinstance(dataset, ShardIndex):
        for shard_id in {row.get("shard_id") for row in rows}:
            shards |= _local_shards(dataset, {shard_id}) or {}
        rows = [row for row in rows if row.get("shard_id") in shards]
        if not rows:
            # Any sample tells whether the capture deferred tokenization, so use a shard that is
            # here. Else each launch from a capture on several nodes could give the warning.
            for shard in dataset.shards_with_samples():
                shards = _local_shards(dataset, {shard["shard_id"]}) or {}
                rows = _rows_to_check(dataset, args, shard["shard_id"]) if shards else []
                if rows:
                    break
    checked, missing = 0, []
    # One at a time: a sample can be large.
    for row in rows:
        if isinstance(dataset, ShardIndex):
            try:
                sample = shards[row["shard_id"]].load(row["data_id"])
            except KeyError:
                continue  # Replay explains a sample that is missing from its shard.
        else:
            sample = dataset.load(row)
        checked += 1
        has_mask = sample.get("packed_loss_mask") is not None
        del sample
        if has_mask:
            continue
        # Training fails on the first such sample, unless min_loss_tokens makes it skip them.
        if int(getattr(args, "min_loss_tokens", 0) or 0) <= 1:
            raise ValueError(
                f"Offline dataset {dataset.root} has samples without a loss mask, such as "
                f"{row['data_id']!r}. {help_text}."
            )
        missing.append(row["data_id"])
    if not checked:
        return [
            f"Offline dataset {dataset.root} may lack loss masks. This node cannot read the samples "
            f"to check, so this is not checked. {help_text}."
        ]
    if missing:
        return [
            f"Offline dataset {dataset.root} has samples without a loss mask: {len(missing)} of "
            f"the {checked} checked, such as {missing[0]!r}. Training learns nothing from them. "
            f"{help_text}."
        ]
    return []


def _local_shards(
    index: ShardIndex, shard_ids: set[str | None]
) -> dict[str, OfflineDataset] | None:
    """Open the shards ``shard_ids`` of ``index`` on this node, or return None if one is elsewhere.

    With ``inference.offline.shard_dirs`` alone, all of them are on the node that starts training.
    """
    described = {shard["shard_id"]: shard for shard in index.shards}
    shards = {}
    for shard_id in shard_ids:
        shard = described.get(shard_id)
        if shard is None:
            return None
        root = Path(shard.get("path", index.root)).expanduser()
        try:
            found = read_shard(root)
        except (OSError, ValueError):
            return None
        if found is None or (found["shard_id"], found["digest"]) != (shard_id, shard["digest"]):
            return None
        shards[shard_id] = OfflineDataset(root)
    return shards


def _validate_dflash_family_objective(
    args: argparse.Namespace, draft_model_config: Any, *, algo: str
) -> None:
    """Validate the selected loss and its hidden-state requirements."""
    store_last_hidden_states = bool(getattr(args, "store_last_hidden_states", True))
    if algo == "DSpark":
        enable_confidence_head = bool(getattr(draft_model_config, "enable_confidence_head", False))
        confidence_head_with_markov = bool(
            getattr(draft_model_config, "confidence_head_with_markov", True)
        )
        markov_rank = int(getattr(draft_model_config, "markov_rank", 0))
        if markov_rank < 0:
            raise ValueError(f"DSpark markov_rank must be >= 0, got {markov_rank}.")
        if enable_confidence_head and confidence_head_with_markov and markov_rank <= 0:
            raise ValueError(
                "confidence_head_with_markov=True requires a Markov head (markov_rank > 0)."
            )

        ce_alpha = float(getattr(args, "dspark_ce_loss_alpha", 0.1))
        l1_alpha = float(getattr(args, "dspark_l1_loss_alpha", 0.9))
        conf_alpha = float(getattr(args, "dspark_confidence_head_alpha", 1.0))
        validate_dspark_loss_weights(
            ce_alpha,
            l1_alpha,
            conf_alpha,
            has_confidence_head=enable_confidence_head,
        )
        if _reads_last_hidden_states(args, draft_model_config) and not store_last_hidden_states:
            raise ValueError(
                "DSpark L1/confidence losses require target last_hidden_states; set "
                "inference.store_last_hidden_states=true in the run config."
            )
        return

    loss_objective = str(getattr(args, "dflash_loss_objective", "decay")).lower()
    if loss_objective not in _VALID_DFLASH_LOSS_OBJECTIVES:
        valid = ", ".join(sorted(_VALID_DFLASH_LOSS_OBJECTIVES))
        raise ValueError(
            f"Unknown DFlash loss objective {loss_objective!r}; expected one of {valid}"
        )
    dpace_alpha = float(getattr(args, "dflash_dpace_alpha", 0.5))
    if not 0.0 <= dpace_alpha <= 1.0:
        raise ValueError(f"dflash_dpace_alpha must be in [0, 1], got {dpace_alpha}")

    ce_alpha = float(getattr(args, "dflash_ce_loss_alpha", 1.0))
    l1_alpha = float(getattr(args, "dflash_l1_loss_alpha", 0.0))
    validate_dflash_loss_weights(
        ce_alpha,
        l1_alpha,
        require_positive_total=algo != "DFlash2",
    )
    if algo == "DFlash2":
        selector_alpha = float(getattr(args, "dflash2_selector_loss_alpha", 1.0))
        if not math.isfinite(selector_alpha) or selector_alpha <= 0.0:
            raise ValueError(f"dflash2_selector_loss_alpha must be positive, got {selector_alpha}")
    if l1_alpha > 0.0 and not store_last_hidden_states:
        raise ValueError(
            "DFlash L1 distillation (dflash_l1_loss_alpha > 0) requires target "
            "last_hidden_states; set inference.store_last_hidden_states=true in the "
            "run config."
        )


def validate_and_configure_dflash(
    args: argparse.Namespace,
    draft_model_config: Any,
    *,
    allow_remote_target_config: bool = False,
    warnings: list[str] | None = None,
) -> dict[str, str]:
    """Validate DFlash/DFlash2/DSpark config and auto-set aux layer IDs.

    Args:
        args: Flattened launch settings, updated with derived capture layer IDs.
        draft_model_config: Draft configuration, updated with normalized target depth and count.
        allow_remote_target_config: Permit online target config reads during validation.
        warnings: Optional list that receives deferred validation warnings.

    Returns:
        The source labels for any inference settings derived during validation.

    Raises:
        ValueError: The draft, capture, or loss settings are inconsistent.
        NotImplementedError: The inference engine or tokenization mode is unsupported.
    """

    if not isinstance(draft_model_config, DFlashConfig):
        return {}

    is_dflash2 = isinstance(draft_model_config, DFlash2Config)
    is_dspark = isinstance(draft_model_config, DSparkConfig)
    algo = "DFlash2" if is_dflash2 else "DSpark" if is_dspark else "DFlash"

    if is_dflash2 and getattr(args, "attention_backend", None) == "usp":
        raise ValueError("DFlash2 does not support training.attention_backend=usp.")
    if getattr(args, "train_with_decode", False):
        refuse_moe_serving(draft_model_config)
    if warnings is not None and getattr(draft_model_config, "enable_moe", False):
        warnings.append(
            f"No inference engine loads a {algo} draft with enable_moe yet: this run can train and "
            "evaluate it, but tools/convert_to_hf.py will refuse to export it."
        )

    engine_type = getattr(args, "inference_engine_type", "hf")
    if engine_type not in ("vllm", "sgl", "trtllm", "offline"):
        raise NotImplementedError(
            f"{algo} supports inference_engine_type in "
            f"('vllm', 'sgl', 'trtllm', 'offline'), got '{engine_type}'."
        )
    if getattr(args, "defer_tokenization", False):
        raise NotImplementedError(f"{algo} does not support defer_tokenization=True.")

    block_size = int(getattr(args, "dflash_block_size", 7 if is_dspark else 16))
    min_block_size = 1 if is_dspark else 2
    if block_size < min_block_size:
        raise ValueError(
            f"{algo} requires training.dflash_block_size >= {min_block_size}, got {block_size}."
        )
    if is_dflash2 and block_size != draft_model_config.block_size:
        raise ValueError(
            "training.dflash_block_size must match dflash_config.block_size "
            f"({block_size} != {draft_model_config.block_size})."
        )

    num_anchors_key = "dspark_num_anchors" if is_dspark else "dflash_num_anchors"
    num_anchors = int(getattr(args, num_anchors_key, 512))
    if num_anchors <= 0:
        raise ValueError(f"training.{num_anchors_key} must be positive, got {num_anchors}.")
    validate_anchor_trim(getattr(args, "anchor_trim", "none"))

    min_loss = getattr(args, "min_loss_tokens", 0)
    if min_loss < 2 * block_size:
        raise ValueError(
            f"{algo} requires dataset.min_loss_tokens >= 2 * training.dflash_block_size "
            f"({min_loss} < {2 * block_size}). Set dataset.min_loss_tokens={2 * block_size}."
        )

    sources = _configure_dflash_capture(
        args,
        draft_model_config,
        algo=algo,
        engine_type=engine_type,
        allow_remote_target_config=allow_remote_target_config,
        warnings=warnings,
    )
    _validate_draft_attention_schedule(draft_model_config, algo)
    _validate_dflash_family_objective(args, draft_model_config, algo=algo)
    return sources


def validate_deepseek_v41_capture(args: argparse.Namespace, config: DeepseekV41DraftConfig) -> None:
    """Reject settings that capture other hidden states than the draft takes."""
    if args.inference_engine_type != "vllm":
        raise ValueError(
            "Only inference.inference_engine_type=vllm captures the hidden states that the DeepSeek "
            f"V4.1 draft needs, not {args.inference_engine_type}"
        )
    required = {
        "inference.store_last_hidden_states": (args.store_last_hidden_states, True),
        # The objective applies the final norm of the target itself.
        "inference.last_hidden_states_prenorm": (args.last_hidden_states_prenorm, True),
        "inference.vllm.pp_size": (args.vllm_pp_size, 1),  # Others are not tested.
    }
    _require("The DeepSeek V4.1 draft", required)
    config.shape.check_snapshot(args.target_model_path)


def _require(what: str, settings: dict[str, tuple[Any, Any]]) -> None:
    wrong = [
        f"{name}={needed!r} (got {found!r})"
        for name, (found, needed) in settings.items()
        if found != needed
    ]
    if wrong:
        raise ValueError(f"{what} needs {', '.join(wrong)}")


def validate_deepseek_v41_training(
    args: argparse.Namespace, config: DeepseekV41DraftConfig
) -> None:
    """Reject settings that ``DeepseekV41DSparkTrainer`` does not support."""
    required = {
        # The draft has 14 billion weights, too many for a full copy on each GPU.
        "training.fsdp_strategy": (str(args.fsdp_strategy).upper(), "FULL_SHARD"),
        "training.micro_batch_size": (args.micro_batch_size, 1),
        "dataset.eval_micro_batch_size": (args.eval_micro_batch_size or 1, 1),
        "training.dflash_block_size": (args.dflash_block_size, config.block_size),
        "training.anchor_trim": (args.anchor_trim, "none"),
        "training.compile_model": (args.compile_model, False),
        "training.train_with_decode": (args.train_with_decode, False),
        "training.continual_training": (args.continual_training, False),
        # The initial weights are in the checkpoint of the target.
        "model.initial_draft_model_path": (args.initial_draft_model_path, None),
        # FSDP gathers most weights in it.
        "compute_dtype of the draft config": (config.compute_dtype, "bfloat16"),
        # The objective applies the final norm of the target itself.
        "inference.store_last_hidden_states": (args.store_last_hidden_states, True),
        "inference.last_hidden_states_prenorm": (args.last_hidden_states_prenorm, True),
    }
    if args.attention_backend == "usp":
        raise ValueError("The DeepSeek V4.1 draft does not support training.attention_backend=usp")
    _require("The DeepSeek V4.1 draft", required)
    if args.inference_engine_type != "offline":
        validate_deepseek_v41_capture(args, config)
    config.shape.check_snapshot(args.target_model_path)


def validate_expert_learning_rate(args: argparse.Namespace, draft_config: Any) -> None:
    multiplier = args.moe_expert_lr_multiplier
    if not 0 < multiplier < math.inf:
        raise ValueError(
            f"training.moe_expert_lr_multiplier must be positive and finite, got {multiplier}"
        )
    has_experts = getattr(draft_config, "enable_moe", False) or isinstance(
        draft_config, DeepseekV41DraftConfig
    )
    if multiplier != 1 and not has_experts:
        raise ValueError("training.moe_expert_lr_multiplier needs a draft with routed experts")


def validate_collapse_limits(args: argparse.Namespace, draft_config: Any) -> None:
    """Reject limits on an evaluation that does not exist or does not report the metric."""
    limits = {
        "training.max_accept_len_drop": args.max_accept_len_drop,
        "training.max_expert_share": args.max_expert_share,
    }
    for name, limit in limits.items():
        if not limit >= 0:
            raise ValueError(f"{name} must be 0 (off) or positive, got {limit}")
        # A replay evaluates on its capture instead. validate_offline_dataset_config checks that.
        if limit and args.inference_engine_type != "offline" and not args.eval_data_path:
            raise ValueError(f"{name} needs dataset.eval_data_path")
    if args.max_accept_len_drop and not isinstance(draft_config, (DFlashConfig, DSparkConfig)):
        raise ValueError(
            "training.max_accept_len_drop is only for DFlash, DFlash2 and DSpark drafts, whose "
            "evaluation reports eval/accept_len"
        )
    if args.max_expert_share and not isinstance(draft_config, DeepseekV41DraftConfig):
        raise ValueError("training.max_expert_share is only for the DeepSeek V4.1 draft")


def _driver_needs_target(args: argparse.Namespace) -> bool:
    """Whether a launch surely reads the target's config or tokenizer on this node."""
    draft_model_config = resolve_draft_model_config(args, allow_target_autogenerate=False)
    if draft_model_config is None:  # It is derived from the target.
        return True
    # A replay checks the V4.1 draft against the target too.
    if isinstance(draft_model_config, DeepseekV41DraftConfig):
        return True
    if args.inference_engine_type == "offline":
        return False
    if isinstance(draft_model_config, DFlashConfig):  # Its layers are checked against the target.
        return True
    for path, prompt_key in (
        (args.train_data_path, args.prompt_key),
        (args.eval_data_path, args.eval_prompt_key or args.prompt_key),
    ):
        # A Hugging Face dataset is not looked up.
        if path and is_local_data_path(path):
            split_args = copy.copy(args)
            split_args.train_data_path = path
            split_args.prompt_key = prompt_key
            if needs_target_tokenizer(split_args):
                return True
    return False


def validate_local_paths(args: argparse.Namespace) -> list[str]:
    """Refuse a local model or dataset that this node needs and lacks; return warnings.

    Hugging Face ids are not looked up.
    """
    if args.inference_engine_type != "offline":  # Replay reads inference.offline.data_path.
        if not args.train_data_path:
            raise ValueError("dataset.train_data_path is not set")
        for name in ("train_data_path", "eval_data_path"):
            value = getattr(args, name)
            if not value or not is_local_data_path(value):
                continue
            path = Path(value).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"dataset.{name} does not exist: {path}")
            if path.is_dir():
                try:
                    local_directory_data_files(str(path))
                except ValueError as e:
                    raise ValueError(f"dataset.{name}: {e}") from e

    target = args.target_model_path
    if not target:
        raise ValueError("model.target_model_path is not set")
    # A Hugging Face id is "name" or "owner/name".
    is_local = target.startswith((".", "/", "~")) or target.count("/") > 1
    if not is_local or Path(target).is_dir():
        return []
    hint = " (~ is not expanded here)" if target.startswith("~") else ""
    message = f"model.target_model_path is not a directory: {target}{hint}"
    if _driver_needs_target(args):
        raise FileNotFoundError(message)
    return [f"{message}. The GPU nodes need it."]


def validate_eagle3_config(args: argparse.Namespace) -> None:
    """Validate Eagle3-specific training arguments."""
    ttt_length = int(getattr(args, "ttt_length", 7))
    if ttt_length < 1:
        raise ValueError(f"training.ttt_length must be >= 1, got {ttt_length}.")

    loss_type = str(getattr(args, "loss_type", "forward_kl"))
    if loss_type not in _VALID_EAGLE3_LOSS_TYPES:
        valid = ", ".join(sorted(_VALID_EAGLE3_LOSS_TYPES))
        raise ValueError(f"Unknown training.loss_type {loss_type!r}; expected one of {valid}.")

    num_anchors = int(getattr(args, "eagle3_num_anchors", 0))
    if num_anchors < 0:
        raise ValueError(f"training.eagle3_num_anchors must be >= 0, got {num_anchors}.")

    if validate_anchor_trim(getattr(args, "anchor_trim", "none")) != "none":
        raise ValueError(
            "training.anchor_trim is only supported for DFlash, DFlash2 and DSpark drafts."
        )

    ploss_weights = getattr(args, "ploss_weights", None)
    if ploss_weights is not None:
        weights = [float(w) for w in ploss_weights]
        if len(weights) != ttt_length:
            raise ValueError(
                f"training.ploss_weights length ({len(weights)}) must match "
                f"training.ttt_length ({ttt_length})."
            )
        if any(not math.isfinite(w) or w < 0.0 for w in weights) or sum(weights) <= 0.0:
            raise ValueError(
                f"training.ploss_weights must contain finite non-negative weights with positive "
                f"sum, got {weights}."
            )

    if not bool(getattr(args, "store_last_hidden_states", True)):
        raise ValueError(
            "Eagle3 training requires target last_hidden_states; set "
            "inference.store_last_hidden_states=true."
        )


def _validate_dcp_files(directory: Path) -> None:
    """Check the filesystem layout written by TorchSpec's DCP saves."""
    metadata = directory / ".metadata"
    if not metadata.is_file() or not metadata.stat().st_size:
        raise ValueError(f"DCP checkpoint {directory} is missing a nonempty .metadata file.")
    if not any(shard.is_file() and shard.stat().st_size for shard in directory.glob("*.distcp")):
        raise ValueError(f"DCP checkpoint {directory} is missing nonempty .distcp shards.")


def _validate_rng_file(path: Path) -> None:
    """Verify a saved RNG file and its CPU generator states."""

    try:
        rng = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, EOFError, pickle.UnpicklingError, RuntimeError) as exc:
        raise ValueError(f"Cannot read checkpoint RNG state at {path}: {exc}") from exc

    if not isinstance(rng, dict) or not isinstance(rng.get("other_ranks", {}), dict):
        raise ValueError(f"Checkpoint RNG state at {path} has an invalid layout.")
    generator = torch.Generator(device="cpu")
    try:
        generator.set_state(rng["torch"])
        for rank_state in rng.get("other_ranks", {}).values():
            generator.set_state(rank_state["torch"])
    except (KeyError, TypeError, RuntimeError) as exc:
        raise ValueError(f"Checkpoint RNG state at {path} has an invalid CPU RNG stream.") from exc


def _validate_dcp_load_path(
    load_path: str,
    *,
    continual_training: bool,
    ckpt_step: int | None = None,
) -> tuple[CheckpointPlan, list[str]]:
    """Strictly validate an explicitly configured ``training.load_path``."""
    root_path = Path(load_path).expanduser()
    if not root_path.exists():
        mode_desc = (
            "weights-only warm start (training.continual_training=true)"
            if continual_training
            else "failure-recovery resume (training.continual_training=false)"
        )
        raise ValueError(
            f"training.load_path does not exist: {root_path}. Refusing to silently skip "
            f"checkpoint loading for {mode_desc}. Pass a valid DCP checkpoint directory or "
            "unset training.load_path (null) to train from scratch."
        )

    if root_path.suffix == ".safetensors" or (
        root_path.is_dir()
        and (root_path / "model.safetensors").is_file()
        and not (root_path / "latest_checkpointed_iteration.txt").exists()
    ):
        raise ValueError(
            f"training.load_path ({root_path}) looks like a serving-format safetensors "
            "checkpoint rather than a DCP training checkpoint directory. Use "
            "model.initial_draft_model_path for a weights-only warm start from serving weights."
        )

    if not root_path.is_dir():
        raise ValueError(
            f"training.load_path must be a DCP checkpoint directory, got non-directory: {root_path}"
        )

    if ckpt_step is None:
        tracker_file = root_path / "latest_checkpointed_iteration.txt"
        if not tracker_file.is_file():
            raise ValueError(
                f"training.load_path ({root_path}) has no latest_checkpointed_iteration.txt "
                "tracker file; refusing to silently skip checkpoint loading."
            )
        raw_step = tracker_file.read_text(encoding="utf-8").strip()
        try:
            target_step = int(raw_step)
        except ValueError as exc:
            raise ValueError(f"Invalid iteration value {raw_step!r} in {tracker_file}.") from exc
        if target_step <= 0:
            raise ValueError(
                f"Iteration in {tracker_file} must be a positive integer, got {target_step}."
            )
    else:
        target_step = int(ckpt_step)
        if target_step <= 0:
            raise ValueError(f"ckpt_step must be positive, got {target_step}.")

    iter_dir = root_path / f"iter_{target_step:07d}"
    model_dir = iter_dir / "model"
    if not model_dir.is_dir():
        raise ValueError(
            f"Model checkpoint directory not found at {model_dir} (for training.load_path="
            f"{root_path}, iteration={target_step}); refusing to silently skip checkpoint loading."
        )
    _validate_dcp_files(model_dir)

    optimizer_dir = iter_dir / "optimizer"
    if not continual_training:
        if not optimizer_dir.is_dir():
            raise ValueError(
                f"Failure-recovery resume requires an optimizer checkpoint at {optimizer_dir}, "
                "which does not exist. Set training.continual_training=true if you intend a "
                "weights-only warm start with a fresh optimizer instead of resuming training state."
            )
        _validate_dcp_files(optimizer_dir)
        lr_scheduler_dir = iter_dir / "lr_scheduler"
        rng_path = iter_dir / "rng.pt"
        has_lr_scheduler = lr_scheduler_dir.exists()
        has_rng = rng_path.exists()
        if has_lr_scheduler:
            _validate_dcp_files(lr_scheduler_dir)
        if has_rng:
            _validate_rng_file(rng_path)

        found = ["model", "optimizer"]
        missing_labels: list[str] = []
        missing_paths: list[str] = []
        if has_lr_scheduler:
            found.append("lr_scheduler")
        else:
            missing_labels.append("lr_scheduler")
            missing_paths.append(str(lr_scheduler_dir))
        if has_rng:
            found.append("RNG state")
        else:
            missing_labels.append("RNG state")
            missing_paths.append(str(rng_path))

        if not missing_labels:
            return (
                CheckpointPlan(
                    mode="resume",
                    restores_optimizer=True,
                    resolved_path=str(model_dir),
                    resolved_optimizer_path=str(optimizer_dir),
                    iteration=target_step,
                    details=(
                        f"failure recovery from DCP iteration {target_step} "
                        "(model, optimizer, lr_scheduler, and RNG state found; "
                        "DCP contents verified during load)"
                    ),
                ),
                [],
            )

        missing_desc = " and ".join(missing_labels)
        found_desc = ", ".join(found)
        return (
            CheckpointPlan(
                mode="resume",
                restores_optimizer=True,
                resolved_path=str(model_dir),
                resolved_optimizer_path=str(optimizer_dir),
                iteration=target_step,
                details=(
                    f"partial failure recovery from DCP iteration {target_step} "
                    f"(found {found_desc}; missing {missing_desc} will start fresh)"
                ),
            ),
            [
                f"Partial failure-recovery checkpoint at {iter_dir}: missing {missing_desc} "
                f"({', '.join(missing_paths)}). checkpoint.load() will skip absent optional "
                "components and start them fresh instead of restoring prior state."
            ],
        )

    has_fp32_masters = optimizer_dir.is_dir() and (optimizer_dir / ".metadata").exists()
    master_note = (
        "restores fp32 master params from optimizer/.metadata"
        if has_fp32_masters
        else "syncs fp32 master params from bf16 model weights (no optimizer/.metadata)"
    )
    return (
        CheckpointPlan(
            mode="warm_start_continual",
            restores_optimizer=False,
            resolved_path=str(model_dir),
            resolved_optimizer_path=str(optimizer_dir) if optimizer_dir.is_dir() else None,
            iteration=target_step,
            details=(
                f"weights-only warm start from DCP iteration {target_step} "
                f"(fresh optimizer, scheduler, and RNG; {master_note})"
            ),
        ),
        [],
    )


def validate_checkpoint_config(args: argparse.Namespace) -> tuple[CheckpointPlan, list[str]]:
    """Validate checkpoint / warm-start / resume settings and classify mode."""

    warnings: list[str] = []
    initial_draft_path = getattr(args, "initial_draft_model_path", None)
    load_path = getattr(args, "load_path", None)
    continual_training = bool(getattr(args, "continual_training", False))
    ckpt_step = getattr(args, "ckpt_step", None)

    resolved_initial: Path | None = None
    if initial_draft_path:
        resolved_initial = resolve_initial_draft_checkpoint(initial_draft_path)

    if continual_training and not load_path:
        raise ValueError(
            "training.continual_training=true requires training.load_path to select a DCP "
            "checkpoint. For a weights-only warm start from published serving weights, set "
            "model.initial_draft_model_path instead."
        )

    if load_path:
        plan, dcp_warnings = _validate_dcp_load_path(
            load_path,
            continual_training=continual_training,
            ckpt_step=ckpt_step,
        )
        warnings.extend(dcp_warnings)
        if resolved_initial is not None:
            warnings.append(
                f"Both model.initial_draft_model_path ({resolved_initial}) and "
                f"training.load_path ({plan.resolved_path}) are set; training.load_path "
                f"({plan.mode}) will overwrite initial draft weights during trainer init."
            )
        return plan, warnings

    if resolved_initial is not None:
        return (
            CheckpointPlan(
                mode="warm_start_initial_draft",
                restores_optimizer=False,
                resolved_path=str(resolved_initial),
                details=(
                    "weights-only warm start from published serving safetensors "
                    "(fresh optimizer, scheduler, and RNG)"
                ),
            ),
            warnings,
        )

    return (
        CheckpointPlan(
            mode="scratch",
            restores_optimizer=False,
            details="fresh draft initialization (no checkpoint loaded; fresh optimizer)",
        ),
        warnings,
    )


def validate_offline_dataset_config(
    args: argparse.Namespace,
    draft_model_config: Any | None = None,
    warnings: list[str] | None = None,
    allow_remote_target_config: bool = True,
) -> dict[str, str]:
    """Validate offline replay dataset metadata on CPU.

    Returns a mapping of config keys populated or overridden from offline
    replay metadata to their provenance source labels.
    """
    if getattr(args, "inference_engine_type", None) != "offline":
        return {}

    offline_dataset = open_training_dataset(
        args.offline_data_path, checksum=getattr(args, "offline_checksum", False)
    )
    configure_offline_args(offline_dataset, args)
    capture_warnings = check_training_capture(
        offline_dataset, args, local_files_only=not allow_remote_target_config
    )
    capture_warnings += _check_captured_last_hidden_states(
        offline_dataset, args, draft_model_config or getattr(args, "draft_model_config_obj", None)
    )
    capture_warnings += _check_captured_loss_masks(offline_dataset, args)
    if warnings is not None:
        warnings.extend(capture_warnings)
    if getattr(args, "max_accept_len_drop", 0) or getattr(args, "max_expert_share", 0):
        found = len(offline_dataset.rows("eval"))
        if found < args.dp_size:
            raise ValueError(
                "training.max_accept_len_drop and training.max_expert_share need an eval sample "
                f"for each of the {args.dp_size} data-parallel ranks, but the capture has {found}"
            )
    metadata_path = offline_dataset.root / (
        SHARD_INDEX_FILE if isinstance(offline_dataset, ShardIndex) else "dataset.json"
    )
    derived_sources = {
        "inference.last_hidden_states_prenorm": f"offline_dataset:{metadata_path}",
    }

    if draft_model_config is not None:
        draft_vocab_size = getattr(draft_model_config, "draft_vocab_size", None)
        vocab_size = getattr(draft_model_config, "vocab_size", None)
        if (
            draft_vocab_size is not None
            and vocab_size is not None
            and draft_vocab_size != vocab_size
            and not getattr(args, "keep_initial_vocab_mapping", False)
        ):
            load_vocab_mapping(offline_dataset)

    return derived_sources


def resolve_draft_model_config(
    args: argparse.Namespace, *, allow_target_autogenerate: bool = True
) -> Any | None:
    """Load explicit ``draft_model_config`` or optionally auto-generate from target."""

    draft_config_path = getattr(args, "draft_model_config", None)
    if draft_config_path is not None:
        path = Path(draft_config_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"model.draft_model_config file not found: {draft_config_path}")
        return AutoDraftModelConfig.from_file(str(path))

    if not allow_target_autogenerate:
        return None

    config_dict = generate_draft_model_config(
        target_model_path=args.target_model_path,
        cache_dir=getattr(args, "model_download_dir", None),
    )
    return AutoDraftModelConfig.from_dict(config_dict)


def _algorithm_name(args: argparse.Namespace, draft_model_config: Any | None) -> str:
    if isinstance(draft_model_config, DFlash2Config):
        return "DFlash2"
    if isinstance(draft_model_config, DSparkConfig):
        return "DSpark"
    if isinstance(draft_model_config, DFlashConfig):
        return "DFlash"
    if int(getattr(args, "eagle3_num_anchors", 0)) > 0:
        return "AnchoredEagle3"
    return "Eagle3"


def _describe_attention_schedule(draft_model_config: Any) -> dict[str, Any]:
    num_layers = int(getattr(draft_model_config, "num_hidden_layers", 1))
    layer_types = list(getattr(draft_model_config, "layer_types", []) or [])
    if not layer_types:
        layer_types = ["full_attention"] * num_layers
    return {
        "layer_types": layer_types,
        "sliding_window": getattr(draft_model_config, "sliding_window", None),
        "is_causal": getattr(draft_model_config, "is_causal", None),
        "full_attention_causal": getattr(draft_model_config, "full_attention_causal", None),
        "sliding_window_non_causal": getattr(draft_model_config, "sliding_window_non_causal", None),
    }


def _build_preflight_report(
    *,
    config: DictConfig,
    flat_args: argparse.Namespace,
    draft_model_config: Any | None,
    sources: dict[str, str],
    checkpoint_plan: CheckpointPlan,
    warnings: list[str],
) -> PreflightReport:
    """Build a grouped report from the resolved config and validated launch arguments.

    Label each value with its source or derivation. Include the checkpoint plan
    and carry forward warnings about partial or deferred validation.
    """

    algorithm = _algorithm_name(flat_args, draft_model_config)
    entries: list[PreflightEntry] = []

    def add(section: str, key: str, value: Any, source: str | None = None) -> None:
        entries.append(
            PreflightEntry(
                section=section,
                key=key,
                value=value,
                source=source if source is not None else sources.get(key, "derived"),
            )
        )

    # Model & Draft
    add("Model & Draft", "algorithm", algorithm, "derived")
    add("Model & Draft", "model.target_model_path", flat_args.target_model_path)
    add("Model & Draft", "model.target_model_backend", flat_args.target_model_backend)
    add("Model & Draft", "model.draft_model_config", flat_args.draft_model_config)
    if draft_model_config is not None:
        draft_src = f"draft_config:{flat_args.draft_model_config or 'generated'}"
        add(
            "Model & Draft",
            "draft.architectures",
            getattr(draft_model_config, "architectures", None),
            draft_src,
        )
        add(
            "Model & Draft",
            "draft.num_hidden_layers",
            getattr(draft_model_config, "num_hidden_layers", None),
            draft_src,
        )
        if isinstance(draft_model_config, DFlashConfig):
            expected_ids, is_explicit = expected_dflash_target_layer_ids(
                draft_model_config,
                target_num_hidden_layers=draft_model_config.target_num_hidden_layers,
            )
            add(
                "Model & Draft",
                "draft.target_layer_ids",
                expected_ids,
                (
                    draft_src
                    if is_explicit
                    else f"derived({draft_src})"
                    if expected_ids is not None
                    else "deferred(target_model_path)"
                ),
            )
            add(
                "Model & Draft",
                "draft.attention_schedule",
                _describe_attention_schedule(draft_model_config),
                draft_src,
            )
        if isinstance(draft_model_config, DFlash2Config):
            add("Model & Draft", "draft.block_size", draft_model_config.block_size, draft_src)
            add(
                "Model & Draft",
                "draft.attention_mode",
                draft_model_config.attention_mode,
                draft_src,
            )
        if isinstance(draft_model_config, DSparkConfig):
            add(
                "Model & Draft",
                "draft.enable_confidence_head",
                draft_model_config.enable_confidence_head,
                draft_src,
            )
            add("Model & Draft", "draft.markov_rank", draft_model_config.markov_rank, draft_src)
    else:
        add(
            "Model & Draft",
            "draft.architectures",
            "auto-generated from target_model_path (Eagle3)",
            "derived",
        )

    # Inference & Hidden-State Capture
    add("Inference", "inference.inference_engine_type", flat_args.inference_engine_type)
    add("Inference", "inference.aux_hidden_states_layers", flat_args.aux_hidden_states_layers)
    add("Inference", "inference.store_last_hidden_states", flat_args.store_last_hidden_states)
    add("Inference", "inference.last_hidden_states_prenorm", flat_args.last_hidden_states_prenorm)
    add("Inference", "inference.inference_batch_size", flat_args.inference_batch_size)
    add("Inference", "inference.inference_num_gpus", flat_args.inference_num_gpus)
    add(
        "Inference",
        "inference.inference_num_gpus_per_engine",
        flat_args.inference_num_gpus_per_engine,
    )
    if flat_args.inference_engine_type == "offline":
        add("Inference", "inference.offline.data_path", flat_args.offline_data_path)
        add("Inference", "inference.offline.num_engines", flat_args.offline_num_engines)

    # Training & Objective
    add("Training", "training.attention_backend", flat_args.attention_backend)
    add("Training", "training.fsdp_strategy", flat_args.fsdp_strategy)
    add("Training", "training.placement_strategy", flat_args.placement_strategy)
    add("Training", "training.training_num_nodes", flat_args.training_num_nodes)
    add("Training", "training.training_num_gpus_per_node", flat_args.training_num_gpus_per_node)
    add("Training", "training.world_size", flat_args.world_size, "derived")
    add("Training", "training.dp_size", flat_args.dp_size, "derived")
    add("Training", "training.micro_batch_size", flat_args.micro_batch_size)
    add("Training", "training.draft_accumulation_steps", flat_args.draft_accumulation_steps)
    add("Training", "training.per_dp_rank_batch_size", flat_args.per_dp_rank_batch_size, "derived")
    add("Training", "training.global_batch_size", flat_args.global_batch_size, "derived")
    add("Training", "training.learning_rate", flat_args.learning_rate)
    add("Training", "training.max_grad_norm", flat_args.max_grad_norm)
    add("Training", "training.max_seq_length", flat_args.max_seq_length)

    if isinstance(draft_model_config, DSparkConfig):
        add("Objective", "training.dflash_block_size", flat_args.dflash_block_size)
        add("Objective", "training.dspark_num_anchors", flat_args.dspark_num_anchors)
        add("Objective", "training.anchor_trim", flat_args.anchor_trim)
        add("Objective", "training.dspark_num_target_layers", flat_args.dspark_num_target_layers)
        add("Objective", "training.dspark_loss_decay_gamma", flat_args.dspark_loss_decay_gamma)
        add("Objective", "training.dspark_ce_loss_alpha", flat_args.dspark_ce_loss_alpha)
        add("Objective", "training.dspark_l1_loss_alpha", flat_args.dspark_l1_loss_alpha)
        add(
            "Objective",
            "training.dspark_confidence_head_alpha",
            flat_args.dspark_confidence_head_alpha,
        )
        uses_last_hs = flat_args.dspark_l1_loss_alpha > 0 or (
            bool(draft_model_config.enable_confidence_head)
            and flat_args.dspark_confidence_head_alpha > 0
        )
        add("Objective", "objective.uses_target_hidden_states", uses_last_hs, "derived")
    elif isinstance(draft_model_config, DFlashConfig):
        add("Objective", "training.dflash_block_size", flat_args.dflash_block_size)
        add("Objective", "training.dflash_num_anchors", flat_args.dflash_num_anchors)
        add("Objective", "training.anchor_trim", flat_args.anchor_trim)
        add("Objective", "training.dflash_num_target_layers", flat_args.dflash_num_target_layers)
        add("Objective", "training.dflash_loss_objective", flat_args.dflash_loss_objective)
        add("Objective", "training.dflash_loss_decay_gamma", flat_args.dflash_loss_decay_gamma)
        add("Objective", "training.dflash_ce_loss_alpha", flat_args.dflash_ce_loss_alpha)
        add("Objective", "training.dflash_l1_loss_alpha", flat_args.dflash_l1_loss_alpha)
        if isinstance(draft_model_config, DFlash2Config):
            add(
                "Objective",
                "training.dflash2_selector_loss_alpha",
                flat_args.dflash2_selector_loss_alpha,
            )
        add(
            "Objective",
            "objective.uses_target_hidden_states",
            flat_args.dflash_l1_loss_alpha > 0,
            "derived",
        )
    else:
        add("Objective", "training.ttt_length", flat_args.ttt_length)
        add("Objective", "training.loss_type", flat_args.loss_type)
        add("Objective", "training.ploss_weights", flat_args.ploss_weights)
        add("Objective", "training.eagle3_num_anchors", flat_args.eagle3_num_anchors)
        add("Objective", "model.freeze_lm_head", flat_args.freeze_lm_head)

    # Dataset & Supervision
    add("Dataset", "dataset.train_data_path", flat_args.train_data_path)
    add("Dataset", "dataset.eval_data_path", flat_args.eval_data_path)
    add("Dataset", "dataset.min_loss_tokens", flat_args.min_loss_tokens)
    add("Dataset", "dataset.chat_template", flat_args.chat_template)
    add("Dataset", "dataset.renderer", flat_args.renderer)
    add("Dataset", "dataset.rendering_backend", flat_args.rendering_backend)
    add("Dataset", "dataset.defer_tokenization", flat_args.defer_tokenization)
    add("Dataset", "dataset.dynamic_loss_mask", flat_args.dynamic_loss_mask, "derived")

    # Checkpoint & Recovery
    add("Checkpoint", "checkpoint.mode", checkpoint_plan.mode, "derived")
    add(
        "Checkpoint",
        "checkpoint.restores_optimizer",
        checkpoint_plan.restores_optimizer,
        "derived",
    )
    add("Checkpoint", "model.initial_draft_model_path", flat_args.initial_draft_model_path)
    add("Checkpoint", "training.load_path", flat_args.load_path)
    add("Checkpoint", "training.continual_training", flat_args.continual_training)
    if checkpoint_plan.resolved_path is not None:
        add("Checkpoint", "checkpoint.resolved_path", checkpoint_plan.resolved_path, "derived")
    if checkpoint_plan.resolved_optimizer_path is not None:
        add(
            "Checkpoint",
            "checkpoint.resolved_optimizer_path",
            checkpoint_plan.resolved_optimizer_path,
            "derived",
        )
    add("Checkpoint", "checkpoint.details", checkpoint_plan.details, "derived")
    add("Checkpoint", "output_dir", flat_args.output_dir)
    add("Checkpoint", "checkpoint_dir", flat_args.checkpoint_dir, "derived")

    return PreflightReport(
        algorithm=algorithm,
        entries=entries,
        checkpoint=checkpoint_plan,
        sources=sources,
        warnings=warnings,
    )


def resolve_and_validate_config(
    config_path: str | None = None,
    cli_args: list[str] | None = None,
    base_config: DictConfig | None = None,
    *,
    save_snapshot: bool = False,
    allow_target_autogenerate: bool = False,
    allow_remote_target_config: bool = False,
) -> tuple[DictConfig, argparse.Namespace, PreflightReport]:
    """Resolve config, run all CPU-side launch validations, and build a report.

    This is the single shared path used by normal training launches,
    ``--validate-only``, and ``--print-config-only``.

    Args:
        config_path: Optional YAML file applied after the schema and base config.
        cli_args: CLI dotlist overrides applied after the YAML.
        base_config: Optional overrides to the schema defaults.
        save_snapshot: Save the validated configuration to ``output_dir/config.yaml``
            when an output directory is configured.
        allow_target_autogenerate: Derive a draft config from the target model
            when the caller supplies no draft config.
        allow_remote_target_config: Allow remote reads of the target config for
            online DFlash-family validation. Otherwise use local files or cache.

    Returns:
        The merged configuration, flattened launch arguments, and preflight report.

    Raises:
        ValueError: The configuration has unresolved placeholders, incompatible
            settings, or invalid checkpoint artifacts.
        FileNotFoundError: A required config, checkpoint, or replay artifact is missing.
        NotImplementedError: The selected engine or training configuration is unsupported.
    """
    sources = collect_config_sources(
        config_path=config_path,
        cli_args=cli_args,
        base_config=base_config,
    )
    config = load_config(
        config_path=config_path,
        cli_args=cli_args,
        base_config=base_config,
        save_snapshot=False,
    )

    unresolved = _find_unresolved_placeholders(
        config_path=config_path,
        cli_args=cli_args,
        base_config=base_config,
        merged_config=config,
    )
    if unresolved:
        raise ValueError(
            "Unresolved placeholder config key(s) (`???`): "
            f"{', '.join(unresolved)}. Provide concrete values in the YAML or as CLI overrides."
        )

    raw_last_hs_prenorm = OmegaConf.select(config, "inference.last_hidden_states_prenorm")
    raw_renderer = OmegaConf.select(config, "dataset.renderer")
    raw_defer_tok = OmegaConf.select(config, "dataset.defer_tokenization")

    flat_args = config_to_flat_args(config)
    flat_args.rank = 0
    flat_args.world_size = flat_args.training_num_nodes * flat_args.training_num_gpus_per_node

    defaults = {
        "colocate": False,
        "dp_size": None,
        "save_debug_train_data": None,
    }
    for key, value in defaults.items():
        if not hasattr(flat_args, key) or getattr(flat_args, key) is None:
            setattr(flat_args, key, value)

    path_warnings = validate_local_paths(flat_args)
    resolve_batch_size(flat_args)
    validate_usp_args(flat_args)
    validate_placement_args(flat_args)

    if (
        getattr(flat_args, "inference_engine_type", None) == "offline"
        and getattr(flat_args, "max_sample_pool_size", 0) <= 0
    ):
        flat_args.max_sample_pool_size = max(
            flat_args.global_batch_size,
            # Not multiplied by the engines: they share the memory these samples wait in.
            getattr(flat_args, "inference_batch_size", 1) * 2,
        )
        sources["inference.max_sample_pool_size"] = "derived"
        logger.info(
            "Offline replay set max_sample_pool_size=%d for bounded Mooncake staging",
            flat_args.max_sample_pool_size,
        )

    if raw_renderer != flat_args.renderer:
        sources["dataset.renderer"] = "derived"
    if raw_defer_tok != flat_args.defer_tokenization:
        sources["dataset.defer_tokenization"] = "derived"

    draft_model_config = resolve_draft_model_config(
        flat_args, allow_target_autogenerate=allow_target_autogenerate
    )
    if draft_model_config is not None:
        flat_args.draft_model_config_obj = draft_model_config

    is_dflash = isinstance(draft_model_config, DFlashConfig)
    validate_lr_config(flat_args, prefer_dflash_keys=is_dflash)

    dflash_warnings: list[str] = []
    if is_dflash:
        derived_sources = validate_and_configure_dflash(
            flat_args,
            draft_model_config,
            allow_remote_target_config=allow_remote_target_config,
            warnings=dflash_warnings,
        )
        sources.update(derived_sources)
        if "inference.aux_hidden_states_layers" in derived_sources:
            config.inference.aux_hidden_states_layers = list(flat_args.aux_hidden_states_layers)
    else:
        validate_eagle3_config(flat_args)

    validate_collapse_limits(flat_args, draft_model_config)
    prev_prenorm_source = sources.get("inference.last_hidden_states_prenorm", "default")
    offline_warnings: list[str] = []
    offline_sources = validate_offline_dataset_config(
        flat_args,
        draft_model_config,
        warnings=offline_warnings,
        allow_remote_target_config=allow_remote_target_config,
    )
    sources.update(offline_sources)
    if (
        "inference.last_hidden_states_prenorm" not in offline_sources
        and raw_last_hs_prenorm is None
        and flat_args.last_hidden_states_prenorm is not None
    ):
        sources["inference.last_hidden_states_prenorm"] = "derived"

    if isinstance(draft_model_config, DeepseekV41DraftConfig):
        validate_deepseek_v41_training(flat_args, draft_model_config)
    validate_expert_learning_rate(flat_args, draft_model_config)

    checkpoint_plan, checkpoint_warnings = validate_checkpoint_config(flat_args)
    warnings = [*path_warnings, *dflash_warnings, *offline_warnings, *checkpoint_warnings]
    if (
        "inference.last_hidden_states_prenorm" in offline_sources
        and raw_last_hs_prenorm is not None
        and bool(raw_last_hs_prenorm) != bool(flat_args.last_hidden_states_prenorm)
    ):
        warnings.append(
            f"inference.last_hidden_states_prenorm={raw_last_hs_prenorm} from "
            f"{prev_prenorm_source} was overridden to {flat_args.last_hidden_states_prenorm} "
            f"by offline replay metadata ({offline_sources['inference.last_hidden_states_prenorm']})."
        )

    if draft_model_config is None:
        warnings.append(
            "model.draft_model_config is null; draft architecture will be auto-generated "
            f"(Eagle3) from model.target_model_path={flat_args.target_model_path!r} at launch."
        )

    if save_snapshot:
        _save_config_snapshot(config)

    report = _build_preflight_report(
        config=config,
        flat_args=flat_args,
        draft_model_config=draft_model_config,
        sources=sources,
        checkpoint_plan=checkpoint_plan,
        warnings=warnings,
    )
    return config, flat_args, report


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a TorchSpec training config on CPU before launch."
    )
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to YAML config")
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Emit the preflight report as JSON",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone CPU-only preflight CLI entry point."""
    parser = _build_cli_parser()
    cli, unknown = parser.parse_known_args(list(argv) if argv is not None else None)
    try:
        _, _, report = resolve_and_validate_config(
            config_path=cli.config,
            cli_args=unknown if unknown else None,
            save_snapshot=False,
            allow_target_autogenerate=False,
        )
    except Exception as exc:
        print(f"Preflight validation FAILED: {exc}", file=sys.stderr)
        return 1

    if cli.output_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
