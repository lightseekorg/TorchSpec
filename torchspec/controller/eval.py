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

"""Eval-specific setup and runtime helpers for the controller loop."""

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import ray
import torch
import wandb
from omegaconf import OmegaConf
from tqdm import tqdm

from torchspec.data.parse import THINKING_POLICY_CACHE_VERSION, KimiK25Parser
from torchspec.data.renderers import RENDERER_REGISTRY
from torchspec.data.renderers.smg import SMG_MIN_BINDING_VERSION, SmgRenderer, effective_renderer
from torchspec.data.renderers.smg_k3 import SmgK3Renderer
from torchspec.data.template import TEMPLATE_REGISTRY
from torchspec.models.ops.loss_mask import DYNAMIC_LOSS_MASK_CACHE_VERSION
from torchspec.training.checkpoint import _read_checkpoint_metadata, _write_checkpoint_metadata
from torchspec.utils.logging import logger

EVAL_CACHE_IDLE_TIMEOUT = 300.0
_LOCAL_DATASET_SUFFIXES = (".json", ".jsonl", ".parquet", ".arrow")


def load_eval_cache_file(cache_dir: str, rank: int, *, dp_rank: int | None = None) -> list | None:
    """Load one rank's cached eval batch list, returning None if missing or corrupt."""
    path = os.path.join(cache_dir, f"eval_rank_{rank}.pt")
    if not os.path.exists(path):
        return None
    log_rank = rank if dp_rank is None else dp_rank
    try:
        loaded = torch.load(path, weights_only=False, mmap=True)
        if not isinstance(loaded, list):
            raise TypeError(f"Expected list of eval batches, got {type(loaded).__name__}")
    except Exception as e:
        logger.warning(f"[Rank {log_rank}] Corrupt eval cache at {path}, ignoring: {e}")
        return None
    logger.info(f"[Rank {log_rank}] Loaded {len(loaded)} eval batches from {path}")
    return loaded


@dataclass
class EvalSetupState:
    eval_interval: int
    eval_enabled: bool
    eval_cache_loaded: bool
    eval_cache_path: str | None
    best_eval_score: float
    eval_dispatch_bs: int
    eval_dataset_size: int
    dp_size: int
    initial_eval_submit_count: int = 0


def _check_idle_timeout(
    dispatched_samples: int, last_progress_at: float, total_samples: int
) -> None:
    idle_for = time.monotonic() - last_progress_at
    if idle_for >= EVAL_CACHE_IDLE_TIMEOUT:
        raise TimeoutError(
            "Timed out while waiting for eval cache generation "
            f"(no progress during eval for {idle_for:.1f}s, "
            f"idle_timeout={EVAL_CACHE_IDLE_TIMEOUT:.1f}s, "
            f"dispatched={dispatched_samples}/{total_samples} samples)"
        )


def update_checkpoint_eval_meta(
    checkpoint_dir: str | None,
    step: int,
    eval_metrics: dict,
    current_best: float,
) -> float:
    """Append eval metrics to checkpoint meta.json and track best checkpoint."""
    if not checkpoint_dir or not eval_metrics:
        return current_best

    base_dir = Path(checkpoint_dir).expanduser()
    step_id = step + 1
    meta_path = base_dir / f"iter_{step_id:07d}" / "meta.json"

    metadata = _read_checkpoint_metadata(meta_path)
    if not metadata:
        logger.warning(f"Checkpoint meta.json not found at {meta_path}, skipping eval meta update")
        return current_best

    for key in ("eval/avg_loss", "eval/avg_acc", "eval/simulated_acc_len"):
        if key in eval_metrics:
            metadata[key] = eval_metrics[key]
    _write_checkpoint_metadata(meta_path, metadata)

    score = eval_metrics.get("eval/simulated_acc_len")
    if score is not None and score > current_best:
        current_best = score
        (base_dir / "best_checkpointed_iteration.txt").write_text(str(step_id))
        _write_checkpoint_metadata(base_dir / "best_meta.json", metadata)
        logger.info(f"New best checkpoint: iter_{step_id:07d} (simulated_acc_len={score:.2f})")

    return current_best


def generate_eval_cache(
    controller,
    train_group,
    eval_state: EvalSetupState,
) -> None:
    """Drain eval results from inference and cache on each trainer."""
    eval_dataset_size = eval_state.eval_dataset_size
    dp_size = eval_state.dp_size
    dispatch_bs = eval_state.eval_dispatch_bs
    eval_cache_path = eval_state.eval_cache_path

    last_progress_at = time.monotonic()
    logger.info(
        f"Caching eval hidden states from inference engine "
        f"({eval_dataset_size} samples, dispatch_bs={dispatch_bs})..."
    )
    dispatched_samples = 0
    next_submit_idx = eval_state.initial_eval_submit_count
    eval_progress = tqdm(total=eval_dataset_size, desc="Eval caching", unit="sample")

    while dispatched_samples < eval_dataset_size:
        ok = ray.get(controller.try_dispatch_eval_batch.remote())
        if ok:
            train_group.cache_eval_samples(dispatch_bs // dp_size)
            dispatched_samples += dispatch_bs
            if next_submit_idx < eval_dataset_size:
                next_end = min(next_submit_idx + dispatch_bs, eval_dataset_size)
                ray.get(controller.submit_eval_chunk.remote(next_submit_idx, next_end))
                next_submit_idx = next_end
            last_progress_at = time.monotonic()
            eval_progress.update(dispatch_bs)
        else:
            _check_idle_timeout(dispatched_samples, last_progress_at, eval_dataset_size)
            time.sleep(0.01)

    eval_progress.close()

    ray.get(controller.finalize_eval_dispatch.remote())
    logger.info(f"Eval caching complete ({dispatched_samples} samples)")
    if eval_cache_path:
        train_group.async_save_eval_cache(eval_cache_path)
        logger.info(f"Eval cache save started (async) to {eval_cache_path}")


def run_eval(step: int, train_group, eval_enabled: bool) -> dict:
    """Run forward-only eval from cache. Assumes eval cache is already populated."""
    if not eval_enabled:
        return {}
    eval_results = train_group.run_eval()
    eval_metrics = eval_results[0] if eval_results else {}
    if eval_metrics:
        eval_metrics["eval/step"] = step
        if wandb.run is not None:
            wandb.log(eval_metrics)
        logger.info(
            f"Step {step} eval: "
            f"loss={eval_metrics.get('eval/avg_loss', 0):.4f}, "
            f"acc={eval_metrics.get('eval/avg_acc', 0):.4f}, "
            f"sim_acc_len={eval_metrics.get('eval/simulated_acc_len', 0):.2f}"
        )
    return eval_metrics


def _eval_source_fingerprint(data_source: str, *, offline: bool) -> list | None:
    if not data_source:
        return None
    expanded = os.path.expanduser(data_source)
    if os.path.isfile(expanded):
        st = os.stat(expanded)
        return ["file", st.st_size, st.st_mtime_ns]
    if os.path.isdir(expanded):
        root = Path(expanded)
        if offline:
            entries = []
            for name in ("dataset.json", "manifest.jsonl"):
                file_path = root / name
                if file_path.is_file():
                    st = file_path.stat()
                    entries.append([name, st.st_size, st.st_mtime_ns])
            return ["offline_dir", entries]
        entries = []
        for file_path in sorted(root.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in _LOCAL_DATASET_SUFFIXES:
                st = file_path.stat()
                entries.append([file_path.relative_to(root).as_posix(), st.st_size, st.st_mtime_ns])
        return ["dir", entries]
    return None


def _resolve_eval_last_hidden_states_prenorm(
    args, data_source: str, *, offline: bool
) -> bool | None:
    value = getattr(args, "last_hidden_states_prenorm", None)
    if value is not None:
        return bool(value)
    if offline and data_source:
        dataset_json = Path(os.path.expanduser(data_source)) / "dataset.json"
        if dataset_json.is_file():
            try:
                metadata = json.loads(dataset_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                metadata = {}
            recorded = metadata.get("last_hidden_states_prenorm")
            if recorded is not None:
                return bool(recorded)
        return None
    return getattr(args, "inference_engine_type", None) == "vllm"


def _to_plain_json(value):
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, dict):
        return {k: _to_plain_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain_json(v) for v in value]
    return value


def _normalize_smg_template_kwargs(raw) -> dict:
    if not raw:
        return {}
    plain = _to_plain_json(raw)
    return dict(plain) if isinstance(plain, dict) else {}


def _build_eval_cache_key(args, eval_dataset_size: int) -> str:
    """Build a cache key covering all inputs that shape cached per-rank eval batches."""
    offline = getattr(args, "inference_engine_type", None) == "offline"
    data_source = (
        getattr(args, "offline_data_path", "") if offline else getattr(args, "eval_data_path", "")
    )
    aux_hidden_states_layers = getattr(args, "aux_hidden_states_layers", None)
    if aux_hidden_states_layers is not None:
        # Hydra exposes YAML sequences as OmegaConf ListConfig objects,
        # which json.dumps cannot serialize directly.
        aux_hidden_states_layers = list(aux_hidden_states_layers)

    store_last_hidden_states = bool(getattr(args, "store_last_hidden_states", True))
    dynamic_loss_mask = bool(getattr(args, "dynamic_loss_mask", False))
    last_turn_loss_only = getattr(args, "last_turn_loss_only", False)
    usp_enabled = getattr(args, "attention_backend", None) == "usp"

    payload: dict = {
        "data_source": data_source,
        "source_fingerprint": _eval_source_fingerprint(data_source, offline=offline),
        "offline": offline,
        "target_model_path": getattr(args, "target_model_path", ""),
        "max_seq_length": getattr(args, "max_seq_length", 0),
        "aux_hidden_states_layers": aux_hidden_states_layers,
        "dp_size": int(args.dp_size),
        "eval_dataset_size": int(eval_dataset_size),
        "usp_enabled": usp_enabled,
        "store_last_hidden_states": store_last_hidden_states,
        "dynamic_loss_mask": dynamic_loss_mask,
        "last_turn_loss_only": last_turn_loss_only,
        "min_loss_tokens": int(getattr(args, "min_loss_tokens", 0)),
    }
    if usp_enabled:
        payload["sp_ulysses_size"] = int(getattr(args, "sp_ulysses_size", 1))
        payload["sp_ring_size"] = int(getattr(args, "sp_ring_size", 1))
        payload["ttt_length"] = int(getattr(args, "ttt_length", 1))
    if store_last_hidden_states:
        payload["last_hidden_states_prenorm"] = _resolve_eval_last_hidden_states_prenorm(
            args, data_source, offline=offline
        )
    if dynamic_loss_mask:
        payload["dynamic_loss_mask_version"] = DYNAMIC_LOSS_MASK_CACHE_VERSION
    if last_turn_loss_only == "auto":
        payload["thinking_policy_version"] = THINKING_POLICY_CACHE_VERSION

    if not offline or dynamic_loss_mask:
        renderer = effective_renderer(args)
        template_name = getattr(args, "chat_template", None)
        payload["renderer"] = renderer
        payload["chat_template"] = template_name
        if renderer == "smg-kimi-k3":
            payload["renderer_version"] = {
                "version": SmgK3Renderer.CACHE_VERSION,
                "binding": SMG_MIN_BINDING_VERSION,
            }
        elif renderer == "smg":
            payload["renderer_version"] = {
                "version": SmgRenderer.CACHE_VERSION,
                "binding": SMG_MIN_BINDING_VERSION,
            }
        elif renderer and renderer in RENDERER_REGISTRY.get_all_renderer_names():
            payload["renderer_version"] = RENDERER_REGISTRY.cache_version(renderer)

        if renderer in ("smg", "smg-kimi-k3"):
            payload["smg_revision"] = getattr(args, "smg_revision", None)
            payload["smg_template_kwargs"] = _normalize_smg_template_kwargs(
                getattr(args, "smg_template_kwargs", None)
            )
            payload["smg_include_end_token"] = bool(getattr(args, "smg_include_end_token", True))
            payload["smg_render_instant"] = getattr(args, "smg_render_instant", None)
            if renderer == "smg" and template_name:
                payload["smg_supervision"] = TEMPLATE_REGISTRY.get(template_name).model_dump_json()
        elif renderer is None and template_name:
            template = TEMPLATE_REGISTRY.get(template_name)
            payload["template_spec"] = template.model_dump_json()
            if template.parser_type == "kimi-k25":
                payload["kimi_k25_parser_version"] = KimiK25Parser.CACHE_VERSION

    if not offline:
        payload["prompt_key"] = getattr(args, "eval_prompt_key", None) or getattr(
            args, "prompt_key", "text"
        )
        payload["defer_tokenization"] = bool(getattr(args, "defer_tokenization", False))
        payload["train_with_decode"] = bool(getattr(args, "train_with_decode", False))

    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.md5(serialized.encode()).hexdigest()[:12]


def setup_eval(controller, train_group, args, eval_dataset_size: int) -> EvalSetupState:
    """Prepare eval runtime settings and optionally load/submit eval cache input."""
    eval_interval = args.eval_interval
    eval_enabled = eval_dataset_size > 0
    eval_cache_path: str | None = None
    eval_cache_loaded = False
    initial_eval_submit_count = 0

    eval_dispatch_bs = min(args.dp_size, eval_dataset_size)

    best_eval_score = -float("inf")
    if eval_enabled and args.checkpoint_dir:
        best_meta_path = Path(args.checkpoint_dir).expanduser() / "best_meta.json"
        if best_meta_path.exists():
            existing = _read_checkpoint_metadata(best_meta_path)
            if "eval/simulated_acc_len" in existing:
                best_eval_score = existing["eval/simulated_acc_len"]
                logger.info(f"Resumed best eval score: {best_eval_score:.2f}")

    if eval_enabled:
        cache_dir = os.path.abspath(getattr(args, "cache_dir", "./cache"))
        cache_key = _build_eval_cache_key(args, eval_dataset_size)
        eval_cache_path = os.path.join(cache_dir, "eval_cache", cache_key)

        loaded = train_group.load_eval_cache(eval_cache_path)
        expected_per_rank = (
            eval_dataset_size // args.dp_size
            if args.dp_size > 0 and eval_dataset_size % args.dp_size == 0
            else 0
        )
        cache_complete = bool(loaded) and all(n > 0 for n in loaded)
        if cache_complete:
            if expected_per_rank > 0:
                cache_complete = all(n == expected_per_rank for n in loaded)
            else:
                cache_complete = len(set(loaded)) == 1

        if cache_complete:
            eval_cache_loaded = True
            logger.info(
                f"Eval: loaded cached tensors from {eval_cache_path} ({loaded[0]} batches per rank)"
            )
        else:
            if loaded and any(n > 0 for n in loaded):
                logger.warning(
                    f"Eval: incomplete or mismatched cache at {eval_cache_path} "
                    f"(loaded={loaded}, expected={expected_per_rank or 'uniform'} per rank); "
                    "clearing partial cache and regenerating"
                )
                if hasattr(train_group, "clear_eval_cache"):
                    train_group.clear_eval_cache()
            inference_batch_size = args.inference_batch_size
            initial_eval_submit_count = min(
                eval_dataset_size,
                max(eval_dispatch_bs * 2, inference_batch_size),
            )
            ray.get(controller.submit_eval_chunk.remote(0, initial_eval_submit_count))
            logger.info(
                f"Eval: {eval_dataset_size} samples, dispatch_bs={eval_dispatch_bs}, "
                f"initial_submit={initial_eval_submit_count}"
            )

    return EvalSetupState(
        eval_interval=eval_interval,
        eval_enabled=eval_enabled,
        eval_cache_loaded=eval_cache_loaded,
        eval_cache_path=eval_cache_path,
        best_eval_score=best_eval_score,
        eval_dispatch_bs=eval_dispatch_bs,
        eval_dataset_size=eval_dataset_size,
        dp_size=args.dp_size,
        initial_eval_submit_count=initial_eval_submit_count,
    )
