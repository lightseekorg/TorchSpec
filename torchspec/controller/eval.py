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
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import ray
import wandb
from omegaconf import OmegaConf
from tqdm import tqdm

from torchspec.data.parse import THINKING_POLICY_CACHE_VERSION, KimiK25Parser
from torchspec.data.renderers import RENDERER_REGISTRY
from torchspec.data.renderers.smg import INSTALLED_SMG_VERSION, SmgRenderer, effective_renderer
from torchspec.data.renderers.smg_k3 import SmgK3Renderer
from torchspec.data.template import TEMPLATE_REGISTRY
from torchspec.models.ops.loss_mask import DYNAMIC_LOSS_MASK_CACHE_VERSION
from torchspec.offline.shards import SHARD_INDEX_FILE
from torchspec.training.checkpoint import _read_checkpoint_metadata, _write_checkpoint_metadata
from torchspec.utils.logging import logger

EVAL_CACHE_IDLE_TIMEOUT = 300.0
# Preferred first. A checkpoint directory scored with one key is never ranked against
# scores of another: accept_len is exact and on a different scale.
_BEST_SCORE_KEYS = ("eval/accept_len", "eval/simulated_acc_len")
_BEST_TRACKER = "best_checkpointed_iteration.txt"
_BEST_METADATA = "best_meta.json"
_EVAL_BASELINE = "eval_baseline.json"
_LOCAL_DATASET_SUFFIXES = (".json", ".jsonl", ".parquet", ".arrow")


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


def _best_score_key(metadata) -> str | None:
    """The first of ``_BEST_SCORE_KEYS`` that ``metadata`` holds a finite score for."""
    if not isinstance(metadata, dict):
        return None
    for key in _BEST_SCORE_KEYS:
        score = metadata.get(key)
        if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score):
            return key
    return None


def _write_best_checkpoint(base_dir: Path, iteration: int, metadata: dict) -> None:
    """Write best-checkpoint metadata before publishing the iteration pointer."""
    _write_checkpoint_metadata(base_dir / _BEST_METADATA, metadata)
    tracker = base_dir / _BEST_TRACKER
    pending = tracker.with_suffix(".tmp")
    pending.write_text(str(iteration))
    pending.replace(tracker)


def refresh_best_checkpoint(base_dir: Path, retained: list[Path]) -> float:
    """Publish the best scored checkpoint in the retention window.

    Args:
        base_dir: Directory that holds the best-checkpoint pointer and metadata.
        retained: Checkpoint directories that will survive rotation.

    Returns:
        The highest finite retained score, or negative infinity if no score qualifies.
    """
    scored = []
    for checkpoint_dir in retained:
        if not (checkpoint_dir / "model" / ".metadata").is_file():
            continue
        metadata = _read_checkpoint_metadata(checkpoint_dir / "meta.json")
        key = _best_score_key(metadata)
        if key is not None:
            scored.append((key, int(checkpoint_dir.name.removeprefix("iter_")), metadata))

    best_score = -math.inf
    best = None
    rank_key = next((k for k in _BEST_SCORE_KEYS if any(key == k for key, _, _ in scored)), None)
    for key, iteration, metadata in scored:
        if key == rank_key and metadata[key] > best_score:
            best_score = metadata[key]
            best = (iteration, metadata)

    if best is None:
        (base_dir / _BEST_METADATA).unlink(missing_ok=True)
        (base_dir / _BEST_TRACKER).unlink(missing_ok=True)
    else:
        _write_best_checkpoint(base_dir, *best)
    return best_score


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

    for key in ("eval/avg_loss", "eval/avg_acc", *_BEST_SCORE_KEYS):
        if key in eval_metrics:
            metadata[key] = eval_metrics[key]
    _write_checkpoint_metadata(meta_path, metadata)

    score_key = _best_score_key(eval_metrics)
    if score_key is None:
        return current_best
    best_key = _best_score_key(_read_checkpoint_metadata(base_dir / _BEST_METADATA))
    if best_key is not None and best_key != score_key:
        if _BEST_SCORE_KEYS.index(score_key) > _BEST_SCORE_KEYS.index(best_key):
            # A lesser key never displaces a best ranked by a preferred one.
            return current_best
        logger.info(f"Best checkpoint now ranked by {score_key}; earlier {best_key} scores dropped")
        current_best = -math.inf
    score = eval_metrics[score_key]
    if score > current_best:
        current_best = score
        _write_best_checkpoint(base_dir, step_id, metadata)
        logger.info(
            f"New best checkpoint: iter_{step_id:07d} "
            f"({score_key.removeprefix('eval/')}={score:.3f})"
        )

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


class TrainingCollapsed(RuntimeError):
    """An evaluation crossed a limit, so the run stopped.

    Its earlier checkpoints are still there. Only the checkpoint of the last step is saved before its
    evaluation, so that one can have the collapsed weights, and then it has no score.
    """


class CollapseGuard:
    """Stops a run by the limits ``training.max_accept_len_drop`` and ``training.max_expert_share``.

    Too high a learning rate can make the draft much worse, or make a MoE router send almost every
    token to the same experts. More training does not undo either one.
    """

    def __init__(self, args, eval_enabled: bool):
        self.max_drop = getattr(args, "max_accept_len_drop", 0.0)
        self.max_share = getattr(args, "max_expert_share", 0.0)
        if (self.max_drop or self.max_share) and not eval_enabled:
            raise ValueError(
                "training.max_accept_len_drop and training.max_expert_share need an eval dataset"
            )
        self._path = None
        if args.checkpoint_dir:
            self._path = Path(args.checkpoint_dir).expanduser() / _EVAL_BASELINE
        self._load_path = self._path
        if getattr(args, "load_path", None):
            self._load_path = Path(args.load_path).expanduser() / _EVAL_BASELINE
        self.baseline: float | None = None

    def start(self, start_step: int, evaluate) -> None:
        """Score the initial weights, or read their score if this run resumes."""
        if not self.max_drop:
            return
        if start_step == 0:
            evaluate(0)
            return
        saved = _read_checkpoint_metadata(self._load_path) if self._load_path else {}
        self.baseline = saved.get("eval/accept_len")
        if self.baseline is not None and self._path not in (None, self._load_path):
            self._path.parent.mkdir(parents=True, exist_ok=True)
            _write_checkpoint_metadata(self._path, saved)  # For the next resume from there.
        if self.baseline is None:
            logger.warning(
                "No accept length of the initial weights at %s, so training.max_accept_len_drop "
                "compares with the next evaluation instead",
                self._load_path,
            )

    def check(self, step: int, metrics: dict) -> None:
        if self.max_drop:
            score = self._metric(metrics, "eval/accept_len", "max_accept_len_drop")
            if self.baseline is None:
                self.baseline = score
                if self._path is not None:
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                    _write_checkpoint_metadata(self._path, {"eval/accept_len": score, "step": step})
            # Written so that NaN also stops the run.
            if not score >= self.baseline - self.max_drop:
                raise TrainingCollapsed(
                    f"Stopped at step {step}: eval/accept_len is {score:.3f}, more than "
                    f"training.max_accept_len_drop={self.max_drop} below {self.baseline:.3f}, "
                    "where it started"
                )
        if self.max_share:
            shares = {k: v for k, v in metrics.items() if k.startswith("eval/max_expert_share")}
            name = max(shares, key=shares.get, default="eval/max_expert_share")
            share = self._metric(shares, name, "max_expert_share")
            if share > self.max_share:
                raise TrainingCollapsed(
                    f"Stopped at step {step}: {name} is {share:.3f}, above "
                    f"training.max_expert_share={self.max_share}"
                )

    @staticmethod
    def _metric(metrics: dict, name: str, setting: str) -> float:
        if name not in metrics:
            raise ValueError(
                f"training.{setting} needs {name}, which this evaluation does not have"
            )
        return metrics[name]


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
            for name in ("dataset.json", "manifest.jsonl", "journal.log", SHARD_INDEX_FILE):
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


def _legacy_eval_cache_key(args) -> str:
    """Preserve the existing cache identity for runs that train with decode."""
    offline = getattr(args, "inference_engine_type", None) == "offline"
    data_source = (
        getattr(args, "offline_data_path", "") if offline else getattr(args, "eval_data_path", "")
    )
    # Cached eval batches already contain the rendered IDs and loss masks.
    cache_policy = ""
    if getattr(args, "dynamic_loss_mask", False):
        cache_policy += f"|dynamic-mask={DYNAMIC_LOSS_MASK_CACHE_VERSION}"
    if not offline:
        if getattr(args, "last_turn_loss_only", False) == "auto":
            cache_policy += f"|thinking-policy={THINKING_POLICY_CACHE_VERSION}"
        renderer = effective_renderer(args)
        template_name = getattr(args, "chat_template", None)
        if renderer in ("smg", "smg-kimi-k3"):
            version = (SmgK3Renderer if renderer == "smg-kimi-k3" else SmgRenderer).CACHE_VERSION
            cache_policy += f"|{renderer}={version};smg={INSTALLED_SMG_VERSION}"
        elif renderer is None and template_name:
            template = TEMPLATE_REGISTRY.get(template_name)
            if template.parser_type == "kimi-k25":
                cache_policy += f"|kimi-k25-parser={KimiK25Parser.CACHE_VERSION}"
    aux_hidden_states_layers = getattr(args, "aux_hidden_states_layers", None)
    if aux_hidden_states_layers is not None:
        # Hydra exposes YAML sequences as OmegaConf ListConfig objects,
        # which json.dumps cannot serialize directly.
        aux_hidden_states_layers = list(aux_hidden_states_layers)
    return hashlib.md5(
        f"{data_source}|"
        f"{getattr(args, 'target_model_path', '')}|"
        f"{getattr(args, 'max_seq_length', 0)}|"
        f"{json.dumps(aux_hidden_states_layers, separators=(',', ':'))}"
        f"{cache_policy}".encode()
    ).hexdigest()[:12]


def _build_eval_cache_key(args, eval_dataset_size: int) -> str:
    """Identify the prefill inputs that shape each rank's cached eval batches."""
    inference_engine_type = getattr(args, "inference_engine_type", None)
    offline = inference_engine_type == "offline"
    data_source = (
        getattr(args, "offline_data_path", "") if offline else getattr(args, "eval_data_path", "")
    ) or ""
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
        "version": 2,
        "data_source": data_source,
        "source_fingerprint": _eval_source_fingerprint(data_source, offline=offline),
        "inference_engine_type": inference_engine_type,
        "target_model_path": getattr(args, "target_model_path", ""),
        "max_seq_length": getattr(args, "max_seq_length", 0),
        "aux_hidden_states_layers": aux_hidden_states_layers,
        "dp_size": int(args.dp_size),
        "world_size": int(getattr(args, "world_size", args.dp_size)),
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
    if offline and getattr(args, "offline_checksum", False):
        payload["offline_checksum"] = True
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
                "smg": INSTALLED_SMG_VERSION,
            }
        elif renderer == "smg":
            payload["renderer_version"] = {
                "version": SmgRenderer.CACHE_VERSION,
                "smg": INSTALLED_SMG_VERSION,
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
        if inference_engine_type == "vllm":
            # Older caches can hold samples longer than max_seq_length: text that vLLM tokenized,
            # or images that it expanded. Nothing here tells whether the data has images.
            payload["prompts_cut_to_max_seq_length"] = True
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
        best_meta_path = Path(args.checkpoint_dir).expanduser() / _BEST_METADATA
        if best_meta_path.exists():
            existing = _read_checkpoint_metadata(best_meta_path)
            best_key = _best_score_key(existing)
            if best_key is not None:
                best_eval_score = existing[best_key]
                logger.info(f"Resumed best eval score: {best_key}={best_eval_score:.3f}")

    if eval_enabled:
        cache_dir = os.path.abspath(getattr(args, "cache_dir", "./cache"))
        prefill_only = not getattr(args, "train_with_decode", False)
        cache_key = (
            _build_eval_cache_key(args, eval_dataset_size)
            if prefill_only
            else _legacy_eval_cache_key(args)
        )
        eval_cache_path = os.path.join(cache_dir, "eval_cache", cache_key)

        loaded = train_group.load_eval_cache(eval_cache_path)
        if prefill_only:
            # The controller truncates eval to complete DP batches. USP peers
            # also cache one copy per training rank for each dispatched batch.
            expected_per_rank, remainder = divmod(eval_dataset_size, args.dp_size)
            expected_ranks = getattr(args, "world_size", args.dp_size)
            eval_cache_loaded = (
                remainder == 0
                and expected_per_rank > 0
                and len(loaded) == expected_ranks
                and all(count == expected_per_rank for count in loaded)
            )
            if not eval_cache_loaded and any(count > 0 for count in loaded):
                logger.warning(
                    "Eval: incomplete cache at %s (loaded=%s, expected=%s batches on %s ranks). "
                    "Clearing cached batches before regeneration.",
                    eval_cache_path,
                    loaded,
                    expected_per_rank,
                    expected_ranks,
                )
                train_group.clear_eval_cache()
        else:
            eval_cache_loaded = all(n > 0 for n in loaded)

        if eval_cache_loaded:
            logger.info(
                f"Eval: loaded cached tensors from {eval_cache_path} ({loaded[0]} batches per rank)"
            )
        else:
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
