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

from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint.stateful import Stateful

from torchspec.models.draft.base import Eagle3DraftModel
from torchspec.models.draft.dflash2 import DFlash2DraftModel
from torchspec.models.draft.dspark import DSparkDraftModel
from torchspec.models.draft.keymap import to_internal_keys
from torchspec.models.draft.moe import stack_latent_experts, upcycle_dense_mlps
from torchspec.utils.distributed import get_gloo_group
from torchspec.utils.logging import logger


class ModelState(Stateful):
    """Wrapper for model state only."""

    def __init__(self, model):
        self.model = model

    def state_dict(self):
        model_state_dict, _ = get_state_dict(self.model, optimizers=[])
        return {"model": model_state_dict}

    def load_state_dict(self, state_dict):
        set_state_dict(
            self.model, optimizers=[], model_state_dict=state_dict["model"], optim_state_dict=None
        )


def _fp32_param_names(optimizer) -> list[str]:
    """Names for a ``BF16Optimizer``'s fp32 master copies, in ``fp32_params`` order."""
    return [name for name, param in optimizer.model.named_parameters() if param.requires_grad]


def _named_fp32_params(optimizer) -> dict[str, torch.Tensor]:
    return {
        name: master.detach()
        for name, master in zip(_fp32_param_names(optimizer), optimizer.fp32_params, strict=True)
    }


class OptimizerState(Stateful):
    """Wrapper for optimizer + fp32 master params."""

    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer
        self._is_bf16_optimizer = hasattr(optimizer, "sync_fp32_params_from_model")

    def state_dict(self):
        if self._is_bf16_optimizer:
            return {
                "optim": self.optimizer.state_dict(),
                # Keyed by name: which parameters are trainable can differ between the run
                # that saved and the run that loads.
                "fp32_params": _named_fp32_params(self.optimizer),
            }
        _, optimizer_state_dict = get_state_dict(self.model, optimizers=[self.optimizer])
        return {"optim": optimizer_state_dict}

    def load_state_dict(self, state_dict):
        if self._is_bf16_optimizer:
            self.optimizer.load_state_dict(state_dict["optim"])
            saved = state_dict.get("fp32_params")
            if saved:
                names = _fp32_param_names(self.optimizer)
                missing = [name for name in names if name not in saved]
                if missing:
                    raise ValueError(
                        "Optimizer checkpoint does not cover every trainable parameter: "
                        f"{missing[:5]}{'...' if len(missing) > 5 else ''}. The saved run trained "
                        "a different parameter set (for example it froze the lm_head and this one "
                        "does not). Use training.continual_training=true to start a fresh "
                        "optimizer from those weights instead of resuming this one."
                    )
                with torch.no_grad():
                    for name, master in zip(names, self.optimizer.fp32_params, strict=True):
                        master.data.copy_(saved[name])
                logger.info("Restored fp32 master params from checkpoint")
            return
        set_state_dict(
            self.model,
            optimizers=[self.optimizer],
            model_state_dict=None,
            optim_state_dict=state_dict["optim"],
        )


class _BF16OptimizerLoadPlanner(dcp.DefaultLoadPlanner):
    """Provide DCP destinations for AdamW state created lazily on the first update."""

    def __init__(self, optimizer):
        super().__init__()
        self._optimizer = optimizer

    def set_up_planner(self, state_dict, metadata, is_coordinator=False):
        optimizer_state = state_dict["optim_state"]
        optim = optimizer_state["optim"]
        masters = {
            param_id: master
            for saved, group in zip(
                optim["param_groups"], self._optimizer.param_groups, strict=True
            )
            for param_id, master in zip(saved["params"], group["params"], strict=True)
        }
        moments = {}
        for key, path in metadata.planner_data.items():
            if len(path) != 5 or path[:3] != ("optim_state", "optim", "state"):
                continue
            param_id, slot = int(path[3]), path[4]
            master = masters[param_id]
            spec = metadata.state_dict_metadata[key]
            # The fused Adam step is a device scalar. Moments follow the master,
            # including its DTensor placement when the model is fully sharded.
            value = (
                torch.empty(spec.size, device=master.device, dtype=spec.properties.dtype)
                if slot == "step"
                else torch.empty_like(master, dtype=spec.properties.dtype)
            )
            moments.setdefault(param_id, {})[slot] = value
        optim["state"] = moments
        super().set_up_planner(state_dict, metadata, is_coordinator)


class LRSchedulerState(Stateful):
    """Wrapper for LR scheduler state only."""

    def __init__(self, lr_scheduler):
        self.lr_scheduler = lr_scheduler

    def state_dict(self):
        return {"lr_scheduler": self.lr_scheduler.state_dict()}

    def load_state_dict(self, state_dict):
        self.lr_scheduler.load_state_dict(state_dict["lr_scheduler"])


def _read_checkpoint_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse checkpoint metadata at {path}")
        return {}


def _write_checkpoint_metadata(path: Path, metadata: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    tmp_path.replace(path)


def resolve_initial_draft_checkpoint(path: str) -> Path:
    """Resolve ``model.initial_draft_model_path`` to the ``model.safetensors`` file it names.

    Either the file itself or the directory holding it is accepted; anything else is rejected
    rather than ignored, since a typo here would start a full training run from random weights.
    """
    checkpoint_path = Path(path).expanduser()
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "model.safetensors"
    if checkpoint_path.suffix != ".safetensors" or not checkpoint_path.is_file():
        raise ValueError(
            "initial_draft_model_path must be a serving-format model.safetensors file "
            f"(or the directory holding it), got {path!r}"
        )
    return checkpoint_path


@torch.no_grad()
def _upgrade_to_eagle4(tensors: dict, expected: dict) -> dict:
    """Initialize the EAGLE-4 parts a published EAGLE3 or EAGLE-4 draft does not carry."""
    # Latent MoE experts are served one key per expert; keys the model does not own keep their
    # serving names through the first to_internal_keys.
    tensors = to_internal_keys(stack_latent_experts(tensors), expected)

    # Pruned head: draft row i predicts target token i + d2t[i]; other rows keep the head the
    # trainer seeded from the target.
    if "d2t" in tensors and "d2t" not in expected:
        d2t = tensors.pop("d2t")
        tensors.pop("t2d", None)
        head = expected["lm_head.weight"].clone()
        head[torch.arange(len(d2t)) + d2t] = tensors["lm_head.weight"].to(head.dtype)
        tensors["lm_head.weight"] = head

    # Post-MLP norm starts as the final norm, as SGLang's EAGLE-4 loader does.
    if "midlayer.post_mlp_layernorm.weight" in expected:
        tensors.setdefault("midlayer.post_mlp_layernorm.weight", tensors["norm.weight"])

    # attn_norm: SVD-factor the stacked EAGLE3 q/k/v into eh_proj (2H -> H) and H-wide q/k/v.
    eh_proj = "midlayer.eh_proj.weight"
    if eh_proj in expected and eh_proj not in tensors:
        qkv = [f"midlayer.self_attn.{p}_proj.weight" for p in "qkv"]
        sizes = [tensors[k].shape[0] for k in qkv]
        stacked = torch.cat([tensors[k] for k in qkv]).float()
        rank = expected[eh_proj].shape[0]
        # For a narrow Q/K/V stack, keep an orthonormal basis for the additional
        # eh_proj rows. Zero columns in Q/K/V preserve the original projection.
        u, s, vh = torch.linalg.svd(stacked, full_matrices=stacked.shape[0] < rank)
        projected = u[:, :rank] * s[:rank]
        if projected.shape[1] < rank:
            projected = torch.nn.functional.pad(projected, (0, rank - projected.shape[1]))
        tensors[eh_proj] = vh[:rank]
        tensors.update(zip(qkv, projected.split(sizes)))
        tensors["midlayer.pre_attention_layernorm.weight"] = torch.ones(rank)

    return tensors


def _load_initial_weights(
    draft_model: torch.nn.Module,
    path: str,
    *,
    upgrade_keys: set[str],
    allow_missing_embedding: bool,
    error_type: type[Exception] = RuntimeError,
    upgrade=None,
) -> Path:
    """Load shared weights strictly; new modules must be wholly absent or complete."""
    checkpoint_path = resolve_initial_draft_checkpoint(path)
    expected = draft_model.state_dict()
    with safe_open(checkpoint_path, framework="pt", device="cpu") as f:
        tensors = to_internal_keys({key: f.get_tensor(key) for key in f.keys()}, expected)
    if upgrade is not None:
        tensors = upgrade(tensors, expected)
    tensors = upcycle_dense_mlps(tensors, expected)

    present_upgrade = upgrade_keys.intersection(tensors)
    if present_upgrade and present_upgrade != upgrade_keys:
        raise error_type(
            f"Incomplete {type(draft_model).__name__} upgrade weights: "
            f"missing={sorted(upgrade_keys - present_upgrade)}"
        )
    allowed_missing = {"embed_tokens.weight"} if allow_missing_embedding else set()
    if not present_upgrade:
        allowed_missing |= upgrade_keys
    missing = set(expected) - set(tensors) - allowed_missing
    unexpected = set(tensors) - set(expected)
    mismatched = {
        key for key in tensors.keys() & expected.keys() if tensors[key].shape != expected[key].shape
    }
    if missing or unexpected or mismatched:
        raise error_type(
            f"Incompatible initial {type(draft_model).__name__} checkpoint: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}, "
            f"shape_mismatch={sorted(mismatched)}"
        )
    # Validate before modifying the model. Retain only explicitly allowed initialization, and the
    # routed experts that upcycling a dense MLP leaves as the model initialized them.
    tensors = {key: value for key, value in tensors.items() if value is not expected[key]}
    retained = set(expected) - set(tensors)
    draft_model.load_state_dict({**expected, **tensors}, strict=True)
    logger.info(
        "Loaded %d initial draft tensors from %s; retained initialization for %s",
        len(tensors),
        checkpoint_path,
        sorted(retained),
    )
    return checkpoint_path


def load_initial_dflash_weights(draft_model: torch.nn.Module, path: str) -> Path:
    """Warm-start DFlash, DFlash2 or DSpark from a compatible published backbone.

    DFlash2 convolutions/selector or DSpark Markov/confidence heads may be wholly
    absent, retaining their constructor initialization. Partial additions and missing
    backbone weights are errors. The embedding is loaded separately from the target.
    """

    extra = set()
    if isinstance(draft_model, DFlash2DraftModel):
        extra = {
            key
            for key in draft_model.state_dict()
            if ".attention_conv." in key
            or ".mlp_conv." in key
            or key.startswith("candidate_selector.")
        }
    elif isinstance(draft_model, DSparkDraftModel):
        extra = {
            key
            for key in draft_model.state_dict()
            if key.startswith(("markov_head.", "confidence_head."))
        }
    return _load_initial_weights(
        draft_model, path, upgrade_keys=extra, allow_missing_embedding=True, error_type=ValueError
    )


def load_initial_draft_weights(draft_model: torch.nn.Module, path: str) -> Path:
    """Load published draft weights, including a compatible EAGLE3 -> 3.1 warm start.

    EAGLE's new per-input FC norms may be wholly absent; their unit-scale constructor
    initialization is retained. Post-norm feedback is selected by config.norm_output
    and adds no weights. This changes computation, so it is a training initialization,
    not an output-preserving conversion. Head and vocabulary mappings remain strict.
    The frozen EAGLE embedding may be absent because the trainer loads it from target.
    This path does not restore optimizer or scheduler state.
    """

    is_eagle = isinstance(draft_model, Eagle3DraftModel)
    extra = {key for key in draft_model.state_dict() if is_eagle and key.startswith("fc_norm.")}
    is_eagle4 = "LlamaForCausalLMEagle4" in (draft_model.config.architectures or ())
    return _load_initial_weights(
        draft_model,
        path,
        upgrade_keys=extra,
        allow_missing_embedding=is_eagle,
        upgrade=_upgrade_to_eagle4 if is_eagle4 else None,
    )


def resolve_resume_model_dir(args: Any) -> Path | None:
    """Model directory ``training.load_path`` resolves to, or None if there is nothing to resume.

    Resolution is deliberately soft so a run can point at an output directory that has no
    checkpoint yet, but callers that need weights to actually arrive must check the result
    rather than the path string.
    """
    load_root = getattr(args, "load_path", None)
    if load_root is None:
        return None

    root_path = Path(load_root).expanduser()
    if not root_path.exists():
        logger.info(f"Checkpoint directory {root_path} not found; skipping load.")
        return None

    target_step = getattr(args, "ckpt_step", None)
    if target_step is None:
        tracker_file = root_path / "latest_checkpointed_iteration.txt"
        if not tracker_file.exists():
            logger.info(f"No tracker file at {tracker_file}; skipping load.")
            return None
        target_step = int(tracker_file.read_text().strip())

    model_dir = root_path / f"iter_{target_step:07d}" / "model"
    if not model_dir.exists():
        logger.info(f"Model checkpoint {model_dir} not found; skipping load.")
        return None
    return model_dir


def _rate_limits(actor: Any) -> list[tuple[float, float]]:
    """The peak and the minimum learning rate of each parameter group."""
    common = actor.lr_scheduler
    return [
        (group.get("max_lr", common.max_lr), group.get("min_lr", common.min_lr))
        for group in common.optimizer.param_groups
    ]


def load(actor: Any) -> dict[str, Any] | None:
    """Load checkpoint from disk.

    Model weights and optimizer state live in separate directories. A resume requires both:
    restoring weights without the matching optimizer state would leave the fp32 masters stale.
    Use training.continual_training=true to start from the weights alone.
    """
    model_dir = resolve_resume_model_dir(actor.args)
    if model_dir is None:
        load_path = getattr(actor.args, "load_path", None)
        if load_path is not None:
            # Preflight found it on the driver, but this node may not see the same storage.
            raise RuntimeError(
                f"No checkpoint to load at training.load_path={load_path} on {socket.gethostname()}"
            )
        return None

    checkpoint_dir = model_dir.parent
    target_step = int(checkpoint_dir.name.removeprefix("iter_"))
    optimizer_dir = checkpoint_dir / "optimizer"
    lr_scheduler_dir = checkpoint_dir / "lr_scheduler"

    # Load model weights (always)
    model_state = ModelState(actor.model)
    state_dict = {"model_state": model_state}

    try:
        dcp.load(state_dict=state_dict, checkpoint_id=str(model_dir))
        logger.info(f"Loaded model from {model_dir}")
        loaded = ["model"]
    except (Exception, dcp.CheckpointException) as e:
        raise RuntimeError(f"Failed to load model checkpoint from {model_dir}: {e}") from e

    continual_training = getattr(actor.args, "continual_training", False)

    # Keep optimizer/LR state out of continual training so it starts fresh.
    load_optimizer = not continual_training and hasattr(actor, "optimizer")
    configured_rates = _rate_limits(actor) if hasattr(actor, "lr_scheduler") else None
    if load_optimizer and optimizer_dir.exists():
        optimizer_state = OptimizerState(actor.model, actor.optimizer)
        optim_state_dict = {"optim_state": optimizer_state}
        try:
            planner = (
                _BF16OptimizerLoadPlanner(actor.optimizer)
                if optimizer_state._is_bf16_optimizer
                else None
            )
            dcp.load(state_dict=optim_state_dict, checkpoint_id=str(optimizer_dir), planner=planner)
            logger.info(f"Loaded optimizer from {optimizer_dir}")
            loaded.append("optimizer")
        except (Exception, dcp.CheckpointException) as e:
            # The model is already restored but the fp32 masters still hold their pre-load
            # values, and the first step would copy those back over the loaded weights.
            raise RuntimeError(
                f"Failed to load optimizer from {optimizer_dir}: {e}. The model weights were "
                "restored, so continuing would let stale fp32 master params overwrite them on "
                "the first optimizer step. Set training.continual_training=true to start a "
                "fresh optimizer from these weights."
            ) from e
    elif load_optimizer:
        raise RuntimeError(
            f"No optimizer checkpoint at {optimizer_dir}. Resuming without it would leave the "
            "fp32 master params holding their pre-load values, which the first optimizer step "
            "would copy over the restored weights. Set training.continual_training=true to "
            "start a fresh optimizer from these weights."
        )

    # Load LR scheduler state (optional)
    load_lr_scheduler = (
        not continual_training and hasattr(actor, "lr_scheduler") and lr_scheduler_dir.exists()
    )
    if load_lr_scheduler:
        lr_scheduler_state = LRSchedulerState(actor.lr_scheduler)
        lr_scheduler_state_dict = {"lr_scheduler_state": lr_scheduler_state}
        try:
            dcp.load(state_dict=lr_scheduler_state_dict, checkpoint_id=str(lr_scheduler_dir))
            logger.info(f"Loaded LR scheduler from {lr_scheduler_dir}")
            loaded.append("lr_scheduler")
        except (Exception, dcp.CheckpointException) as e:
            # The schedule would start again at step 0, with the weights of a later step.
            raise RuntimeError(
                f"Failed to load LR scheduler from {lr_scheduler_dir}: {e}. Resume from another "
                "checkpoint. Drafts that support training.continual_training=true can also start a "
                "new schedule and a fresh optimizer from these weights."
            ) from e
    elif hasattr(actor, "lr_scheduler"):
        logger.info(
            f"LR scheduler checkpoint not found at {lr_scheduler_dir}, skipping LR scheduler load."
        )

    if configured_rates is not None and _rate_limits(actor) != configured_rates:
        logger.warning(
            "This resume keeps the (peak, minimum) learning rates of the checkpoint, %s, and not the "
            "configured ones, %s. To train at other rates, start a new run",
            _rate_limits(actor),
            configured_rates,
        )

    rng_state = None
    rng_path = checkpoint_dir / "rng.pt"
    if not continual_training and rng_path.exists():
        rng_state = torch.load(rng_path, map_location="cpu")
        # Older checkpoints stored only rank zero's streams.
        other_ranks = rng_state.pop("other_ranks", {})
        if other_ranks:
            rng_state = other_ranks.get(dist.get_rank(), rng_state)
        loaded.append("rng")

    actor.checkpoint_source = f"{checkpoint_dir} ({', '.join(loaded)})"

    metadata = _read_checkpoint_metadata(checkpoint_dir / "meta.json")

    return {
        "rng": rng_state,
        "metadata": metadata,
        "iteration": target_step,
        "optimizer_dir": optimizer_dir,
    }


def _restore_fp32_master_params(actor: Any, optim_dir: Path) -> None:
    """Sync BF16Optimizer's fp32 master params after model-only checkpoint load.

    When optimizer state is skipped for continual training, the fp32 master copies
    still hold pre-checkpoint (random init) values.  The first optimizer step
    would copy these back to the model, overwriting the loaded weights.

    Read only the named masters from the optimizer directory. Fall back to the
    loaded bf16 weights when the checkpoint has no compatible masters.
    """
    opt = actor.optimizer
    if not hasattr(opt, "fp32_params"):
        return

    if optim_dir.exists() and (optim_dir / ".metadata").exists():
        try:
            masters = {"optim_state": {"fp32_params": _named_fp32_params(opt)}}
            dcp.load(state_dict=masters, checkpoint_id=str(optim_dir))
            opt.optimizer.state.clear()
            logger.info(f"Loaded fp32 master params from {optim_dir}")
            return
        except (Exception, dcp.CheckpointException) as e:
            logger.warning(f"Failed to load fp32 params from optimizer checkpoint: {e}")

    if hasattr(opt, "sync_fp32_params_from_model"):
        opt.sync_fp32_params_from_model()
        logger.info("Synced optimizer fp32 master params from bf16 model weights (lossy)")


def finalize_load(actor: Any, checkpoint_payload: dict[str, Any] | None) -> None:
    if checkpoint_payload is None:
        dist.barrier()
        return

    continual_training = getattr(actor.args, "continual_training", False)

    if checkpoint_payload.get("rng") is not None and not continual_training:
        rng_state = checkpoint_payload["rng"]
        if "torch" in rng_state:
            torch.set_rng_state(rng_state["torch"])
        if torch.cuda.is_available() and "cuda" in rng_state:
            torch.cuda.set_rng_state_all(rng_state["cuda"])

    metadata = checkpoint_payload.get("metadata") or {}
    iteration = checkpoint_payload.get("iteration")
    if metadata and not continual_training:
        actor.global_step = int(metadata.get("global_step", actor.global_step))
        next_step = metadata.get("next_step") or metadata.get("next_inference_id")
        if next_step is not None:
            actor.args.start_step = next_step
    elif iteration is not None and not continual_training:
        if getattr(actor.args, "start_step", None) is None:
            actor.args.start_step = iteration

    if continual_training and hasattr(actor, "optimizer"):
        _restore_fp32_master_params(actor, checkpoint_payload["optimizer_dir"])

    torch.cuda.synchronize()
    dist.barrier()


def save(actor: Any, step: int) -> None:
    """Save checkpoint to disk.

    Saves model weights and optimizer state to separate directories.
    This allows loading weights without optimizer or deleting optimizer before loading.
    """
    torch.cuda.synchronize()

    base_dir = Path(actor.args.checkpoint_dir).expanduser()
    step_id = step + 1
    checkpoint_dir = base_dir / f"iter_{step_id:07d}"
    model_dir = checkpoint_dir / "model"
    optimizer_dir = checkpoint_dir / "optimizer"
    lr_scheduler_dir = checkpoint_dir / "lr_scheduler"

    # DCP creates each component directory and coordinates its writers. Keep the
    # planner's object collectives off the training GPUs, including between updates.
    group = get_gloo_group()

    # Save model weights
    model_state = ModelState(actor.model)
    state_dict = {"model_state": model_state}
    dcp.save(state_dict, checkpoint_id=str(model_dir), process_group=group)

    if hasattr(actor, "optimizer") and actor.optimizer is not None:
        optimizer_state = OptimizerState(actor.model, actor.optimizer)
        optim_state_dict = {"optim_state": optimizer_state}
        dcp.save(optim_state_dict, checkpoint_id=str(optimizer_dir), process_group=group)

    if hasattr(actor, "lr_scheduler") and actor.lr_scheduler is not None:
        lr_scheduler_state = LRSchedulerState(actor.lr_scheduler)
        lr_scheduler_state_dict = {"lr_scheduler_state": lr_scheduler_state}
        dcp.save(lr_scheduler_state_dict, checkpoint_id=str(lr_scheduler_dir), process_group=group)

    rank = dist.get_rank()
    try:
        rng = {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}
    except Exception as exc:
        rng = f"rank {rank}: {type(exc).__name__}: {exc}"
    states = [None] * dist.get_world_size() if rank == 0 else None
    dist.gather_object(rng, states, dst=0, group=group)

    # Report failures on all ranks before they resume training or publish a new step.
    error = [None]
    if rank == 0:
        try:
            for state in states:
                if isinstance(state, str):
                    raise RuntimeError(f"Failed to capture RNG on {state}")
            _finish_checkpoint(actor, step, checkpoint_dir, states)
        except Exception as exc:
            error[0] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(error, src=0, group=group)
    if error[0] is not None:
        raise RuntimeError(f"Failed to finish checkpoint {checkpoint_dir}: {error[0]}")


def _finish_checkpoint(actor: Any, step: int, checkpoint_dir: Path, rng_states: list) -> None:
    step_id = step + 1
    # Keep the rank-zero fields readable by existing checkpoint consumers.
    rng_state = {**rng_states[0], "other_ranks": dict(enumerate(rng_states[1:], start=1))}
    torch.save(rng_state, checkpoint_dir / "rng.pt")

    metadata = {
        "iteration": step_id,
        "step": step,
        "inference_id": step,  # compat: old checkpoints use this key
        "next_step": step + 1,
        "next_inference_id": step + 1,  # compat: old checkpoints use this key
        "global_step": actor.global_step,
        "world_size": dist.get_world_size(),
        "timestamp": time.time(),
    }
    _write_checkpoint_metadata(checkpoint_dir / "meta.json", metadata)

    tracker_file = checkpoint_dir.parent / "latest_checkpointed_iteration.txt"
    tmp_tracker = tracker_file.with_suffix(".tmp")
    tmp_tracker.write_text(str(step_id))
    tmp_tracker.replace(tracker_file)
    logger.info(f"Saved checkpoint to {checkpoint_dir}")
