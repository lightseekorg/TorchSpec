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

import abc
import concurrent.futures
import dataclasses
import itertools
import json
import logging
import os
import time
from argparse import Namespace
from contextlib import nullcontext
from typing import Callable, Optional

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh

from torchspec.config.mooncake_config import MooncakeConfig
from torchspec.data.utils import DataCollatorWithPadding
from torchspec.models.draft.moe import refuse_moe_serving, update_router_biases
from torchspec.training import checkpoint
from torchspec.training.data_fetcher import MooncakeDataFetcher, PrefetchedDataFetcher
from torchspec.training.fsdp import init_empty_weights
from torchspec.training.optimizer import BF16Optimizer
from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore
from torchspec.utils.distributed import get_gloo_group, get_usp_device_mesh, get_usp_grad_sync_mesh
from torchspec.utils.logging import logger
from torchspec.utils.processing import get_assistant_token_ids
from torchspec.utils.profiling import TrainProfiler
from torchspec.utils.train_dump import extract_gradients, extract_model_weights


@dataclasses.dataclass
class DeferredTrainMetrics:
    """One-step-delayed GPU metric transfer.

    The current step enqueues a non-blocking copy into pinned host memory. The
    next step is submitted before these values are materialized, allowing CPU
    launch work to overlap the previous step's device-to-host dependency.
    """

    cpu_values: torch.Tensor
    source_values: torch.Tensor
    ready_event: torch.cuda.Event
    metric_step: int
    finalize_values: Callable[[list[float]], dict]
    data_time: float = 0.0
    compute_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = dataclasses.field(
        default_factory=list
    )
    optimizer_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = dataclasses.field(
        default_factory=list
    )
    step_events: Optional[tuple[torch.cuda.Event, torch.cuda.Event]] = None
    step_lr: Optional[float] = None

    def finalize(self) -> dict:
        if self.step_events is not None:
            self.step_events[1].synchronize()
        else:
            self.ready_event.synchronize()

        metrics = self.finalize_values(self.cpu_values.tolist())
        metrics["_metrics_step"] = self.metric_step
        metrics["train/step_lr"] = self.step_lr

        if self.step_events is not None:
            metrics["perf/step_time"] = (
                self.step_events[0].elapsed_time(self.step_events[1]) / 1000.0
            )
            metrics["perf/data_time"] = self.data_time
            metrics["perf/compute_time"] = (
                sum(start.elapsed_time(end) for start, end in self.compute_events) / 1000.0
            )
            metrics["perf/optimizer_time"] = (
                sum(start.elapsed_time(end) for start, end in self.optimizer_events) / 1000.0
            )

        # The copy and timing events are complete; release the CUDA source now.
        self.source_values = torch.empty(0)
        return metrics


class Trainer(abc.ABC):
    """Base trainer for async training pipeline.

    Provides shared infrastructure: device mesh, data fetching, training loop
    skeleton, checkpointing, and profiling. Subclasses implement model-specific
    logic via ``init_model``, ``_train_step``, and ``_aggregate_metrics``.
    """

    # FSDP keeps whole, unsharded gradients between micro-batches that do not sync. A large draft
    # saves that memory by syncing each one.
    _sync_every_micro_batch = False

    def __init__(self, args: Namespace):
        self.args = args

        self._setup_device_mesh()
        torch.manual_seed(getattr(args, "seed", 42))

        self.fsdp_cpu_offload = getattr(args, "fsdp_cpu_offload", False)

        self.global_step = 0
        self.model = None
        self.draft_model = None
        self.optimizer: Optional[BF16Optimizer] = None
        self.lr_scheduler = None
        self.checkpoint_source = "none"
        self.data_fetcher: Optional[MooncakeDataFetcher] = None
        self.train_queue = None
        self.mooncake_store: Optional[EagleMooncakeStore] = None
        self._eval_cache: list[dict] = []

        self.prof = TrainProfiler(args)

        self.dynamic_loss_mask = getattr(args, "dynamic_loss_mask", False)
        self.last_turn_loss_only = getattr(args, "last_turn_loss_only", False)
        self.assistant_header_ids, self.end_token_ids, self.skip_after_header = (
            get_assistant_token_ids(self.args)
        )

        self.save_debug_train_data = getattr(args, "save_debug_train_data", None)
        self.max_dump_steps = getattr(args, "max_dump_steps", 5)

        self._enable_perf_metrics = getattr(args, "enable_perf_metrics", True)
        self._pending_train_metrics: Optional[DeferredTrainMetrics] = None

        self._io_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._eval_cache_save_future: Optional[concurrent.futures.Future] = None

    # ------------------------------------------------------------------
    # Device mesh
    # ------------------------------------------------------------------

    def _setup_device_mesh(self) -> None:
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        self.cache_rank = rank

        usp_mesh = None
        if getattr(self.args, "attention_backend", None) == "usp":
            usp_mesh = get_usp_device_mesh()

        if usp_mesh is not None:
            self.mesh = usp_mesh
            self.dp_size = getattr(self.args, "dp_size", world_size)
            self.dp_mesh = usp_mesh["draft_dp"]
            self.grad_sync_mesh = get_usp_grad_sync_mesh()
            if self.grad_sync_mesh is None:
                raise RuntimeError("USP grad sync mesh has not been initialized")
            self.dp_group = usp_mesh.get_group("draft_dp")
            self.dp_rank = dist.get_rank(self.dp_group)
            logger.info(
                f"[Rank {rank}] Device mesh (USP): world_size={world_size}, dp_size={self.dp_size}, "
                f"dp_rank={self.dp_rank}, grad_sync_size={world_size}"
            )
            return

        self.dp_size = world_size
        self.dp_rank = rank

        self.mesh = init_device_mesh("cuda", mesh_shape=(self.dp_size,), mesh_dim_names=("dp",))
        self.dp_group = self.mesh.get_group("dp")
        self.dp_mesh = self.mesh
        self.grad_sync_mesh = self.dp_mesh

        logger.info(
            f"[Rank {rank}] Device mesh (1D): world_size={world_size}, dp_size={self.dp_size}"
        )

    def _get_init_weight_context_manager(self):
        """Meta-device context for non-rank-0 processes to save memory."""

        def cpu_init_weights():
            return torch.device("cpu")

        if dist.get_rank() != 0:
            return init_empty_weights
        return cpu_init_weights

    # ------------------------------------------------------------------
    # Mooncake store
    # ------------------------------------------------------------------

    def init_mooncake_store(
        self,
        mooncake_config: Optional[MooncakeConfig] = None,
    ) -> EagleMooncakeStore:
        if mooncake_config is None:
            mooncake_config = MooncakeConfig.from_flat_args(self.args)

        mooncake_config = dataclasses.replace(
            mooncake_config,
            global_segment_size=0,
            async_put_pool_size=0,
        )

        store = EagleMooncakeStore(mooncake_config)
        store.setup(device=torch.cuda.current_device())
        self.mooncake_store = store
        logger.info(f"[Rank {self.dp_rank}] EagleMooncakeStore initialized")
        return store

    # ------------------------------------------------------------------
    # Data queue
    # ------------------------------------------------------------------

    def set_train_queue(
        self,
        queue,
        mooncake_config: Optional[MooncakeConfig] = None,
        per_dp_rank_batch_size: int = 1,
    ) -> None:
        self.train_queue = queue
        self.per_dp_rank_batch_size = per_dp_rank_batch_size
        usp_enabled = getattr(self.args, "attention_backend", None) == "usp"
        if usp_enabled and per_dp_rank_batch_size != 1:
            raise ValueError("USP requires per_dp_rank_batch_size=1")
        if mooncake_config is not None and self.mooncake_store is None:
            self.init_mooncake_store(mooncake_config)

        collator = DataCollatorWithPadding(usp_enabled=usp_enabled)

        prefetch_depth = getattr(self.args, "prefetch_depth", 0)
        gpu_device = torch.cuda.current_device()

        # When prefetching, stage data on CPU to avoid GPU contention between
        # background Mooncake TCP transfers and forward/backward compute.
        fetch_device = "cpu" if prefetch_depth > 0 else gpu_device

        inner_fetcher = MooncakeDataFetcher(
            queue=self.train_queue,
            mooncake_store=self.mooncake_store,
            collator=collator,
            device=fetch_device,
            batch_size=per_dp_rank_batch_size,
            assistant_header_ids=self.assistant_header_ids,
            end_token_ids=self.end_token_ids,
            dynamic_loss_mask=self.dynamic_loss_mask,
            last_turn_loss_only=self.last_turn_loss_only,
            skip_after_header=self.skip_after_header,
            min_loss_tokens=getattr(self.args, "min_loss_tokens", 0),
            usp_enabled=usp_enabled,
            ttt_length=getattr(self.args, "ttt_length", 1),
            max_seq_length=getattr(self.args, "max_seq_length", None),
        )

        if prefetch_depth > 0:
            self.data_fetcher = PrefetchedDataFetcher(
                inner_fetcher,
                prefetch_depth=prefetch_depth,
                target_device=gpu_device,
            )
            logger.info(
                f"[Rank {self.dp_rank}] Prefetched data fetcher initialized "
                f"(batch_size={per_dp_rank_batch_size}, prefetch_depth={prefetch_depth}, "
                f"staging=CPU, target={gpu_device})"
            )
        else:
            self.data_fetcher = inner_fetcher
            logger.info(
                f"[Rank {self.dp_rank}] Data fetcher initialized with batch_size={per_dp_rank_batch_size}"
            )

    # ------------------------------------------------------------------
    # Eval queue & CPU cache
    # ------------------------------------------------------------------

    def set_eval_queue(
        self,
        queue,
        mooncake_config: Optional[MooncakeConfig] = None,
        per_dp_rank_batch_size: int = 1,
    ) -> None:
        usp_enabled = getattr(self.args, "attention_backend", None) == "usp"
        if mooncake_config is not None and self.mooncake_store is None:
            self.init_mooncake_store(mooncake_config)

        collator = DataCollatorWithPadding(usp_enabled=usp_enabled)

        self._eval_data_fetcher = MooncakeDataFetcher(
            queue=queue,
            mooncake_store=self.mooncake_store,
            collator=collator,
            device=torch.cuda.current_device(),
            batch_size=per_dp_rank_batch_size,
            assistant_header_ids=self.assistant_header_ids,
            end_token_ids=self.end_token_ids,
            dynamic_loss_mask=self.dynamic_loss_mask,
            last_turn_loss_only=self.last_turn_loss_only,
            skip_after_header=self.skip_after_header,
            min_loss_tokens=getattr(self.args, "min_loss_tokens", 0),
            usp_enabled=usp_enabled,
            ttt_length=getattr(self.args, "ttt_length", 1),
            max_seq_length=getattr(self.args, "max_seq_length", None),
        )
        self._eval_collator = collator
        self._eval_cache: list[dict] = []
        logger.info(
            f"[Rank {self.dp_rank}] Eval data fetcher initialized "
            f"with batch_size={per_dp_rank_batch_size}"
        )

    def cache_eval_samples(self, count: int) -> int:
        for sample in itertools.islice(self._eval_data_fetcher, count):
            cpu_sample = {
                k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in sample.items()
            }
            self._eval_cache.append(cpu_sample)
        return len(self._eval_cache)

    def save_eval_cache(self, cache_dir: str) -> None:
        if not getattr(self, "_eval_cache", None):
            return
        self._wait_for_eval_cache_save()

        cache_snapshot = list(self._eval_cache)
        rank = self.cache_rank

        def _save() -> None:
            os.makedirs(cache_dir, exist_ok=True)
            path = os.path.join(cache_dir, f"eval_rank_{rank}.pt")
            tmp_path = path + ".tmp"
            torch.save(cache_snapshot, tmp_path)
            os.replace(tmp_path, path)
            logger.info(f"[Rank {rank}] Saved {len(cache_snapshot)} eval batches to {path}")

        self._eval_cache_save_future = self._io_executor.submit(_save)

    def _wait_for_eval_cache_save(self) -> None:
        fut = self._eval_cache_save_future
        if fut is not None:
            fut.result()
            self._eval_cache_save_future = None

    def clear_eval_cache(self) -> None:
        """Wait for any pending save before dropping the cached eval batches."""
        self._wait_for_eval_cache_save()
        self._eval_cache = []

    def load_eval_cache(self, cache_dir: str) -> int:
        # Safe guard to wait for eval cache save to complete.
        self._wait_for_eval_cache_save()
        prefill_only = not getattr(self.args, "train_with_decode", False)
        if prefill_only:
            self._eval_cache = []

        path = os.path.join(cache_dir, f"eval_rank_{self.cache_rank}.pt")
        if not os.path.exists(path):
            return 0
        try:
            loaded = torch.load(path, weights_only=False, mmap=True)
        except Exception as exc:
            logger.warning("[Rank %s] Corrupt eval cache at %s: %s", self.dp_rank, path, exc)
            return 0
        if prefill_only and (
            not isinstance(loaded, list) or any(not isinstance(batch, dict) for batch in loaded)
        ):
            logger.warning("[Rank %s] Invalid eval batch list at %s", self.dp_rank, path)
            return 0

        self._eval_cache = loaded
        logger.info("[Rank %s] Loaded %s eval batches from %s", self.dp_rank, len(loaded), path)
        return len(loaded)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train_from_queue(self, step: int, num_batches: int) -> dict:
        if self.data_fetcher is None:
            raise RuntimeError("Data fetcher not initialized. Call set_train_queue first.")
        perf = self._enable_perf_metrics
        if perf:
            t0 = time.time()
            step_start = torch.cuda.Event(enable_timing=True)
            step_end = torch.cuda.Event(enable_timing=True)
            step_start.record()
        metrics = self._train_core_from_queue(step=step, num_batches=num_batches)
        if isinstance(metrics, DeferredTrainMetrics):
            if perf:
                step_end.record()
                metrics.step_events = (step_start, step_end)
            previous_metrics = self._pending_train_metrics
            self._pending_train_metrics = metrics
            metrics = previous_metrics.finalize() if previous_metrics is not None else {}
        elif perf:
            # Immediate metric aggregation has already synchronized the step.
            metrics["perf/step_time"] = time.time() - t0
        self.prof.step(step=step)
        return metrics

    def flush_pending_metrics(self) -> dict:
        """Materialize the final deferred training metrics, if any."""
        pending = self._pending_train_metrics
        self._pending_train_metrics = None
        return pending.finalize() if pending is not None else {}

    def _train_core_from_queue(self, step: int, num_batches: int) -> dict:
        """Training loop skeleton.

        Calls ``_train_step`` for each micro-batch, wrapped with debug logging
        and optional dump extraction.  One optimizer step is performed after
        all micro-batches.  ``global_step`` counts optimizer steps.
        """
        self.model.train()
        accumulation_steps = num_batches

        all_step_metrics: list[dict] = []
        grad_norm = None
        step_lr = None

        perf = self._enable_perf_metrics
        if perf:
            data_time = 0.0
            compute_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            t_data_start = time.time()

        # Gradient sync control for micro-batch accumulation.
        # FSDP2 fully_shard: use set_requires_gradient_sync(bool)
        # replicate (DDP): use no_sync() context manager
        _model = getattr(self.model, "_orig_mod", self.model)
        _set_grad_sync = getattr(_model, "set_requires_gradient_sync", None)
        _no_sync = getattr(_model, "no_sync", None) if _set_grad_sync is None else None

        batches = self.prof.iterate_train_actor(self._iter_batches_from_queue(num_batches))
        for batch_idx, batch in enumerate(batches):
            is_last = batch_idx == num_batches - 1

            if perf:
                data_time += time.time() - t_data_start
                evt_start = torch.cuda.Event(enable_timing=True)
                evt_end = torch.cuda.Event(enable_timing=True)
                evt_start.record()

            if logger.isEnabledFor(logging.DEBUG):
                self._log_batch_debug(batch, step, batch_idx, num_batches)

            if _set_grad_sync is not None:
                _set_grad_sync(is_last or self._sync_every_micro_batch)
                ctx = nullcontext()
            else:
                ctx = _no_sync() if (_no_sync is not None and not is_last) else nullcontext()

            with ctx:
                step_metrics = self._train_step(
                    batch=batch,
                    accumulation_steps=accumulation_steps,
                    step=step,
                    batch_idx=batch_idx,
                    num_batches=num_batches,
                )

            if is_last:
                self._maybe_dump(batch, step_metrics, step, batch_idx)
                _evt_opt_s = torch.cuda.Event(enable_timing=True)
                _evt_opt_e = torch.cuda.Event(enable_timing=True)
                _evt_opt_s.record()
                # The step also advances the schedule, so afterwards this is the next step's rate.
                step_lr = self.optimizer.get_learning_rate()
                grad_norm = self.optimizer.step()
                _evt_opt_e.record()
                step_metrics["_opt_events"] = (_evt_opt_s, _evt_opt_e)

            if perf:
                evt_end.record()
                compute_events.append((evt_start, evt_end))

            all_step_metrics.append(step_metrics)

            if perf:
                t_data_start = time.time()

        if len(all_step_metrics) < num_batches:
            # The queue does not recover, so another step would wait for data forever.
            raise RuntimeError(
                f"The training data ended after {len(all_step_metrics)} of {num_batches} batches of "
                f"step {step + 1}, so its optimizer step did not run"
            )

        self.global_step += 1

        if all_step_metrics:
            self._constrain_weights()
            self._balance_moe_load(step)

        metrics = self._aggregate_metrics(all_step_metrics, step, grad_norm=grad_norm)
        if isinstance(metrics, DeferredTrainMetrics):
            metrics.step_lr = step_lr
        else:
            metrics["train/step_lr"] = step_lr
        if perf:
            optimizer_events = []
            for m in all_step_metrics:
                if "_opt_events" in m:
                    optimizer_events.append(m["_opt_events"])

            if isinstance(metrics, DeferredTrainMetrics):
                metrics.data_time = data_time
                metrics.compute_events = compute_events
                metrics.optimizer_events = optimizer_events
            else:
                # Immediate aggregation synchronized CUDA, so event queries are ready.
                metrics["perf/data_time"] = data_time
                metrics["perf/compute_time"] = (
                    sum(start.elapsed_time(end) for start, end in compute_events) / 1000.0
                )
                metrics["perf/optimizer_time"] = (
                    sum(start.elapsed_time(end) for start, end in optimizer_events) / 1000.0
                )

        return metrics

    def _constrain_weights(self) -> None:
        """Put the updated weights back into the range that the draft allows, if it has one."""

    def _balance_moe_load(self, step: int) -> None:
        """Step the draft's MoE router biases, if it has any. Runs on every rank."""
        imbalance = update_router_biases(self.draft_model)
        if imbalance is not None and step % 50 == 0:
            ratios = ", ".join(f"{ratio:.2f}" for ratio in imbalance.tolist())
            logger.info(f"step {step}: MoE max/mean expert load {ratios}")

    def _iter_batches_from_queue(self, num_batches: int):
        yield from itertools.islice(self.data_fetcher, num_batches)

    # ------------------------------------------------------------------
    # Checkpointing & persistence
    # ------------------------------------------------------------------

    def save_model(self, step: int, force_sync: bool = False) -> None:
        if not self.args.checkpoint_dir:
            return
        checkpoint.save(self, step=step)

    def _write_serving_artifacts(self, model, state_dict: dict, output_dir: str) -> None:
        if hasattr(model, "config"):
            config = (
                model.config_for_serving() if hasattr(model, "config_for_serving") else model.config
            )
            if isinstance(config, dict):
                with open(os.path.join(output_dir, "config.json"), "w") as config_file:
                    json.dump(config, config_file, indent=2)
            else:
                config.save_pretrained(output_dir)
        if hasattr(model, "state_dict_for_serving"):
            state_dict = model.state_dict_for_serving(state_dict)
        torch.save(state_dict, os.path.join(output_dir, "pytorch_model.bin"))

    def _synchronize_serving_error(self, error: Exception | None) -> str | None:
        if not dist.is_initialized():
            return None if error is None else f"{type(error).__name__}: {error}"

        group = get_gloo_group()
        errors = [None] * dist.get_world_size(group)
        local_error = None if error is None else f"{type(error).__name__}: {error}"
        dist.all_gather_object(errors, local_error, group=group)
        return next((message for message in errors if message is not None), None)

    def save_draft_model_for_serving(self, output_dir: str) -> None:
        """Save draft model in HuggingFace format for serving update."""
        model = self.draft_model
        if hasattr(model, "module"):
            model = model.module
        refuse_moe_serving(getattr(model, "config", None))
        os.makedirs(output_dir, exist_ok=True)

        custom_schema = hasattr(model, "config_for_serving") or hasattr(
            model, "state_dict_for_serving"
        )

        save_error = None
        try:
            state_dict = get_model_state_dict(
                self.draft_model,
                options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            )

            if self.dp_rank == 0:
                if hasattr(model, "save_pretrained"):
                    if custom_schema:
                        self._write_serving_artifacts(model, state_dict, output_dir)
                    else:
                        if hasattr(model, "config"):
                            model.config.save_pretrained(output_dir)
                        torch.save(state_dict, os.path.join(output_dir, "pytorch_model.bin"))
                    logger.info(f"[Rank {self.dp_rank}] Saved draft model to {output_dir}")
                else:
                    torch.save(state_dict, os.path.join(output_dir, "pytorch_model.bin"))
                    logger.info(
                        f"[Rank {self.dp_rank}] Saved draft model state dict to {output_dir}"
                    )

        except Exception as error:
            save_error = error

        if custom_schema:
            synchronized_error = self._synchronize_serving_error(save_error)
            if synchronized_error is None:
                return

            strategy = getattr(getattr(self, "args", None), "fsdp_strategy", "REPLICATE")
            if strategy.upper() == "FULL_SHARD":
                if save_error is not None:
                    raise save_error
                raise RuntimeError(
                    f"Failed to save a full serving state dict on another rank: "
                    f"{synchronized_error}"
                )

            logger.warning(
                f"[Rank {self.dp_rank}] Failed to save with FSDP2 state dict, trying fallback: "
                f"{synchronized_error}"
            )
            fallback_error = None
            try:
                if self.dp_rank == 0:
                    self._write_serving_artifacts(model, model.state_dict(), output_dir)
                    logger.info(
                        f"[Rank {self.dp_rank}] Saved draft model using save_pretrained to {output_dir}"
                    )
            except Exception as error:
                fallback_error = error

            synchronized_error = self._synchronize_serving_error(fallback_error)
            if synchronized_error is not None:
                if fallback_error is not None:
                    raise fallback_error
                raise RuntimeError(
                    f"Failed to save serving artifacts on another rank: {synchronized_error}"
                )
            return

        if save_error is not None:
            logger.warning(
                f"[Rank {self.dp_rank}] Failed to save with FSDP2 state dict, trying fallback: "
                f"{save_error}"
            )
            if self.dp_rank == 0:
                if hasattr(model, "save_pretrained"):
                    model.save_pretrained(output_dir)
                    logger.info(
                        f"[Rank {self.dp_rank}] Saved draft model using save_pretrained to {output_dir}"
                    )
                else:
                    torch.save(model.state_dict(), os.path.join(output_dir, "pytorch_model.bin"))
                    logger.info(
                        f"[Rank {self.dp_rank}] Saved draft model state dict to {output_dir}"
                    )

        if dist.is_initialized():
            dist.barrier()

    def load_checkpoint(self) -> dict | None:
        return checkpoint.load(self)

    def close(self) -> None:
        self._wait_for_eval_cache_save()
        self._io_executor.shutdown(wait=True)
        if self.mooncake_store is not None and hasattr(self.mooncake_store, "close"):
            self.mooncake_store.close()
            logger.info(f"[Rank {self.dp_rank}] EagleMooncakeStore closed")

    # ------------------------------------------------------------------
    # Debug logging & dump helpers
    # ------------------------------------------------------------------

    def _log_batch_debug(self, batch: dict, step: int, batch_idx: int, num_batches: int) -> None:
        batch_size = batch["input_ids"].shape[0]
        seq_len = batch["input_ids"].shape[1]
        hs_shape = (
            tuple(batch["hidden_states"].shape) if batch.get("hidden_states") is not None else None
        )
        logger.debug(
            f"step={step} batch={batch_idx}/{num_batches} | "
            f"batch_size={batch_size}, seq_len={seq_len}, "
            f"input_ids={tuple(batch['input_ids'].shape)}, hidden_states={hs_shape}"
        )

    def _should_dump_step(self) -> bool:
        return bool(self.save_debug_train_data and (self.global_step + 1) <= self.max_dump_steps)

    def _maybe_dump(self, batch: dict, step_metrics: dict, step: int, batch_idx: int) -> None:
        if not self._should_dump_step():
            return

        self._save_dump_data(
            batch=batch,
            step_metrics=step_metrics,
            gradients=extract_gradients(self.model),
            model_weights=extract_model_weights(self.model),
            step=step,
            batch_idx=batch_idx,
        )

    def _save_dump_data(
        self,
        *,
        batch: dict,
        step_metrics: dict,
        gradients: dict,
        model_weights: dict,
        step: int,
        batch_idx: int,
    ) -> None:
        """Save debug dump data. Override in subclass for model-specific dumps."""

    # ------------------------------------------------------------------
    # Subclass contract
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def init_model(self, *args, **kwargs) -> int:
        """Initialize model, optimizer, and load checkpoint.

        Returns:
            Start step.
        """
        ...

    @abc.abstractmethod
    def _train_step(
        self,
        batch: dict,
        accumulation_steps: int,
        step: int,
        batch_idx: int,
        num_batches: int,
    ) -> dict:
        """Run forward + backward for a single micro-batch.

        The optimizer step is handled by the base class after the last
        micro-batch — do NOT call ``self.optimizer.step()`` here.

        Returns:
            Dict of step-level metrics for later aggregation.
        """
        ...

    @abc.abstractmethod
    def _aggregate_metrics(
        self, all_step_metrics: list[dict], step: int, *, grad_norm: torch.Tensor = None
    ) -> dict:
        """Aggregate per-step metrics into a single metrics dict.

        Called once per optimizer step after all micro-batches.
        """
        ...
