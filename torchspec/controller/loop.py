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

"""Pipeline training loop: main training loop with sync training and async inference."""

import re
import shutil
import tempfile
import time
from pathlib import Path

import ray
import wandb
from tqdm import tqdm

from torchspec.controller import eval as eval_utils
from torchspec.controller.eval import (
    generate_eval_cache,
    run_eval,
    setup_eval,
    update_checkpoint_eval_meta,
)
from torchspec.controller.health import StepGate, TrainingUnhealthy, update_status
from torchspec.utils.logging import get_tb_writer, logger


def _write_training_metrics(metrics: dict, train_step: int, inference_step: int) -> None:
    loss = metrics.get("train/avg_loss")
    if isinstance(loss, (int, float)):
        parts = []
        grad_norm = metrics.get("train/grad_norm")
        if isinstance(grad_norm, (int, float)):
            parts.append(f" grad_norm={grad_norm:.6g}")
        if "train/step_lr" in metrics:
            parts.append(f" lr={metrics['train/step_lr']:.3g} update={update_status(metrics)}")
        supervised_tokens = metrics.get("train/supervised_tokens")
        if isinstance(supervised_tokens, (int, float)):
            parts.append(f" supervised_tokens={int(round(supervised_tokens))}")
        supervised_anchors = metrics.get("train/supervised_anchors")
        if isinstance(supervised_anchors, (int, float)):
            parts.append(f" anchors={int(round(supervised_anchors))}")
        logger.info("TRAIN_STEP step=%d loss=%.6f%s", train_step, loss, "".join(parts))

    if getattr(wandb, "run", None) is not None:
        wandb.log(metrics)

    tb_writer = get_tb_writer()
    if tb_writer is not None:
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                scalar_step = inference_step if key.startswith("inference/") else train_step
                tb_writer.add_scalar(key, value, scalar_step)


def _maybe_sync_draft_weights(args, completed_steps, train_group, inference_engines):
    """Sync draft model weights to inference engines (decode mode only)."""
    weight_sync_enabled = getattr(args, "decode_weight_sync_enabled", False)
    weight_sync_interval = getattr(args, "decode_weight_sync_interval", 500)
    if not (
        getattr(args, "train_with_decode", False)
        and weight_sync_enabled
        and inference_engines
        and weight_sync_interval > 0
        and completed_steps > 0
        and completed_steps % weight_sync_interval == 0
    ):
        return

    # NOTE: uses local tmp dir; for multi-node, ensure output_dir is on shared filesystem.
    tmp_dir = tempfile.mkdtemp(prefix="draft_weight_sync_")
    try:
        logger.info(f"Step {completed_steps}: saving draft model to {tmp_dir}")
        train_group.save_draft_model_for_serving(tmp_dir)

        logger.info(f"Step {completed_steps}: updating {len(inference_engines)} engine(s)")
        update_results = ray.get(
            [engine.update_weights_from_disk.remote(tmp_dir) for engine in inference_engines]
        )
        for i, res in enumerate(update_results):
            log_fn = logger.info if res.get("success") else logger.warning
            log_fn(f"Engine {i}: success={res.get('success')}, message={res.get('message')}")
    except Exception:
        logger.exception(f"Step {completed_steps}: weight sync failed, skipping")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        logger.info(f"Cleaned up temp dir {tmp_dir}")


def _is_save_interval_step(step: int, interval: int) -> bool:
    return interval > 0 and step % interval == 0


def _cleanup_old_checkpoints(
    checkpoint_dir: str | None, max_checkpoints: int, current_best: float = -float("inf")
) -> float:
    """Keep the most recent checkpoints and return the best score among them."""
    if not checkpoint_dir or max_checkpoints <= 0:
        return current_best

    base_dir = Path(checkpoint_dir).expanduser()
    if not base_dir.exists():
        return current_best

    # Checkpoint save uses seven digits, expanding only for larger iteration numbers.
    iter_dirs = sorted(
        (
            d
            for d in base_dir.iterdir()
            if re.fullmatch(r"iter_(?:[0-9]{7}|[1-9][0-9]{7,})", d.name) and d.is_dir()
        ),
        key=lambda d: int(d.name.removeprefix("iter_")),
    )

    # An interrupted save can leave a directory newer than the latest finished checkpoint. It must
    # not take the place of a finished one.
    newer_dirs = []
    tracker = base_dir / "latest_checkpointed_iteration.txt"
    if tracker.is_file():
        latest = int(tracker.read_text())
        newer_dirs = [d for d in iter_dirs if int(d.name.removeprefix("iter_")) > latest]
        iter_dirs = iter_dirs[: len(iter_dirs) - len(newer_dirs)]

    # Publish the new best before deleting the checkpoint the old pointer may name.
    best_score = eval_utils.refresh_best_checkpoint(
        base_dir, iter_dirs[-max_checkpoints:] + newer_dirs
    )
    for old_dir in iter_dirs[:-max_checkpoints]:
        logger.info(f"Removing old checkpoint: {old_dir}")
        try:
            shutil.rmtree(old_dir)
        except OSError as e:
            logger.warning(f"Failed to remove old checkpoint {old_dir}: {e}")
    return best_score


def _save_final_checkpoint(
    args, step, train_group, evaluate, best_eval_score, max_checkpoints
) -> None:
    logger.info(f"Saving final checkpoint at step {step}...")
    # Save first, so that a failed eval does not lose the checkpoint.
    train_group.save_model(step, force_sync=True)
    eval_metrics = evaluate(step)
    best_eval_score = update_checkpoint_eval_meta(
        args.checkpoint_dir, step, eval_metrics, best_eval_score
    )
    _cleanup_old_checkpoints(args.checkpoint_dir, max_checkpoints, best_eval_score)


def _save_before_stopping(step: int, train_group) -> None:
    """Keep the steps since the last save, but let the error that stops the run through."""
    try:
        # No rotation: this checkpoint may be a bad one, and must not replace a good one.
        train_group.save_model(step, force_sync=True)
    except Exception:
        logger.exception(f"Failed to save a checkpoint at step {step}")


def _safe_training_cleanup(
    args, inference_manager, inference_future, inference_engines=None
) -> None:
    """Best-effort teardown for inference manager and mooncake master actor."""
    if inference_manager is not None:
        try:
            ray.get(inference_manager.stop.remote())
        except Exception as exc:
            logger.warning(f"Failed to stop inference manager: {exc}")
        if inference_future is not None:
            try:
                ray.get(inference_future)
            except Exception as exc:
                logger.warning(
                    f"Inference manager run loop exited with error during cleanup: {exc}"
                )

    if inference_engines:
        logger.info(f"Shutting down {len(inference_engines)} inference engine(s)...")
        shutdown_refs = []
        for engine in inference_engines:
            try:
                shutdown_refs.append(engine.shutdown.remote())
            except Exception as exc:
                logger.warning(f"Failed to initiate engine shutdown: {exc}")
        for ref in shutdown_refs:
            try:
                ray.get(ref, timeout=30)
            except Exception as exc:
                logger.warning(f"Engine shutdown timed out or failed: {exc}")

    mooncake_master_actor = getattr(args, "_mooncake_master_actor", None)
    if mooncake_master_actor is not None:
        try:
            ray.get(mooncake_master_actor.shutdown.remote(), timeout=10)
        except Exception as exc:
            logger.warning(f"Failed to shutdown mooncake master actor: {exc}")


def _inference_is_idle(inference_manager, controller_status: dict) -> bool:
    """Whether every prompt has failed or has its sample in the pool.

    Queue sizes would not show this: a prompt or a sample on its way between the two actors is in
    no queue, and can take long to arrive.
    """
    if controller_status["prompt_buffer_size"] > 0:
        return False
    manager_status = ray.get(inference_manager.get_status.remote())
    return manager_status["prompts_done"] == controller_status["prompts_taken"]


def training_loop(
    args,
    controller,
    inference_manager,
    train_group,
    inference_engines=None,
    dataset_size=None,
    eval_dataset_size=None,
):
    """Run the training loop with sync training and async inference.

    Training is synchronous - waits for each step to complete.
    Inference runs in background, continuously producing data.

    Each optimizer step (with draft_accumulation_steps dispatches):
      1. Controller dispatches per_dp_rank_batch_size * dp_size samples, accumulation_steps times
      2. Each DP rank receives per_dp_rank_batch_size * accumulation_steps samples total
      3. train_from_queue(num_batches=accumulation_steps) processes all micro-batches
      4. Optimizer steps after the last micro-batch

    completed_steps counts optimizer steps (consistent with lr_total_steps).

    Args:
        args: Configuration arguments.
        controller: AsyncTrainingController ray actor handle (dataset already loaded).
        inference_manager: AsyncInferenceManager ray actor handle.
        train_group: Training group with set_train_queues method.
        dataset_size: Number of training samples. If None, queried from controller.
        eval_dataset_size: Number of eval samples. If None, queried from controller. 0 means no eval.
    """
    if dataset_size is None:
        dataset_size = ray.get(controller.get_dataset_size.remote())
    if dataset_size <= 0:
        raise ValueError(
            f"Training dataset size is {dataset_size}. "
            f"Ensure controller.load_dataset() was called before run_training_loop()."
        )
    if eval_dataset_size is None:
        eval_dataset_size = ray.get(controller.get_eval_dataset_size.remote())

    # ── Eval setup ──────────────────────────────────────────────
    eval_state = setup_eval(controller, train_group, args, eval_dataset_size)

    # Inference engine is alive. Run eval hs generation first.
    if eval_state.eval_enabled and not eval_state.eval_cache_loaded:
        generate_eval_cache(controller, train_group, eval_state)

    eval_interval = eval_state.eval_interval
    eval_enabled = eval_state.eval_enabled
    best_eval_score = eval_state.best_eval_score
    guard = eval_utils.CollapseGuard(args, eval_enabled)

    def evaluate(step: int) -> dict:
        eval_metrics = run_eval(step, train_group, eval_enabled)
        guard.check(step, eval_metrics)
        return eval_metrics

    dp_size = (
        getattr(args, "dp_size", None) or args.training_num_nodes * args.training_num_gpus_per_node
    )
    num_steps = args.num_train_steps
    accumulation_steps = getattr(args, "draft_accumulation_steps", 1)
    # steps_per_epoch in optimizer steps, pre-computed in auto_calculate_training_steps
    steps_per_epoch = getattr(args, "steps_per_epoch", dataset_size // args.global_batch_size)
    if steps_per_epoch == 0:
        steps_per_epoch = 1
    num_epochs = getattr(args, "num_epochs", 1)

    # Submit training data AFTER eval hs generation so that training prompts don't
    # leak into the inference pipeline during eval.
    # Resume is best-effort: completed optimizer steps determine epoch/skip, but
    # async prompt/result buffers can still lose or replay a small tail.
    start_step = ray.get(train_group._actor_handlers[0].get_global_step.remote())
    resume_epoch = start_step // steps_per_epoch if steps_per_epoch > 0 else 0
    resume_skip = (start_step % steps_per_epoch) * args.global_batch_size if start_step > 0 else 0
    guard.start(start_step, evaluate)
    ray.get(controller.submit_training_dataset.remote(epoch=resume_epoch, skip=resume_skip))

    logger.info(
        f"Starting: num_steps={num_steps}, num_epochs={num_epochs}, "
        f"steps_per_epoch={steps_per_epoch}, global_batch_size={args.global_batch_size}, "
        f"accumulation_steps={accumulation_steps}, "
        f"dp_size={dp_size}, per_dp_rank_batch_size={args.per_dp_rank_batch_size}"
    )

    enable_perf = getattr(args, "enable_perf_metrics", True)
    prefetch_batches = max(accumulation_steps, getattr(args, "prefetch_depth", 0))

    actor = train_group._actor_handlers[0]
    gate = StepGate(
        lambda: ray.get(actor.get_checkpoint_source.remote()),
        resumed=start_step > 0,
    )

    def max_checkpoints() -> int:
        # The weights may be bad, so keep the older checkpoints until a step is good again.
        return 0 if gate.bad_steps else getattr(args, "max_checkpoints", 0)

    def report_step(metrics: dict, step: int, dispatch_wait: float | None) -> None:
        """Log the metrics of a step, and stop the run if it is unhealthy."""
        # Add step counters for wandb x-axis (required in shared mode)
        metrics["train/step"] = step
        metrics["inference/step"] = completed_steps

        # Add inference metrics (e2e_latency, spec metrics, etc.)
        metrics.update(ray.get(inference_manager.flush_metrics.remote()))

        if enable_perf and dispatch_wait is not None:
            metrics["perf/dispatch_wait"] = dispatch_wait
            step_time = metrics.get("perf/step_time", 0)
            if step_time > 0:
                metrics["perf/train_capacity"] = args.global_batch_size / step_time

            if step % 5 == 0 or step <= 5:
                data_t = metrics.get("perf/data_time", 0)
                compute_t = metrics.get("perf/compute_time", 0)
                fwd_t = metrics.get("perf/forward_time", 0)
                bwd_t = metrics.get("perf/backward_time", 0)
                opt_t = metrics.get("perf/optimizer_time", 0)
                logger.info(
                    f"TIMING step={step}: "
                    f"step={step_time:.3f}s "
                    f"data={data_t:.3f}s "
                    f"compute={compute_t:.3f}s "
                    f"[fwd={fwd_t:.3f}s bwd={bwd_t:.3f}s opt={opt_t:.3f}s] "
                    f"dispatch={dispatch_wait:.3f}s"
                )

        _write_training_metrics(metrics, step, completed_steps)
        try:
            gate.check(step, metrics)
        except TrainingUnhealthy:
            trained = gate.effective_step is not None
            if trained and args.checkpoint_dir and last_saved_step != completed_steps:
                _save_before_stopping(completed_steps, train_group)
            raise

    def flush_metrics() -> None:
        """Check the last step before a save, as Eagle3 reports each step one step later."""
        nonlocal shown_metrics
        results = train_group.flush_pending_train_metrics()
        if isinstance(results, (list, tuple)) and results and results[0]:
            shown_metrics = results[0]
            step = int(shown_metrics.pop("_metrics_step", completed_steps))
            report_step(shown_metrics, step, previous_dispatch_wait)

    def ready_to_save() -> bool:
        """Check the last step. Skip a save that has only bad steps to add to what was loaded."""
        flush_metrics()
        if gate.bad_steps and gate.effective_step is None:
            logger.warning(f"Not saving step {completed_steps}: no step of this run trained yet")
            return False
        return True

    # The progress bar keeps the last metrics when a step has none to show yet.
    shown_metrics: dict = {}
    completed_steps = start_step
    current_epoch = completed_steps // steps_per_epoch + 1
    steps_in_current_epoch = completed_steps % steps_per_epoch
    if start_step > 0:
        logger.info(f"Resuming from step {start_step} (epoch {current_epoch})")
    dispatch_attempts = 0
    consecutive_failures = 0
    queued_batches = 0
    # Until a pass over the dataset has given a batch, inference may be slow or failing.
    pass_has_batch = False
    idle_checks = 0
    pool_size_before_pass = 0
    is_full_pass = resume_skip == 0
    last_saved_step: int | None = None
    previous_dispatch_wait: float | None = None
    progress = tqdm(total=num_steps, desc="Training", unit="step", initial=start_step)
    while completed_steps < num_steps:
        remaining_steps = min(
            num_steps - completed_steps,
            steps_per_epoch - steps_in_current_epoch,
        )
        target_queued_batches = min(
            prefetch_batches,
            remaining_steps * accumulation_steps,
        )
        if enable_perf:
            t_dispatch = time.time()
        status = None
        while queued_batches < target_queued_batches:
            dispatch_attempts += 1

            dispatched = ray.get(controller.try_dispatch_batch.remote())
            if dispatched:
                queued_batches += 1
                consecutive_failures = 0
                pass_has_batch = True
            else:
                consecutive_failures += 1
                if queued_batches >= accumulation_steps:
                    # The current step can run while inference refills the pool.
                    target_queued_batches = queued_batches
                    consecutive_failures = 0
                    continue

                # Only fetch status when needed for logging or reload decision
                if dispatch_attempts % 100 == 0 or consecutive_failures >= 500:
                    status = ray.get(controller.get_full_status.remote())

                if dispatch_attempts % 100 == 0 and status is not None:
                    logger.debug(
                        f"Epoch {current_epoch}, Step {completed_steps}: "
                        f"dispatch failed {dispatch_attempts} times "
                        f"(consecutive={consecutive_failures}), "
                        f"pool_size={status['sample_pool_size']}, "
                        f"need={status['dispatch_batch_size']}"
                    )

                should_reload = False
                if steps_in_current_epoch >= steps_per_epoch:
                    should_reload = True
                elif not pass_has_batch:
                    # The first samples can take long, for example while an engine compiles. The
                    # last one can also reach the pool just after its size was read, so inference
                    # must be idle in two checks.
                    if consecutive_failures >= 500 and consecutive_failures % 100 == 0:
                        idle = _inference_is_idle(inference_manager, status)
                        idle_checks = idle_checks + 1 if idle else 0
                    pool_size = status["sample_pool_size"] if status is not None else 0
                    if idle_checks >= 2 and pool_size < status["dispatch_batch_size"]:
                        if is_full_pass and pool_size <= pool_size_before_pass:
                            # The trainers still work, so keep the steps since the last save.
                            if args.checkpoint_dir and completed_steps not in (
                                start_step,
                                last_saved_step,
                            ):
                                try:
                                    if ready_to_save():
                                        _save_final_checkpoint(
                                            args,
                                            completed_steps,
                                            train_group,
                                            evaluate,
                                            best_eval_score,
                                            max_checkpoints(),
                                        )
                                except eval_utils.TrainingCollapsed:
                                    raise  # More samples would not help this run.
                                except TrainingUnhealthy as unhealthy:
                                    logger.error(f"The last step was also unhealthy. {unhealthy}")
                                except Exception:
                                    logger.exception(
                                        f"Failed to save or evaluate the final checkpoint at step "
                                        f"{completed_steps}"
                                    )
                            raise RuntimeError(
                                f"Training cannot continue after step {completed_steps}: inference "
                                "has processed the whole training dataset and produced no new "
                                "samples. Look for 'Engine dispatch failed' in the log."
                            )
                        logger.warning(
                            f"Inference is done, but the next batch needs "
                            f"{status['dispatch_batch_size']} samples and only {pool_size} are "
                            f"there. Reloading dataset."
                        )
                        pool_size_before_pass = pool_size
                        should_reload = True
                elif (
                    consecutive_failures >= 500
                    and status is not None
                    and status["sample_pool_size"] < status["dispatch_batch_size"]
                    and status.get("prompt_buffer_size", 0) == 0
                ):
                    logger.warning(
                        f"Pool insufficient for dispatch "
                        f"(pool_size={status['sample_pool_size']}, "
                        f"need={status['dispatch_batch_size']}, "
                        f"{queued_batches}/{accumulation_steps} batches queued, "
                        f"{steps_in_current_epoch}/{steps_per_epoch} steps in epoch). "
                        f"Reloading dataset."
                    )
                    pool_size_before_pass = status["sample_pool_size"]
                    should_reload = True

                if should_reload:
                    if completed_steps < num_steps:
                        current_epoch += 1
                        steps_in_current_epoch = 0
                        consecutive_failures = 0
                        idle_checks, is_full_pass, pass_has_batch = 0, True, False
                        logger.info(f"Dataset exhausted, reloading (epoch {current_epoch})...")
                        ray.get(controller.reload_dataset.remote())
                    else:
                        logger.info("Max steps reached, stopping")
                        break

                time.sleep(0.01)
        else:
            # The current optimizer step is fully queued.
            if enable_perf:
                dispatch_wait = time.time() - t_dispatch
            else:
                dispatch_wait = 0.0

            train_futures = [
                actor.train_from_queue.remote(
                    step=completed_steps,
                    num_batches=accumulation_steps,
                )
                for actor in train_group._actor_handlers
            ]

            train_results = ray.get(train_futures)
            queued_batches -= accumulation_steps
            completed_steps += 1

            # Log metrics from training (use rank 0's metrics - they're already all-reduced)
            metrics = train_results[0] if train_results and train_results[0] else {}
            metric_step = int(metrics.pop("_metrics_step", completed_steps))
            metric_dispatch_wait = (
                previous_dispatch_wait
                if metric_step != completed_steps and previous_dispatch_wait is not None
                else dispatch_wait
            )
            previous_dispatch_wait = dispatch_wait
            if metrics:
                shown_metrics = metrics
                report_step(metrics, metric_step, metric_dispatch_wait)

            # ── Eval at explicit interval (if configured) ─────────
            # Skip if a checkpoint save is about to run (it will eval anyway)
            save_due = _is_save_interval_step(completed_steps, args.save_interval)
            eval_due = eval_interval > 0 and completed_steps % eval_interval == 0
            if eval_due and not save_due:
                evaluate(completed_steps)

            steps_in_current_epoch += 1
            dispatch_attempts = 0

            status = ray.get(controller.get_full_status.remote())
            postfix = {
                "loss": f"{shown_metrics.get('train/avg_loss', 0):.3f}",
                "acc": f"{shown_metrics.get('train/avg_acc', 0):.3f}",
                "acc_len": (
                    f"{shown_metrics['train/accept_len']:.2f}"
                    if "train/accept_len" in shown_metrics
                    else f"{shown_metrics.get('train/simulated_acc_len', 0):.2f}"
                ),
                "thru": f"{status['inference_speed']:.1f}",
            }
            if enable_perf:
                postfix["I"] = f"{shown_metrics.get('perf/infer_capacity', 0):.1f}"
                postfix["T"] = f"{shown_metrics.get('perf/train_capacity', 0):.1f}"
                postfix["wait"] = f"{dispatch_wait:.1f}s"
                postfix["pool"] = status["sample_pool_size"]
            postfix["epoch"] = f"{current_epoch}/{num_epochs}"
            # Set postfix before update so tqdm emits only one line
            progress.set_postfix(postfix, refresh=False)
            progress.update(1)

            if save_due and ready_to_save():
                eval_metrics = evaluate(completed_steps)
                logger.info(f"Saving checkpoint at step {completed_steps}...")
                train_group.save_model(completed_steps)
                last_saved_step = completed_steps
                best_eval_score = update_checkpoint_eval_meta(
                    args.checkpoint_dir, completed_steps, eval_metrics, best_eval_score
                )
                best_eval_score = _cleanup_old_checkpoints(
                    args.checkpoint_dir, max_checkpoints(), best_eval_score
                )
            elif save_due and eval_due:
                evaluate(completed_steps)  # The skipped save would have done it.

            _maybe_sync_draft_weights(args, completed_steps, train_group, inference_engines)

            # Check if epoch completed
            if steps_in_current_epoch >= steps_per_epoch:
                logger.info(
                    f"Epoch {current_epoch} completed ({steps_in_current_epoch} steps). "
                    f"Total steps: {completed_steps}/{num_steps}"
                )

                if (
                    args.save_per_epoch
                    and args.checkpoint_dir
                    and last_saved_step != completed_steps
                    and ready_to_save()
                ):
                    eval_metrics = evaluate(completed_steps)
                    logger.info(
                        f"Saving checkpoint at end of epoch {current_epoch} "
                        f"(step {completed_steps})..."
                    )
                    train_group.save_model(completed_steps)
                    last_saved_step = completed_steps
                    best_eval_score = update_checkpoint_eval_meta(
                        args.checkpoint_dir, completed_steps, eval_metrics, best_eval_score
                    )
                    best_eval_score = _cleanup_old_checkpoints(
                        args.checkpoint_dir, max_checkpoints(), best_eval_score
                    )

                if completed_steps < num_steps:
                    current_epoch += 1
                    steps_in_current_epoch = 0
                    # Samples can arrive during a checkpoint save, so read the pool size again.
                    status = ray.get(controller.get_full_status.remote())
                    pool_size_before_pass = status["sample_pool_size"]
                    idle_checks, is_full_pass, pass_has_batch = 0, True, False
                    logger.info(f"Dataset exhausted, reloading (epoch {current_epoch})...")
                    ray.get(controller.reload_dataset.remote())
                else:
                    logger.info("Max steps reached")
                    break
            continue

        # Inner while broke (max steps reached during reload), break outer loop
        break

    flush_metrics()
    gate.finish()

    progress.close()

    # Always save a final checkpoint unless saved.
    if args.checkpoint_dir and last_saved_step != completed_steps and ready_to_save():
        _save_final_checkpoint(
            args, completed_steps, train_group, evaluate, best_eval_score, max_checkpoints()
        )

    final_status = ray.get(controller.get_full_status.remote())
    logger.info(
        f"Training completed: {completed_steps} steps in {final_status['elapsed_seconds']:.1f}s | "
        f"avg inference={final_status['avg_inference_speed']:.1f} entries/s | "
        f"avg training={final_status['avg_training_speed']:.1f} entries/s"
    )


def run_training_loop(
    args,
    controller,
    inference_manager,
    train_group,
    inference_engines=None,
    dataset_size=None,
    eval_dataset_size=None,
):
    inference_future = inference_manager.run.remote()
    try:
        return training_loop(
            args,
            controller,
            inference_manager,
            train_group,
            inference_engines=inference_engines,
            dataset_size=dataset_size,
            eval_dataset_size=eval_dataset_size,
        )
    finally:
        _safe_training_cleanup(
            args=args,
            inference_manager=inference_manager,
            inference_future=inference_future,
            inference_engines=inference_engines,
        )
