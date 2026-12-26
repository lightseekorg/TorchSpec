"""Materialize live target-model outputs for offline training."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import ray
import torch
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from torchspec.config.train_config import config_to_flat_args, load_config
from torchspec.controller.inference_manager import AsyncInferenceManager
from torchspec.controller.loop import _safe_training_cleanup
from torchspec.controller.setup import build_mooncake_config
from torchspec.controller.training_controller import AsyncTrainingController
from torchspec.inference.factory import create_inference_engines
from torchspec.offline.dataset import OfflineDataset, capture_settings, check_draft_layers
from torchspec.offline.disk_budget import DiskBudget, DiskFullError
from torchspec.offline.saving_actor import OfflineSavingActor
from torchspec.ray.placement_group import _ensure_ray_initialized, create_placement_groups
from torchspec.train_entry import (
    _get_draft_model_config,
    _resolve_batch_size,
    _validate_and_configure_dflash,
)
from torchspec.transfer.mooncake.utils import launch_mooncake_master
from torchspec.utils.env import get_torchspec_env_vars
from torchspec.utils.logging import logger


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "-c", required=True)
    parser.add_argument("--output", "-o", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--allow-changed-input",
        action="store_true",
        help="resume even if the input of saved samples changed, and keep those samples",
    )
    cli, unknown = parser.parse_known_args()
    args = config_to_flat_args(load_config(cli.config, cli_args=unknown or None))
    args.rank = 0
    args.world_size = args.training_num_nodes * args.training_num_gpus_per_node
    if getattr(args, "attention_backend", None) == "usp":
        raise ValueError("Offline materialization does not support USP")
    _resolve_batch_size(args)
    return cli, args


def _has_reduced_vocab(draft_config) -> bool:
    return getattr(draft_config, "draft_vocab_size", None) not in (None, draft_config.vocab_size)


def _save_vocab_mapping(controller, output_dir: str, draft_config) -> None:
    if not _has_reduced_vocab(draft_config):
        return
    path = Path(output_dir) / "vocab_mapping.pt"
    d2t, t2d = ray.get(
        controller.compute_vocab_mapping.remote(
            draft_config.vocab_size, draft_config.draft_vocab_size
        )
    )
    temporary = path.with_suffix(".pt.tmp")
    torch.save({"d2t": d2t.cpu(), "t2d": t2d.cpu()}, temporary)
    os.replace(temporary, path)


def _disk_full_report(dataset, input_digests, exc: DiskFullError) -> DiskFullError:
    saved = sum(len(dataset.ids(split) & ids.keys()) for split, ids in input_digests.items())
    total = sum(len(ids) for ids in input_digests.values())
    # Ray adds the actor's traceback to the message; ``cause`` is the error as it was raised.
    reason = getattr(exc, "cause", exc)
    return DiskFullError(
        f"The disk is full: {saved} of {total} samples are saved in {dataset.root}. {reason} "
        "To capture the rest, free space or change the limit, then run the same command again "
        "without --overwrite."
    )


def materialize(
    args, output_dir: str, *, overwrite: bool = False, allow_changed_input: bool = False
) -> dict[str, int]:
    if getattr(args, "inference_engine_type", None) == "offline":
        raise ValueError("Materialization requires a live inference engine")

    draft_config = _get_draft_model_config(args)
    args.draft_model_config_obj = draft_config
    _validate_and_configure_dflash(args, draft_config)
    # A one-item dispatch lets the saving actor persist every source sample,
    # including a final partial inference batch.
    args.per_dp_rank_batch_size = 1
    capture = capture_settings(args)
    check_draft_layers(capture, draft_config)  # Before the whole capture, or an overwrite.
    disk = DiskBudget(args.offline_disk_limit_gb, args.offline_disk_reserve_gb)
    dataset = OfflineDataset(
        output_dir,
        create=True,
        last_hidden_states_prenorm=args.last_hidden_states_prenorm,
        overwrite=overwrite,
        storage=args.offline_storage_backend,
        checksum=args.offline_checksum,
        capture=capture,
        disk=disk,
    )

    try:
        _ensure_ray_initialized()
        driver_node_id = ray.get_runtime_context().get_node_id()
        controller = AsyncTrainingController.options(
            runtime_env={"env_vars": get_torchspec_env_vars()},
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=driver_node_id, soft=False),
        ).remote(args, 1)
        train_size, eval_size = ray.get(
            [controller.load_dataset.remote(args), controller.load_eval_dataset.remote(args)]
        )
        input_digests = ray.get(controller.input_digests.remote())
        # Before anything is written, so a refused resume leaves the dataset as it was.
        changed = dataset.check_inputs(input_digests, allow_changed=allow_changed_input)
        if changed and _has_reduced_vocab(draft_config):
            raise ValueError(
                "--allow-changed-input does not work with a reduced draft vocabulary. It would be "
                "chosen from the changed input, not from the saved samples that training uses. "
                "Restore the input, capture to a new path, or replace the dataset with --overwrite."
            )
        if any(ids.keys() - dataset.ids(split) for split, ids in input_digests.items()):
            try:
                dataset.check_disk()  # before writing anything or loading the target model
            except DiskFullError as exc:
                raise _disk_full_report(dataset, input_digests, exc) from exc
        # The vocab mapping counts tokens over the whole dataset, so build it before skipping.
        _save_vocab_mapping(controller, output_dir, draft_config)
        if dataset.storage == "segment":
            saved = {split: dataset.ids(split) for split in ("train", "eval")}
            train_size, eval_size = ray.get(controller.skip_saved.remote(saved))
            if not train_size and not eval_size:
                ray.get(controller.shutdown.remote())
                counts = {split: len(ids) for split, ids in saved.items()}
                logger.info("Offline dataset at %s is already complete: %s", output_dir, counts)
                return counts

        inference_pg = create_placement_groups(args, roles={"inference"})["inference"]
        launch_mooncake_master(args)
        mooncake_config = build_mooncake_config(args)
        engines = create_inference_engines(args, inference_pg, mooncake_config)
    finally:
        dataset.close()  # the saver takes the writer lock next

    saver = OfflineSavingActor.remote(
        output_dir, mooncake_config, dataset.metadata, input_digests, disk
    )
    train_queues, eval_queues = ray.get(
        [controller.get_train_queues.remote(), controller.get_eval_queues.remote()]
    )
    ray.get(saver.set_queues.remote(train_queues[0], eval_queues[0]))

    if getattr(args, "max_sample_pool_size", 0) <= 0:
        args.max_sample_pool_size = max(
            8,
            getattr(args, "inference_batch_size", 1)
            * getattr(args, "max_concurrent_batches", 1)
            * 4,
        )
    manager = AsyncInferenceManager.remote(
        args,
        controller,
        inference_engines=engines,
        max_concurrent_batches=getattr(args, "max_concurrent_batches", 1),
    )
    if eval_size:
        ray.get(controller.submit_eval_chunk.remote(0, eval_size))
    ray.get(controller.submit_training_dataset.remote())

    manager_future = manager.run.remote()
    expected = {"train": train_size, "eval": eval_size}
    processed = {"train": 0, "eval": 0}
    counts = None
    disk_full = None
    try:
        while processed != expected:
            made_progress = False
            for split, method in (
                ("eval", controller.try_dispatch_eval_batch),
                ("train", controller.try_dispatch_batch),
            ):
                if processed[split] < expected[split] and ray.get(method.remote()):
                    ray.get(saver.save_from_queue.remote(split))
                    processed[split] += 1
                    made_progress = True

            if made_progress:
                logger.info("Materialization progress: %s / %s", processed, expected)
                continue

            manager_status, controller_status = ray.get(
                [manager.get_status.remote(), controller.get_full_status.remote()]
            )
            drained = (
                manager_status["prompt_buffer_size"] == 0
                and manager_status["pending_tasks"] == 0
                and controller_status["prompt_buffer_size"] == 0
                and controller_status["sample_pool_size"] == 0
                and ray.get(controller.get_eval_pool_size.remote()) == 0
            )
            if drained:
                raise RuntimeError(
                    f"Inference drained early: processed={processed}, expected={expected}"
                )
            time.sleep(0.05)

        if eval_size:
            ray.get(controller.finalize_eval_dispatch.remote())
        ray.get(saver.flush.remote())
        counts = ray.get(saver.counts.remote())
    except DiskFullError as exc:
        disk_full = exc
    finally:
        try:
            ray.get(saver.close.remote())
        except Exception as exc:
            logger.warning("Failed to close offline saver: %s", exc)
        _safe_training_cleanup(args, manager, manager_future, engines)
        try:
            ray.get(controller.shutdown.remote())
        except Exception as exc:
            logger.warning("Failed to stop materialization controller: %s", exc)

    if disk_full is not None:
        # Reopened after the saver closed it, so this counts what is really on disk.
        raise _disk_full_report(OfflineDataset(output_dir), input_digests, disk_full)
    logger.info("Offline dataset ready at %s: %s", output_dir, counts)
    return counts


def main() -> None:
    cli, args = _parse_args()
    try:
        materialize(
            args,
            cli.output,
            overwrite=cli.overwrite,
            allow_changed_input=cli.allow_changed_input,
        )
    except DiskFullError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
