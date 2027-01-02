"""Materialize live target-model outputs for offline training."""

from __future__ import annotations

import argparse
import errno
import time
import uuid
from pathlib import Path

import ray
import torch
from ray.util.placement_group import placement_group_table
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from torchspec.config.preflight import validate_deepseek_v41_capture
from torchspec.config.train_config import config_to_flat_args, load_config
from torchspec.controller.inference_manager import AsyncInferenceManager
from torchspec.controller.loop import _safe_training_cleanup
from torchspec.controller.setup import build_mooncake_config
from torchspec.controller.training_controller import AsyncTrainingController
from torchspec.inference.factory import create_inference_engines
from torchspec.models.draft.deepseek_v41 import DeepseekV41DraftConfig
from torchspec.offline.dataset import (
    OfflineDataset,
    capture_settings,
    check_draft_layers,
    create_new_dataset,
    new_segment_layout,
    open_old_dataset,
)
from torchspec.offline.disk_budget import DiskBudget, DiskFullError
from torchspec.offline.saving_actor import OfflineSavingActor
from torchspec.offline.segment_store import OldDataset
from torchspec.offline.sharded_capture import (
    MissingShardError,
    NotPublishedError,
    ShardedCapture,
    ShardSavers,
)
from torchspec.offline.shards import SHARD_FILE, SHARD_INDEX_FILE, SHARD_PLAN_FILE
from torchspec.offline.vocab_mapping import VOCAB_MAPPING_FILE, save_vocab_mapping
from torchspec.ray.placement_group import (
    _ensure_ray_initialized,
    _normalize_node_constraints,
    create_placement_groups,
)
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


def _compute_vocab_mapping(controller, draft_config) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not _has_reduced_vocab(draft_config):
        return None
    return ray.get(
        controller.compute_vocab_mapping.remote(
            draft_config.vocab_size, draft_config.draft_vocab_size
        )
    )


def _save_vocab_mapping(
    dataset: OfflineDataset | ShardedCapture, mapping: tuple[torch.Tensor, torch.Tensor] | None
) -> None:
    if mapping is None:
        return
    is_sharded = isinstance(dataset, ShardedCapture)
    capture_id = dataset.capture_id if is_sharded else dataset.metadata.get("id")
    save_vocab_mapping(dataset.root, *mapping, capture_id)


class NoRoomForVocabMapping(DiskFullError):
    """The vocab mapping did not fit, on a run that kept the samples already saved."""


def _disk_full_report(dataset, input_digests, exc: DiskFullError) -> DiskFullError:
    saved = sum(len(dataset.ids(split) & ids.keys()) for split, ids in input_digests.items())
    total = sum(len(ids) for ids in input_digests.values())
    # Ray adds the actor's traceback to the message; ``cause`` is the error as it was raised.
    reason = getattr(exc, "cause", exc)
    if isinstance(reason, NotPublishedError):
        return DiskFullError(
            f"The disk is full: all {total} samples are saved in {dataset.root}, but the capture "
            f"is not published. {reason} Free space, then run the same command again without "
            "--overwrite: it publishes the capture without inference."
        )
    if saved == total and isinstance(reason, NoRoomForVocabMapping):
        return DiskFullError(
            f"The disk is full: all {total} samples are saved in {dataset.root}. {reason} Free "
            "space, then run the same command again without --overwrite."
        )
    return DiskFullError(
        f"The disk is full: {saved} of {total} samples are saved in {dataset.root}. {reason} "
        "To capture the rest, free space or change the limit, then run the same command again "
        "without --overwrite."
    )


def _dataset_options(args) -> dict:
    # OfflineDataset checks this too, but only after an overwrite has deleted the old samples.
    if args.offline_checksum and args.offline_storage_backend != "segment":
        raise ValueError(
            "inference.offline.checksum requires inference.offline.storage_backend=segment"
        )
    return {
        "last_hidden_states_prenorm": args.last_hidden_states_prenorm,
        "storage": args.offline_storage_backend,
        "checksum": args.offline_checksum,
        "capture": capture_settings(args),
        "disk": DiskBudget(args.offline_disk_limit_gb, args.offline_disk_reserve_gb),
    }


def _open_dataset(output_dir: str, options: dict) -> OfflineDataset:
    root = Path(output_dir).expanduser()
    # Any one of them: training would open an index that was left behind, not the new samples.
    sharded_files = (SHARD_PLAN_FILE, SHARD_INDEX_FILE, SHARD_FILE)
    if any((root / name).exists() for name in sharded_files):
        raise ValueError(
            f"{output_dir} holds part of a sharded capture. Set "
            "inference.offline.shard_across_nodes=true or inference.offline.shard_dirs as the run "
            "that made it did to continue it, or replace this node's part with --overwrite."
        )
    return OfflineDataset(output_dir, create=True, **options)


def _check_saver_path(saver, root: Path) -> None:
    """Refuse a saver on a node with another disk before the old dataset on this one is deleted."""
    probe = root / f".probe-{uuid.uuid4().hex}"
    probe.touch()
    try:
        if not ray.get(saver.sees.remote(probe.name)):
            raise RuntimeError(
                f"The process that saves the samples runs on a node that does not see {root}. Use "
                "storage that all nodes share, or set inference.offline.shard_across_nodes=true."
            )
    finally:
        probe.unlink()


def _replace_old_dataset(old: OldDataset, options: dict, new_bytes: int) -> OfflineDataset:
    """Delete the old dataset and create the new one. ``old`` stays locked."""
    old.check(new_bytes)
    old.clear()
    old.check_empty()
    create_new_dataset(old.root, options, is_locked=True)
    return OfflineDataset(old.root)


def _give_up_overwrite(old: OldDataset | ShardedCapture | None, output_dir: str) -> None:
    """Release the locks of an overwrite that failed, and say what is left of the old data.

    ``old`` is None if it failed before it locked anything.
    """
    if old is not None and old.cleared:
        logger.error(
            "The old data at %s is deleted. If no other capture uses that path now, run this one "
            "again without --overwrite, unless that run asks for it.",
            output_dir,
        )
    elif old is not None and old.deleting:
        logger.error(
            "This run stopped while it replaced the old data at %s, so part of that may be gone. "
            "Run it again with --overwrite.",
            output_dir,
        )
    else:
        logger.error(
            "This run deleted nothing. To replace the old data at %s, run it again with "
            "--overwrite. Without that, new samples would be added to the old ones.",
            output_dir,
        )
    if old is not None:
        old.close()


def _shard_dirs(args) -> list[str] | None:
    """The directories of ``inference.offline.shard_dirs``, or None if it is not set."""
    directories = getattr(args, "offline_shard_dirs", None)
    return None if directories is None else [str(Path(str(d))) for d in directories]


def _is_sharded(args) -> bool:
    return bool(getattr(args, "offline_shard_across_nodes", False)) or _shard_dirs(args) is not None


def _open_shards(
    args, output_dir: str, options: dict, input_digests, listed: list, *, overwrite: bool
):
    """Open a sharded capture; return it with the placement group, or None if all is saved.

    ``listed`` are the storage nodes from the config. Without any, the nodes that run inference
    store the samples, or only the driver's node without ``shard_across_nodes``.

    Nodes can join until the placement group is ready. So unless there is nothing left to
    infer, get it first: every node that runs an engine is then part of what is checked, cleared
    and written. The shards are read again after that wait, because another run may have added
    samples in the meantime.
    """
    shard_dirs = _shard_dirs(args)
    if not overwrite:
        try:
            capture = ShardedCapture(output_dir, shard_dirs=shard_dirs, **options)
            if capture.shard_ids and capture.holds_all(input_digests):
                _find_storage_nodes(listed)  # Not needed now, but a wrong list is still refused.
                return capture, None
        except MissingShardError as exc:
            logger.warning("%s Waiting for the inference nodes in case it still joins.", exc)
    inference_pg = create_placement_groups(args, roles={"inference"})["inference"]
    if listed:
        storage_nodes = _find_storage_nodes(listed)
    elif getattr(args, "offline_shard_across_nodes", False):
        storage_nodes = set(_bundle_nodes(inference_pg))
    else:
        storage_nodes = {ray.get_runtime_context().get_node_id()}
    capture = ShardedCapture(
        output_dir,
        storage_nodes=storage_nodes,
        shard_dirs=shard_dirs,
        overwrite=overwrite,
        **options,
    )
    return capture, inference_pg


def _bundle_nodes(inference_pg) -> list[str]:
    """Id of the node of each GPU, in the order in which the engines take them."""
    group, bundles, _gpu_ids = inference_pg
    nodes = placement_group_table(group)["bundles_to_node_id"]
    return [nodes[bundle] for bundle in bundles]


def _engine_nodes(args, engines, inference_pg, addresses: dict[str, str]) -> list[list[str]]:
    """Addresses of the nodes that each engine runs on."""
    prefix = "sglang" if args.inference_engine_type == "sgl" else args.inference_engine_type
    nnodes = getattr(args, f"{prefix}_nnodes", 1)
    if nnodes == 1:
        return [[address] for address in ray.get([e.get_node_ip.remote() for e in engines])]
    nodes, size = _bundle_nodes(inference_pg), nnodes * args.inference_num_gpus_per_node
    return [
        sorted({addresses[node] for node in nodes[i * size : (i + 1) * size]})
        for i in range(len(engines))
    ]


def _listed_storage_nodes(args) -> list:
    """The storage nodes from the config, checked as far as possible without Ray."""
    listed = _normalize_node_constraints(args, "offline_storage")
    if listed and not getattr(args, "offline_shard_across_nodes", False):
        raise ValueError(
            "inference.offline.storage_node_ips and storage_node_selectors require "
            "inference.offline.shard_across_nodes=true"
        )
    for entry in listed:
        if listed.count(entry) > 1:
            raise ValueError(f"Storage node {entry.selector_for_log} is listed more than once")
    return listed


def _find_storage_nodes(listed: list) -> list[str]:
    """Ids of the listed nodes. An IP stands for one node, a selector for all that match it."""
    alive = [node for node in ray.nodes() if node["Alive"]]
    chosen: dict[str, str] = {}
    for entry in listed:
        labels, name = entry.to_label_selector(), entry.selector_for_log
        matches = [
            node
            for node in alive
            if (
                node["NodeManagerAddress"] == entry.ip
                if entry.ip
                else labels.items() <= (node.get("Labels") or {}).items()
            )
        ]
        if not matches:
            raise ValueError(f"No alive Ray node matches storage node {name}")
        if entry.ip and len(matches) > 1:
            raise ValueError(f"Several alive Ray nodes have the address {name}")
        for node in matches:
            if node["NodeID"] in chosen:
                raise ValueError(
                    f"Node {node['NodeManagerAddress']} matches two storage node selectors: "
                    f"{chosen[node['NodeID']]} and {name}"
                )
            chosen[node["NodeID"]] = name
    return list(chosen)


def materialize(
    args, output_dir: str, *, overwrite: bool = False, allow_changed_input: bool = False
) -> dict[str, int]:
    if getattr(args, "inference_engine_type", None) == "offline":
        raise ValueError("Materialization requires a live inference engine")
    is_decode = getattr(args, "train_with_decode", False)
    if is_decode and getattr(args, "inference_engine_type", None) != "sgl":
        raise ValueError("training.train_with_decode=true requires inference_engine_type=sgl")
    # With decode, the engine makes the loss masks.
    if getattr(args, "defer_tokenization", False) and not is_decode:
        raise ValueError(
            "A capture does not support dataset.defer_tokenization=true: its samples would have no "
            "loss masks, and training from a capture cannot compute them. Set "
            "dataset.defer_tokenization=false. Train on images and videos online instead."
        )

    draft_config = _get_draft_model_config(args)
    args.draft_model_config_obj = draft_config
    _validate_and_configure_dflash(args, draft_config)
    if isinstance(draft_config, DeepseekV41DraftConfig):
        validate_deepseek_v41_capture(args, draft_config)
    # A one-item dispatch lets the saving actor persist every source sample,
    # including a final partial inference batch.
    args.per_dp_rank_batch_size = 1
    listed = _listed_storage_nodes(args)
    options = _dataset_options(args)
    # Before the whole capture, or an overwrite.
    check_draft_layers(options["capture"], draft_config)
    sharded = _is_sharded(args)
    root = Path(output_dir).expanduser()
    inference_pg = dataset = None
    # What an overwrite has not deleted yet. It stays until the first new sample is in memory.
    old: OldDataset | ShardedCapture | None = None
    if not sharded and overwrite and root.exists():
        old = open_old_dataset(root, options["storage"], options["checksum"], options["disk"])
    elif not sharded:
        dataset = _open_dataset(output_dir, options)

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
        if sharded:
            dataset, inference_pg = _open_shards(
                args, output_dir, options, input_digests, listed, overwrite=overwrite
            )
            old = dataset if overwrite else None
        if old is None:
            # Before anything is written, so a refused resume leaves the dataset as it was.
            # vLLM used to save samples longer than max_seq_length. Other engines are not checked,
            # but an old dataset does not say which one it used.
            engines = dataset.engines() | {getattr(args, "inference_engine_type", None)}
            maybe_vllm = bool(engines & {"vllm", None})
            changed = dataset.check_inputs(
                input_digests,
                allow_changed=allow_changed_input,
                max_seq_length=getattr(args, "max_seq_length", None) if maybe_vllm else None,
            )
            if changed and _has_reduced_vocab(draft_config):
                raise ValueError(
                    "--allow-changed-input does not work with a reduced draft vocabulary. It would "
                    "be chosen from the changed input, not from the saved samples that training "
                    "uses. Restore the input, capture to a new path, or replace the dataset with "
                    "--overwrite."
                )
            if any(ids.keys() - dataset.ids(split) for split, ids in input_digests.items()):
                try:
                    # Before writing anything or loading the target model. The savers of a
                    # sharded capture skip full disks, so it stops only if all of them are.
                    dataset.check_disk(each=False) if sharded else dataset.check_disk()
                except DiskFullError as exc:
                    raise _disk_full_report(dataset, input_digests, exc) from exc
        elif sharded:
            dataset.check_disk()
        if sharded:
            try:
                dataset.begin(input_digests)
            except DiskFullError as exc:
                if old is not None:
                    raise  # An overwrite saves nothing of the old data, so there is nothing to count.
                raise _disk_full_report(dataset, input_digests, exc) from exc
        # The vocab mapping counts tokens over the whole dataset, so build it before skipping.
        vocab_mapping = _compute_vocab_mapping(controller, draft_config)
        if old is None:
            try:
                _save_vocab_mapping(dataset, vocab_mapping)
            except OSError as exc:
                if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
                    raise
                # A sharded resume may have withdrawn the old index by now; the next run publishes.
                no_room = NoRoomForVocabMapping(
                    f"No room for {VOCAB_MAPPING_FILE}: {exc.strerror}."
                )
                raise _disk_full_report(dataset, input_digests, no_room) from exc
        # A shard can only drop samples it holds itself, so a sharded resume always skips them.
        if old is None and (sharded or dataset.storage == "segment"):
            saved = {split: dataset.ids(split) for split in ("train", "eval")}
            train_size, eval_size = ray.get(controller.skip_saved.remote(saved))
            if not train_size and not eval_size:
                ray.get(controller.shutdown.remote())
                counts = {split: len(ids) for split, ids in saved.items()}
                if sharded:  # The run that saved the last sample may have stopped before this.
                    try:
                        counts = dataset.publish(input_digests)
                    except DiskFullError as exc:
                        raise _disk_full_report(dataset, input_digests, exc) from exc
                logger.info("Offline dataset at %s is already complete: %s", output_dir, counts)
                return counts

        if inference_pg is None:
            inference_pg = create_placement_groups(args, roles={"inference"})["inference"]
        launch_mooncake_master(args)
        mooncake_config = build_mooncake_config(args)
        engines = create_inference_engines(args, inference_pg, mooncake_config)
    except BaseException:
        if old is not None or (sharded and overwrite):
            _give_up_overwrite(old, output_dir)
        raise
    finally:
        if not sharded and dataset is not None:
            dataset.close()  # the saver takes the writer lock next

    savers = saver = manager = manager_future = counts = disk_full = None
    try:
        if getattr(args, "max_sample_pool_size", 0) <= 0:
            args.max_sample_pool_size = max(
                8,
                getattr(args, "inference_batch_size", 1)
                * getattr(args, "max_concurrent_batches", 1)
                * 4,
            )
        train_queues, eval_queues = ray.get(
            [controller.get_train_queues.remote(), controller.get_eval_queues.remote()]
        )
        if sharded:
            queues = {"train": train_queues[0], "eval": eval_queues[0]}
            # Samples waiting for a saver also occupy Mooncake, so they share the limit of the pool.
            max_pending = max(1, args.max_sample_pool_size // 2)
            args.max_sample_pool_size = max(1, args.max_sample_pool_size - max_pending)
            savers = ShardSavers(
                dataset, mooncake_config, input_digests, queues, max_pending=max_pending
            )
        else:
            metadata = dataset.metadata if old is None else None
            saver = OfflineSavingActor.remote(
                output_dir,
                mooncake_config,
                metadata,
                input_digests,
                options["disk"],
                layout=new_segment_layout(options),
            )
            ray.get(saver.set_queues.remote(train_queues[0], eval_queues[0]))
            if old is not None:
                _check_saver_path(saver, root)

        manager = AsyncInferenceManager.remote(
            args,
            controller,
            inference_engines=engines,
            max_concurrent_batches=getattr(args, "max_concurrent_batches", 1),
            # Listed storage nodes share the samples evenly, wherever the engines run.
            engine_nodes=_engine_nodes(args, engines, inference_pg, dataset.addresses)
            if sharded and not listed
            else None,
        )
        if eval_size:
            ray.get(controller.submit_eval_chunk.remote(0, eval_size))
        ray.get(controller.submit_training_dataset.remote())

        manager_future = manager.run.remote()
        expected = {"train": train_size, "eval": eval_size}
        processed = {"train": 0, "eval": 0}
        while processed != expected:
            made_progress = False
            for split, method in (
                ("eval", controller.try_dispatch_eval_batch),
                ("train", controller.try_dispatch_batch),
            ):
                if processed[split] == expected[split]:
                    continue
                if sharded:
                    # A dispatched sample leaves the pool, so it needs a place among the
                    # pending ones first.
                    savers.wait_for_slot()
                if ray.get(method.remote()):
                    if old is not None:
                        # The new sample waits in memory, so old and new need not both fit on the
                        # disk, and a capture that cannot start deletes nothing.
                        if sharded:
                            dataset.replace_old(savers.receive_first(split))
                        else:
                            new_bytes = ray.get(saver.receive_from_queue.remote(split))
                            dataset = _replace_old_dataset(old, options, new_bytes)
                        try:
                            _save_vocab_mapping(dataset, vocab_mapping)
                        except OSError as exc:
                            if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
                                raise
                            raise DiskFullError(
                                f"No room for {VOCAB_MAPPING_FILE} in {dataset.root}: "
                                f"{exc.strerror}. The old data is deleted, so free space and run "
                                "this one again without --overwrite."
                            ) from exc
                        old.close()  # The savers take the writer locks next.
                        old = None
                        logger.info(
                            "Deleted the old data at %s, because the first new sample has "
                            "arrived. If this capture stops, run it again without --overwrite.",
                            output_dir,
                        )
                        if sharded:
                            savers.save_first()
                        else:
                            ray.get(saver.open.remote(dataset.metadata))
                            ray.get(saver.save_received.remote())
                    elif sharded:
                        savers.save_from_queue(split)
                    else:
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
        if sharded:
            savers.flush()
            counts = dataset.publish(input_digests)
        else:
            ray.get(saver.flush.remote())
            counts = ray.get(saver.counts.remote())
    except DiskFullError as exc:
        disk_full = exc
    finally:
        if old is not None:
            _give_up_overwrite(old, output_dir)
        try:
            if savers is not None:
                savers.close()
            if saver is not None:
                ray.get(saver.close.remote())
        except Exception as exc:
            logger.warning("Failed to close offline saver: %s", exc)
        _safe_training_cleanup(args, manager, manager_future, engines)
        try:
            ray.get(controller.shutdown.remote())
        except Exception as exc:
            logger.warning("Failed to stop materialization controller: %s", exc)

    if disk_full is not None:
        if old is not None:  # Its samples are not from this run.
            raise disk_full
        # Reopened after the savers closed it, so this counts what is really on disk.
        dataset = (
            ShardedCapture(output_dir, shard_dirs=_shard_dirs(args), **options)
            if sharded
            else OfflineDataset(output_dir)
        )
        raise _disk_full_report(dataset, input_digests, disk_full)
    logger.info("Offline dataset ready at %s: %s", output_dir, counts)
    return counts


def main() -> None:
    cli, args = _parse_args()
    if getattr(args, "offline_shard_dirs", None) is not None:
        # Like the output path, so that "~" there and in the shard directories is the same place.
        args.offline_shard_dirs = [str(Path(str(d)).expanduser()) for d in args.offline_shard_dirs]
    try:
        materialize(
            args,
            # Training looks for the same path on every node, whatever the home directory is there.
            str(Path(cli.output).expanduser()),
            overwrite=cli.overwrite,
            allow_changed_input=cli.allow_changed_input,
        )
    except DiskFullError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
