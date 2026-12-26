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

"""Training entry point for Eagle3 speculative decoding."""

import argparse
import json
import os
import sys
import time

# Fix PyTorch 2.9+ TorchInductor GEMM backend regression: without this,
# FlexAttention backward pass hits NoValidChoicesError and training is 3x slower.
# See Phase E in docs/inference/dflash/training_results.md.
os.environ.setdefault("TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS", "ATEN,TRITON")
from collections import namedtuple
from contextlib import contextmanager
from typing import Any, Generator

from omegaconf import OmegaConf

from torchspec.config.preflight import (
    resolve_and_validate_config,
    resolve_batch_size,
    resolve_draft_model_config,
    validate_and_configure_dflash,
    validate_checkpoint_config,
    validate_usp_args,
)
from torchspec.utils.logging import logger

_Phase = namedtuple("_Phase", ["name", "duration", "is_async", "blocked"])


class _InitTimer:
    """Lightweight segmented timer for initialization phases."""

    def __init__(self) -> None:
        self._t0 = time.time()
        self._phases: list[_Phase] = []
        self._pending: dict[str, float] = {}

    @contextmanager
    def phase(self, name: str) -> Generator[None, None, None]:
        """Time a synchronous phase."""
        start = time.time()
        yield
        self._phases.append(_Phase(name, time.time() - start, is_async=False, blocked=0.0))

    def begin_async(self, name: str) -> None:
        """Mark the start of an async operation (e.g., ray.remote dispatch)."""
        self._pending[name] = time.time()

    def wait(self, name: str, refs) -> Any:
        """Wrap ray.get for async phases. Returns the result."""
        import ray

        if name not in self._pending:
            raise ValueError(f"No async phase '{name}' was started via begin_async()")
        t_before = time.time()
        result = ray.get(refs)
        t_after = time.time()
        dispatch_time = self._pending.pop(name)
        total = t_after - dispatch_time
        blocked = t_after - t_before
        self._phases.append(_Phase(name, total, is_async=True, blocked=blocked))
        return result

    def log_summary(self) -> None:
        total = time.time() - self._t0
        lines = ["Initialization timing:"]
        for p in self._phases:
            suffix = f"  (blocked {p.blocked:.2f}s)" if p.is_async else ""
            lines.append(f"  {p.name:<48s} {p.duration:>8.2f}s{suffix}")
        lines.append(f"  {'─' * 57}")
        lines.append(f"  {'Total':<48s} {total:>8.2f}s")
        logger.info("\n".join(lines))


def parse_config():
    """Parse YAML config, run launch validation, and convert to flat args.

    Supports configs with sections matching the Config dataclass:
    model, dataset, training, debug, inference, logging, mooncake, decode.

    The config is flattened via config_to_flat_args(), with prefixed sections:
    mooncake_*, sglang_*, offline_*, decode_*.
    """

    parser = argparse.ArgumentParser(description="Eagle3 speculative decoding training")
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to YAML config")
    parser.add_argument(
        "--print-config-only",
        action="store_true",
        help="Validate and print resolved config, then exit",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Run CPU-only config preflight validation, report effective values/sources, and exit",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="preflight_json",
        help="Emit the --validate-only preflight report as JSON",
    )

    args, unknown = parser.parse_known_args()
    dry_run = args.validate_only or args.print_config_only

    config, flat_args, report = resolve_and_validate_config(
        config_path=args.config,
        cli_args=unknown if unknown else None,
        save_snapshot=not dry_run,
        allow_target_autogenerate=False,
        allow_remote_target_config=not dry_run,
    )

    if args.validate_only:
        if args.preflight_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(report.format_text())
        sys.exit(0)

    logger.info("Resolved config:\n%s", OmegaConf.to_yaml(config))
    for warning in report.warnings:
        logger.warning("%s", warning)

    if args.print_config_only:
        sys.exit(0)

    return flat_args


def _maybe_create_scratch_draft(args, train_group):
    """Auto-create scratch draft checkpoint for inference engine if not provided."""
    if (
        getattr(args, "train_with_decode", False)
        and getattr(args, "decode_speculative_algorithm", None)
        and getattr(args, "decode_speculative_draft_model_path", None) is None
    ):
        scratch_dir = os.path.join(getattr(args, "output_dir", "./outputs"), "scratch_draft_model")
        os.makedirs(scratch_dir, exist_ok=True)
        logger.info(f"Auto-creating scratch draft checkpoint at {scratch_dir}")
        train_group.save_draft_model_for_serving(scratch_dir)
        args.decode_speculative_draft_model_path = scratch_dir
        logger.info(f"Set decode_speculative_draft_model_path = {scratch_dir}")


def _resolve_batch_size(args):
    """Derive dp_size, per_dp_rank_batch_size, dispatch_batch_size, and global_batch_size."""
    resolve_batch_size(args)


def _validate_usp_args(args) -> None:
    validate_usp_args(args)


def _get_draft_model_config(args):
    """Resolve draft model config from args or auto-generate from target model."""
    return resolve_draft_model_config(args, allow_target_autogenerate=True)


def _validate_and_configure_dflash(args, draft_model_config) -> None:
    """Validate DFlash-specific config and auto-set aux layer IDs.

    Called before dataset loading to fail fast on misconfigurations.
    """
    validate_and_configure_dflash(args, draft_model_config, allow_remote_target_config=True)


def train_async_no_generation(args):
    """Entry point for Eagle3 asynchronous training.

    Supports prefill-only mode (default) and decode mode (train_with_decode=True)
    with speculative decoding. Uses distributed Ray actors with placement groups.
    Engines store tensors in mooncake and return keys to AsyncInferenceManager.
    """
    import ray
    import torch
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    from torchspec.controller import (
        AsyncTrainingController,
        auto_calculate_training_steps,
        build_mooncake_config,
        run_training_loop,
        setup_async_training_with_engines,
    )
    from torchspec.inference.factory import prepare_inference_engines
    from torchspec.ray.placement_group import (
        allocate_train_group,
        create_placement_groups,
    )
    from torchspec.training.trainer_actor import TrainerActor
    from torchspec.transfer.mooncake.utils import launch_mooncake_master
    from torchspec.utils.env import get_torchspec_env_vars
    from torchspec.utils.logging import init_tracking

    if (
        getattr(args, "train_with_decode", False)
        and getattr(args, "inference_engine_type", "sgl") != "sgl"
    ):
        raise ValueError("train_with_decode=True requires inference_engine_type=sgl")

    if getattr(args, "inference_engine_type", None) == "offline":
        from torchspec.offline.dataset import (
            OfflineDataset,
            check_training_capture,
            configure_offline_args,
        )

        offline_dataset = OfflineDataset(
            args.offline_data_path, checksum=getattr(args, "offline_checksum", False)
        )
        configure_offline_args(offline_dataset, args)

    # Resolve & validate draft model config and checkpoint settings before tracking or Ray actors.
    draft_model_config = getattr(args, "draft_model_config_obj", None)
    if draft_model_config is None:
        draft_model_config = _get_draft_model_config(args)
        args.draft_model_config_obj = draft_model_config
    _validate_and_configure_dflash(args, draft_model_config)
    if getattr(args, "inference_engine_type", None) == "offline":
        # Preflight reported the warnings, but DFlash layers may have been unknown until now.
        check_training_capture(offline_dataset, args)
    validate_checkpoint_config(args)

    init_tracking(args)
    timer = _InitTimer()

    # [1] Create controller early (lightweight: only needs args + dp_size)
    with timer.phase("Create controller"):
        driver_node_id = ray.get_runtime_context().get_node_id()
        controller = AsyncTrainingController.options(
            runtime_env={"env_vars": get_torchspec_env_vars()},
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=driver_node_id, soft=False),
        ).remote(args, args.dp_size)

    # [2] Kick off dataset loading on controller (async — runs on actor while driver continues)
    timer.begin_async("Dataset loading")
    dataset_size_ref = controller.load_dataset.remote(args)
    eval_dataset_size_ref = controller.load_eval_dataset.remote(args)

    # [3] Do initialization that doesn't depend on dataset in parallel
    with timer.phase("Driver-side init"):
        roles = (
            {"training"}
            if getattr(args, "inference_engine_type", None) == "offline"
            else {"training", "inference"}
        )
        pgs = create_placement_groups(args, roles=roles)
        launch_mooncake_master(args)
        mooncake_config = build_mooncake_config(args)

    # [4] Wait for dataset sizes (small ints, unlike the old ray.put of the full dataset)
    dataset_size, eval_dataset_size = timer.wait(
        "Dataset loading", [dataset_size_ref, eval_dataset_size_ref]
    )
    logger.info(f"Dataset loaded on controller: {dataset_size} train, {eval_dataset_size} eval")

    # [5] Auto-calculate training steps (needs dataset_size)
    with timer.phase("Auto-calculate training steps"):
        auto_calculate_training_steps(args, dataset_size)

    # [6] Generate vocab mapping on controller if vocab pruning is enabled
    vocab_mapping = None
    draft_vocab_size = getattr(draft_model_config, "draft_vocab_size", None)
    vocab_size = draft_model_config.vocab_size
    if draft_vocab_size is not None and draft_vocab_size != vocab_size:
        with timer.phase("Vocab mapping"):
            if getattr(args, "keep_initial_vocab_mapping", False):
                logger.info(
                    "keep_initial_vocab_mapping=True: training against the mapping stored in the "
                    "loaded draft weights, so no mapping is computed for this dataset"
                )
            elif getattr(args, "inference_engine_type", None) == "offline":
                mapping_path = os.path.join(args.offline_data_path, "vocab_mapping.pt")
                if not os.path.isfile(mapping_path):
                    raise FileNotFoundError(
                        "Offline replay requires the vocabulary mapping produced during "
                        f"materialization: {mapping_path}"
                    )
                saved_mapping = torch.load(mapping_path, map_location="cpu", weights_only=True)
                vocab_mapping = (saved_mapping["d2t"], saved_mapping["t2d"])
            else:
                logger.info(
                    f"Computing vocab mapping on controller "
                    f"(target={vocab_size}, draft={draft_vocab_size})..."
                )
                vocab_mapping = ray.get(
                    controller.compute_vocab_mapping.remote(vocab_size, draft_vocab_size)
                )
            if vocab_mapping is not None:
                logger.info(
                    f"Generated vocab mapping: "
                    f"d2t={vocab_mapping[0].shape}, t2d={vocab_mapping[1].shape}"
                )

    # [7] Create training actors + inference engines (args now has num_train_steps)
    timer.begin_async("Actor initialization")
    with timer.phase("Allocate actors + dispatch init"):
        train_group = allocate_train_group(
            args=args,
            num_nodes=args.training_num_nodes,
            num_gpus_per_node=args.training_num_gpus_per_node,
            pg=pgs["training"],
            training_class=TrainerActor,
        )
        train_init_refs = train_group.async_init(
            args, role="training", mooncake_config=mooncake_config, with_ref=False
        )

        # Decode mode: create scratch draft checkpoint before inference engines
        # are prepared, since they need decode_speculative_draft_model_path on args.
        # This blocks on train actor init (FSDP gather), so inference engines are
        # dispatched after to maximize parallelism with the wait below.
        _maybe_create_scratch_draft(args, train_group)

        inference_engines, engine_init_refs = prepare_inference_engines(
            args, pgs["inference"], mooncake_config
        )

    # [8] Wait for all actor init to complete concurrently
    n_train = len(train_init_refs)
    logger.info(
        f"Waiting for {n_train} training actors and {len(engine_init_refs)} "
        f"inference engines to initialize in parallel..."
    )
    all_results = timer.wait("Actor initialization", train_init_refs + engine_init_refs)

    train_results = all_results[:n_train]
    assert len(set(train_results)) == 1
    logger.info(
        f"All {n_train} training actors and {len(engine_init_refs)} inference engines initialized"
    )

    if vocab_mapping is not None:
        train_group.set_vocab_buffers(*vocab_mapping)
        logger.info("Loaded vocab mapping into training actors")

    # [9] Setup async training with pre-created controller
    with timer.phase("Setup async training"):
        controller, inference_manager = setup_async_training_with_engines(
            args, train_group, mooncake_config, inference_engines, controller=controller
        )

    timer.log_summary()

    # [10] Run training loop (no ray.put needed — dataset lives on controller)
    run_training_loop(
        args,
        controller,
        inference_manager,
        train_group,
        inference_engines=inference_engines,
        dataset_size=dataset_size,
        eval_dataset_size=eval_dataset_size,
    )


if __name__ == "__main__":
    args = parse_config()
    train_async_no_generation(args)
