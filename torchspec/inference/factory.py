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

"""Inference engine creation and initialization with Ray placement groups."""

import dataclasses
import math
import os

import ray
from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy,
    PlacementGroupSchedulingStrategy,
)

from torchspec.offline.shards import (
    SHARD_INDEX_FILE,
    ShardIndex,
    inspect_shards,
    load_shard_index,
)
from torchspec.ray.ray_actor import try_on_nodes
from torchspec.utils.env import get_torchspec_env_vars
from torchspec.utils.logging import logger

# Multi-node TP worker engines must stay alive to participate in NCCL
# operations but are never called directly. Store refs here to prevent GC.
_alive_worker_engines: list = []


def create_inference_engines(args, inference_pg, mooncake_config, engine_group: int = 0):
    """Create inference engines based on configured engine type (blocking).

    Supports live inference engines and the CPU-only ``offline`` replay engine.

    Returns:
        List of head engines used for dispatching requests. Multi-node TP
        worker engines (if any) are kept alive internally but not returned.
    """
    engine_type = getattr(args, "inference_engine_type", "hf")
    if engine_type == "offline":
        engines, init_refs = _prepare_offline_replay_engines(args, mooncake_config, engine_group)
        _wait_for_init(init_refs, "OfflineReplay", timeout=300)
        return engines

    if engine_type not in ("hf", "sgl", "vllm", "trtllm", "tokenspeed"):
        raise ValueError(f"Unknown inference_engine_type: {engine_type}")

    logger.info(f"Using {engine_type} engine for inference")

    engines = init_engines(
        args,
        inference_pg,
        engine_type=engine_type,
        mooncake_config=mooncake_config,
        engine_group=engine_group,
    )

    logger.info(
        f"Created {len(engines)} distributed {engine_type} engines from {args.target_model_path}"
    )
    return engines


def prepare_inference_engines(args, inference_pg, mooncake_config, engine_group: int = 0):
    """Create inference engines and fire init calls without waiting.

    Use this to parallelize engine initialization with other setup work
    (e.g., training actor initialization). Call ray.get() on the returned
    init_refs before using the engines.

    Returns:
        Tuple of (head_engines, init_refs) where head_engines are the engines
        for dispatching requests, and init_refs are ObjectRefs to wait on.
    """
    engine_type = getattr(args, "inference_engine_type", "hf")
    if engine_type == "offline":
        return _prepare_offline_replay_engines(args, mooncake_config, engine_group)

    if engine_type not in ("hf", "sgl", "vllm", "trtllm", "tokenspeed"):
        raise ValueError(f"Unknown inference_engine_type: {engine_type}")

    logger.info(f"Preparing {engine_type} inference engines...")

    if engine_type == "hf":
        engines, init_refs = _prepare_hf_engines(args, inference_pg, mooncake_config, engine_group)
    elif engine_type == "sgl":
        engines, init_refs = _prepare_sgl_engines(args, inference_pg, mooncake_config, engine_group)
    elif engine_type == "trtllm":
        engines, init_refs = _prepare_trtllm_engines(
            args, inference_pg, mooncake_config, engine_group
        )
    elif engine_type == "tokenspeed":
        engines, init_refs = _prepare_tokenspeed_engines(
            args, inference_pg, mooncake_config, engine_group
        )
    else:
        engines, init_refs = _prepare_vllm_engines(
            args, inference_pg, mooncake_config, engine_group
        )

    return engines, init_refs


def _replay_segment_size(
    mooncake_config, num_engines: int, samples_per_engine: int, sample_size: int
) -> int:
    """Split the configured Mooncake memory between replay engines."""
    # Samples wait in Mooncake for earlier ones from another engine. Without room for them, a
    # setting that is enough for one engine could fill up before a training batch is complete.
    # Twice their size, because each segment can end in a gap too small for another sample. An
    # eighth more, because Mooncake rounds sizes up to steps of at most that much.
    waiting = (num_engines - 1) * samples_per_engine * 2.25 * sample_size
    return math.ceil((mooncake_config.global_segment_size + waiting) / num_engines)


def _warn_if_step_may_not_fit(args, mooncake_config) -> None:
    """Warn when one training step of the largest samples exceeds the configured memory."""
    # A step may free no sample until all its accumulation batches are queued. Samples reach
    # training in whole inference batches, and one can arrive when a single sample is missing.
    # Batches that are fetched ahead for later steps are not counted.
    needed = args.global_batch_size + args.inference_batch_size - 1
    needed *= args.offline_max_sample_size
    if needed > mooncake_config.global_segment_size:
        logger.warning(
            "A training step of the largest saved samples can need %.1f GiB in Mooncake, but "
            "mooncake.global_segment_size is %.1f GiB. When Mooncake is full, samples are "
            "dropped and training can stall; raise mooncake.global_segment_size or lower "
            "inference.inference_batch_size if that happens.",
            needed / 1024**3,
            mooncake_config.global_segment_size / 1024**3,
        )


def _owner(plan: dict, root: str) -> str:
    """The output path of the capture that a shard plan in ``root`` belongs to, expanded.

    Plans from before shard directories name none: they are at their capture's output path.
    """
    owner = plan.get("output")
    return os.path.abspath(os.path.expanduser(owner if isinstance(owner, str) else root))


def _locate_shards(data_path: str, index: ShardIndex) -> list[str]:
    """Return the id of the one live node that holds each shard with samples, in index order.

    A shard is looked for in its own directory if it has one, else at ``data_path``.
    """
    addresses = {
        node["NodeID"]: node["NodeManagerAddress"] for node in ray.nodes() if node["Alive"]
    }
    paths = {shard["shard_id"]: shard.get("path", data_path) for shard in index.shards}
    holders: dict[str, list[str]] = {shard["shard_id"]: [] for shard in index.shards_with_samples()}
    digests = {shard["shard_id"]: shard["digest"] for shard in index.shards}
    empty = {shard_id: digest for shard_id, digest in digests.items() if shard_id not in holders}
    roots = list(dict.fromkeys([data_path, *paths.values()]))
    found, errors = try_on_nodes(inspect_shards, addresses, roots, empty)
    # A node that has nothing to do with training may be unable to answer.
    unknown = [f"{addresses[node]} ({error})" for node, error in errors.items()]
    unlisted, changed, other_capture, unusable = {}, [], [], []
    for node, states in found.items():
        address = addresses[node]
        for root, (shard, plan, problem, unreadable) in states.items():
            # The capture's path is named only if it is not the one of every shard.
            place = address if root == data_path else f"{address} ({root})"
            if unreadable is not None:
                unknown.append(f"{place} ({unreadable})")
                continue
            if problem is not None:
                unusable.append(f"On node {place}, {problem}")
            if shard is None:
                continue
            shard_id = shard["shard_id"]
            if digests.get(shard_id) != shard["digest"]:
                # A capture that was moved still names its old path, but its shards match.
                if plan is not None and _owner(plan, root) != _owner({}, data_path):
                    continue  # A shard directory of the same name on a node of another capture.
                other_capture.append(f"Node {place} holds {shard_id}")
                continue
            if paths[shard_id] != root:
                other_capture.append(
                    f"Node {place} holds {shard_id}, which {SHARD_INDEX_FILE} puts in "
                    f"{paths[shard_id]}"
                )
                continue
            if shard_id in holders:
                holders[shard_id].append(node)
            # Shards that got no new samples still match an old index, so only the plan shows it.
            if plan is not None:
                unlisted.update(
                    {entry[0]: entry[1] for entry in plan["shards"] if entry[0] not in digests}
                )
                if plan.get("revision") != index.revision:
                    changed.append(place)
    if unknown:
        logger.warning(
            "Could not look for a shard of %s on: %s", ", ".join(roots), "; ".join(unknown)
        )
    if unlisted or changed:
        change = (
            "also has " + ", ".join(f"{other} on node {home}" for other, home in unlisted.items())
            if unlisted
            else f"has another revision on node {', '.join(changed)}"
        )
        raise ValueError(
            f"{data_path}/{SHARD_INDEX_FILE} on this node is out of date. The capture "
            f"{change}. Start training on the node where the capture last ran."
        )
    if other_capture:
        raise ValueError(
            f"{'; '.join(other_capture)} of another capture than the one that "
            f"{data_path}/{SHARD_INDEX_FILE} describes"
        )
    if unusable:
        raise ValueError(
            f"{'; '.join(unusable)}. Run the sharded capture at {data_path} again with "
            "--overwrite, or in a new directory."
        )

    missing = [shard_id for shard_id, held_by in holders.items() if not held_by]
    if missing:
        lost = sum(row["shard_id"] in missing for row in index.entries)
        message = (
            f"No live node holds {', '.join(f'{s} at {paths[s]}' for s in missing)}, so {lost} "
            f"of {len(index.entries)} samples are missing"
        )
        if unknown:
            message += (
                f". These nodes did not answer, or could not read a directory, and may hold "
                f"them: {'; '.join(unknown)}"
            )
        raise ValueError(message)
    repeated = {
        shard_id: [addresses[node] for node in held_by]
        for shard_id, held_by in holders.items()
        if len(held_by) > 1
    }
    if repeated:
        raise ValueError(
            f"Several nodes hold the same shard at {data_path}: {repeated}. Each shard must be on "
            "the local disk of one node, not on storage that the nodes share."
        )
    return [held_by[0] for held_by in holders.values()]


def _prepare_offline_replay_engines(
    args, mooncake_config, engine_group: int = 0
) -> tuple[list, list]:
    """Create CPU replay actors; they do not consume inference placement GPUs.

    Every shard gets ``num_engines`` of them on the node that holds it. A capture that is not
    sharded is replayed on this node.
    """
    # Loads that engine's packages.
    from torchspec.inference.engine.offline_replay_engine import (  # noqa: PLC0415
        OfflineReplayEngine,
    )

    num_engines = args.offline_num_engines
    if num_engines <= 0:
        raise ValueError("inference.offline.num_engines must be positive")
    ReplayRayActor = ray.remote(OfflineReplayEngine)
    env_vars = get_torchspec_env_vars()
    _warn_if_step_may_not_fit(args, mooncake_config)
    index = load_shard_index(args.offline_data_path)
    if index is None:
        # The capture may be on a local disk, and this node has already read it for validation.
        node_ids, shards = [ray.get_runtime_context().get_node_id()], [None]
    else:
        # The other nodes do not share this process's working directory.
        args.offline_data_path = os.path.abspath(os.path.expanduser(args.offline_data_path))
        node_ids = _locate_shards(args.offline_data_path, index)
        shards = index.shards_with_samples()
        # The inference manager sends each sample to an engine that has its shard.
        args.offline_engine_shards = [
            shard["shard_id"] for shard in shards for _ in range(num_engines)
        ]
    # Mooncake places samples on any node, so all engines count toward the memory they share.
    mooncake_config = dataclasses.replace(
        mooncake_config,
        global_segment_size=_replay_segment_size(
            mooncake_config,
            num_engines * len(node_ids),
            args.inference_batch_size * args.max_concurrent_batches,
            args.offline_max_sample_size,
        ),
    )
    engines, init_refs = [], []
    for node_id, shard in zip(node_ids, shards, strict=True):
        for _ in range(num_engines):
            engine = ReplayRayActor.options(
                # Training may have reserved this node's CPUs, and an engine that has to run here
                # would then wait for one forever.
                num_cpus=0,
                num_gpus=0,
                runtime_env={"env_vars": env_vars},
                scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False),
            ).remote(args=args, rank=len(engines), engine_group=engine_group)
            engines.append(engine)
            init_refs.append(engine.init.remote(mooncake_config=mooncake_config, shard=shard))
    logger.info(
        "Preparing %d CPU offline replay engine(s) on %d node(s)", len(engines), len(set(node_ids))
    )
    return engines, init_refs


def init_engines(args, pg, engine_type: str, mooncake_config=None, engine_group: int = 0) -> list:
    """Initialize inference engines with Ray placement groups.

    Args:
        args: Configuration arguments.
        pg: Placement group tuple (pg, reordered_bundle_indices, reordered_gpu_ids).
        engine_type: Engine type ("hf", "sgl", "vllm", or "trtllm").
        mooncake_config: MooncakeConfig object.

    Returns:
        List of head engines for dispatching requests.
    """
    if engine_type == "hf":
        return _init_hf_engines(args, pg, mooncake_config, engine_group)
    elif engine_type == "sgl":
        return _init_sgl_engines(args, pg, mooncake_config, engine_group)
    elif engine_type == "vllm":
        return _init_vllm_engines(args, pg, mooncake_config, engine_group)
    elif engine_type == "trtllm":
        return _init_trtllm_engines(args, pg, mooncake_config, engine_group)
    elif engine_type == "tokenspeed":
        return _init_tokenspeed_engines(args, pg, mooncake_config, engine_group)
    else:
        raise ValueError(f"Unknown engine_type: {engine_type}")


def _prepare_hf_engines(args, pg, mooncake_config=None, engine_group: int = 0) -> tuple[list, list]:
    """Create HF engine actors and fire init calls without waiting.

    Returns:
        Tuple of (engines, init_handles).
    """
    num_gpus_total = getattr(args, "inference_num_gpus", 1)
    num_gpus_per_engine = getattr(args, "inference_num_gpus_per_engine", 1)
    num_gpus_per_node = getattr(args, "inference_num_gpus_per_node", 8)

    num_gpus_per_engine = min(num_gpus_per_engine, num_gpus_per_node)
    num_engines = num_gpus_total // num_gpus_per_engine

    logger.info(f"Initializing {num_engines} HF engines ({num_gpus_per_engine} GPU(s) each)")

    # Loads that engine's packages.
    from torchspec.inference.engine.hf_engine import HFEngine  # noqa: PLC0415

    HFRayActor = ray.remote(HFEngine)
    return _create_and_init_actors(
        args,
        pg,
        num_engines,
        num_gpus_per_engine,
        HFRayActor,
        mooncake_config,
        engine_group=engine_group,
    )


def _init_hf_engines(args, pg, mooncake_config=None, engine_group: int = 0) -> list:
    """Initialize HF engines with Ray placement groups."""
    engines, init_handles = _prepare_hf_engines(args, pg, mooncake_config, engine_group)
    _wait_for_init(init_handles, "HF", timeout=1200)
    return engines


def _prepare_sgl_engines(
    args, pg, mooncake_config=None, engine_group: int = 0
) -> tuple[list, list]:
    """Create SGL engine actors and fire init calls without waiting.

    Handles three cases:
      - Single-node, multiple engines: one engine per group of GPUs
      - Multi-node, single replica: one engine per node, all forming one TP group
      - Multi-node, multiple replicas: N independent TP groups, each spanning nnodes

    For multi-node, worker engines are stored in a module-level list to prevent GC.

    Returns:
        Tuple of (head_engines, init_handles). head_engines are the engines that
        accept generate() calls. init_handles are ObjectRefs for ALL engines
        (head + worker) that must be waited on before use.
    """

    nnodes = getattr(args, "sglang_nnodes", 1)
    num_gpus_total = getattr(args, "inference_num_gpus", 1)

    if nnodes > 1:
        gpus_per_node = getattr(args, "inference_num_gpus_per_node", 8)
        gpus_per_replica = nnodes * gpus_per_node
        num_replicas = num_gpus_total // gpus_per_replica
        num_engines = num_replicas * nnodes
        gpus_per_engine = gpus_per_node
    else:
        gpus_per_engine = getattr(args, "inference_num_gpus_per_engine", 1)
        num_replicas = num_gpus_total // gpus_per_engine
        num_engines = num_replicas

    logger.info(
        f"Initializing {num_engines} Sgl engines "
        f"({gpus_per_engine} GPU(s) each, nnodes={nnodes}, replicas={num_replicas})"
    )

    # Loads that engine's packages.
    from torchspec.inference.engine.sgl_engine import SglEngine  # noqa: PLC0415

    pg_obj, reordered_bundle_indices, reordered_gpu_ids = pg

    SglRayActor = ray.remote(SglEngine)
    env_vars = get_torchspec_env_vars()

    # Step 1: Create all engine actors (without calling init yet)
    engines = []
    for i in range(num_engines):
        node_rank = i % nnodes if nnodes > 1 else 0

        bundle_offset = i * gpus_per_engine
        base_gpu_id = int(reordered_gpu_ids[bundle_offset])

        scheduling_strategy = PlacementGroupSchedulingStrategy(
            placement_group=pg_obj,
            placement_group_capture_child_tasks=True,
            placement_group_bundle_index=reordered_bundle_indices[bundle_offset],
        )

        engine = SglRayActor.options(
            num_cpus=0.2,
            num_gpus=0.2,
            scheduling_strategy=scheduling_strategy,
            runtime_env={"env_vars": env_vars},
        ).remote(
            args=args,
            rank=i,
            base_gpu_id=base_gpu_id,
            num_gpus_per_engine=gpus_per_engine,
            node_rank=node_rank,
            engine_group=engine_group,
        )
        engines.append(engine)

    # Step 2: Auto-negotiate dist_init_addr for each multi-node replica
    # Uses RayActor.get_node_ip() and .find_free_port() on the node_rank=0 engine
    dist_init_addrs: dict[int, str] = {}
    if nnodes > 1:
        configured_addr = getattr(args, "sglang_dist_init_addr", None)
        for replica_idx in range(num_replicas):
            if configured_addr and num_replicas == 1:
                dist_init_addrs[replica_idx] = configured_addr
                logger.info(
                    f"Replica {replica_idx}: using configured dist_init_addr: {configured_addr}"
                )
            else:
                head_engine = engines[replica_idx * nnodes]
                ip, port = ray.get(
                    [head_engine.get_node_ip.remote(), head_engine.find_free_port.remote()],
                    timeout=120,
                )
                addr = f"{ip}:{port}"
                dist_init_addrs[replica_idx] = addr
                logger.info(f"Replica {replica_idx}: auto-negotiated dist_init_addr: {addr}")

    # Step 2.5: Pre-allocate ports to avoid TOCTOU races between parallel engines.
    # Each engine needs 2 consecutive ports; allocate sequentially so engines
    # on the same node never collide.
    pre_allocated_ports: dict[int, int] = {}
    next_start = 10000
    for i in range(num_engines):
        port = ray.get(
            engines[i].find_free_port.remote(start_port=next_start, consecutive=2),
            timeout=120,
        )
        pre_allocated_ports[i] = port
        next_start = port + 2
        logger.info(f"Engine {i}: pre-allocated ports {port}, {port + 1}")

    # Step 3: Fire init() on all engines (non-blocking)
    init_handles = []
    for i, engine in enumerate(engines):
        replica_idx = i // nnodes if nnodes > 1 else i
        init_handles.append(
            engine.init.remote(
                mooncake_config=mooncake_config,
                dist_init_addr=dist_init_addrs.get(replica_idx),
                pre_allocated_port=pre_allocated_ports.get(i),
            )
        )

    # Separate head/worker engines for multi-node
    if nnodes > 1:
        head_engines = [engines[i] for i in range(num_engines) if i % nnodes == 0]
        worker_engines = [engines[i] for i in range(num_engines) if i % nnodes != 0]
        # Keep worker engines alive (they participate in NCCL TP) via module-level ref
        _alive_worker_engines.extend(worker_engines)
        logger.info(
            f"Prepared multi-node Sgl engines: {len(head_engines)} heads + "
            f"{len(worker_engines)} workers ({num_replicas} replicas)"
        )
        return head_engines, init_handles

    return engines, init_handles


def _init_sgl_engines(args, pg, mooncake_config=None, engine_group: int = 0) -> list:
    """Initialize SGLang engines with Ray placement groups (blocking)."""
    head_engines, init_handles = _prepare_sgl_engines(args, pg, mooncake_config, engine_group)
    nnodes = getattr(args, "sglang_nnodes", 1)
    init_timeout = getattr(args, "sglang_init_timeout", 300 if nnodes == 1 else 600)
    _wait_for_init(init_handles, "Sgl", timeout=init_timeout)
    return head_engines


def _prepare_vllm_engines(
    args, pg, mooncake_config=None, engine_group: int = 0
) -> tuple[list, list]:
    """Create vLLM engine actors and fire init calls without waiting.

    Handles three cases:
      - Single-node, multiple engines: one engine per group of GPUs
      - Multi-node, single replica: one engine per node, all forming one TP group
      - Multi-node, multiple replicas: N independent TP groups, each spanning nnodes

    For multi-node, worker engines are stored in a module-level list to prevent GC.

    Returns:
        Tuple of (head_engines, init_handles). head_engines are the engines that
        accept generate() calls. init_handles are ObjectRefs for ALL engines
        (head + worker) that must be waited on before use.
    """
    nnodes = getattr(args, "vllm_nnodes", 1)
    num_gpus_total = getattr(args, "inference_num_gpus", 1)

    if nnodes > 1:
        gpus_per_node = getattr(args, "inference_num_gpus_per_node", 8)
        gpus_per_replica = nnodes * gpus_per_node
        num_replicas = num_gpus_total // gpus_per_replica
        num_engines = num_replicas * nnodes
        gpus_per_engine = gpus_per_node
    else:
        gpus_per_engine = getattr(args, "inference_num_gpus_per_engine", 1)
        num_replicas = num_gpus_total // gpus_per_engine
        num_engines = num_replicas

    logger.info(
        f"Initializing {num_engines} vLLM engines "
        f"({gpus_per_engine} GPU(s) each, nnodes={nnodes}, replicas={num_replicas})"
    )

    # Loads that engine's packages.
    from torchspec.inference.engine.vllm_engine import VllmEngine  # noqa: PLC0415

    pg_obj, reordered_bundle_indices, reordered_gpu_ids = pg

    VllmRayActor = ray.remote(VllmEngine)
    env_vars = get_torchspec_env_vars()

    engines = []
    for i in range(num_engines):
        node_rank = i % nnodes if nnodes > 1 else 0

        bundle_offset = i * gpus_per_engine
        base_gpu_id = int(reordered_gpu_ids[bundle_offset])

        scheduling_strategy = PlacementGroupSchedulingStrategy(
            placement_group=pg_obj,
            placement_group_capture_child_tasks=True,
            placement_group_bundle_index=reordered_bundle_indices[bundle_offset],
        )

        engine = VllmRayActor.options(
            num_cpus=0.2,
            num_gpus=0.2,
            scheduling_strategy=scheduling_strategy,
            runtime_env={"env_vars": env_vars},
        ).remote(
            args=args,
            rank=i,
            base_gpu_id=base_gpu_id,
            num_gpus_per_engine=gpus_per_engine,
            node_rank=node_rank,
            engine_group=engine_group,
        )
        engines.append(engine)

    # Pre-allocate ports to avoid TOCTOU races between parallel engines.
    # Each engine needs 2 consecutive ports (dist_init + nccl).
    pre_allocated_ports: dict[int, int] = {}
    next_start = 10000
    for i in range(num_engines):
        port = ray.get(
            engines[i].find_free_port.remote(start_port=next_start, consecutive=2),
            timeout=30,
        )
        pre_allocated_ports[i] = port
        next_start = port + 2
        logger.info(f"vLLM Engine {i}: pre-allocated ports {port}, {port + 1}")

    dist_init_addrs: dict[int, str] = {}
    if nnodes > 1:
        configured_addr = getattr(args, "vllm_dist_init_addr", None)
        for replica_idx in range(num_replicas):
            if configured_addr and num_replicas == 1:
                dist_init_addrs[replica_idx] = configured_addr
                logger.info(
                    f"Replica {replica_idx}: using configured dist_init_addr: {configured_addr}"
                )
            else:
                head_idx = replica_idx * nnodes
                head_engine = engines[head_idx]
                ip = ray.get(head_engine.get_node_ip.remote(), timeout=30)
                addr = f"{ip}:{pre_allocated_ports[head_idx]}"
                dist_init_addrs[replica_idx] = addr
                logger.info(
                    f"Replica {replica_idx}: dist_init_addr from pre-allocated port: {addr}"
                )

    init_handles = []
    for i, engine in enumerate(engines):
        replica_idx = i // nnodes if nnodes > 1 else i
        init_handles.append(
            engine.init.remote(
                mooncake_config=mooncake_config,
                dist_init_addr=dist_init_addrs.get(replica_idx),
                pre_allocated_port=pre_allocated_ports.get(i),
            )
        )

    if nnodes > 1:
        head_engines = [engines[i] for i in range(num_engines) if i % nnodes == 0]
        worker_engines = [engines[i] for i in range(num_engines) if i % nnodes != 0]
        _alive_worker_engines.extend(worker_engines)
        logger.info(
            f"Prepared multi-node vLLM engines: {len(head_engines)} heads + "
            f"{len(worker_engines)} workers ({num_replicas} replicas)"
        )
        return head_engines, init_handles

    return engines, init_handles


def _init_vllm_engines(args, pg, mooncake_config=None, engine_group: int = 0) -> list:
    """Initialize vLLM engines with Ray placement groups (blocking)."""
    head_engines, init_handles = _prepare_vllm_engines(args, pg, mooncake_config, engine_group)
    nnodes = getattr(args, "vllm_nnodes", 1)
    init_timeout = getattr(args, "vllm_init_timeout", 300 if nnodes == 1 else 600)
    _wait_for_init(init_handles, "Vllm", timeout=init_timeout)
    return head_engines


def _prepare_trtllm_engines(
    args, pg, mooncake_config=None, engine_group: int = 0
) -> tuple[list, list]:
    """Create TensorRT-LLM engine actors and fire init calls without waiting.

    Single-node only: each engine owns a contiguous block of
    ``inference_num_gpus_per_engine`` GPUs and runs TRT-LLM's own MPI workers
    across them (TP degree = num_gpus_per_engine). Unlike sgl/vllm there is no
    cross-node dist-init negotiation or port pre-allocation — TRT-LLM manages
    worker bring-up internally.

    Returns:
        Tuple of (engines, init_handles).
    """
    nnodes = getattr(args, "trtllm_nnodes", 1)
    if nnodes > 1:
        raise NotImplementedError(
            f"trtllm backend supports single-node TP only (trtllm_nnodes={nnodes})."
        )

    num_gpus_total = getattr(args, "inference_num_gpus", 1)
    gpus_per_engine = getattr(args, "inference_num_gpus_per_engine", 1)
    num_engines = num_gpus_total // gpus_per_engine

    logger.info(
        f"Initializing {num_engines} TensorRT-LLM engines "
        f"({gpus_per_engine} GPU(s) each, tp_size={gpus_per_engine})"
    )

    # Loads that engine's packages.
    from torchspec.inference.engine.trtllm_engine import TrtllmEngine  # noqa: PLC0415

    pg_obj, reordered_bundle_indices, reordered_gpu_ids = pg

    TrtllmRayActor = ray.remote(TrtllmEngine)
    env_vars = get_torchspec_env_vars()

    # TRT-LLM's MPI workers bind GPUs themselves, so assignment differs by TP degree:
    # tp==1 drops NOSET and reserves a whole GPU so Ray scopes it as cuda:0 per engine;
    # tp>1 keeps NOSET, pins a contiguous block in init(), and reserves a 0.2 placeholder.
    single_gpu = gpus_per_engine == 1
    if single_gpu:
        env_vars.pop("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", None)
    actor_num_gpus = float(gpus_per_engine) if single_gpu else 0.2

    engines = []
    for i in range(num_engines):
        bundle_offset = i * gpus_per_engine
        base_gpu_id = int(reordered_gpu_ids[bundle_offset])

        scheduling_strategy = PlacementGroupSchedulingStrategy(
            placement_group=pg_obj,
            placement_group_capture_child_tasks=True,
            placement_group_bundle_index=reordered_bundle_indices[bundle_offset],
        )

        engine = TrtllmRayActor.options(
            num_cpus=0.2,
            num_gpus=actor_num_gpus,
            scheduling_strategy=scheduling_strategy,
            runtime_env={"env_vars": env_vars},
        ).remote(
            args=args,
            rank=i,
            base_gpu_id=base_gpu_id,
            num_gpus_per_engine=gpus_per_engine,
            node_rank=0,
            engine_group=engine_group,
        )
        engines.append(engine)

    init_handles = [engine.init.remote(mooncake_config=mooncake_config) for engine in engines]
    return engines, init_handles


def _init_trtllm_engines(args, pg, mooncake_config=None, engine_group: int = 0) -> list:
    """Initialize TensorRT-LLM engines with Ray placement groups (blocking)."""
    engines, init_handles = _prepare_trtllm_engines(args, pg, mooncake_config, engine_group)
    init_timeout = getattr(args, "trtllm_init_timeout", 600)
    _wait_for_init(init_handles, "Trtllm", timeout=init_timeout)
    return engines


def _prepare_tokenspeed_engines(
    args, pg, mooncake_config=None, engine_group: int = 0
) -> tuple[list, list]:
    """Create single-node TokenSpeed engine actors."""
    nnodes = getattr(args, "tokenspeed_nnodes", 1)
    if nnodes != 1:
        raise NotImplementedError(
            "The initial TokenSpeed backend supports single-node inference only"
        )

    num_gpus_total = getattr(args, "inference_num_gpus", 1)
    gpus_per_engine = getattr(args, "inference_num_gpus_per_engine", 1)
    num_engines = num_gpus_total // gpus_per_engine
    if num_engines <= 0:
        raise ValueError("TokenSpeed requires at least one inference engine")

    # Loads that engine's packages.
    from torchspec.inference.engine.tokenspeed_engine import TokenSpeedEngine  # noqa: PLC0415

    pg_obj, reordered_bundle_indices, reordered_gpu_ids = pg
    TokenSpeedRayActor = ray.remote(TokenSpeedEngine)
    env_vars = get_torchspec_env_vars()
    engines = []
    for index in range(num_engines):
        bundle_offset = index * gpus_per_engine
        base_gpu_id = int(reordered_gpu_ids[bundle_offset])
        scheduling_strategy = PlacementGroupSchedulingStrategy(
            placement_group=pg_obj,
            placement_group_capture_child_tasks=True,
            placement_group_bundle_index=reordered_bundle_indices[bundle_offset],
        )
        engines.append(
            TokenSpeedRayActor.options(
                num_cpus=0.2,
                num_gpus=0.2,
                scheduling_strategy=scheduling_strategy,
                runtime_env={"env_vars": env_vars},
            ).remote(
                args=args,
                rank=index,
                base_gpu_id=base_gpu_id,
                num_gpus_per_engine=gpus_per_engine,
                node_rank=0,
                engine_group=engine_group,
            )
        )

    init_refs = [engine.init.remote(mooncake_config=mooncake_config) for engine in engines]
    logger.info(
        "Preparing %d TokenSpeed engine(s), %d GPU(s) each",
        num_engines,
        gpus_per_engine,
    )
    return engines, init_refs


def _init_tokenspeed_engines(args, pg, mooncake_config=None, engine_group: int = 0) -> list:
    engines, init_refs = _prepare_tokenspeed_engines(args, pg, mooncake_config, engine_group)
    timeout = getattr(args, "tokenspeed_init_timeout", 600)
    _wait_for_init(init_refs, "TokenSpeed", timeout=timeout)
    return engines


def _create_and_init_actors(
    args,
    pg,
    num_engines,
    num_gpus_per_engine,
    ray_actor_cls,
    mooncake_config,
    extra_kwargs=None,
    engine_group: int = 0,
) -> tuple[list, list]:
    """Create Ray actors and start their init calls.

    Args:
        args: Configuration arguments.
        pg: Placement group tuple.
        num_engines: Number of engines to create.
        num_gpus_per_engine: GPUs per engine.
        ray_actor_cls: The ray.remote-wrapped actor class.
        mooncake_config: Mooncake configuration dict.
        extra_kwargs: Extra kwargs to pass to actor constructor (e.g. num_gpus_per_engine for Sgl).
        engine_group: Group index for log file disambiguation.

    Returns:
        Tuple of (engines list, init_handles list).
    """
    pg_obj, reordered_bundle_indices, reordered_gpu_ids = pg

    engines = []
    init_handles = []

    for i in range(num_engines):
        num_gpus = 0.2
        num_cpus = num_gpus

        base_gpu_id = int(reordered_gpu_ids[i * num_gpus_per_engine])

        scheduling_strategy = PlacementGroupSchedulingStrategy(
            placement_group=pg_obj,
            placement_group_capture_child_tasks=True,
            placement_group_bundle_index=reordered_bundle_indices[i * num_gpus_per_engine],
        )

        env_vars = get_torchspec_env_vars()

        constructor_kwargs = {
            "args": args,
            "rank": i,
            "base_gpu_id": base_gpu_id,
            "engine_group": engine_group,
        }
        if extra_kwargs:
            constructor_kwargs.update(extra_kwargs)

        engine = ray_actor_cls.options(
            num_cpus=num_cpus,
            num_gpus=num_gpus,
            scheduling_strategy=scheduling_strategy,
            runtime_env={"env_vars": env_vars},
        ).remote(**constructor_kwargs)

        engines.append(engine)
        init_handles.append(engine.init.remote(mooncake_config=mooncake_config))

    return engines, init_handles


def _wait_for_init(init_handles: list, engine_label: str, timeout: int = 300):
    """Wait for engine init calls to complete with error handling.

    Args:
        init_handles: List of init() call ObjectRefs.
        engine_label: Label for log messages (e.g. "HF", "Sgl").
        timeout: Timeout in seconds.
    """
    try:
        logger.info(
            f"Waiting for {len(init_handles)} {engine_label} engines to initialize "
            f"(timeout={timeout}s)..."
        )
        ray.get(init_handles, timeout=timeout)
    except ray.exceptions.GetTimeoutError:
        logger.error(f"Timeout waiting for {engine_label} engines to initialize after {timeout}s")
        ready, not_ready = ray.wait(init_handles, num_returns=len(init_handles), timeout=0)
        logger.error(f"Initialized: {len(ready)}/{len(init_handles)}, Failed: {len(not_ready)}")
        raise
    except Exception as e:
        logger.error(f"Failed to initialize {engine_label} engines: {e}")
        raise

    logger.info(f"Successfully initialized {len(init_handles)} {engine_label} engines")
