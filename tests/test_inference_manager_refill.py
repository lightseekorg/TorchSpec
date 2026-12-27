"""Tests for how the inference manager refills, dispatches and forwards batches."""

import asyncio
from argparse import Namespace
from collections import deque
from types import SimpleNamespace

import pytest

from torchspec.controller.inference_manager import AsyncInferenceManager
from torchspec.utils.types import InferenceInput


class _Controller:
    """Hands out prompts in order, as the training controller does."""

    def __init__(self, num_prompts):
        self.prompts = deque(InferenceInput(data_id=f"p{i}") for i in range(num_prompts))
        self.get_prompts = SimpleNamespace(remote=self._get_prompts)

    async def _get_prompts(self, n):
        return [self.prompts.popleft() for _ in range(min(n, len(self.prompts)))]


def _dispatched_batches(*, batch_size, threshold, fetch_batch, num_prompts):
    """Run refill and dispatch in turn until neither makes progress."""
    args = Namespace(
        inference_batch_size=batch_size,
        inference_buffer_threshold=threshold,
        inference_fetch_batch=fetch_batch,
        max_sample_pool_size=0,
    )

    async def run():
        manager_class = AsyncInferenceManager.__ray_metadata__.modified_class
        manager = manager_class(args, _Controller(num_prompts), inference_engines=[object()])
        batches = []

        async def record(entries):
            batches.append([entry.data_id for entry in entries])
            return []

        manager._dispatch_batch = record
        # Each round dispatches at least one batch unless the manager is stalled.
        for _ in range(num_prompts + 2):
            await manager._refill_buffer()
            await manager._dispatch_ready_batches()
            if manager._pending_tasks:
                await manager._collect_completed()
        return batches

    return asyncio.run(run())


@pytest.mark.parametrize(
    ("batch_size", "threshold", "fetch_batch"),
    [
        (16, 8, 1),  # threshold below the batch size: used to dispatch nothing
        (12, 8, 8),  # one fetch is also smaller than a batch
        (16, 16, 1),
        (4, 8, 1),
        (4, 8, 32),
    ],
)
def test_every_prompt_is_dispatched_in_order(batch_size, threshold, fetch_batch):
    num_prompts = 50  # not a multiple of any batch size, so the last batch is partial
    batches = _dispatched_batches(
        batch_size=batch_size,
        threshold=threshold,
        fetch_batch=fetch_batch,
        num_prompts=num_prompts,
    )

    assert [data_id for batch in batches for data_id in batch] == [
        f"p{i}" for i in range(num_prompts)
    ]
    assert all(len(batch) == batch_size for batch in batches[:-1])


@pytest.mark.parametrize(
    ("engine_type", "expected"),
    [
        ("offline", ["p0", "p1", "p2", "p3", "p4", "p5"]),
        ("vllm", ["p1", "p0", "p3", "p2", "p5", "p4"]),  # live engines do not wait for each other
    ],
)
def test_only_offline_replay_forwards_samples_in_dispatch_order(engine_type, expected):
    args = Namespace(
        inference_batch_size=1,
        inference_buffer_threshold=8,
        inference_fetch_batch=1,
        max_sample_pool_size=0,
        inference_engine_type=engine_type,
    )

    async def run():
        manager_class = AsyncInferenceManager.__ray_metadata__.modified_class
        manager = manager_class(args, _Controller(6), inference_engines=[object(), object()])
        finished = {f"p{i}": asyncio.Event() for i in range(6)}
        forwarded = []

        async def dispatch(entries):
            await finished[entries[0].data_id].wait()
            return [(entries[0], None)]

        async def forward(results):
            forwarded.extend(entry.data_id for entry, _ in results)

        manager._dispatch_batch, manager._forward_results = dispatch, forward
        await manager._refill_buffer()
        for first, second in (("p0", "p1"), ("p2", "p3"), ("p4", "p5")):
            await manager._dispatch_ready_batches()
            finished[second].set()
            collecting = asyncio.create_task(manager._collect_completed())
            for _ in range(5):
                await asyncio.sleep(0)
            finished[first].set()
            await collecting
            if manager._pending_tasks:
                await manager._collect_completed()
        return forwarded

    assert asyncio.run(run()) == expected
