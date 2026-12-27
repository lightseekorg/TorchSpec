# Copyright (c) 2026 LightSeek Foundation
# MIT License

"""Every sample goes from the dataset to the trainer once, unchanged, and leaves no keys behind.

Runs the real inference manager, controller, Mooncake store client and data fetcher in one
process. Only the engines and the Mooncake server are fake.

Runs on CPU: ``pytest -p tests.mooncake_cpu_stubs tests/test_streaming_loop.py``.
"""

import asyncio
import ctypes
import queue
from functools import partial
from types import SimpleNamespace

import pytest
import torch

# Without the stubs, the native extension cannot load on a machine without CUDA.
pytest.importorskip("mooncake.store", exc_type=ImportError)

from torchspec.config.mooncake_config import MooncakeConfig  # noqa: E402
from torchspec.controller import inference_manager, training_controller  # noqa: E402
from torchspec.data.utils import (  # noqa: E402
    DataCollatorWithPadding,
    pack_loss_mask,
    serialize_packed_loss_mask,
)
from torchspec.training.data_fetcher import MooncakeDataFetcher  # noqa: E402
from torchspec.transfer.mooncake import store as mooncake_store  # noqa: E402
from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore  # noqa: E402

BATCH_SIZE = 4  # Prompts per engine call.
HIDDEN_SIZE = 8
NUM_LAYERS = 3
TIMEOUT = 30  # Seconds, only reached if a sample is lost.


class MooncakeServer:
    """Keeps the stored bytes. A second put of a key fails, like a duplicate sample."""

    def __init__(self):
        self.data = {}
        self.num_puts = 0
        self.buffers = []  # Kept, because readers use the memory after the call returns.

    def setup(self, *args, **kwargs):
        return 0

    register_buffer = unregister_buffer = setup

    def close(self):
        pass

    def is_exist(self, key):
        return int(key in self.data)

    def batch_is_exist(self, keys):
        return [self.is_exist(key) for key in keys]

    def batch_put_from(self, keys, pointers, sizes, config=None):
        for key, pointer, size in zip(keys, pointers, sizes, strict=True):
            assert key not in self.data
            self.data[key] = ctypes.string_at(pointer, size)
            self.num_puts += 1
        return [0] * len(keys)

    def batch_get_buffer(self, keys):
        memory = [ctypes.create_string_buffer(self.data[key], len(self.data[key])) for key in keys]
        self.buffers += memory
        return [
            SimpleNamespace(ptr=partial(ctypes.addressof, item), size=partial(len, item))
            for item in memory
        ]

    def batch_remove(self, keys, force=False):
        """Delete keys. Accepts force=True."""
        for key in keys:
            self.data.pop(key, None)
        return [0] * len(keys)


class Remote:
    """Calls the methods of a local object the way a Ray actor handle does."""

    def __init__(self, target):
        self._target = target

    def __getattr__(self, name):
        async def call(*args, **kwargs):
            result = getattr(self._target, name)(*args, **kwargs)
            return await result if asyncio.iscoroutine(result) else result

        return SimpleNamespace(remote=call)


def expected_tensors(data_id):
    """What an engine computes for a sample. Every token of every sample is different."""
    number = int(data_id)
    input_ids = torch.arange(5 + number * 3) + 1000 * number
    columns = torch.arange(HIDDEN_SIZE * (NUM_LAYERS + 1))
    # Integers below 256 are exact in bfloat16.
    states = ((input_ids[:, None] * 37 + columns * 11) % 251).to(torch.bfloat16)
    return input_ids, *states.split([HIDDEN_SIZE * NUM_LAYERS, HIDDEN_SIZE], dim=1)


class Engine:
    """Stores its tensors like a real engine. ``fault`` applies to its second call."""

    def __init__(self, store, name, layered, fault):
        self.store, self.name, self.layered, self.fault = store, name, layered, fault
        self.lost = []
        self.num_calls = 0

    async def generate(self, data_id, input_ids_ref, packed_loss_mask_list, **kwargs):
        self.num_calls += 1
        faulty = self.fault is not None and self.num_calls == 2
        if faulty and self.fault == "error":
            self.lost += data_id
            raise ValueError("engine error")
        results = [
            self._store_sample(*sample)
            for sample in zip(data_id, input_ids_ref, packed_loss_mask_list, strict=True)
            if not (faulty and sample[0] == data_id[1])
        ]
        if faulty:
            self.lost.append(data_id[1])
            results.insert(1, None)
        self.store.flush()
        return results

    def _store_sample(self, data_id, input_ids, packed_loss_mask):
        expected_ids, hidden_states, last_hidden_states = expected_tensors(data_id)
        assert torch.equal(input_ids, expected_ids)
        key = f"{self.name}_{data_id}"
        metadata = {}
        if self.layered:  # One object per layer, as the vLLM connector writes them.
            layers = [*hidden_states.split(HIDDEN_SIZE, dim=1), last_hidden_states]
            manifest = []
            for i, layer in enumerate(layers):
                fragment = f"{key}_layer{i}"
                self.store.put_raw_tensors(
                    [f"{fragment}_hs", f"{fragment}_ids"], [layer.contiguous(), input_ids]
                )
                role = "last_hidden_states" if i == NUM_LAYERS else "hidden_states"
                manifest.append({"layer_id": i, "mooncake_key": fragment, "role": role})
            metadata = {"vllm_pp_layer_manifest": manifest, "vllm_pp_complete": True}
        else:
            self.store.put(key, hidden_states, input_ids, last_hidden_states)
        tensors = {
            "hidden_states": hidden_states,
            "input_ids": input_ids,
            "last_hidden_states": last_hidden_states,
        }
        return {
            "mooncake_key": key,
            "metadata": metadata,
            "tensor_shapes": {name: tuple(tensor.shape) for name, tensor in tensors.items()},
            "tensor_dtypes": {
                name: str(tensor.dtype).removeprefix("torch.") for name, tensor in tensors.items()
            },
            "packed_loss_mask": packed_loss_mask,
        }


def local_class(actor):
    # Another test module may have replaced ray.remote before the class was imported.
    metadata = getattr(actor, "__ray_metadata__", None)
    return metadata.modified_class if metadata else actor


def loss_mask(data_id):
    mask = torch.zeros(len(expected_tensors(data_id)[0]), dtype=torch.long)
    mask[2:] = 1
    return mask


async def stream(server, *, num_engines, layered, fault, num_ranks, num_samples=48):
    """Stream one epoch; return the batches of all ranks and the ids that an engine lost."""
    args = SimpleNamespace(
        per_dp_rank_batch_size=1,
        inference_batch_size=BATCH_SIZE,
        inference_buffer_threshold=2 * BATCH_SIZE,
        max_sample_pool_size=2 * BATCH_SIZE,
    )
    controller = local_class(training_controller.AsyncTrainingController)(args, num_ranks)
    controller._stored_dataset = [
        {
            "data_id": str(i),
            "input_ids": expected_tensors(i)[0],
            "packed_loss_mask": serialize_packed_loss_mask(pack_loss_mask(loss_mask(i))),
        }
        for i in range(num_samples)
    ]

    def connect():
        store = EagleMooncakeStore(MooncakeConfig(async_put_pool_size=1, host_buffer_size=1 << 20))
        store.setup(torch.device("cpu"))
        return store

    engines = [
        Engine(connect(), f"engine{i}", layered, fault if i == 0 else None)
        for i in range(num_engines)
    ]
    manager = local_class(inference_manager.AsyncInferenceManager)(
        args, Remote(controller), inference_engines=[Remote(engine) for engine in engines]
    )
    trainers = [
        iter(
            MooncakeDataFetcher(
                train_queue, connect(), DataCollatorWithPadding(), torch.device("cpu"), batch_size=1
            )
        )
        for train_queue in controller.train_queues
    ]

    controller.submit_training_dataset()
    running = asyncio.create_task(manager.run())
    batches = []
    async with asyncio.timeout(TIMEOUT):
        while len(batches) < num_samples - sum(len(engine.lost) for engine in engines):
            if controller.try_dispatch_batch():
                batches += [next(trainer) for trainer in trainers]
            await asyncio.sleep(0)
        manager.stop()
        await running
    controller.shutdown()
    assert [next(trainer, None) for trainer in trainers] == [None] * num_ranks
    assert not controller.sample_pool
    assert min(engine.num_calls for engine in engines) > 1
    return batches, [data_id for engine in engines for data_id in engine.lost]


@pytest.fixture
def server(monkeypatch):
    server = MooncakeServer()
    monkeypatch.setattr(mooncake_store, "MooncakeDistributedStore", lambda: server)
    monkeypatch.setattr(training_controller, "Queue", queue.Queue)
    monkeypatch.setattr(inference_manager.ray, "put", lambda value: value)
    monkeypatch.setattr(inference_manager, "MOONCAKE_BACKPRESSURE_POLL_INTERVAL", 0)
    return server


@pytest.mark.parametrize("layered", [False, True], ids=["packed", "layered"])
@pytest.mark.parametrize(
    ("num_engines", "num_ranks", "fault", "num_lost"),
    [
        pytest.param(1, 1, None, 0, id="one-engine"),
        pytest.param(3, 2, None, 0, id="three-engines-two-ranks"),
        pytest.param(3, 1, "error", BATCH_SIZE, id="one-of-three-engines-fails-a-batch"),
        pytest.param(3, 1, "missing", 1, id="one-of-three-engines-misses-a-sample"),
    ],
)
def test_every_sample_arrives_once(server, layered, num_engines, num_ranks, fault, num_lost):
    batches, lost = asyncio.run(
        stream(server, num_engines=num_engines, layered=layered, fault=fault, num_ranks=num_ranks)
    )

    assert len(lost) == num_lost
    arrived = [str(int(batch["input_ids"][0, 0]) // 1000) for batch in batches]
    assert sorted(arrived + lost, key=int) == [str(i) for i in range(48)]
    for data_id, batch in zip(arrived, batches, strict=True):
        input_ids, hidden_states, last_hidden_states = expected_tensors(data_id)
        length = len(input_ids)  # The collator pads the rest.
        assert batch["attention_mask"][0].nonzero().flatten().tolist() == list(range(length))
        assert torch.equal(batch["input_ids"][0, :length], input_ids)
        assert torch.equal(batch["hidden_states"][0, :length], hidden_states)
        assert torch.equal(batch["last_hidden_states"][0, :length], last_hidden_states)
        assert torch.equal(batch["loss_mask"][0, :length].long(), loss_mask(data_id))
        assert not batch["loss_mask"][0, length:].any()
    assert server.num_puts > 0
    assert server.data == {}
