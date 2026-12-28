"""Publishing through host staging must not wait for work queued on the GPU.

``LateGpu`` stands in for a GPU that has not run anything yet: tensors on it have a
shape but no data until ``run()``. A blocking copy needs that data at once, so it is
recorded as a wait. The published bytes are compared after the GPU has caught up.
"""

import ctypes
import operator
import threading
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map

from torchspec.config.mooncake_config import MooncakeConfig
from torchspec.inference.engine.mooncake_hidden_states_connector import (
    MooncakeConnectorMetadata,
    MooncakeHiddenStatesConnector,
)
from torchspec.transfer.mooncake.buffers import AsyncPutManager, GPUSendBuffer, HostBufferPool
from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore

LAYERS = [2, 5, 9]
BLOCK_SIZE = 4
HIDDEN = 6
NUM_BLOCKS = 8
_real_tensor = torch.tensor


class _GpuTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, gpu, meta, on_cpu=None):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            meta.size(),
            strides=meta.stride(),
            storage_offset=meta.storage_offset(),
            dtype=meta.dtype,
            device="cuda:0",
        )

    def __init__(self, gpu, meta, on_cpu=None):
        self.gpu = gpu
        self.meta = meta
        self.on_cpu = on_cpu

    # A CPU build of PyTorch cannot run these four on a CUDA tensor.
    def __getitem__(self, index):
        return self.gpu.queue(operator.getitem, (self, index), {})

    def contiguous(self):
        return self.gpu.queue(torch.Tensor.contiguous, (self,), {})

    def copy_(self, source, non_blocking=False):
        self.gpu.queue(torch.Tensor.copy_, (self, source), {})
        self.gpu.check_upload(source, non_blocking)
        return self

    def record_stream(self, stream):
        pass

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise AssertionError(f"{func} ran outside LateGpu")


class _Stream:
    device = torch.device("cuda:0")

    def __init__(self):
        self.tasks = []

    def wait_event(self, event):
        self.tasks.append(event)


class LateGpu(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.compute = _Stream()
        self.copy = _Stream()
        self.current = self.compute
        self.waits = []
        self._pinned = set()

    def launch(self, task):
        self.current.tasks.append(task)

    def run(self):
        """Run everything queued, the copy stream as early as its events allow."""
        while self.copy.tasks or self.compute.tasks:
            for stream in (self.copy, self.compute):
                if stream.tasks and self._ready(stream.tasks[0]):
                    task = stream.tasks.pop(0)
                    if callable(task):
                        task()
                    break
            else:
                raise AssertionError("The queued GPU work can never run")

    @staticmethod
    def _ready(task):
        return callable(task) or task.done.is_set()

    def _wait(self, what):
        self.waits.append(what)
        self.run()

    def event(self):
        done = threading.Event()

        def synchronize():
            # The background put may wait. The thread that runs the engine may not.
            if threading.current_thread() is threading.main_thread():
                self._wait("Event.synchronize")
            assert done.wait(timeout=30)

        return SimpleNamespace(
            done=done, record=lambda: self.launch(done.set), synchronize=synchronize
        )

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous

    def tensor(self, data, *, device=None, **kwargs):
        # torch.tensor() copies to the GPU below Python dispatch, and always blocks.
        result = _real_tensor(data, **kwargs)
        return result if device is None else result.to(device)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func.overloadpacket.__name__
        if name == "is_pinned":
            return args[0].data_ptr() in self._pinned
        if name == "_pin_memory":
            pinned = args[0].clone()
            self._pinned.add(pinned.data_ptr())
            return pinned

        to_gpu = torch.device(kwargs.get("device") or "cpu").type == "cuda"
        on_gpu = any(issubclass(t, _GpuTensor) for t in types)
        if not to_gpu and not on_gpu:
            return func(*args, **kwargs)

        if name == "copy_" and not isinstance(args[0], _GpuTensor):
            target, source = args[:2]
            self.launch(lambda: target.copy_(source.on_cpu))
            if not (kwargs.get("non_blocking") or (len(args) > 2 and args[2])):
                self._wait("blocking copy to the CPU")
            return target

        out = self.queue(func, args, kwargs)
        if name == "_to_copy":
            self.check_upload(args[0], kwargs.get("non_blocking"))
        return out

    def check_upload(self, source, non_blocking):
        """Only a pinned, non-blocking copy from the CPU lets the CPU go on."""
        if isinstance(source, _GpuTensor):
            return
        if not (non_blocking and source.data_ptr() in self._pinned):
            self._wait("blocking copy to the GPU")

    def queue(self, func, args, kwargs):
        """Queue ``func`` on the current stream. Only the result's shape is known yet."""

        def on(device, value):
            if isinstance(value, _GpuTensor):
                return value.meta if device == "meta" else value.on_cpu
            if isinstance(value, torch.Tensor):
                return value.to(device)
            return torch.device(device) if isinstance(value, torch.device) else value

        def call(device):
            return func(
                *tree_map(partial(on, device), args), **tree_map(partial(on, device), kwargs)
            )

        out = _GpuTensor(self, call("meta"))

        def task():
            out.on_cpu = call("cpu")

        self.launch(task)
        return out


class _RawStore:
    """Keeps the bytes that Mooncake would have read at the time of each put."""

    def __init__(self):
        self.objects = {}

    def batch_put_from(self, keys, ptrs, sizes, config=None):
        return self.batch_put_from_multi_buffers(keys, [[p] for p in ptrs], [[s] for s in sizes])

    def batch_put_from_multi_buffers(self, keys, ptrs, sizes, config=None):
        for key, key_ptrs, key_sizes in zip(keys, ptrs, sizes):
            assert key not in self.objects
            self.objects[key] = b"".join(map(ctypes.string_at, key_ptrs, key_sizes))
        return [0] * len(keys)


def _cache(padded):
    """Return the cache view, whose pages may be longer than their contents."""
    stride = BLOCK_SIZE * HIDDEN * len(LAYERS) + (10 if padded else 0)
    pages = torch.full((NUM_BLOCKS * stride,), -1.0, dtype=torch.bfloat16)
    return pages.as_strided(
        (NUM_BLOCKS, len(LAYERS), BLOCK_SIZE, HIDDEN),
        (stride, BLOCK_SIZE * HIDDEN, HIDDEN, 1),
    )


def _connector(cache, raw_store, host_buffer_size=1 << 20, pool_size=4):
    config = MooncakeConfig(host_buffer_size=host_buffer_size, async_put_pool_size=pool_size)
    store = EagleMooncakeStore(config)
    store._store = raw_store
    store._initialized = True
    store._init_event.set()
    store._host_buffer_pool = HostBufferPool(host_buffer_size, pool_size)
    store._host_buffer_pool.initialize()
    store._async_put_manager = AsyncPutManager(raw_store, max_workers=pool_size)

    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._connector_metadata = None
    connector._block_size = BLOCK_SIZE
    connector._kv_cache = cache
    connector._layer_ids = LAYERS
    connector.num_hidden_states = len(LAYERS)
    connector._pp_size = 1
    connector._pp_rank = 0
    connector._request_token_ids = {}
    connector._req_metadata = {}
    connector._pending_saves = {}
    connector._mooncake_store = store
    connector._mooncake_setup_done = True
    return connector


def _hidden_states(req_id, num_tokens):
    generator = torch.Generator().manual_seed(sum(req_id.encode()))
    shape = (num_tokens, len(LAYERS), HIDDEN)
    return torch.randn(shape, generator=generator).to(torch.bfloat16)


def _write(cache, req_id, num_tokens, blocks):
    """The forward step that caches a request's hidden states."""
    for token, values in enumerate(_hidden_states(req_id, num_tokens)):
        cache[blocks[token // BLOCK_SIZE], :, token % BLOCK_SIZE] = values


def _token_ids(req_id, num_tokens):
    return [len(req_id) * 1000 + token for token in range(num_tokens)]


def _finish(connector, requests):
    """Finish requests on the scheduler, then report them on the worker."""
    for req_id, num_tokens, blocks, status in requests:
        request = SimpleNamespace(
            request_id=req_id, prompt_token_ids=_token_ids(req_id, num_tokens), status=status
        )
        assert connector.request_finished(request, blocks)[0] is True
    pending = list(connector._pending_saves.values())
    connector._pending_saves.clear()
    metadata = MooncakeConnectorMetadata(pending_saves=pending)
    connector.has_connector_metadata = lambda: True
    connector._get_connector_metadata = lambda: metadata
    assert connector.get_finished(set()) == ({request[0] for request in requests}, None)


def _expected(requests):
    objects = {}
    for req_id, num_tokens, _, status in requests:
        if status != DONE:
            continue
        hidden = _hidden_states(req_id, num_tokens)
        ids = torch.tensor(_token_ids(req_id, num_tokens), dtype=torch.int64)
        for position, layer in enumerate(LAYERS):
            key = f"{req_id}_layer{layer}"
            objects[f"{key}_hs"] = _bytes(hidden[:, position])
            objects[f"{key}_ids"] = _bytes(ids)
    return objects


def _bytes(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


DONE = "FINISHED_STOPPED"
ABORTED = "FINISHED_ABORTED"
# Each case lists, per engine step, the requests that finished: (id, tokens, blocks, status).
CASES = {
    "one_request": [[("a", 8, [5, 2], DONE)]],
    "short_request": [[("a", 1, [3], DONE)]],
    "partial_last_block": [[("a", 6, [6, 1], DONE)]],
    "several_requests_in_one_step": [
        [("a", 7, [4, 0], DONE), ("bb", 4, [2], DONE), ("ccc", 9, [7, 1, 3], DONE)]
    ],
    "aborted_request": [[("a", 7, [4, 0], ABORTED), ("bb", 5, [2, 6], DONE)]],
    "blocks_reused_by_the_next_step": [
        [("a", 8, [5, 2], DONE)],
        [("bb", 6, [2, 5], DONE), ("ccc", 3, [0], DONE)],
    ],
}


@pytest.fixture
def gpu(monkeypatch):
    gpu = LateGpu()
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: None)
    monkeypatch.setattr(torch.cuda, "Event", gpu.event)
    monkeypatch.setattr(torch.cuda, "stream", gpu.stream)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch, "tensor", gpu.tensor)
    return gpu


@pytest.mark.parametrize("padded", [False, True], ids=["packed", "padded"])
@pytest.mark.parametrize("split", [False, True], ids=["one_put", "several_puts"])
@pytest.mark.parametrize("case", CASES)
def test_host_staging_publishes_without_waiting_for_the_gpu(gpu, case, split, padded):
    steps = CASES[case]
    pages = _cache(padded)
    cache = _GpuTensor(gpu, pages.to("meta"), pages)
    raw_store = _RawStore()
    # The small buffer holds the largest tensor here, so every put is split.
    connector = _connector(
        cache, raw_store, host_buffer_size=120 if split else 1 << 20, pool_size=32
    )
    store = connector._mooncake_store
    store._copy_stream = gpu.copy

    with gpu:
        for requests in steps:
            for req_id, num_tokens, blocks, _ in requests:
                gpu.launch(lambda args=(req_id, num_tokens, blocks): _write(pages, *args))
            _finish(connector, requests)
        # The blocks are free now, so the next step may overwrite all of them.
        gpu.launch(lambda: pages.fill_(-2.0))

    assert gpu.waits == []
    assert not [key for key in raw_store.objects if key.endswith("_hs")]

    gpu.run()
    store.flush()
    assert raw_store.objects == _expected([request for step in steps for request in step])


@pytest.mark.parametrize("padded", [False, True], ids=["packed", "padded"])
@pytest.mark.parametrize("registered", [False, True], ids=["send_buffer", "registered_cache"])
@pytest.mark.parametrize("case", CASES)
def test_gpu_direct_publishes_the_same_bytes(monkeypatch, case, registered, padded):
    """GPU Direct still waits for the GPU, so here the cache is ready from the start."""
    pages = _cache(padded)
    raw_store = _RawStore()
    connector = _connector(pages, raw_store)
    connector._cache_gpu_direct_registered = registered
    store = connector._mooncake_store
    store._gpu_direct_available = True
    store._gpu_send_buffer = GPUSendBuffer(1 << 20, device="cpu")
    store._gpu_send_buffer.initialize()
    synchronized = []
    stream = SimpleNamespace(synchronize=lambda: synchronized.append(True))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)

    for requests in CASES[case]:
        for req_id, num_tokens, blocks, _ in requests:
            _write(pages, req_id, num_tokens, blocks)
        _finish(connector, requests)
        pages.fill_(-2.0)

    assert synchronized
    assert raw_store.objects == _expected([request for step in CASES[case] for request in step])


@pytest.mark.parametrize("case", CASES)
def test_send_buffer_waits_only_before_the_put(monkeypatch, gpu, case):
    """The send buffer needs one wait per put, not one per layer."""
    sync = SimpleNamespace(synchronize=lambda: gpu._wait("before the put"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: sync)
    pages = _cache(padded=False)
    raw_store = _RawStore()
    connector = _connector(_GpuTensor(gpu, pages.to("meta"), pages), raw_store)
    memory = torch.zeros(1 << 20, dtype=torch.uint8)
    buffer = GPUSendBuffer(memory.numel(), device="cuda:0")
    buffer._tensor = _GpuTensor(gpu, memory.to("meta"), memory)
    buffer._ptr = memory.data_ptr()
    buffer._initialized = True
    store = connector._mooncake_store
    store._gpu_direct_available = True
    store._gpu_send_buffer = buffer

    with gpu:
        for requests in CASES[case]:
            for req_id, num_tokens, blocks, _ in requests:
                gpu.launch(lambda args=(req_id, num_tokens, blocks): _write(pages, *args))
            _finish(connector, requests)
            gpu.launch(lambda: pages.fill_(-2.0))

    assert gpu.waits == ["before the put"] * len(CASES[case])
    assert raw_store.objects == _expected([request for step in CASES[case] for request in step])
