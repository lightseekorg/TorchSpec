"""GPUDirect reads return valid bytes that do not alias the shared receive buffer."""

from unittest.mock import Mock, call, patch

import pytest
import torch

# Without a GPU driver the installed package raises ImportError (libcuda), not
# ModuleNotFoundError. CI runs this file with tests.mooncake_cpu_stubs instead.
pytest.importorskip("mooncake.store", exc_type=ImportError)

from torchspec.config.mooncake_config import MooncakeConfig  # noqa: E402
from torchspec.training.data_fetcher import MooncakeDataset, TrainSample  # noqa: E402
from torchspec.transfer.mooncake.buffers import GPUReceiveBuffer  # noqa: E402
from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore  # noqa: E402
from torchspec.transfer.mooncake.store import MooncakeLeaseExpiredError  # noqa: E402

KEYS = ["sample_hs", "sample_lhs", "sample_ids"]
PTRS = [4096, 8192, 12288]
SIZES = [72, 16, 8]
EXPIRED = -707


@pytest.fixture
def store():
    store = EagleMooncakeStore(MooncakeConfig(get_retry_max_wait_seconds=15.0))
    store._store = Mock()
    store._initialized = True
    store._init_event.set()
    return store


def test_expired_lease_rereads_the_entire_sample(store):
    store._store.batch_get_into.side_effect = [[EXPIRED] * 3, [72, EXPIRED, 8], SIZES]
    assert store.read_registered(KEYS, PTRS, SIZES) == 2
    assert store._store.batch_get_into.call_args_list == [call(KEYS, PTRS, SIZES)] * 3


def test_zero_means_success(store):
    store._store.batch_get_into.return_value = [0, 0, 0]
    assert store.read_registered(KEYS, PTRS, SIZES) == 0


@pytest.mark.parametrize("rc", [[72, 8], [72, 15, 8], [EXPIRED, -1, 8], [72, 16, 8, 8]])
def test_other_failures_and_short_reads_are_not_retried(store, rc):
    store._store.batch_get_into.return_value = rc
    with pytest.raises(RuntimeError, match="batch_get_into"):
        store.read_registered(KEYS, PTRS, SIZES)
    store._store.batch_get_into.assert_called_once()


def test_attempts_are_bounded_without_a_time_budget(store):
    store.config.get_retry_max_wait_seconds = 0
    store._store.batch_get_into.return_value = [EXPIRED] * 3
    with pytest.raises(MooncakeLeaseExpiredError, match="3 attempts"):
        store.read_registered(KEYS, PTRS, SIZES)


def test_time_budget_stops_before_the_attempt_limit(store):
    store._store.batch_get_into.return_value = [EXPIRED] * 3
    with patch("torchspec.transfer.mooncake.store.time.monotonic", side_effect=[0.0, 15.0, 30.0]):
        with pytest.raises(MooncakeLeaseExpiredError, match="2 attempts"):
            store.read_registered(KEYS, PTRS, SIZES)


@pytest.mark.parametrize("rc", [[EXPIRED], [71]])
def test_failed_gpu_read_exposes_no_bytes_and_uses_the_host_path(store, rc):
    store._gpu_direct_available = True
    store._gpu_receive_buffer = Mock(size=256, ptr=4096)
    store._store.batch_get_into.return_value = rc
    assert store._get_tensors_gpu_direct(["hs"], [("hs", (9,), torch.int64)], None) is None
    store._gpu_receive_buffer.get_slice.assert_not_called()


class _Tensors(dict):
    def to_tensor_dict(self):
        return dict(self)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("batch_size", [1, 2])
def test_loaded_sample_does_not_alias_the_receive_buffer(store, batch_size):
    """A second load into the same real GPU buffer leaves the first sample intact."""
    device = torch.device("cuda", 0)
    buffer = GPUReceiveBuffer(size=1 << 20, device=device)
    buffer.initialize()
    store._gpu_receive_buffer = buffer
    fill = iter([1.0, 2.0])

    def get(**_kwargs):
        view = buffer.get_slice(0, 1 << 20).view(torch.float32)
        view.fill_(next(fill))
        torch.cuda.synchronize(device)  # a real GET returns once the bytes have landed
        return _Tensors(hidden_states=view)

    store.get = get
    store.remove_eagle3_tensors = Mock()
    dataset = MooncakeDataset(None, store, device, batch_size=batch_size)
    samples = [
        dataset._load_from_mooncake(TrainSample(mooncake_key=k, tensor_shapes={}))
        for k in ("first", "second")
    ]
    assert [s["hidden_states"].unique().tolist() for s in samples] == [[1.0], [2.0]]
    buffer.free()


def test_only_receive_buffer_views_are_copied(store):
    """Host-path tensors keep the zero-copy path at batch size 1."""
    source = torch.ones(4)
    store.get = lambda **_kwargs: _Tensors(hidden_states=source)
    store.remove_eagle3_tensors = Mock()
    dataset = MooncakeDataset(None, store, torch.device("cpu"))
    result = dataset._load_from_mooncake(TrainSample(mooncake_key="k", tensor_shapes={}))
    assert result["hidden_states"] is source
