"""Completed-request publication lifecycle for the vLLM Mooncake connector."""

import importlib
import sys
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from torchspec.inference.engine.mooncake_hidden_states_connector import (
    MooncakeConnectorMetadata,
    MooncakeHiddenStatesConnector,
    _cache_layer_fragments,
    _cache_registration_nbytes,
    _PendingSave,
)


def _scheduler_connector() -> MooncakeHiddenStatesConnector:
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._cache_layer_group_id = 1
    connector._request_token_ids = {"req": [10, 20, 30]}
    connector._req_metadata = {"req": {"mooncake_key": "req"}}
    connector._pending_saves = {}
    connector._num_training_layers = 3
    connector._hidden_size = 8
    connector.num_hidden_states = 4
    connector._pp_size = 2
    connector._layer_ids = [2, 46, 90, 93]
    connector._num_target_layers = 93
    connector._store_last_hidden_states = True
    return connector


def test_request_finished_queues_completed_save_and_delays_blocks():
    connector = _scheduler_connector()
    request = SimpleNamespace(request_id="req", prompt_token_ids=[10, 20, 30])

    delay_free, metadata = connector.request_finished(request, [7, 11])

    assert delay_free is True
    assert metadata == {"mooncake_key": "req"}
    pending = connector._pending_saves["req"]
    assert pending.req_id == "req"
    assert pending.token_ids.tolist() == [10, 20, 30]
    assert pending.block_ids == [7, 11]


def test_request_finished_all_groups_selects_hidden_state_group():
    connector = _scheduler_connector()
    request = SimpleNamespace(request_id="req", prompt_token_ids=[10, 20, 30])

    connector.request_finished_all_groups(request, ([1], [7, 11], [99]))

    assert connector._pending_saves["req"].block_ids == [7, 11]


def test_build_connector_meta_moves_pending_saves_to_worker():
    connector = _scheduler_connector()
    pending = _PendingSave("req", torch.tensor([1, 2]), [3])
    connector._pending_saves = {"req": pending}
    scheduler_output = SimpleNamespace(scheduled_new_reqs=[])

    metadata = connector.build_connector_meta(scheduler_output)

    assert metadata.pending_saves == [pending]
    assert connector._pending_saves == {}


def test_save_kv_layer_is_noop_for_latest_vllm_lifecycle():
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector.save_kv_layer("cache_only_layers.93", MagicMock(), MagicMock())


def test_import_names_required_vllm_when_cache_group_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", SimpleNamespace())
    monkeypatch.delitem(sys.modules, MooncakeHiddenStatesConnector.__module__)

    with pytest.raises(ImportError, match=r"requires vLLM >= 0\.35\.0"):
        importlib.import_module(MooncakeHiddenStatesConnector.__module__)


def test_publish_pending_saves_pack_pipeline_fragments(monkeypatch):
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._block_size = 3
    connector._kv_cache = torch.arange(2 * 4 * 3 * 2, dtype=torch.float16).view(2, 4, 3, 2)
    connector._pp_size = 2
    connector._layer_ids = [2, 46, 90, 93]
    connector._mooncake_store = MagicMock()
    connector._mooncake_store.config.host_buffer_size = 1024
    monkeypatch.setattr(connector, "_ensure_mooncake_store", lambda: True)
    monkeypatch.setattr(connector, "_local_layer_positions", lambda: [0, 1])
    pending = _PendingSave("req", torch.tensor([10, 20, 30]), [1])

    connector._publish_pending_saves([pending])

    connector._mooncake_store.put_raw_tensors.assert_called_once()
    keys, tensors = connector._mooncake_store.put_raw_tensors.call_args.args
    assert keys == [
        "req_layer2_hs",
        "req_layer2_ids",
        "req_layer46_hs",
        "req_layer46_ids",
    ]
    assert tensors[0].shape == (3, 2)
    assert tensors[0].dtype == torch.bfloat16
    assert tensors[1].tolist() == [10, 20, 30]
    assert tensors[2].dtype == torch.bfloat16


def test_pending_save_tensors_uses_layer_objects_for_tp():
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._block_size = 3
    connector._kv_cache = torch.arange(2 * 4 * 3 * 2, dtype=torch.float16).view(2, 4, 3, 2)
    connector._pp_size = 1
    connector._layer_ids = [2, 46, 90, 93]
    pending = _PendingSave("req", torch.tensor([10, 20, 30]), [1])

    tensors = connector._pending_save_tensors(pending, [0, 1, 2, 3])

    assert [key for key, _ in tensors] == [
        "req_layer2_hs",
        "req_layer2_ids",
        "req_layer46_hs",
        "req_layer46_ids",
        "req_layer90_hs",
        "req_layer90_ids",
        "req_layer93_hs",
        "req_layer93_ids",
    ]
    assert tensors[0][1].dtype == torch.bfloat16
    assert tensors[1][1].dtype == torch.int64
    assert tensors[2][1].dtype == torch.bfloat16


def test_publish_pending_saves_splits_at_host_buffer_capacity(monkeypatch):
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._block_size = 3
    connector._kv_cache = torch.randn(4, 4, 3, 2, dtype=torch.bfloat16)
    connector._pp_size = 2
    connector._layer_ids = [2, 46, 90, 93]
    connector._mooncake_store = MagicMock()
    connector._mooncake_store.config.host_buffer_size = 60
    monkeypatch.setattr(connector, "_ensure_mooncake_store", lambda: True)
    monkeypatch.setattr(connector, "_local_layer_positions", lambda: [0, 1])
    pending = [
        _PendingSave("req0", torch.tensor([1, 2, 3]), [1]),
        _PendingSave("req1", torch.tensor([4, 5, 6]), [2]),
    ]

    connector._publish_pending_saves(pending)

    calls = connector._mooncake_store.put_raw_tensors.call_args_list
    assert len(calls) == 3
    assert calls[0].args[0] == [
        "req0_layer2_hs",
        "req0_layer2_ids",
        "req0_layer46_hs",
    ]
    assert calls[1].args[0] == [
        "req0_layer46_ids",
        "req1_layer2_hs",
        "req1_layer2_ids",
    ]
    assert calls[2].args[0] == [
        "req1_layer46_hs",
        "req1_layer46_ids",
    ]


def test_cache_layer_fragments_preserve_token_order_across_blocks():
    cache = torch.empty((5, 4, 3, 2), dtype=torch.bfloat16)

    ptrs, sizes = _cache_layer_fragments(
        cache,
        block_ids=[3, 1],
        layer_position=2,
        num_tokens=5,
    )

    element_size = cache.element_size()
    assert ptrs == [
        cache.data_ptr() + (3 * cache.stride(0) + 2 * cache.stride(1)) * element_size,
        cache.data_ptr() + (1 * cache.stride(0) + 2 * cache.stride(1)) * element_size,
    ]
    assert sizes == [3 * 2 * element_size, 2 * 2 * element_size]


def test_registered_cache_publish_uses_scatter_put_for_hidden_states():
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._kv_cache = torch.empty((5, 4, 3, 2), dtype=torch.bfloat16)
    connector._layer_ids = [2, 46, 90, 93]
    connector._mooncake_store = MagicMock()
    connector._mooncake_store.config.host_buffer_size = 1024
    pending = _PendingSave("req", torch.tensor([10, 20, 30, 40, 50]), [3, 1])

    connector._publish_pending_saves_from_registered_cache([pending], [0, 2])

    direct = connector._mooncake_store.put_from_registered_multi_buffers
    direct.assert_called_once()
    keys, all_ptrs, all_sizes = direct.call_args.args
    assert keys == ["req_layer2_hs", "req_layer90_hs"]
    assert len(all_ptrs) == 2
    assert all_sizes == [[12, 8], [12, 8]]
    connector._mooncake_store.put_raw_tensors.assert_called_once()
    id_keys, id_tensors = connector._mooncake_store.put_raw_tensors.call_args.args
    assert id_keys == ["req_layer2_ids", "req_layer90_ids"]
    assert [tensor.tolist() for tensor in id_tensors] == [
        [10, 20, 30, 40, 50],
        [10, 20, 30, 40, 50],
    ]


def test_registered_cache_publish_uses_scatter_put_for_tp_hidden_states():
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._kv_cache = torch.empty((5, 4, 3, 2), dtype=torch.bfloat16)
    connector._layer_ids = [2, 46, 90, 93]
    connector._mooncake_store = MagicMock()
    connector._mooncake_store.config.host_buffer_size = 1024
    pending = _PendingSave("req", torch.tensor([10, 20, 30, 40, 50]), [3, 1])

    connector._publish_pending_saves_from_registered_cache([pending], [0, 1, 2, 3])

    direct = connector._mooncake_store.put_from_registered_multi_buffers
    direct.assert_called_once()
    keys, all_ptrs, all_sizes = direct.call_args.args
    assert keys == [
        "req_layer2_hs",
        "req_layer46_hs",
        "req_layer90_hs",
        "req_layer93_hs",
    ]
    assert len(all_ptrs) == 4
    assert all_sizes == [[12, 8], [12, 8], [12, 8], [12, 8]]


def test_tp_registers_hidden_state_cache_for_gpu_direct(monkeypatch):
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._pp_size = 1
    connector._kv_cache = MagicMock()
    connector._kv_cache.is_cuda = True
    connector._kv_cache.dtype = torch.bfloat16
    connector._kv_cache.numel.return_value = 1024
    connector._kv_cache.shape = (4, 2, 8, 16)
    connector._kv_cache.stride.return_value = (320, 128, 16, 1)
    connector._kv_cache.element_size.return_value = 2
    connector._kv_cache.data_ptr.return_value = 4096
    connector._mooncake_store = MagicMock()
    connector._mooncake_store.config.enable_gpu_direct = True
    connector._mooncake_store.config.protocol = "rdma"
    connector._mooncake_store.supports_multi_buffer_put = True
    connector._mooncake_store.register_external_buffer.return_value = True
    monkeypatch.setattr(connector, "_ensure_mooncake_store", lambda: True)
    monkeypatch.setattr(
        "torchspec.inference.engine.mooncake_hidden_states_connector._cache_layer_fragments",
        lambda *_args: ([4096], [2]),
    )

    connector._register_hidden_state_cache_for_gpu_direct()

    connector._mooncake_store.register_external_buffer.assert_called_once_with(4096, 2432)
    assert connector._cache_gpu_direct_registered is True


def test_published_token_ids_are_a_plain_list():
    connector = _scheduler_connector()
    connector._pp_size = 1
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(req_id="req", prompt_token_ids=array("i", [10, 20, 30]))
        ]
    )

    connector.build_connector_meta(scheduler_output)

    # vLLM sends this metadata over msgpack, which rejects array subclasses.
    token_ids = connector._req_metadata["req"]["input_ids_list"]
    assert type(token_ids) is list
    assert token_ids == [10, 20, 30]


def test_build_connector_meta_includes_layer_manifest_for_tp():
    connector = _scheduler_connector()
    connector._pp_size = 1
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req", prompt_token_ids=[10, 20, 30])]
    )

    connector.build_connector_meta(scheduler_output)

    assert connector._req_metadata["req"]["pp_layer_manifest"] == [
        {"layer_id": 2, "mooncake_key": "req_layer2", "role": "hidden_states"},
        {"layer_id": 46, "mooncake_key": "req_layer46", "role": "hidden_states"},
        {"layer_id": 90, "mooncake_key": "req_layer90", "role": "hidden_states"},
        {"layer_id": 93, "mooncake_key": "req_layer93", "role": "last_hidden_states"},
    ]


def test_build_connector_meta_without_last_hidden_states():
    connector = _scheduler_connector()
    connector._layer_ids = [2, 46, 90]
    connector.num_hidden_states = 3
    connector._store_last_hidden_states = False

    connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="req", prompt_token_ids=[10, 20, 30])]
        )
    )

    metadata = connector._req_metadata["req"]
    assert metadata["tensor_shapes"] == {"hidden_states": (3, 24), "input_ids": (3,)}
    assert metadata["tensor_dtypes"].keys() == metadata["tensor_shapes"].keys()
    assert [entry["role"] for entry in metadata["pp_layer_manifest"]] == ["hidden_states"] * 3


@pytest.mark.parametrize(
    ("store_last", "layer_ids", "valid"),
    [
        (True, [2, 93], True),
        (True, [2, 90], False),
        (False, [2, 90], True),
        (False, [2, 93], False),
        (False, [2, 94], False),
    ],
)
def test_the_last_layer_must_agree_with_the_setting(monkeypatch, store_last, layer_ids, valid):
    monkeypatch.setenv("MOONCAKE_MASTER_SERVER", "localhost:1")
    extra = {"store_last_hidden_states": store_last}
    draft = SimpleNamespace(hf_config=SimpleNamespace(eagle_aux_hidden_state_layer_ids=layer_ids))
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(draft_model_config=draft),
        kv_transfer_config=SimpleNamespace(get_from_extra_config=extra.get),
        model_config=SimpleNamespace(
            get_hidden_size=lambda: 8, get_total_num_hidden_layers=lambda: 93
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        cache_config=SimpleNamespace(block_size=16),
    )

    def base_init(self, vllm_config, role, kv_cache_config):
        self._vllm_config = vllm_config

    monkeypatch.setattr(MooncakeHiddenStatesConnector.__mro__[1], "__init__", base_init)
    if valid:
        connector = MooncakeHiddenStatesConnector(vllm_config, role=None)
        assert connector._num_training_layers == len(layer_ids) - store_last
    else:
        with pytest.raises(ValueError, match="aux layer id"):
            MooncakeHiddenStatesConnector(vllm_config, role=None)


def test_response_metadata_holds_plain_lists():
    # vLLM 0.35.0 passes prompts as an array subclass its msgpack encoder rejects.
    connector = _scheduler_connector()
    prompt = array("i", [10, 20, 30])

    connector.build_connector_meta(
        SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(req_id="req", prompt_token_ids=prompt)])
    )

    input_ids = connector._req_metadata["req"]["input_ids_list"]
    assert type(input_ids) is list
    assert input_ids == [10, 20, 30]


def _connector_with_pending(monkeypatch, pp_rank, pp_size=2):
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._pp_rank = pp_rank
    connector._pp_size = pp_size
    connector.num_hidden_states = 4
    connector._mooncake_store = MagicMock()
    pending = _PendingSave("req", torch.tensor([1]), [2])
    metadata = MooncakeConnectorMetadata(pending_saves=[pending])
    monkeypatch.setattr(connector, "has_connector_metadata", lambda: True)
    monkeypatch.setattr(connector, "_get_connector_metadata", lambda: metadata)
    return connector


def test_get_finished_checks_errors_without_drain(monkeypatch):
    connector = _connector_with_pending(monkeypatch, pp_rank=1)
    events = []
    monkeypatch.setattr(connector, "_publish_pending_saves", lambda items: events.append("put"))
    connector._mooncake_store.check_async_errors.side_effect = lambda: events.append("check")

    finished_sending, finished_receiving = connector.get_finished(set())

    assert events == ["put", "check"]
    connector._mooncake_store.flush.assert_not_called()
    assert finished_sending == {"req"}
    assert finished_receiving is None


def test_get_finished_propagates_put_failure(monkeypatch):
    connector = _connector_with_pending(monkeypatch, pp_rank=1)
    monkeypatch.setattr(
        connector,
        "_publish_pending_saves",
        MagicMock(side_effect=RuntimeError("put failed")),
    )

    with pytest.raises(RuntimeError, match="put failed"):
        connector.get_finished(set())

    connector._mooncake_store.check_async_errors.assert_not_called()


def test_earlier_pp_stage_reports_without_publishing(monkeypatch):
    connector = _connector_with_pending(monkeypatch, pp_rank=0)
    connector._mooncake_store = None
    connector._kv_cache = None

    assert connector.get_finished(set()) == ({"req"}, None)


@pytest.mark.parametrize("has_cache_layer", [False, True])
def test_earlier_pp_stage_must_not_hold_the_cache(monkeypatch, has_cache_layer):
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._pp_rank = 0
    connector._pp_size = 2
    connector._vllm_config = MagicMock()
    connector._kv_cache = None
    module = "torchspec.inference.engine.mooncake_hidden_states_connector"
    layers = {"cache_only_layers.0": MagicMock()} if has_cache_layer else {}
    monkeypatch.setattr(f"{module}.get_layers_from_vllm_config", lambda *args: layers)
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models.extract_hidden_states",
        SimpleNamespace(CacheOnlyAttentionLayer=object),
    )

    if has_cache_layer:
        with pytest.raises(RuntimeError, match="0.35.0"):
            connector.register_kv_caches({})
    else:
        connector.register_kv_caches({})
        assert connector._kv_cache is None


def test_cache_group_is_found_on_a_stage_without_the_cache_layer(monkeypatch):
    class HiddenStateCacheSpec:
        pass

    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.kv_cache_interface",
        SimpleNamespace(HiddenStateCacheSpec=HiddenStateCacheSpec),
    )
    # vLLM keeps a group's specs in distinct_specs when a stage holds none of its layers.
    groups = [
        SimpleNamespace(kv_cache_specs={"layers.0": object()}, distinct_specs=(object(),)),
        SimpleNamespace(kv_cache_specs={}, distinct_specs=(HiddenStateCacheSpec(),), block_size=8),
    ]
    config = SimpleNamespace(kv_cache_groups=groups)

    group_id = MooncakeHiddenStatesConnector._find_cache_layer_group_id(config)

    assert group_id == 1
    assert MooncakeHiddenStatesConnector._get_cache_block_size(None, config, group_id) == 8


def _cache_in_layout(layout: str) -> torch.Tensor:
    """Build a cache as vLLM does: allocate in physical order, view in logical order."""
    logical = {"B": 5, "H": 4, "N": 8, "C": 16}
    physical = layout.removeprefix("L")
    cache = torch.zeros([logical[dim] for dim in physical], dtype=torch.bfloat16)
    return cache.permute([physical.index(dim) for dim in "BHNC"])


def test_requested_layout_supports_direct_publication():
    layout = MooncakeHiddenStatesConnector.get_required_kvcache_layout(MagicMock())

    ptrs, sizes = _cache_layer_fragments(_cache_in_layout(layout), [3, 1], 2, 11)

    assert len(ptrs) == 2
    assert sizes == [8 * 16 * 2, 3 * 16 * 2]


def test_interleaved_layout_is_rejected_for_direct_publication():
    with pytest.raises(ValueError, match="not contiguous"):
        _cache_layer_fragments(_cache_in_layout("LBNHC"), [3, 1], 2, 11)


def test_registration_covers_padded_pages_without_overrunning():
    blocks, layers, block_size, hidden = 9, 6, 8, 16
    page = layers * block_size * hidden + 64
    offset = 32
    pool = torch.empty(blocks * page + offset, dtype=torch.bfloat16)
    cache = pool.as_strided(
        (blocks, layers, block_size, hidden), (page, block_size * hidden, hidden, 1), offset
    )

    end = cache.data_ptr() + _cache_registration_nbytes(cache)

    ptrs, sizes = _cache_layer_fragments(cache, [blocks - 1], layers - 1, block_size)
    assert ptrs[0] + sizes[0] == end
    assert end <= pool.data_ptr() + pool.numel() * pool.element_size()
    unpadded = cache.contiguous()
    assert _cache_registration_nbytes(unpadded) == unpadded.numel() * unpadded.element_size()


@pytest.mark.parametrize("status", ["FINISHED_ABORTED", "FINISHED_ERROR", "FINISHED_IGNORED"])
def test_unfinished_prefill_releases_blocks_without_publishing(monkeypatch, status):
    connector = _scheduler_connector()
    connector._mooncake_store = MagicMock()
    for req_id, req_status in (("req", status), ("ok", "FINISHED_LENGTH_CAPPED")):
        request = SimpleNamespace(request_id=req_id, prompt_token_ids=[1, 2], status=req_status)
        delay_free, metadata = connector.request_finished(request, [0])
        assert delay_free is True
        assert metadata is None
    connector_meta = connector.build_connector_meta(SimpleNamespace(scheduled_new_reqs=[]))
    monkeypatch.setattr(connector, "has_connector_metadata", lambda: True)
    monkeypatch.setattr(connector, "_get_connector_metadata", lambda: connector_meta)
    publish = MagicMock()
    monkeypatch.setattr(connector, "_publish_pending_saves", publish)

    finished_sending, _ = connector.get_finished(set())

    assert finished_sending == {"req", "ok"}
    assert [pending.req_id for pending in publish.call_args.args[0]] == ["ok"]


def test_only_aborted_requests_are_reported_without_publishing(monkeypatch):
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._pp_size = 2
    connector._mooncake_store = MagicMock()
    pending = _PendingSave("req", torch.empty(0, dtype=torch.long), [], release_only=True)
    metadata = MooncakeConnectorMetadata(pending_saves=[pending])
    monkeypatch.setattr(connector, "has_connector_metadata", lambda: True)
    monkeypatch.setattr(connector, "_get_connector_metadata", lambda: metadata)
    publish = MagicMock()
    monkeypatch.setattr(connector, "_publish_pending_saves", publish)

    assert connector.get_finished(set()) == ({"req"}, None)

    publish.assert_not_called()
