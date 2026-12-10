# Copyright (c) 2026 LightSeek Foundation
# MIT License

"""Import stubs for the isolated CPU Mooncake unit-test invocation."""

import sys
import types


def _requires_backend(*args, **kwargs):
    raise AssertionError("Mock the backend operation in the CPU unit test")


class _KVConnectorBase:
    has_connector_metadata = _requires_backend
    _get_connector_metadata = _requires_backend


class _SupportsHMA:
    pass


class _KVConnectorMetadata:
    pass


def _install_module(name, **members):
    module = types.ModuleType(name)
    module.__dict__.update(members)
    sys.modules[name] = module
    parent, _, child = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], child, module)
    return module


def pytest_configure():
    """Install CPU-only Mooncake and vLLM stubs before test collection.

    The stubs stay in sys.modules for the lifetime of this dedicated pytest process.
    """
    for name in (
        "mooncake",
        "vllm",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.core",
        "vllm.v1.core.sched",
    ):
        _install_module(name).__path__ = []

    _install_module("mooncake.store", MooncakeDistributedStore=_requires_backend)
    _install_module("vllm.config", VllmConfig=object, get_layers_from_vllm_config=_requires_backend)
    sys.modules["vllm.distributed"].get_pp_group = _requires_backend
    _install_module(
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
        KVConnectorBase_V1=_KVConnectorBase,
        KVConnectorMetadata=_KVConnectorMetadata,
        KVConnectorRole=object,
        SupportsHMA=_SupportsHMA,
    )
    _install_module("vllm.v1.attention.backend", AttentionMetadata=object)
    _install_module("vllm.v1.core.sched.output", SchedulerOutput=object)
