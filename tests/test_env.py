"""Tests for the default environment forwarded to TorchSpec Ray actors."""

from torchspec.utils.env import get_torchspec_env_vars


def test_kimi_k3_attn_res_capture_is_enabled_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_KIMI_K3_AUX_ATTN_RES_STREAM", raising=False)

    env = get_torchspec_env_vars()

    assert env["VLLM_KIMI_K3_AUX_ATTN_RES_STREAM"] == "1"


def test_explicit_kimi_k3_attn_res_value_is_forwarded(monkeypatch):
    monkeypatch.setenv("VLLM_KIMI_K3_AUX_ATTN_RES_STREAM", "0")

    env = get_torchspec_env_vars()

    assert env["VLLM_KIMI_K3_AUX_ATTN_RES_STREAM"] == "0"


def test_pp_layer_partition_reaches_ray_workers(monkeypatch):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "23,24,23,23")

    assert get_torchspec_env_vars()["VLLM_PP_LAYER_PARTITION"] == "23,24,23,23"
