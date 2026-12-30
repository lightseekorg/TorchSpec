"""CPU tests for the exports of tools/convert_to_hf.py."""

import json
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file
from transformers import AutoConfig

from tools import convert_to_hf
from torchspec.models.draft.auto import AutoDraftModelConfig, AutoEagle3DraftModel
from torchspec.models.draft.dflash import DFlashConfig, DFlashDraftModel

_VOCAB_SIZE = 32
_LLAMA = {
    "architectures": ["LlamaForCausalLMEagle3"],
    "model_type": "llama",
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "vocab_size": _VOCAB_SIZE,
    "draft_vocab_size": _VOCAB_SIZE,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "pad_token_id": 0,
    "tie_word_embeddings": False,
}
_KIMI_K2 = {
    **_LLAMA,
    "architectures": ["Eagle3DeepseekV2ForCausalLM"],
    "model_type": "kimi_k2",
    "q_lora_rank": 8,
    "kv_lora_rank": 8,
    "qk_nope_head_dim": 8,
    "qk_rope_head_dim": 4,
    "v_head_dim": 8,
    "eagle_config": {"eagle_aux_hidden_state_layer_ids": [2, 30, 58]},
}


@pytest.mark.parametrize("export_for_vllm", [False, True])
@pytest.mark.parametrize("draft_config", [_LLAMA, _KIMI_K2], ids=["llama", "kimi_k2"])
def test_pruned_export(tmp_path: Path, monkeypatch, draft_config, export_for_vllm):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(draft_config))
    model = AutoEagle3DraftModel.from_config(AutoDraftModelConfig.from_file(str(config_path)))
    source = {key: value.clone() for key, value in model.state_dict().items()}

    # Tokens 5, 9, 20 and 31 are the four most frequent; 7 is dropped, 3 is masked out.
    prompts = [
        {
            "input_ids": torch.tensor([3, 3, 3, 31, 31, 5, 5, 20, 20, 9, 9, 7]),
            "loss_mask": torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        }
    ]
    kept = torch.tensor([5, 9, 20, 31])
    monkeypatch.setattr(
        convert_to_hf,
        "_load_fsdp_state_dict",
        lambda _: {f"model_state.model.draft_model.{k}": v for k, v in source.items()},
    )
    monkeypatch.setattr(convert_to_hf, "_load_tokenized_prompts", lambda *_: prompts)

    output_dir = tmp_path / "output"
    convert_to_hf._convert_fsdp_to_hf(
        str(config_path),
        "checkpoint",
        str(output_dir),
        export_for_vllm=export_for_vllm,
        prune_vocab=True,
        dataset_path="dataset",
        draft_vocab_size=len(kept),
        tokenizer="tokenizer",
        chat_template="template",
    )
    exported = load_file(str(output_dir / "model.safetensors"))

    # Serving engines map draft row i to target token i + d2t[i].
    assert exported["d2t"].dtype == torch.int64
    assert torch.equal(torch.arange(len(kept)) + exported["d2t"], kept)
    assert exported["t2d"].dtype == torch.bool
    assert exported["t2d"].shape == (_VOCAB_SIZE,)
    assert torch.equal(exported["t2d"].nonzero().squeeze(1), kept)
    assert torch.equal(exported["lm_head.weight"], source["lm_head.weight"][kept])

    unpruned = convert_to_hf._remap_weight_keys(source)
    assert set(exported) == set(unpruned) | {"d2t", "t2d"}
    for key in set(unpruned) - {"lm_head.weight"}:
        assert torch.equal(exported[key], unpruned[key]), key

    expected_config = {
        **draft_config,
        "draft_vocab_size": len(kept),
        "torch_dtype": "float32",
        "_torchspec_version": convert_to_hf._get_torchspec_version(),
    }
    if export_for_vllm and draft_config["model_type"] == "kimi_k2":
        # vLLM numbers kimi_k2 layers from one.
        expected_config["eagle_config"] = {"eagle_aux_hidden_state_layer_ids": [3, 31, 59]}
    assert json.loads((output_dir / "config.json").read_text()) == expected_config


_MOE = {
    **_LLAMA,
    "architectures": ["LlamaForCausalLMEagle4"],
    "enable_moe": True,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 8,
    "n_shared_experts": 1,
}
_LATENT_MOE = {
    **_MOE,
    "moe_architecture": "nemotron_latent_relu2",
    "hidden_act": "relu2",
    "moe_latent_size": 12,
    "moe_shared_expert_intermediate_size": 24,
}


@pytest.mark.parametrize("draft_config", [_MOE, _LATENT_MOE], ids=["swiglu", "latent"])
def test_moe_export(tmp_path: Path, draft_config):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(draft_config))
    config = AutoDraftModelConfig.from_file(str(config_path))
    model = AutoEagle3DraftModel.from_config(config).to(torch.bfloat16)
    mlp = model.midlayer.mlp
    with torch.no_grad():
        for weight in mlp.experts.parameters():
            weight.normal_()
        mlp.gate.e_score_correction_bias.normal_()
    state = {f"draft_model.{k}": v for k, v in model.state_dict().items()}

    def export(name):
        dcp.save({"model_state": {"model": state}}, checkpoint_id=tmp_path / name, no_dist=True)
        output_dir = tmp_path / f"{name}_hf"
        convert_to_hf._convert_fsdp_to_hf(str(config_path), str(tmp_path / name), str(output_dir))
        return load_file(output_dir / "model.safetensors")

    exported = export("checkpoint")
    prefix = "layers.0.mlp."
    experts = {k: v for k, v in exported.items() if k.startswith(f"{prefix}experts.")}
    if draft_config is _MOE:
        expected = {f"{prefix}experts.{name}": w for name, w in mlp.experts.named_parameters()}
    else:  # one key per expert
        expected = {
            f"{prefix}experts.{i}.{name}.weight": w[i]
            for name, w in mlp.experts.named_parameters()
            for i in range(4)
        }
    expected[f"{prefix}gate.weight"] = mlp.gate.weight
    expected[f"{prefix}gate.e_score_correction_bias"] = mlp.gate.e_score_correction_bias
    assert set(experts) == {key for key in expected if ".experts." in key}
    for key, value in expected.items():
        assert exported[key].dtype == value.dtype and torch.equal(exported[key], value), key

    state.pop(next(key for key in state if ".mlp.experts." in key))
    with pytest.raises(RuntimeError, match=r"missing=\['midlayer.mlp.experts."):
        export("incomplete")


def _pre_pruned_checkpoint(tmp_path, draft_config, kept):
    """Save a draft with a pruned head the way training does, and return it with its paths."""
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({**draft_config, "draft_vocab_size": 4}))
    config = AutoDraftModelConfig.from_file(str(config_path))
    model = AutoEagle3DraftModel.from_config(config).to(torch.bfloat16)
    if kept is not None:
        t2d = torch.zeros(_VOCAB_SIZE, dtype=torch.bool)
        t2d[kept] = True
        model.set_vocab_buffers(kept - torch.arange(len(kept)), t2d)
    state = {f"draft_model.{k}": v for k, v in model.state_dict().items()}
    checkpoint = tmp_path / "checkpoint"
    dcp.save({"model_state": {"model": state}}, checkpoint_id=str(checkpoint), no_dist=True)
    return model, str(config_path), str(checkpoint)


@pytest.mark.parametrize("draft_config", [_LLAMA, _KIMI_K2], ids=["llama", "kimi_k2"])
def test_draft_pruned_during_training_is_exported_as_it_is(tmp_path: Path, draft_config):
    kept = torch.tensor([5, 9, 20, 31])
    model, config_path, checkpoint = _pre_pruned_checkpoint(tmp_path, draft_config, kept)
    output_dir = tmp_path / "output"
    convert_to_hf._convert_fsdp_to_hf(
        config_path, checkpoint, str(output_dir), export_for_vllm=True
    )

    exported = load_file(str(output_dir / "model.safetensors"))
    expected = convert_to_hf._remap_weight_keys(model.state_dict())
    assert set(exported) == set(expected)
    for key, value in expected.items():
        assert exported[key].dtype == value.dtype and torch.equal(exported[key], value), key
    # Serving engines map draft row i to target token i + d2t[i].
    assert torch.equal(torch.arange(4) + exported["d2t"], kept)
    assert exported["lm_head.weight"].shape[0] == 4

    config = json.loads((output_dir / "config.json").read_text())
    assert (config["draft_vocab_size"], config["torch_dtype"]) == (4, "bfloat16")


def test_pruned_head_without_a_mapping_is_refused(tmp_path: Path):
    _, config_path, checkpoint = _pre_pruned_checkpoint(tmp_path, _LLAMA, kept=None)
    output_dir = tmp_path / "output"
    with pytest.raises(ValueError, match="no valid d2t/t2d mapping"):
        convert_to_hf._convert_fsdp_to_hf(config_path, checkpoint, str(output_dir))
    assert not output_dir.exists()


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"draft_vocab_size": 4}, "already pruned during training"),
        ({"efficient_lm_head_config": {"type": "weighted_low_rank"}}, "needs the full-vocab"),
    ],
    ids=["pruned", "efficient"],
)
def test_head_that_cannot_be_pruned_is_refused_early(tmp_path: Path, monkeypatch, change, error):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({**_LLAMA, **change}))
    monkeypatch.setattr(convert_to_hf, "_load_fsdp_state_dict", None)  # refused before the load
    with pytest.raises(ValueError, match=error):
        convert_to_hf._convert_fsdp_to_hf(
            str(config_path), "checkpoint", str(tmp_path / "output"), prune_vocab=True
        )


def test_generated_config_stays_out_of_the_checkpoint(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "torchspec.config.utils.generate_draft_model_config", lambda **_: dict(_LLAMA)
    )
    path = convert_to_hf._resolve_config_path(str(tmp_path), None, "target")
    assert json.loads(Path(path).read_text()) == _LLAMA
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda s: s.pop("fc.weight"), r"missing=\['fc.weight'\]"),
        (lambda s: s.pop("d2t"), r"missing=\['d2t'\]"),
        (lambda s: s.pop("embed_tokens.weight"), "Pass --target-model-path"),
        (lambda s: s.update(other=torch.ones(1)), r"unexpected=\['other'\]"),
    ],
    ids=["weight", "mapping", "embedding", "unexpected"],
)
def test_checkpoint_must_match_the_config(tmp_path: Path, monkeypatch, change, error):
    model, config_path, _ = _pre_pruned_checkpoint(tmp_path, _LLAMA, torch.tensor([5, 9, 20, 31]))
    state = model.state_dict()
    change(state)
    monkeypatch.setattr(
        convert_to_hf,
        "_load_fsdp_state_dict",
        lambda _: {f"model_state.model.draft_model.{k}": v for k, v in state.items()},
    )
    with pytest.raises(RuntimeError, match=error):
        convert_to_hf._convert_fsdp_to_hf(config_path, "checkpoint", str(tmp_path / "output"))


def _dflash_checkpoint(tmp_path, monkeypatch):
    config = DFlashConfig(
        architectures=["DFlashDraftModel"],
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=_VOCAB_SIZE,
        num_target_layers=1,
        target_hidden_size=16,
        target_num_hidden_layers=4,
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict()))
    state = DFlashDraftModel(config).state_dict()
    monkeypatch.setattr(
        convert_to_hf,
        "_load_fsdp_state_dict",
        lambda _: {f"model_state.model.draft_model.{k}": v for k, v in state.items()},
    )
    return str(config_path)


def test_dflash_export_loads_in_transformers(tmp_path: Path, monkeypatch):
    config_path = _dflash_checkpoint(tmp_path, monkeypatch)
    output_dir = tmp_path / "output"
    convert_to_hf._convert_fsdp_to_hf(config_path, "checkpoint", str(output_dir))
    assert AutoConfig.from_pretrained(output_dir).model_type == "qwen3"


@pytest.mark.parametrize(
    ("architecture", "extra"),
    [
        ("DFlashDraftModel", {}),
        ("DFlash2DraftModel", {"block_size": 4, "selector_rank": 4}),
        ("Qwen3DSparkModel", {"markov_rank": 4}),
        ("K3DSparkModel", {"markov_rank": 4}),
    ],
)
def test_block_draft_with_moe_is_not_exported(tmp_path: Path, monkeypatch, architecture, extra):
    config = {**_MOE, "architectures": [architecture], "mask_token_id": 1, **extra}
    config.pop("model_type")
    config_path, output_dir = tmp_path / "config.json", tmp_path / "output"
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(convert_to_hf, "_load_fsdp_state_dict", None)  # refused before the load
    with pytest.raises(ValueError, match="No inference engine loads"):
        convert_to_hf._convert_fsdp_to_hf(str(config_path), "checkpoint", str(output_dir))
    assert not output_dir.exists()


def test_pruning_refuses_a_draft_without_a_head(tmp_path: Path, monkeypatch):
    config_path = _dflash_checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(convert_to_hf, "_load_fsdp_state_dict", None)  # refused before the load
    output_dir = tmp_path / "output"
    with pytest.raises(ValueError, match="no lm_head of its own"):
        convert_to_hf._convert_fsdp_to_hf(
            config_path,
            "checkpoint",
            str(output_dir),
            prune_vocab=True,
            dataset_path="dataset",
            draft_vocab_size=4,
            tokenizer="tokenizer",
            chat_template="template",
        )
    assert not output_dir.exists()
