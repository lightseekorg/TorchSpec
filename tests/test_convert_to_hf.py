"""CPU tests for the exports of tools/convert_to_hf.py."""

import json
from pathlib import Path

import pytest
import torch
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
