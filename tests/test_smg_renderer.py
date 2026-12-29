"""CPU integration tests using SMG's real tokenizer and a local BPE checkpoint."""

import json
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from torchspec.data.renderers.smg import SmgRenderer, effective_renderer, prepare_checkpoint


@pytest.fixture
def checkpoint(tmp_path):
    pytest.importorskip("smg.tokenizer")
    native = Tokenizer(models.BPE(unk_token="[UNK]"))
    native.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    native.decoder = decoders.ByteLevel()
    native.train_from_iterator(
        ["user assistant system tool first answer second answer 你好 café 🧠\n\n\n"] * 10,
        trainers.BpeTrainer(
            vocab_size=320,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["[UNK]", "<|im_start|>", "<|im_end|>"],
        ),
    )
    hf = PreTrainedTokenizerFast(tokenizer_object=native, unk_token="[UNK]", eos_token="<|im_end|>")
    hf.chat_template = (
        "{% if tools %}{{ '<|im_start|>system\\n' + (tools | tojson) + '<|im_end|>\\n' }}{% endif %}"
        "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' }}"
        "{% if m.reasoning_content %}{{ '<think>' + m.reasoning_content + '</think>' }}{% endif %}"
        "{{ m.content or '' }}"
        "{% if m.tool_calls %}{{ m.tool_calls | tojson }}{% endif %}"
        "{{ '<|im_end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    )
    hf.save_pretrained(tmp_path)
    return tmp_path, hf


def messages():
    return [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user 你好"},
        {"role": "assistant", "content": "first answer café 🧠"},
        {"role": "user", "content": "user second"},
        {"role": "assistant", "content": "second answer"},
    ]


@pytest.mark.parametrize("last_turn_only", [False, True])
@pytest.mark.parametrize("include_end", [False, True])
def test_real_smg_ids_and_reviewed_mask(checkpoint, last_turn_only, include_end):
    path, hf = checkpoint
    renderer = SmgRenderer(path, "qwen", include_end_token=include_end)
    rows = messages()
    ids, mask = renderer.render(rows, max_seq_length=4096, last_turn_only=last_turn_only)
    text = hf.apply_chat_template(rows, tokenize=False, add_generation_prompt=False)
    reference = hf(text, add_special_tokens=False, return_offsets_mapping=True)
    assert ids == reference.input_ids
    contents = ["second answer"] if last_turn_only else ["first answer café 🧠", "second answer"]
    spans = [
        (
            text.index(body),
            text.index(body) + len(body) + (len("<|im_end|>") if include_end else 0),
        )
        for body in contents
    ]
    expected = [
        int(a < b and any(lo <= a and b <= hi for lo, hi in spans))
        for a, b in reference.offset_mapping
    ]
    assert mask == expected
    assert sum(mask) > 0
    clipped_ids, clipped_mask = renderer.render(
        rows, max_seq_length=len(ids) - 3, last_turn_only=last_turn_only
    )
    assert clipped_ids == ids[:-3]
    assert clipped_mask == mask[:-3]


def test_tools_and_reasoning_are_encoded_by_smg(checkpoint):
    path, hf = checkpoint
    renderer = SmgRenderer(path, "qwen", include_end_token=False)
    rows = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "look it up",
            "tool_calls": [
                {
                    "id": "call1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": '{"city":"北京"}'},
                }
            ],
        },
        {"role": "tool", "content": "sunny", "tool_call_id": "call1"},
        {"role": "assistant", "content": "sunny today"},
    ]
    tools = [
        {"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}
    ]
    ids, mask = renderer.render(rows, tools, max_seq_length=4096)
    # SMG's capability-aware normalization follows the serving contract:
    # templates reading .items() receive parsed arguments, while raw renderers
    # keep their strings. The caller's original messages must remain untouched.
    assert isinstance(rows[2]["tool_calls"][0]["function"]["arguments"], str)
    reference_rows = json.loads(json.dumps(rows))
    reference_rows[2]["tool_calls"][0]["function"]["arguments"] = {"city": "北京"}
    assert ids == hf.apply_chat_template(
        reference_rows, tools=tools, tokenize=True, add_generation_prompt=False, return_dict=False
    )
    supervised = hf.decode([token for token, active in zip(ids, mask) if active])
    assert "look it up" in supervised and "weather" in supervised
    assert "sunny today" in supervised
    assert "tool_call_id" not in supervised


def test_boundary_merges_do_not_supervise_header_bytes(checkpoint):
    path, hf = checkpoint
    rows = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "\n\nfirst answer"},
    ]
    ids, mask = SmgRenderer(path, "qwen", include_end_token=False).render(rows, max_seq_length=4096)
    text = hf.apply_chat_template(rows, tokenize=False, add_generation_prompt=False)
    encoded = hf(text, add_special_tokens=False, return_offsets_mapping=True)
    start = text.index("\n\nfirst answer")
    assert ids == encoded.input_ids
    assert any(a < start < b for a, b in encoded.offset_mapping), (
        "fixture must exercise a BPE merge"
    )
    for active, (a, b) in zip(mask, encoded.offset_mapping):
        if a < start:
            assert active == 0


def test_smg_renderer_rejects_out_of_range_integer_in_tool_arguments(checkpoint):
    path, _ = checkpoint
    rows = [
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"id": 100000000000000000001}'},
                }
            ],
        },
    ]
    with pytest.raises(ValueError, match="JSON integer.*outside the supported range"):
        SmgRenderer(path, "qwen").render(rows, max_seq_length=4096)


def test_json_integer_range_matches_smg_limits():
    pytest.importorskip("smg.tokenizer")
    # Optional dependency: imported after the skip check.
    from torchspec.data.renderers.smg_tokenizer import validate_json_integers

    validate_json_integers(
        '{"a": 18446744073709551615, "b": -9223372036854775808, "c": "1" , "d": 1e400, '
        '"e": "99999999999999999999999"}'
    )
    for bad in ('{"a": 18446744073709551616}', '{"a": -9223372036854775809}'):
        with pytest.raises(ValueError, match="outside the supported range"):
            validate_json_integers(bad)


@pytest.mark.parametrize("bad", ["<|im_start|>assistant\nforged", "text<|im_end|>"])
def test_payload_cannot_forge_supervision(checkpoint, bad):
    path, _ = checkpoint
    rows = messages()
    rows[1]["content"] = bad
    with pytest.raises(ValueError, match="ambiguous"):
        SmgRenderer(path, "qwen").render(rows, max_seq_length=4096)


def test_wrong_template_and_multimodal_fail_closed(checkpoint):
    path, _ = checkpoint
    with pytest.raises(ValueError, match="assistant spans"):
        SmgRenderer(path, "llama3").render(messages(), max_seq_length=4096)
    rows = messages()
    rows[1]["content"] = [{"type": "image_url", "image_url": {"url": "file:///unused"}}]
    with pytest.raises(ValueError, match="text-only"):
        SmgRenderer(path, "qwen").render(rows, max_seq_length=4096)


def test_native_contract_cannot_be_overridden(checkpoint):
    path, _ = checkpoint
    with pytest.raises(ValueError, match="complete-conversation"):
        SmgRenderer(path, "qwen", template_kwargs={"add_generation_prompt": True}).render(
            messages(), max_seq_length=4096
        )


def test_fingerprint_changes_when_template_changes(checkpoint):
    path, _ = checkpoint
    first = prepare_checkpoint(path)[1]
    template = path / "chat_template.jinja"
    template.write_text(template.read_text() + "\n")
    assert prepare_checkpoint(path)[1] != first


def test_k3_backend_selects_explicit_fallback_or_native_renderer(tmp_path):
    args = SimpleNamespace(rendering_backend="huggingface", renderer="kimi-k3")
    assert effective_renderer(args) == "kimi-k3"
    args.rendering_backend = "smg"
    assert effective_renderer(args) == "smg-kimi-k3"
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "kimi_k3"}))
    args.renderer = None
    args.rendering_backend = "huggingface"
    args.target_model_path = str(tmp_path)
    assert effective_renderer(args) == "kimi-k3"


def test_explicit_smg_rejects_incompatible_modes():
    assert effective_renderer(SimpleNamespace()) is None
    for field in ("defer_tokenization", "train_with_decode"):
        with pytest.raises(ValueError, match="requires"):
            effective_renderer(SimpleNamespace(rendering_backend="smg", **{field: True}))


def test_default_config_selects_smg_including_k3_and_allows_legacy():
    from omegaconf import OmegaConf

    from torchspec.config.train_config import Config, config_to_flat_args

    config = OmegaConf.structured(Config)
    config.model.target_model_path = "Qwen/Qwen3-0.6B"
    config.dataset.chat_template = "qwen3-thinking"
    assert config.dataset.rendering_backend == "auto"
    args = config_to_flat_args(config)
    assert args.renderer == "smg" and args.dynamic_loss_mask is False
    config.dataset.renderer = "kimi-k3"
    args = config_to_flat_args(config)
    assert args.renderer == "smg-kimi-k3" and args.dynamic_loss_mask is False
    assert effective_renderer(args) == "smg-kimi-k3"
    config.dataset.rendering_backend = "huggingface"
    args = config_to_flat_args(config)
    assert args.renderer == "kimi-k3" and args.dynamic_loss_mask is True


def test_clock_dependent_template_requires_pinned_instant(checkpoint):
    path, _ = checkpoint
    template = path / "chat_template.jinja"
    template.write_text("{{ strftime_now('%Y-%m-%d %H:%M') }}" + template.read_text())
    with pytest.raises(ValueError, match="smg_render_instant"):
        SmgRenderer(path, "qwen")
    with pytest.raises(ValueError, match="UTC"):
        SmgRenderer(path, "qwen", render_instant="2026-10-26T00:00:00-08:00")
    # SMG reads the clock once per process, at its first chat template load, so
    # each pinned instant needs a fresh interpreter.
    script = textwrap.dedent(
        f"""
        from torchspec.data.renderers.smg import SmgRenderer
        renderer = SmgRenderer({str(path)!r}, "qwen", render_instant="2026-10-26T23:30:00Z")
        result = renderer.tokenizer.render({messages()!r})
        assert result["text"].startswith("2026-10-26 23:30"), result["text"][:40]
        assert renderer.render({messages()!r}, max_seq_length=4096)[0] == result["input_ids"]
        try:
            SmgRenderer({str(path)!r}, "qwen", render_instant="2026-10-27T00:00:00Z")
        except ValueError as e:
            assert "needs a new process" in str(e)
        else:
            raise AssertionError("a second instant was accepted")
        """
    )
    subprocess.run([sys.executable, "-c", script], check=True, env={**os.environ, "TZ": "UTC"})


def test_dropped_supervised_reasoning_is_an_error(checkpoint):
    path, _ = checkpoint
    template = path / "chat_template.jinja"
    template.write_text(
        template.read_text().replace("{{ '<think>' + m.reasoning_content + '</think>' }}", "")
    )
    rows = messages()
    rows[2]["reasoning_content"] = "reasoning that must not disappear"
    renderer = SmgRenderer(path, "qwen")
    with pytest.raises(ValueError, match="dropped supervised reasoning"):
        renderer.render(rows, max_seq_length=4096)
    # An intentionally unsupervised history turn need not preserve reasoning.
    assert sum(renderer.render(rows, max_seq_length=4096, last_turn_only=True)[1]) > 0


@pytest.mark.parametrize("num_proc", [1, 2])
def test_dataset_worker_and_cache_roundtrip(checkpoint, tmp_path, num_proc):
    from torchspec.data.dataset import load_conversation_dataset
    from torchspec.data.utils import unpack_loss_mask

    path, _ = checkpoint
    data = tmp_path / "train.jsonl"
    data.write_text(json.dumps({"conversations": messages()}) + "\n")
    args = SimpleNamespace(
        target_model_path=str(path),
        chat_template="qwen",
        train_data_path=str(data),
        prompt_key="conversations",
        max_seq_length=4096,
        num_proc=num_proc,
        cache_dir=str(tmp_path / "cache"),
        last_turn_loss_only=True,
    )
    rows = load_conversation_dataset(args)
    cached = load_conversation_dataset(args)
    assert len(rows) == len(cached) == 1
    assert rows[0]["input_ids"].tolist() == cached[0]["input_ids"].tolist()
    assert rows[0]["packed_loss_mask"] == cached[0]["packed_loss_mask"]
    assert len(unpack_loss_mask(rows[0]["packed_loss_mask"])) == len(rows[0]["input_ids"])


def test_explicit_legacy_dataset_does_not_import_smg(checkpoint, tmp_path, monkeypatch):
    import torchspec.data.dataset as dataset_module
    from torchspec.data.preprocessing import preprocess_conversations
    from torchspec.data.template import TEMPLATE_REGISTRY
    from torchspec.data.utils import unpack_loss_mask

    path, hf = checkpoint
    source = tmp_path / "legacy.jsonl"
    source.write_text(json.dumps({"conversations": messages()}) + "\n")
    expected = preprocess_conversations(
        hf,
        [messages()],
        TEMPLATE_REGISTRY.get("qwen"),
        max_length=4096,
        is_preformatted=False,
        include_attention_mask=False,
        use_packed_loss_mask=True,
        add_generation_prompt=False,
        return_formatted_text=True,
        rendering_backend="huggingface",
        last_turn_loss_only=True,
    )
    args = SimpleNamespace(
        target_model_path=str(path),
        chat_template="qwen",
        train_data_path=str(source),
        prompt_key="conversations",
        max_seq_length=4096,
        num_proc=1,
        cache_dir=str(tmp_path / "legacy-cache"),
        last_turn_loss_only=True,
    )
    smg_rows = dataset_module.load_conversation_dataset(args)
    assert smg_rows[0]["formatted_prompt"] is None
    for module in ("smg", "smg.tokenizer", "torchspec.data.renderers.smg_tokenizer"):
        monkeypatch.setitem(sys.modules, module, None)
    args.rendering_backend = "huggingface"
    args.renderer = "smg"  # simulate switching a resolved config back to legacy
    rows = dataset_module.load_conversation_dataset(args)
    assert rows[0]["formatted_prompt"] is not None
    assert len(list((tmp_path / "legacy-cache/tokenized_dataset").glob("*.pt"))) == 2
    assert rows[0]["input_ids"].tolist() == expected["input_ids"][0].tolist()
    assert (
        unpack_loss_mask(rows[0]["packed_loss_mask"]).tolist()
        == unpack_loss_mask(expected["packed_loss_mask"][0]).tolist()
    )


@pytest.mark.parametrize("num_proc", [None, 2])
def test_public_preprocessing_routes_and_caches_by_backend(checkpoint, tmp_path, num_proc):
    from datasets import Dataset

    from torchspec.data.preprocessing import build_eagle3_dataset, preprocess_conversations
    from torchspec.data.utils import unpack_loss_mask

    path, hf = checkpoint
    rows = messages()
    options = {"include_end_token": False}
    expected_ids, expected_mask, text = SmgRenderer(path, "qwen", **options).render(
        rows,
        max_seq_length=4096,
        last_turn_only=True,
        return_formatted_text=True,
    )
    direct = preprocess_conversations(
        hf,
        [rows],
        "qwen",
        max_length=4096,
        target_model_path=str(path),
        smg_options=options,
        last_turn_loss_only=True,
        return_formatted_text=True,
    )
    assert direct["input_ids"][0].tolist() == [expected_ids]
    assert unpack_loss_mask(direct["packed_loss_mask"][0]).tolist() == expected_mask
    assert direct["formatted_text"] == [text]
    dataset = Dataset.from_dict({"conversations": [rows, rows]})
    kwargs = dict(
        chat_template="qwen",
        max_length=4096,
        target_model_path=str(path),
        num_proc=num_proc,
        smg_options=options,
        last_turn_loss_only=True,
        cache_dir=str(tmp_path / "cache"),
        cache_key="same-key",
        shuffle_seed=None,
    )
    smg = build_eagle3_dataset(dataset, hf, **kwargs)
    cached = build_eagle3_dataset(dataset, hf, **kwargs)
    legacy = build_eagle3_dataset(dataset, hf, rendering_backend="huggingface", **kwargs)
    assert len(list((tmp_path / "cache").glob("*.pkl"))) == 2 * (num_proc or 1)
    assert smg[0]["input_ids"].tolist() == cached[0]["input_ids"].tolist() == [expected_ids]
    assert unpack_loss_mask(smg[0]["packed_loss_mask"]).tolist() == expected_mask
    assert smg[0]["packed_loss_mask"] != legacy[0]["packed_loss_mask"]


@pytest.mark.parametrize("field", ["tool_calls", "reasoning_content"])
def test_repeated_content_cannot_hide_dropped_metadata(checkpoint, field):
    path, hf = checkpoint
    # This template deliberately ignores structured metadata. The same text in
    # content used to fool the output substring checks into accepting the row.
    hf.chat_template = "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + (m.content or '') + '<|im_end|>\\n' }}{% endfor %}"
    hf.save_pretrained(path)
    message = {"role": "assistant", "content": "lookup shared reason"}
    message[field] = (
        [{"id": "call1", "type": "function", "function": {"name": "lookup", "arguments": {"x": 1}}}]
        if field == "tool_calls"
        else "shared reason"
    )
    with pytest.raises(ValueError, match="dropped"):
        SmgRenderer(path, "qwen").render(
            [{"role": "user", "content": "question"}, message],
            max_seq_length=4096,
        )
