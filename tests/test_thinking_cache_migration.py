"""Upgrade tests for cached thinking decisions and Kimi rendering."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from torchspec.controller import eval as eval_utils
from torchspec.data.dataset import load_conversation_dataset
from torchspec.data.parse import create_parser, has_unbalanced_thinking_tags
from torchspec.data.template import TEMPLATE_REGISTRY
from torchspec.data.utils import pack_loss_mask, serialize_packed_loss_mask, unpack_loss_mask


@pytest.fixture
def local_tokenizer(tmp_path):
    tokens = ["[PAD]", "[UNK]", *sorted(pre_tokenizers.ByteLevel.alphabet())]
    vocab = {token: index for index, token in enumerate(tokens)}
    native = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
    native.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    native.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=native, pad_token="[PAD]", unk_token="[UNK]"
    )
    tokenizer.chat_template = (
        "{% for message in messages %}{{ '<|im_start|>' + message.role + '\\n' "
        "+ message.content + '<|im_end|>\\n' }}{% endfor %}"
    )
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    return tokenizer


@pytest.mark.parametrize(
    ("template", "last_turn_loss_only", "old_parser_key"),
    [("qwen", "auto", ""), ("kimi-k25-vlm", False, "-kimi-k25-parser=v2")],
)
def test_dataset_rebuilds_base_cache(
    tmp_path, local_tokenizer, template, last_turn_loss_only, old_parser_key
):
    first_answer = "First answer."
    final_answer = "Literal tag: <think></think> done."
    messages = [
        {"role": "user", "content": "First question."},
        {"role": "assistant", "content": first_answer},
        {"role": "user", "content": "Second question."},
        {"role": "assistant", "content": final_answer},
    ]
    source = tmp_path / "data.jsonl"
    source.write_text(json.dumps({"conversations": messages}) + "\n")
    args = SimpleNamespace(
        target_model_path=str(tmp_path / "tokenizer"),
        train_data_path=str(source),
        prompt_key="conversations",
        chat_template=template,
        rendering_backend="huggingface",
        last_turn_loss_only=last_turn_loss_only,
        max_seq_length=1024,
        num_proc=1,
        cache_dir=str(tmp_path / "cold"),
    )
    [cold] = load_conversation_dataset(args)

    parser = create_parser(local_tokenizer, TEMPLATE_REGISTRY.get(template))
    stale_prompt = cold["formatted_prompt"]
    if template == "kimi-k25-vlm":
        stale_prompt = stale_prompt.replace(
            "<think></think>" + final_answer, "<think>" + final_answer
        )
    stale_ids, stale_mask = parser.parse(
        stale_prompt, args.max_seq_length, preformatted=True, last_turn_only=template == "qwen"
    )
    stale = {
        **cold,
        "input_ids": stale_ids.unsqueeze(0),
        "packed_loss_mask": serialize_packed_loss_mask(pack_loss_mask(stale_mask)),
        "formatted_prompt": stale_prompt,
    }
    if template == "qwen":
        stale["metadata"] = {"has_thinking": True}
        assert first_answer not in local_tokenizer.decode(stale_ids[stale_mask.bool()].tolist())

    args.cache_dir = str(tmp_path / "warm")
    cache_dir = Path(args.cache_dir) / "tokenized_dataset"
    cache_dir.mkdir(parents=True)
    stat = source.stat()
    # Use the base cache recipe without deriving it from the code under test.
    old_key = hashlib.md5(
        (
            f"{source.name}-{source}-{stat.st_size}-{stat.st_mtime}-{args.target_model_path}"
            f"-1024-template={template}-renderer=None-renderer-version=None"
            f"-ltlo={last_turn_loss_only}-defer=False-decode=False-mlt=0{old_parser_key}"
        ).encode()
    ).hexdigest()
    torch.save([stale], cache_dir / f"{old_key}.pt")

    [rebuilt] = load_conversation_dataset(args)

    assert len(list(cache_dir.glob("*.pt"))) == 2
    assert rebuilt["formatted_prompt"] == cold["formatted_prompt"]
    assert torch.equal(rebuilt["input_ids"], cold["input_ids"])
    assert rebuilt["packed_loss_mask"] == cold["packed_loss_mask"]
    assert rebuilt["metadata"] == cold["metadata"]
    if template == "qwen":
        mask = unpack_loss_mask(rebuilt["packed_loss_mask"]).bool()
        supervised = local_tokenizer.decode(rebuilt["input_ids"][0, mask].tolist())
        assert supervised == f"{first_answer}<|im_end|>\n{final_answer}<|im_end|>\n"
        assert rebuilt["metadata"]["has_thinking"] is False
    else:
        assert not has_unbalanced_thinking_tags(rebuilt["formatted_prompt"])
        assert f"<think></think>{final_answer}" in rebuilt["formatted_prompt"]


@pytest.mark.parametrize(
    ("template", "last_turn_loss_only", "old_policy"),
    [("qwen", "auto", ""), ("kimi-k25-vlm", False, "|kimi-k25-parser=v2")],
)
def test_online_eval_regenerates_base_cache(tmp_path, template, last_turn_loss_only, old_policy):
    args = SimpleNamespace(
        eval_interval=1,
        dp_size=1,
        inference_batch_size=1,
        checkpoint_dir=None,
        cache_dir=str(tmp_path),
        eval_data_path="eval.jsonl",
        target_model_path="model",
        max_seq_length=1024,
        chat_template=template,
        rendering_backend="huggingface",
        last_turn_loss_only=last_turn_loss_only,
    )
    old_key = hashlib.md5(f"eval.jsonl|model|1024|null{old_policy}".encode()).hexdigest()[:12]
    old_cache = tmp_path / "eval_cache" / old_key
    old_cache.mkdir(parents=True)
    torch.save([{"loss_mask": torch.tensor([0, 1])}], old_cache / "eval_rank_0.pt")

    def load_cache(cache_dir):
        path = Path(cache_dir) / "eval_rank_0.pt"
        return [len(torch.load(path, weights_only=True))] if path.is_file() else [0]

    train_group = mock.Mock()
    train_group.load_eval_cache.side_effect = load_cache
    controller = mock.Mock()
    controller.try_dispatch_eval_batch.remote.return_value = True

    with mock.patch("torchspec.controller.eval.ray.get", side_effect=lambda ref: ref):
        state = eval_utils.setup_eval(controller, train_group, args, eval_dataset_size=1)
        assert not state.eval_cache_loaded
        assert Path(state.eval_cache_path) != old_cache
        eval_utils.generate_eval_cache(controller, train_group, state)

    controller.submit_eval_chunk.remote.assert_called_once_with(0, 1)
    train_group.cache_eval_samples.assert_called_once_with(1)
    train_group.async_save_eval_cache.assert_called_once_with(state.eval_cache_path)
