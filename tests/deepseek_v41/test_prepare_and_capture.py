# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""The example's data preparation and capture settings."""

import importlib.util
import json
from pathlib import Path

import pytest
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from torchspec.config.preflight import resolve_draft_model_config, validate_and_configure_dflash
from torchspec.config.train_config import config_to_flat_args, load_config
from torchspec.models.deepseek_v41 import DeepseekV41DSparkConfig

EXAMPLE = Path(__file__).parents[2] / "examples" / "deepseek-v41-dspark"


def load_prepare_data():
    path = EXAMPLE / "prepare_data.py"
    spec = importlib.util.spec_from_file_location("v41_prepare_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Like the template of the model: reasoning is kept only after the last user message.
TEMPLATE = (
    "{%- set last = messages | map(attribute='role') | list -%}"
    "{%- set ns = namespace(user=-1) -%}"
    "{%- for r in last -%}{%- if r == 'user' -%}{%- set ns.user = loop.index0 -%}{%- endif -%}"
    "{%- endfor -%}"
    "{%- for m in messages -%}"
    "{%- set think = thinking_mode == 'thinking' and loop.index0 >= ns.user -%}"
    "{%- if m.role == 'user' -%}<U>{{ m.content }}"
    "{%- if add_generation_prompt or not loop.last -%}<A>{{ '<T>' if think else '</T>' }}"
    "{%- endif -%}"
    "{%- else -%}{%- if think -%}{{ m.reasoning_content }}</T>{%- endif -%}{{ m.content }}<E>"
    "{%- endif -%}{%- endfor -%}"
)


@pytest.fixture
def tokenizer():
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    special = ["<U>", "<A>", "<T>", "</T>", "<E>"]
    vocab = {token: i for i, token in enumerate([*alphabet, *special])}
    core = Tokenizer(models.WordLevel(vocab, unk_token="a"))
    core.pre_tokenizer = pre_tokenizers.Split(Regex("[a-z]"), "isolated")
    fast = PreTrainedTokenizerFast(
        tokenizer_object=core, additional_special_tokens=special, clean_up_tokenization_spaces=False
    )
    fast.chat_template = TEMPLATE
    return fast


CHAT = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "yes", "reasoning_content": "rr"},
    {"role": "user", "content": "ok"},
    {"role": "assistant", "content": "no", "reasoning_content": "ss"},
]


@pytest.mark.parametrize(
    "mode, text, trained",
    [
        ("chat", "<U>hi<A></T>yes<E><U>ok<A></T>no<E>", "yes<E>no<E>"),
        # The model wrote "yes" after its reasoning, which the prompt of the last turn lacks.
        ("thinking", "<U>hi<A></T>yes<E><U>ok<A><T>ss</T>no<E>", "ss</T>no<E>"),
    ],
)
def test_render_marks_what_the_model_generated(tokenizer, mode, text, trained):
    ids, mask = load_prepare_data().render(tokenizer, CHAT, thinking_mode=mode)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    assert "".join(tokens) == text
    assert "".join(t for t, keep in zip(tokens, mask, strict=True) if keep) == trained


def test_a_bad_row_leaves_the_previous_output(tokenizer, tmp_path, monkeypatch):
    prepare, output = load_prepare_data(), tmp_path / "tokens.jsonl"
    source = tmp_path / "tokens.jsonl.partial"  # Not the name of a staging file.
    arguments = ["prepare_data.py", "--snapshot=x", f"--input={source}", f"--output={output}"]
    monkeypatch.setattr("sys.argv", arguments)
    monkeypatch.setattr(prepare.AutoTokenizer, "from_pretrained", lambda _: tokenizer)
    good = json.dumps({"messages": CHAT}) + "\n"
    source.write_text(good * 2)
    prepare.main()
    written = output.read_text()
    assert len(written.splitlines()) == 2
    source.write_text(good + "{}\n")
    with pytest.raises(KeyError):
        prepare.main()
    assert output.read_text() == written
    assert set(tmp_path.iterdir()) == {source, output}
    monkeypatch.setattr("sys.argv", [*arguments[:-1], f"--output={source}"])
    with pytest.raises(SystemExit):
        prepare.main()
    assert source.read_text() == good + "{}\n"


def test_the_capture_saves_what_the_draft_takes(tmp_path):
    draft = DeepseekV41DSparkConfig()
    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"num_hidden_layers": draft.target_num_layers}})
    )
    overrides = [
        f"model.target_model_path={tmp_path}",
        f"model.draft_model_config={EXAMPLE / 'draft.json'}",
        "dataset.train_data_path=train.jsonl",
        "dataset.eval_data_path=eval.jsonl",
    ]
    args = config_to_flat_args(load_config(str(EXAMPLE / "config.yaml"), cli_args=overrides))
    validate_and_configure_dflash(args, resolve_draft_model_config(args))
    assert args.inference_engine_type == "vllm"
    assert args.aux_hidden_states_layers == [layer - 1 for layer in draft.target_layer_ids]
    assert args.store_last_hidden_states and args.last_hidden_states_prenorm
