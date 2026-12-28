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

"""Render conversations with the chat template of the model, and mark the tokens to train on.

Reads JSON lines with ``conversations`` or ``messages``, a list of ``role`` and ``content``. Writes
JSON lines with ``data_id``, ``input_ids`` and ``packed_loss_mask``.
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from torchspec.data.utils import pack_loss_mask, serialize_packed_loss_mask


def render(
    tokenizer, messages: list[dict[str, Any]], **template_options
) -> tuple[list[int], torch.Tensor]:
    """Token ids of a conversation, and a mask of the ones that the model generated.

    An assistant turn counts if the text before it is what the model saw when it answered. With
    thinking, the template drops the reasoning of earlier turns, so those turns do not count.
    """

    def text_of(part, add_generation_prompt=False):
        return tokenizer.apply_chat_template(
            part,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **template_options,
        )

    text = text_of(messages)
    spans = []
    for i, message in enumerate(messages):
        if message["role"] == "assistant" and i > 0:
            prompt = text_of(messages[:i], add_generation_prompt=True)
            answered = text_of(messages[: i + 1])
            if answered.startswith(prompt) and text.startswith(answered):
                spans.append((len(prompt), len(answered)))
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    mask = [
        any(start <= first and last <= stop for start, stop in spans)
        for first, last in encoded["offset_mapping"]
    ]
    return encoded["input_ids"], torch.tensor(mask, dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, help="directory of the released checkpoint")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-tokens", type=int, default=32768, help="skip longer conversations")
    parser.add_argument("--thinking-mode", choices=["chat", "thinking"], default="chat")
    args = parser.parse_args()

    if Path(args.output).exists() and Path(args.output).samefile(args.input):
        parser.error("--output is the same file as --input")
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot)
    written, too_long, without_answer = 0, 0, 0
    # A bad row must not leave a short output behind.
    partial = Path(f"{args.output}.{uuid.uuid4().hex}.partial")
    try:
        with open(args.input, encoding="utf-8") as lines, open(partial, "x") as output:
            for number, line in enumerate(lines):
                row = json.loads(line)
                input_ids, mask = render(
                    tokenizer,
                    row.get("conversations") or row["messages"],
                    thinking_mode=args.thinking_mode,
                )
                if len(input_ids) > args.max_tokens:
                    too_long += 1
                elif not (mask[:-1] & mask[1:]).any():
                    without_answer += 1
                else:
                    packed = serialize_packed_loss_mask(pack_loss_mask(mask))
                    data_id = str(row.get("id", f"{Path(args.input).stem}-{number}"))
                    record = dict(data_id=data_id, input_ids=input_ids, packed_loss_mask=packed)
                    output.write(json.dumps(record) + "\n")
                    written += 1
        partial.replace(args.output)
    finally:
        partial.unlink(missing_ok=True)
    print(
        f"Wrote {written} conversations to {args.output}. Skipped {too_long} with more than "
        f"{args.max_tokens} tokens and {without_answer} without an answer to train on."
    )


if __name__ == "__main__":
    main()
