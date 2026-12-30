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

"""SMG's segmented K3 encoding with checkpoint-default generation settings."""

from torchspec.data.renderers.kimi_k3 import K3Renderer


class _K3Tokenizer:
    """Adapt SMG's native segmented encoding to the K3 checkpoint interface.

    Attributes:
        native: SMG tokenizer used for rendering and encoding.
        special_tokens: K3 message-boundary token strings mapped to their IDs.
    """

    # SMG selects its Kimi provider profile, which owns K3 rendering, by model id.
    MODEL_ID = "moonshotai/Kimi-K3"

    def __init__(self, source):
        # Imported here so the legacy backend never loads SMG's Rust runtime.
        from torchspec.data.renderers.smg_tokenizer import SmgTokenizer  # noqa: PLC0415

        self.native = SmgTokenizer(source, model=self.MODEL_ID)
        if self.native.provider_profile != "kimi":
            raise ValueError(
                f"SMG rendered {self.MODEL_ID} under the {self.native.provider_profile!r} "
                "profile; K3 needs SMG's kimi profile"
            )
        self.special_tokens = {
            token: self.native.token_to_id(token)
            for token in ("<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>")
        }

    def apply_chat_template(self, messages, *, tools=None, thinking=True, **kwargs):
        """Return native segmented K3 IDs for a complete text conversation.

        Callers must supply tokenize=True, add_generation_prompt=False,
        preserve_thinking=True, padding=False, truncation=False,
        return_tensors=None and a boolean return_dict, with no extra kwargs except
        thinking_effort. Omitted effort retains SMG's checkpoint default;
        null effort follows SMG's default when thinking is enabled.

        Tool arguments are serialized by SMG, including nested values and floats.
        Returned IDs are neither re-encoded nor truncated here. return_dict=True
        additionally returns native text for callers requesting formatted output.
        """
        template_kwargs = {"thinking": thinking}
        if "thinking_effort" in kwargs:
            effort = kwargs.pop("thinking_effort")
            template_kwargs["thinking_effort"] = effort
        return_dict = kwargs.pop("return_dict", False)
        expected = {
            "tokenize": True,
            "add_generation_prompt": False,
            "preserve_thinking": True,
            "padding": False,
            "truncation": False,
            "return_tensors": None,
        }
        if kwargs != expected or not isinstance(return_dict, bool):
            raise ValueError("SMG K3 requires the complete-conversation training contract")
        for message in messages:
            if message.get("content") is not None and not isinstance(message["content"], str):
                raise ValueError(
                    "SMG K3 training currently accepts text-only string content; "
                    "set dataset.rendering_backend=huggingface for the legacy path"
                )
        result = self.native.render(
            _name_missing_tool_ids(_drop_blank_reasoning(messages)),
            tools=tools,
            template_kwargs=template_kwargs,
        )
        if not result["segmentwise"]:
            raise ValueError("Expected the native segmented K3 renderer")
        return result if return_dict else result["input_ids"]


def _drop_blank_reasoning(messages):
    """Remove whitespace-only reasoning, which the checkpoint encoder never writes.

    The checkpoint renders an assistant turn's ``reasoning_content or reasoning``
    only when it has non-space text, leaving an empty think block otherwise.
    SMG writes such text into the think block, one token more than the checkpoint.
    """
    result = []
    for message in messages:
        if message.get("role") == "assistant":
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if reasoning is not None and not str(reasoning).strip():
                message = {
                    k: v for k, v in message.items() if k not in K3Renderer._REASONING_FIELDS
                }
        result.append(message)
    return result


def _name_missing_tool_ids(messages):
    """Give id-less tool calls and results ids that pair nothing, as the checkpoint does.

    The checkpoint pairs a run of tool results with the calls before it only when
    every result's ``tool_call_id`` names one of those calls. Otherwise it keeps the
    results' order and takes each tool name from its position. SMG requires string
    ids and pairs the same way, so an empty id would pair every result with the
    first call. Placeholders that no other id equals keep the checkpoint's
    positional names. Neither side prints the ids.
    """
    taken = set()
    for message in messages:
        if message.get("tool_call_id") is not None:
            taken.add(str(message["tool_call_id"]))
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict) and call.get("id") is not None:
                taken.add(str(call["id"]))

    def fresh(stem):
        name = stem
        while name in taken:
            name += "_"
        taken.add(name)
        return name

    result = []
    for turn, message in enumerate(messages):
        if message.get("role") == "tool" and message.get("tool_call_id") is None:
            message = {**message, "tool_call_id": fresh(f"torchspec-unpaired-result-{turn}")}
        calls = message.get("tool_calls") or []
        if any(isinstance(c, dict) and c.get("id") is None for c in calls):
            message = {
                **message,
                "tool_calls": [
                    {**c, "id": fresh(f"torchspec-unnamed-call-{turn}-{index}")}
                    if isinstance(c, dict) and c.get("id") is None
                    else c
                    for index, c in enumerate(calls)
                ],
            }
        result.append(message)
    return result


class SmgK3Renderer(K3Renderer):
    """Render Kimi-K3 text using SMG's native segmented encoding.

    Construct with a local checkpoint source path. The parent renderer supplies
    assistant-mask construction, end-of-message exclusion and last-turn selection.
    IDs and masks are truncated together after native rendering.
    """

    # Reuse the established thinking validation, token-ID matcher, EOM policy,
    # last-turn selection. SMG owns tool-argument serialization.
    # v5: SMG's Python tokenizer writes nested tool-call argument values as the
    # checkpoint's encoder does ({"a": 1}), where the earlier binding wrote {"a":1};
    # whitespace-only reasoning is left out, as the checkpoint leaves it out.
    # v6: tool calls and results without ids get placeholder ids that pair
    # nothing, so results keep their positional tool names as in the checkpoint.
    CACHE_VERSION = "smg-k3-native-v6-" + K3Renderer.CACHE_VERSION

    def __init__(self, source):
        super().__init__(_K3Tokenizer(source))

    @classmethod
    def _resolve_generation_config(cls, generation_config):
        # SMG treats missing/null effort as its default max. Keep the shared
        # validation for invalid effort names and contradictory row metadata.
        if isinstance(generation_config, dict):
            generation_config = dict(generation_config)
            generation_config.setdefault("thinking", True)
            if generation_config["thinking"] and generation_config.get("thinking_effort") is None:
                generation_config["thinking_effort"] = "max"
        return super()._resolve_generation_config(generation_config)

    def render(
        self,
        messages,
        tools=None,
        *,
        max_seq_length,
        last_turn_only=False,
        generation_config=None,
        return_formatted_text=False,
    ):
        """Render a complete K3 conversation and mask its native segmented IDs.

        Args:
            messages: Message dictionaries with string or null content, including
                optional reasoning fields and tool calls, passed to SMG.
            tools: Optional tool definitions passed to the renderer.
            max_seq_length: Positive integer limiting both returned sequences.
            last_turn_only: Supervise only the final assistant span, selected
                before right truncation, even if truncation removes that span.
            generation_config: Optional per-row thinking and effort settings.
                Missing or null effort with thinking enabled uses SMG's max default.
            return_formatted_text: Append the same render's full, untruncated text
                as a third result; it is metadata, never a source for re-encoding.

        Returns:
            An (input_ids, loss_mask) tuple of equally sized lists, right-truncated
            to max_seq_length. The binary mask includes selected assistant bodies
            and their outer closing tags, excluding headers and end-of-message
            tokens. With return_formatted_text=True, returns
            (input_ids, loss_mask, formatted_text) instead.

        Raises:
            ValueError: The length, generation settings, or content are invalid;
                thinking is disabled with nonempty assistant reasoning; or SMG
                does not return native segmented encoding.
        """
        if (
            not isinstance(max_seq_length, int)
            or isinstance(max_seq_length, bool)
            or max_seq_length <= 0
        ):
            raise ValueError("max_seq_length must be a positive integer")
        thinking, effort = self._resolve_generation_config(generation_config)
        if not thinking:
            self._validate_disabled_thinking_messages(messages)
        result = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            thinking=thinking,
            thinking_effort=effort,
            tokenize=True,
            add_generation_prompt=False,
            preserve_thinking=True,
            padding=False,
            truncation=False,
            return_tensors=None,
            return_dict=True,
        )
        ids = self._normalize_token_ids(result["input_ids"])
        mask = self.compute_loss_mask(ids, last_turn_only=last_turn_only)
        output = (ids[:max_seq_length], mask[:max_seq_length])
        return (*output, result["text"]) if return_formatted_text else output
