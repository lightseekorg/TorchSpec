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

"""Complete-conversation rendering through SMG's Python tokenizer.

``smg.tokenizer.Tokenizer`` renders a ``/v1/chat/completions`` request as the
SMG gateway does and returns the IDs it would feed the model. This module adds
what training needs on top: a complete conversation with no generation header,
rewrites reported by SMG treated as errors, JSON integers outside SMG's range
rejected instead of rounded, and per-token byte offsets for delimiter masking.
"""

import copy
import json
import os
import re
from pathlib import Path

from smg.tokenizer import Tokenizer
from tokenizers import Tokenizer as OffsetTokenizer

from torchspec.data.renderers.smg import render_epoch

# Strings stay opaque so digits in keys, text and raw tool arguments are skipped.
_JSON_TOKENS = re.compile(r'"(?:[^"\\]|\\.)*"|-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?')
_HUB_SNAPSHOT = re.compile(r"/models--[^/]+--[^/]+/snapshots/[^/]+")
# SMG picks a provider profile from substrings of the model id (kimi, glm,
# minimax, ...). A local directory renders under this fixed id instead of its
# name, so renaming a checkpoint cannot change its tokens.
LOCAL_MODEL_ID = "local/checkpoint"
# Request fields this module sets itself; template kwargs may not replace them.
_REQUEST_FIELDS = frozenset(
    {"add_generation_prompt", "continue_final_message", "messages", "tools"}
)

# llm-tokenizer reads SOURCE_DATE_EPOCH once, when the process loads its first
# chat template. Remember what that load saw so a later renderer cannot ask for
# another instant and silently receive the first one.
_loaded_epoch = None
_loaded = False


def validate_json_integers(text):
    """Reject JSON integer literals that SMG would parse as floats.

    Args:
        text: JSON text of a chat request.

    Raises:
        ValueError: An integer literal lies outside [-2^63, 2^64 - 1].
    """
    for token in _JSON_TOKENS.finditer(text):
        literal = token.group()
        if literal.startswith('"') or any(c in literal for c in ".eE"):
            continue
        value = int(literal)
        if not -(2**63) <= value <= 2**64 - 1:
            raise ValueError(
                f"JSON integer at byte {len(text[: token.start()].encode())} is outside the "
                "supported range [-2^63, 2^64 - 1]"
            )


def _pin_clock(render_instant):
    """Set the template clock for this process before SMG loads a chat template."""
    global _loaded, _loaded_epoch
    # Validates the instant and TZ on every call, before the environment changes.
    epoch = render_epoch(render_instant)
    if not _loaded:
        if epoch is not None:
            os.environ.setdefault("TZ", "UTC")
            os.environ["SOURCE_DATE_EPOCH"] = epoch
        _loaded, _loaded_epoch = True, os.environ.get("SOURCE_DATE_EPOCH")
    elif epoch is not None and epoch != _loaded_epoch:
        # Also after a failed first load: SMG may already have read the clock.
        raise ValueError(
            f"this process already started loading a chat template with "
            f"SOURCE_DATE_EPOCH={_loaded_epoch}; smg_render_instant={render_instant!r} "
            "needs a new process"
        )


class SmgTokenizer:
    """A checkpoint's tokenizer, rendering and encoding as SMG serving does.

    Attributes:
        inner: The ``smg.tokenizer.Tokenizer`` doing the work.
        provider_profile: SMG's provider profile for the model id, such as
            ``"kimi"`` or ``"generic"``.
    """

    def __init__(self, source, *, model=None, render_instant=None):
        """Load a local checkpoint directory.

        Args:
            source: Local checkpoint directory.
            model: Model id the chat requests render under, which selects
                SMG's provider profile. Defaults to the Hub id of a Hugging
                Face cache snapshot, else ``LOCAL_MODEL_ID``.
            render_instant: Optional RFC3339 UTC instant for templates that
                call ``strftime_now``. It applies to the whole process.

        Raises:
            ValueError: The render instant is invalid or conflicts with one
                this process already uses.
        """
        _pin_clock(render_instant)
        # Resolve first, so a link to a Hub cache snapshot still gets its Hub id.
        path = Path(source).resolve()
        if model is None and not _HUB_SNAPSHOT.search(path.as_posix()):
            # SMG derives the id itself only for Hub cache snapshots.
            model = LOCAL_MODEL_ID
        self.inner = Tokenizer(str(path), model=model)
        self.provider_profile = self.inner.provider_profile
        self._offsets_path = path / "tokenizer.json"
        # Loaded on the first render encoded from text; segmented renderers
        # such as K3 never need it.
        self._offsets = None

    @property
    def fingerprint(self):
        """SMG's digest of its build, the model id and the loaded tokenizer files."""
        return self.inner.fingerprint

    def encode(self, text, *, add_special_tokens=False):
        """Return token IDs for text, optionally adding the encoder's special tokens."""
        return self.inner.encode(text, add_special_tokens=add_special_tokens)

    def token_to_id(self, token):
        """Return the vocabulary ID for a token, or None if it is unknown."""
        return self.inner.token_to_id(token)

    def render(self, messages, *, tools=None, template_kwargs=None):
        """Render a complete conversation with exact token IDs and encoding metadata.

        Tool-call arguments that are not strings are sent as JSON text, as a
        client sends them; SMG parses them for templates that take objects.

        Args:
            messages: Message dictionaries in conversation order. SMG's
                request schema requires tool calls in ``{"id", "type",
                "function"}`` form; a flat ``{"name", "arguments"}`` call is
                wrapped, a missing ``type`` becomes ``"function"`` and a missing
                ``id`` becomes ``""``, which templates print as HF prints a
                missing one.
            tools: Optional list of tool definitions.
            template_kwargs: Optional template variables, sent as the request's
                ``chat_template_kwargs``.

        Returns:
            A dictionary with text (the rendered string), input_ids (SMG's
            IDs), offsets (per-token UTF-8 byte ranges, or None) and segmentwise
            (whether a native renderer encoded segment by segment; its IDs are
            not an encode of the text and never get offsets).

        Raises:
            ValueError: SMG refuses or rewrites the request, a JSON integer is
                out of range, the renderer wrote a generation header, or the
                offset tokenizer disagrees with SMG's IDs.
        """
        for key in _REQUEST_FIELDS.intersection(template_kwargs or {}):
            raise ValueError(f"{key} cannot override the complete-conversation contract")
        messages = copy.deepcopy(messages)
        for message in messages:
            calls = message.get("tool_calls") or []
            for index, call in enumerate(calls):
                if isinstance(call, dict) and "function" not in call and "name" in call:
                    call = calls[index] = {
                        "function": {k: call.pop(k) for k in ("name", "arguments") if k in call},
                        **call,
                    }
                if isinstance(call, dict):
                    call.setdefault("id", "")
                    call.setdefault("type", "function")
                function = call.get("function", call)
                if "arguments" in function and not isinstance(function["arguments"], str):
                    function["arguments"] = json.dumps(
                        function["arguments"], ensure_ascii=False, allow_nan=False
                    )
                if isinstance(function.get("arguments"), str):
                    # SMG parses argument text too; the request scan skips strings.
                    validate_json_integers(function["arguments"])
        request = {"messages": messages, "add_generation_prompt": False}
        if tools is not None:
            request["tools"] = tools
        if template_kwargs:
            request["chat_template_kwargs"] = template_kwargs
        text = json.dumps(request, ensure_ascii=False, allow_nan=False)
        validate_json_integers(text)
        rendered = self.inner.render_chat(text)
        if rendered["warnings"]:
            raise ValueError(f"SMG rewrote the request while rendering it: {rendered['warnings']}")
        if rendered["generation_prompt"] or rendered["continued_final_message"]:
            raise ValueError("renderer did not honor complete-conversation mode")
        text, ids = rendered["text"], rendered["token_ids"]
        segmentwise = not rendered["from_text"]
        offsets = None
        if not segmentwise and self._offsets is None and self._offsets_path.is_file():
            self._offsets = OffsetTokenizer.from_file(str(self._offsets_path))
        if not segmentwise and self._offsets is not None:
            aligned = self._offsets.encode(text, add_special_tokens=False)
            if aligned.ids != ids:
                raise ValueError("SMG encoder and offset pipeline disagree on token IDs")
            # Python `tokenizers` reports character offsets; masking works in bytes.
            prefix = [0]
            for char in text:
                prefix.append(prefix[-1] + len(char.encode()))
            offsets = [(prefix[a], prefix[b]) for a, b in aligned.offsets]
        return {"text": text, "input_ids": ids, "offsets": offsets, "segmentwise": segmentwise}
