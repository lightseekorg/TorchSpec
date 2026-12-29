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

"""SMG rendering/encoding with TorchSpec-owned supervision.

The first integration accepts complete text conversations with explicit
assistant/end delimiters. Unsupported encodings and ambiguous boundaries are
errors, not a reason to silently fall back to a different tokenizer.
"""

import hashlib
import importlib.metadata
import json
import os
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

from huggingface_hub import snapshot_download
from packaging.version import Version

from torchspec.data.template import TEMPLATE_REGISTRY

# Qualified release of SMG's Python tokenizer (`smg` on PyPI). Token IDs can
# change between releases, so the installed version is part of every cache key.
SMG_MIN_VERSION = "1.18.0"

# Default routing is deliberately bounded to the supported text profiles.
# Additional templates can still be requested explicitly with backend="smg".
SMG_DEFAULT_TEMPLATES = frozenset({"llama3", "qwen", "qwen3-thinking"})


def effective_renderer(args):
    """Select a renderer for the requested backend and training mode.

    Args:
        args: Namespace with optional rendering_backend, renderer,
            target_model_path, chat_template, defer_tokenization and
            train_with_decode attributes. K3 detection
            also reads model_type from a local checkpoint's config.json.

    Returns:
        "smg" or "smg-kimi-k3" for supported SMG routes, "kimi-k3" for the
        legacy K3 route, an explicit custom renderer name, or None for the
        legacy template parser. For non-K3 models, auto routing preserves
        unsupported modes and templates on the legacy path. Both built-in K3
        renderers require complete, unformatted conversations; selecting
        huggingface does not enable deferred/decode or preformatted/prefix modes.
        Explicit custom renderers retain their own mode contracts.

    Raises:
        ValueError: The backend is unknown, forced SMG would override a custom
            renderer, or a forced SMG route is incompatible with the requested
            training mode. Legacy renderers validate modes at their entry points.
    """
    backend = getattr(args, "rendering_backend", "auto")
    renderer = getattr(args, "renderer", None)
    if backend not in ("auto", "huggingface", "smg"):
        raise ValueError("dataset.rendering_backend must be 'auto', 'huggingface' or 'smg'")
    # Preserve explicit custom renderers, including on K3 model paths.
    if renderer not in (None, "smg", "kimi-k3", "smg-kimi-k3"):
        if backend == "smg":
            raise ValueError(f"SMG cannot override explicit dataset.renderer={renderer!r}")
        return renderer
    model_path = str(getattr(args, "target_model_path", ""))
    is_k3 = renderer in ("kimi-k3", "smg-kimi-k3") or "kimi-k3" in model_path.lower().replace(
        "_", "-"
    )
    config = Path(model_path) / "config.json"
    if config.is_file():
        model_type = json.loads(config.read_text()).get("model_type", "")
        is_k3 |= "kimi-k3" in model_type.lower().replace("_", "-")
    legacy_renderer = "kimi-k3" if is_k3 else None
    # This also allows switching an already-resolved namespace back to legacy.
    if backend == "huggingface":
        return legacy_renderer
    incompatible = getattr(args, "defer_tokenization", False) or getattr(
        args, "train_with_decode", False
    )
    if backend == "auto":
        if incompatible:
            return legacy_renderer
        if (
            not is_k3
            and renderer != "smg"
            and getattr(args, "chat_template", None) not in SMG_DEFAULT_TEMPLATES
        ):
            return legacy_renderer
    if incompatible:
        if is_k3:
            raise ValueError(
                "K3 rendering requires complete, unformatted conversations under every backend, "
                "including huggingface. Set defer_tokenization=false and train_with_decode=false; "
                "for public preprocessing, set is_preformatted=false and add_generation_prompt=false. "
                "The built-in template parser has no K3 XTML template or mask policy."
            )
        raise ValueError(
            "SMG rendering requires defer_tokenization=false and train_with_decode=false; "
            "set dataset.rendering_backend=huggingface for the legacy path"
        )
    return "smg-kimi-k3" if is_k3 else "smg"


def _installed_smg_version():
    return importlib.metadata.version("smg")


try:
    # For cache keys only; smg_version() enforces the requirement.
    INSTALLED_SMG_VERSION = _installed_smg_version()
except importlib.metadata.PackageNotFoundError:
    INSTALLED_SMG_VERSION = "missing"


def smg_version():
    """Return the installed SMG version, or raise if it is missing or unqualified.

    Raises:
        ImportError: SMG is not installed or is older than SMG_MIN_VERSION.
    """
    try:
        version = _installed_smg_version()
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version is None or Version(version) < Version(SMG_MIN_VERSION):
        found = "is not installed" if version is None else f"{version} is installed"
        raise ImportError(
            f"SMG rendering needs smg>={SMG_MIN_VERSION}, but smg {found}; reinstall TorchSpec "
            "(see docs/smg-tokenization.md), or set dataset.rendering_backend=huggingface to use "
            "the legacy tokenizer"
        )
    return version


def prepare_checkpoint(source, revision=None):
    """Resolve once before multiprocessing, and fingerprint actual tokenizer assets.

    Args:
        source: Local checkpoint directory or Hugging Face repository ID.
        revision: Optional repository revision used when downloading artifacts.

    Returns:
        A (resolved_path, digest) tuple containing the absolute local checkpoint
        directory and a SHA-256 fingerprint of the SMG version, adapter cache
        version, and tokenizer asset paths and contents.

    Raises:
        ImportError: SMG is missing or older than SMG_MIN_VERSION.
    """
    version = smg_version()

    root = Path(source)
    if not root.is_dir():
        root = Path(
            snapshot_download(
                source,
                revision=revision,
                allow_patterns=[
                    "*.json",
                    "*.jinja",
                    "*.model",
                    "*.tiktoken",
                    "*.py",
                    "merges.txt",
                    "vocab.txt",
                ],
            )
        )
    digest = hashlib.sha256(f"smg={version};adapter={SmgRenderer.CACHE_VERSION}".encode())
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts) or not path.is_file():
            continue
        if path.suffix not in (
            ".json",
            ".jinja",
            ".model",
            ".tiktoken",
            ".py",
        ) and path.name not in ("merges.txt", "vocab.txt"):
            continue
        digest.update(str(relative).encode())
        digest.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return str(root.resolve()), digest.hexdigest()


_UTC_ZONES = ("UTC", "UTC0", "Etc/UTC")


def normalize_tool_calls(messages):
    """Give tool calls and results the fields SMG's request schema requires, in place.

    SMG refuses a call without a string ``id`` and ``type``, the flat
    ``{name, arguments}`` form, and a tool result without a string
    ``tool_call_id``. HF templates read a missing field as undefined. An empty
    string prints the same way under the usual ``if`` guards, so fill that in.
    ``None`` counts as missing: Arrow and Parquet rows store absent fields as null.
    """
    for message in messages:
        if message.get("role") == "tool" and message.get("tool_call_id") is None:
            message["tool_call_id"] = ""
        calls = message.get("tool_calls") or []
        for index, call in enumerate(calls):
            if not isinstance(call, dict):
                continue
            if call.get("function") is None and "name" in call:
                function = {k: call.pop(k) for k in ("name", "arguments") if k in call}
                call.pop("function", None)
                call = calls[index] = {"function": function, **call}
            if call.get("id") is None:
                call["id"] = ""
            if call.get("type") is None:
                call["type"] = "function"
    return messages


def render_epoch(render_instant):
    """Return the ``SOURCE_DATE_EPOCH`` SMG needs to render at an instant.

    Args:
        render_instant: RFC3339 instant in UTC at a whole second, or None.

    Returns:
        The instant as Unix seconds in a string, or None without an instant.

    Raises:
        ValueError: The instant is not RFC3339, not UTC or not a whole
            second, or TZ names a zone other than UTC.
    """
    if render_instant is None:
        return None
    try:
        instant = datetime.fromisoformat(render_instant)
    except ValueError as exc:
        raise ValueError(f"smg_render_instant must be RFC3339, got {render_instant!r}") from exc
    if instant.utcoffset() != timedelta(0):
        raise ValueError(
            "smg_render_instant must be in UTC (Z or +00:00): SMG writes template dates in UTC"
        )
    if instant.microsecond:
        raise ValueError("smg_render_instant must be a whole second")
    zone = os.environ.get("TZ", "UTC")
    if zone not in _UTC_ZONES:
        raise ValueError(f"smg_render_instant needs TZ=UTC, but TZ={zone!r}")
    return str(int(instant.timestamp()))


def check_render_clock(source, render_instant):
    """Check a checkpoint's template clock before any worker loads it.

    Call this in the parent: a ``multiprocessing.Pool`` restarts workers whose
    initializer raises, so an error there never reaches the caller.

    Args:
        source: Local checkpoint directory.
        render_instant: RFC3339 UTC instant, or None.

    Raises:
        ValueError: A template reads the clock and no instant is pinned, or the
            instant or TZ is invalid (see ``render_epoch``).
    """
    root = Path(source)
    templates = [root / "tokenizer_config.json", *root.rglob("*.jinja")]
    if render_instant is None and any(
        p.is_file() and "strftime_now" in p.read_text() for p in templates
    ):
        raise ValueError(
            "Clock-dependent SMG templates require dataset.smg_render_instant (RFC3339, UTC)"
        )
    render_epoch(render_instant)


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


class SmgRenderer:
    """Render complete text conversations with SMG's Python tokenizer.

    Assistant supervision is derived from template delimiter spans and aligned
    token offsets. Ambiguous delimiters, native segmented encodings and dropped
    supervised reasoning raise errors rather than selecting another backend.
    """

    # v4: SMG's Python tokenizer renders through the gateway's request path,
    # which writes tool definitions in the OpenAI schema's field order.
    # v5: tool calls are normalized to SMG's schema, and decoded arguments are scanned.
    CACHE_VERSION = "text-spans-v5-smg-python"

    def __init__(
        self,
        source,
        chat_template_name,
        *,
        template_kwargs=None,
        include_end_token=True,
        render_instant=None,
    ):
        # Imported here so the legacy backend never loads SMG's Rust runtime.
        from torchspec.data.renderers.smg_tokenizer import SmgTokenizer  # noqa: PLC0415

        self.template = TEMPLATE_REGISTRY.get(chat_template_name)
        self.header = self.template.assistant_header
        self.end = self.template.end_of_turn_token
        if not self.header or not self.end:
            raise ValueError(
                "SMG supervision needs a chat_template with assistant_header and end_of_turn_token"
            )
        check_render_clock(source, render_instant)
        self.tokenizer = SmgTokenizer(source, render_instant=render_instant)
        # The registry's text profiles describe SMG's generic chat rendering. A
        # Hub id can select another provider profile (glm, minimax, kimi).
        if self.tokenizer.provider_profile != "generic":
            raise ValueError(
                f"SMG renders {source} under its {self.tokenizer.provider_profile!r} provider "
                f"profile, but the {chat_template_name!r} template needs the generic one; set "
                "dataset.rendering_backend=huggingface for this checkpoint"
            )
        self.template_kwargs = dict(template_kwargs or {})
        self.include_end_token = include_end_token
        self.render_instant = render_instant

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
        """Render and tokenize a complete conversation with an assistant loss mask.

        Args:
            messages: Message dictionaries with system, developer, user,
                assistant or tool roles and string or null content. Reasoning
                fields and tool calls are passed to SMG; inputs are copied.
            tools: Optional tool definitions passed to the chat template.
            max_seq_length: Positive integer limiting both returned sequences.
            last_turn_only: Supervise only the final assistant span, selected
                before right truncation, even if truncation removes that span.
            generation_config: Optional dictionary whose chat_template_kwargs
                and explicit thinking/reasoning settings override the renderer's
                template kwargs for this row.
            return_formatted_text: Append the same render's full, untruncated text
                as a third result; it is metadata, never a source for re-encoding.

        Returns:
            An (input_ids, loss_mask) tuple of equally sized lists, right-truncated
            to max_seq_length. The binary mask covers selected assistant spans
            and, when configured, their end markers. Tokens crossing a span
            boundary are excluded when offsets are available.

        Raises:
            ValueError: The length, roles, content, generation settings or tool
                JSON are invalid; payloads forge delimiters; output is segmented;
                assistant spans are unclosed, cross roles or have the wrong count;
                tool calls or supervised reasoning are dropped; or token offsets
                or offset-free encoding boundaries cannot be aligned safely.
        """
        if (
            not isinstance(max_seq_length, int)
            or isinstance(max_seq_length, bool)
            or max_seq_length <= 0
        ):
            raise ValueError("max_seq_length must be a positive integer")
        messages = normalize_tool_calls(deepcopy(messages))
        for message in messages:
            if message.get("role") not in ("system", "developer", "user", "assistant", "tool"):
                raise ValueError(f"Unsupported role: {message.get('role')!r}")
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                    raise ValueError("Each tool call needs a function object with a name")
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                raise ValueError(
                    "SMG training currently accepts text-only string content; for multimodal training "
                    "set dataset.rendering_backend=huggingface"
                )
        # Delimiter searching is only safe when payloads cannot forge those
        # delimiters. Fail instead of training user/tool text as assistant text.
        delimiters = {self.header.rstrip("\n"), self.end.rstrip("\n")}
        if self.template.user_header:
            delimiters.add(self.template.user_header.rstrip("\n"))
        payloads = [messages, tools]
        for message in messages:
            for call in message.get("tool_calls") or []:
                arguments = call["function"].get("arguments")
                if isinstance(arguments, str):
                    # SMG decodes argument text before templates print it, so an
                    # escape such as \u003c must not hide a delimiter.
                    try:
                        payloads.append(json.loads(arguments))
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            "Tool arguments must contain valid JSON for this SMG renderer"
                        ) from exc
        for text in _strings(payloads):
            if any(delimiter in text for delimiter in delimiters):
                raise ValueError(
                    "Literal chat delimiters in message/tool content make SMG supervision ambiguous"
                )
        if self.template.system_prompt and not any(m["role"] == "system" for m in messages):
            messages.insert(0, {"role": "system", "content": self.template.system_prompt})
        kwargs = {"preserve_thinking": True, **self.template_kwargs}
        if self.template.enable_thinking:
            kwargs.setdefault("enable_thinking", True)
        if generation_config is not None:
            if not isinstance(generation_config, dict):
                raise ValueError("generation_config must be a dictionary")
            row_kwargs = generation_config.get("chat_template_kwargs", {})
            if not isinstance(row_kwargs, dict):
                raise ValueError("generation_config.chat_template_kwargs must be a dictionary")
            kwargs.update(row_kwargs)
            for key in (
                "thinking",
                "enable_thinking",
                "thinking_effort",
                "reasoning_effort",
                "preserve_thinking",
            ):
                if key in generation_config:
                    kwargs[key] = generation_config[key]
        rendered = self.tokenizer.render(messages, tools=tools, template_kwargs=kwargs)
        text, ids = rendered["text"], rendered["input_ids"]
        if rendered["segmentwise"]:
            raise ValueError(
                "SMG native segment encoding needs training span annotations; use the existing renderer for this model"
            )
        expected = sum(message["role"] == "assistant" for message in messages)
        spans = []
        cursor = 0
        while (start := text.find(self.header, cursor)) >= 0:
            body = start + len(self.header)
            end = text.find(self.end, body)
            if end < 0:
                raise ValueError(
                    "SMG output has an unclosed assistant turn; check dataset.chat_template"
                )
            for delimiter in (self.header, self.template.user_header):
                if delimiter and text.find(delimiter, body, end) >= 0:
                    raise ValueError("SMG assistant span crosses a role boundary")
            # Registry delimiters sometimes include a formatting newline
            # (Qwen), sometimes only the marker (Llama 3). End-token loss has
            # one meaning across profiles: supervise the marker itself, not
            # the newline separating it from the next role.
            spans.append(
                (body, end + len(self.end.rstrip("\n")) if self.include_end_token else end)
            )
            cursor = end + len(self.end)
        if len(spans) != expected:
            raise ValueError(
                f"SMG rendered {len(spans)} assistant spans for {expected} assistant messages; check dataset.chat_template"
            )
        assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]

        def preserves_field(message_index, fields=(), call_index=None):
            # Ordinary content may repeat a tool name or reasoning text. Verify
            # provenance with a unique marker in a COPY, keeping call/result IDs
            # and the conversation structure intact. Train on the original IDs.
            marker = "torchspec_metadata_probe"
            while marker in text:
                marker += "_"
            probe = deepcopy(messages)
            for field in fields:
                if probe[message_index].get(field):
                    probe[message_index][field] = marker
            if call_index is not None:
                call = probe[message_index]["tool_calls"][call_index]
                call["function"]["name"] = marker
            probe_text = self.tokenizer.render(probe, tools=tools, template_kwargs=kwargs)["text"]
            turns = probe_text.split(self.header)
            if len(turns) != expected + 1:
                raise ValueError("SMG metadata probe changed assistant turn boundaries")
            body = turns[assistant_indices.index(message_index) + 1].split(self.end, 1)[0]
            return marker in body

        for index, (a, b) in zip(assistant_indices, spans):
            for call_index, call in enumerate(messages[index].get("tool_calls") or []):
                name = call["function"].get("name")
                if (name and name not in text[a:b]) or not preserves_field(
                    index, call_index=call_index
                ):
                    raise ValueError("SMG template dropped a tool call from the conversation")
        selected = list(zip(assistant_indices, spans))
        if last_turn_only:
            selected = selected[-1:]
        reasoning_fields = ("reasoning_content", "reasoning", "thinking", "thinking_content")
        for index, (a, b) in selected:
            body = text[a:b]
            reasoning_values = [
                value.strip()
                for key in reasoning_fields
                if isinstance(value := messages[index].get(key), str) and value.strip()
            ]
            if reasoning_values and (
                any(value not in body for value in reasoning_values)
                or not preserves_field(index, fields=reasoning_fields)
            ):
                raise ValueError(
                    "SMG template dropped supervised reasoning; use compatible template options or last-turn-only loss"
                )
        if last_turn_only:
            spans = spans[-1:]
        mask = [0] * len(ids)
        offsets = rendered["offsets"]
        if offsets is not None:
            if len(offsets) != len(ids):
                raise ValueError("SMG offsets do not align with input_ids")
            byte_spans = [(len(text[:a].encode()), len(text[:b].encode())) for a, b in spans]
            # A boundary-straddling token is conservatively unsupervised.
            # Prefix re-encoding would incorrectly assume BPE compositionality.
            region = 0
            for i, (a, b) in enumerate(offsets):
                while region < len(byte_spans) and a >= byte_spans[region][1]:
                    region += 1
                if region < len(byte_spans):
                    lo, hi = byte_spans[region]
                    mask[i] = int(a < b and lo <= a and b <= hi)
        else:
            # A flat tiktoken path has no offsets. Only accept exact prefix
            # boundaries; never assume encode(prefix) is a prefix of encode(all).
            for a, b in spans:
                left, right = (self.tokenizer.encode(text[:p]) for p in (a, b))
                if ids[: len(left)] != left or ids[: len(right)] != right:
                    raise ValueError(
                        "SMG tokenizer has no offsets and BPE crosses a supervision boundary"
                    )
                mask[len(left) : len(right)] = [1] * (len(right) - len(left))
        output = (ids[:max_seq_length], mask[:max_seq_length])
        return (*output, text) if return_formatted_text else output
