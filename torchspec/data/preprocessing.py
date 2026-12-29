# coding=utf-8
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in HuggingFace Transformers.
# Portions of this code are adapted from:
#   - https://github.com/EleutherAI/gpt-neox (Apache License 2.0)
#   - https://github.com/huggingface/transformers (Apache License 2.0)
#   - https://github.com/SafeAILab/EAGLE (Apache License 2.0)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import warnings
from collections import Counter
from functools import partial
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple, Union

import numba
import numpy as np
import torch
from datasets import Dataset as HFDataset
from datasets.fingerprint import Hasher
from tqdm import tqdm
from transformers import PreTrainedTokenizer

try:
    from qwen_vl_utils import process_vision_info

    HAS_QWEN_VL_UTILS = True
except ImportError:
    HAS_QWEN_VL_UTILS = False
    process_vision_info = None

from torchspec.data.parse import KimiK25Parser, create_parser
from torchspec.data.renderers.kimi_k3 import K3Renderer
from torchspec.data.renderers.smg import (
    SmgRenderer,
    check_render_clock,
    effective_renderer,
    prepare_checkpoint,
)
from torchspec.data.renderers.smg_k3 import SmgK3Renderer
from torchspec.data.template import TEMPLATE_REGISTRY, ChatTemplate
from torchspec.data.utils import (
    pack_loss_mask,
    serialize_packed_loss_mask,
    unpack_loss_mask,
)
from torchspec.utils.logging import logger
from torchspec.utils.tensor import padding

# define a type called conversation
Conversation = List[Dict[str, Any]]

ROLE_MAPPING = {
    "human": "user",
    "gpt": "assistant",
    "system": "system",
}

_REASONING_FIELDS = ("thinking", "thinking_content", "reasoning_content", "reasoning")


def _normalize_conversation(conversation: Conversation) -> Conversation:
    """
    Normalize conversation format to use role/content keys.
    Handles ShareGPT format (from/value) and converts to standard format (role/content).
    Extended fields such as tool_calls, name, and tool_call_id are preserved.
    """
    if not conversation:
        return conversation

    first_msg = conversation[0]
    if "role" in first_msg and "content" in first_msg:
        return conversation

    if "from" in first_msg and "value" in first_msg:
        normalized = []
        for msg in conversation:
            role = ROLE_MAPPING.get(msg["from"], msg["from"])
            entry = {
                key: value
                for key, value in msg.items()
                if key not in {"from", "value", *_REASONING_FIELDS}
            }
            entry.update(role=role, content=msg["value"])
            for field in _REASONING_FIELDS:
                if msg.get(field):
                    entry["reasoning_content"] = msg[field]
                    break
            normalized.append(entry)
        return normalized

    return conversation


def _prepare_conversation_renderer(
    tokenizer,
    chat_template,
    *,
    rendering_backend,
    is_preformatted,
    add_generation_prompt=False,
    target_model_path=None,
    smg_revision=None,
    smg_options=None,
):
    """Resolve the shared backend policy and a process-local renderer factory."""
    template_name = next(
        (
            name
            for name, template in TEMPLATE_REGISTRY.templates.items()
            if template == chat_template
        ),
        None,
    )
    source = target_model_path or getattr(tokenizer, "name_or_path", "")
    name = effective_renderer(
        SimpleNamespace(
            rendering_backend=rendering_backend,
            chat_template=template_name,
            target_model_path=source,
            defer_tokenization=is_preformatted,
            train_with_decode=add_generation_prompt,
        )
    )
    if name and (is_preformatted or add_generation_prompt):
        raise ValueError("Registered dataset renderers require complete, unformatted conversations")
    options = dict(smg_options or {})
    signature = {"renderer": name, "source": str(source), "options": options}
    if name in ("smg", "smg-kimi-k3"):
        if not source:
            raise ValueError("SMG requires tokenizer.name_or_path or target_model_path")
        source, signature["assets"] = prepare_checkpoint(source, smg_revision)
        if name == "smg-kimi-k3":
            if options.get("template_kwargs") or options.get("render_instant") is not None:
                raise ValueError(
                    "SMG K3 uses per-row generation_config; template overrides are unsupported"
                )
            factory = partial(SmgK3Renderer, source)
            signature["version"] = SmgK3Renderer.CACHE_VERSION
        else:
            if template_name is None:
                raise ValueError("SMG requires a registered chat_template for assistant boundaries")
            check_render_clock(source, options.get("render_instant"))
            factory = partial(SmgRenderer, source, template_name, **options)
            signature["version"] = SmgRenderer.CACHE_VERSION
    elif name == "kimi-k3":
        factory = partial(K3Renderer, tokenizer)
        signature["version"] = K3Renderer.CACHE_VERSION
    else:
        factory = None
        if chat_template is not None and chat_template.parser_type == "kimi-k25":
            signature["version"] = KimiK25Parser.CACHE_VERSION
    return factory, signature


# Copied from https://github.com/SafeAILab/EAGLE/blob/main/eagle/traineagle3/cnets.py
def preprocess_conversations(
    tokenizer: PreTrainedTokenizer,
    conversations: Union[List[Conversation], List[str]],
    chat_template: Union[ChatTemplate, str, None],
    max_length: int = 2048,
    is_preformatted: bool = False,
    include_attention_mask: bool = True,
    use_packed_loss_mask: bool = True,
    add_generation_prompt: bool = False,
    return_formatted_text: bool = False,
    last_turn_loss_only: bool = False,
    min_loss_tokens: int = 0,  # DFlash: skip sequences with too few supervised tokens for anchor sampling
    rendering_backend: str = "auto",
    target_model_path: Optional[str] = None,
    smg_revision: Optional[str] = None,
    smg_options: Optional[dict] = None,
    _renderer=None,
    **kwargs,
) -> Dict[str, List]:
    """
    Preprocess a batch of ShareGPT style conversations or pre-formatted text.

    Args:
        tokenizer: The tokenizer to use for tokenization.
        conversations: A list of conversations (if is_preformatted=False) or
                      a list of pre-formatted text strings (if is_preformatted=True).
        chat_template: The chat template to use for formatting/identifying spans.
        max_length: The maximum length of the tokenized input.
        is_preformatted: Whether the input is already formatted text strings.
        include_attention_mask: Whether to include attention_mask in the output.
                               If False, attention_mask can be generated as ones on the inference side.
        use_packed_loss_mask: If True, store loss_mask as packed string (compact).
                             If False, store as tensor (legacy behavior).
        add_generation_prompt: Whether to append assistant header for generation.
                               Only used when is_preformatted=False.
        return_formatted_text: If True, include full, untruncated rendered text.
        last_turn_loss_only: Whether to supervise only the final assistant turn.
        min_loss_tokens: Minimum supervised tokens required after truncation;
            sequences with no supervised tokens are always skipped.
        rendering_backend: Shared auto/smg/huggingface selection. Auto uses SMG
            for supported complete text conversations; preformatted and generation
            inputs keep their existing paths.
        target_model_path: Checkpoint artifacts for SMG; defaults to tokenizer.name_or_path.
        smg_revision: Optional checkpoint revision, resolved before loading SMG.
        smg_options: Renderer options: template_kwargs, include_end_token, render_instant.

    Returns:
        A dictionary containing:
            - input_ids: List of tokenized input IDs.
            - packed_loss_mask: List of packed loss mask strings (if use_packed_loss_mask=True).
            - loss_mask: List of loss mask tensors (if use_packed_loss_mask=False).
            - attention_mask: List of attention masks (only if include_attention_mask=True).
            - formatted_text: List of formatted text strings (only if return_formatted_text=True).
    """

    if use_packed_loss_mask:
        results = {"input_ids": [], "packed_loss_mask": []}
    else:
        results = {"input_ids": [], "loss_mask": []}
    if include_attention_mask:
        results["attention_mask"] = []
    if return_formatted_text:
        results["formatted_text"] = []

    if isinstance(chat_template, str):
        chat_template = TEMPLATE_REGISTRY.get(chat_template)
    renderer = _renderer
    if renderer is None:
        factory, _ = _prepare_conversation_renderer(
            tokenizer,
            chat_template,
            rendering_backend=rendering_backend,
            is_preformatted=is_preformatted,
            add_generation_prompt=add_generation_prompt,
            target_model_path=target_model_path,
            smg_revision=smg_revision,
            smg_options=smg_options,
        )
        renderer = factory() if factory is not None else None
    if renderer is None and chat_template is None:
        raise ValueError("chat_template is required unless the checkpoint identifies Kimi-K3")
    parser = create_parser(tokenizer, chat_template) if renderer is None else None

    kwargs_list = [{} for _ in range(len(conversations))]
    for key, value_list in kwargs.items():
        for i, value in enumerate(value_list):
            kwargs_list[i][key] = value
    for source, kwargs_item in zip(conversations, kwargs_list):
        if not source:
            continue
        if renderer is not None:
            source = _normalize_conversation(source)
            render_kwargs = dict(
                max_seq_length=max_length,
                last_turn_only=last_turn_loss_only,
                generation_config=kwargs_item.get("generation_config"),
            )
            if isinstance(renderer, (SmgRenderer, SmgK3Renderer)):
                input_ids, loss_mask, formatted = renderer.render(
                    source,
                    kwargs_item.get("tools"),
                    return_formatted_text=True,
                    **render_kwargs,
                )
            else:
                input_ids, loss_mask = renderer.render(
                    source, kwargs_item.get("tools"), **render_kwargs
                )
                formatted = None
                if return_formatted_text:
                    thinking, effort = renderer._resolve_generation_config(
                        kwargs_item.get("generation_config")
                    )
                    effort_kwargs = (
                        {"thinking_effort": effort} if effort is not None or not thinking else {}
                    )
                    formatted = tokenizer.apply_chat_template(
                        source,
                        tools=kwargs_item.get("tools"),
                        tokenize=False,
                        add_generation_prompt=False,
                        preserve_thinking=True,
                        thinking=thinking,
                        **effort_kwargs,
                    )
            input_ids = torch.tensor(input_ids, dtype=torch.long)
            loss_mask = torch.tensor(loss_mask, dtype=torch.long)
        else:
            if is_preformatted:
                formatted = source
            else:
                source = _normalize_conversation(source)
                formatted = parser.format(
                    source, add_generation_prompt=add_generation_prompt, **kwargs_item
                )
            input_ids, loss_mask = parser.parse(
                formatted,
                max_length,
                preformatted=True,
                last_turn_only=last_turn_loss_only,
            )

        # Skip sequences with insufficient supervised tokens. For DFlash, anchor
        # sampling needs enough valid positions; sequences with near-zero loss_mask
        # produce zero gradients and waste training compute.
        if loss_mask.sum() < max(1, min_loss_tokens):
            continue

        results["input_ids"].append(input_ids[None, :])
        if use_packed_loss_mask:
            packed = pack_loss_mask(loss_mask)
            results["packed_loss_mask"].append(serialize_packed_loss_mask(packed))
        else:
            results["loss_mask"].append(loss_mask[None, :])
        if include_attention_mask:
            results["attention_mask"].append(torch.ones_like(loss_mask)[None, :])
        if return_formatted_text:
            results["formatted_text"].append(formatted)
    return results


def build_eagle3_dataset(
    dataset: HFDataset,
    tokenizer: PreTrainedTokenizer,
    chat_template: Optional[str] = None,
    max_length: Optional[int] = 2048,
    shuffle_seed: Optional[int] = 42,
    num_proc: Optional[int] = 8,
    cache_dir: Optional[str] = None,
    cache_key: Optional[str] = None,
    is_preformatted: Optional[bool] = False,
    include_attention_mask: bool = True,
    rendering_backend: str = "auto",
    target_model_path: Optional[str] = None,
    smg_revision: Optional[str] = None,
    smg_options: Optional[dict] = None,
    last_turn_loss_only: bool = False,
    min_loss_tokens: int = 0,
) -> HFDataset:
    """
    Build an Eagle3 dataset using the shared rendering backend policy.

    SMG workers initialize their native renderer once. Explicit caches include
    backend, checkpoint assets, input data and supervision settings in their key.

    Args:
        dataset: HF dataset to process.
        tokenizer: The tokenizer to use for tokenization.
        chat_template: The chat template to use for formatting conversations.
                        This includes the system prompt and user/assistant tokens
                        required to delineate different parts of the conversation
                        for loss mask generation.
        max_length: The maximum length of the tokenized input.
        shuffle_seed: The seed for shuffling the dataset.
        num_proc: The number of processes to use for multiprocessing.
        cache_dir: The directory to use for caching the processed dataset.
        cache_key: The key to use for caching the processed dataset.
        is_preformatted: Whether the dataset contains preformatted text of the conversation
                        (e.g. includes system prompt, user and assistant start and end tokens)
                        and doesn't need to have the chat template applied.
                        Note that the chat_template still needs to be specified to determine
                        the assistant spans for loss mask generation.
                        If True, expects "text" column with ready-to-train text.
                        If False, expects "conversations" column with ShareGPT format.
        include_attention_mask: Whether to include attention_mask in the output.
                               If False, attention_mask can be generated as ones on the inference side.
        rendering_backend: Shared auto/smg/huggingface selection. Auto uses SMG
            for supported complete text conversations; preformatted inputs keep
            their existing path.
        target_model_path: Checkpoint artifacts for SMG; defaults to tokenizer.name_or_path.
        smg_revision: Optional checkpoint revision, resolved before loading SMG.
        smg_options: Renderer options: template_kwargs, include_end_token, render_instant.
        last_turn_loss_only: Whether to supervise only the final assistant turn.
        min_loss_tokens: Minimum supervised tokens required after truncation;
            sequences with no supervised tokens are always skipped.

    Returns:
        The processed HF dataset.
    """
    template = TEMPLATE_REGISTRY.get(chat_template) if chat_template is not None else None

    factory, renderer_signature = _prepare_conversation_renderer(
        tokenizer,
        template,
        rendering_backend=rendering_backend,
        is_preformatted=is_preformatted,
        target_model_path=target_model_path,
        smg_revision=smg_revision,
        smg_options=smg_options,
    )
    if factory is None and template is None:
        raise ValueError("chat_template is required unless the checkpoint identifies Kimi-K3")
    # SMG workers only need resolved checkpoint paths, not a pickled HF tokenizer.
    worker_tokenizer = (
        None if renderer_signature["renderer"] in ("smg", "smg-kimi-k3") else tokenizer
    )
    renderer = None  # Native objects are initialized inside each map worker.

    if shuffle_seed is not None:
        dataset = dataset.shuffle(seed=shuffle_seed)
    original_cols = dataset.column_names

    def preprocess_function(examples):
        nonlocal renderer
        if renderer is None and factory is not None:
            renderer = factory()
        backend_kwargs = dict(
            rendering_backend=rendering_backend,
            target_model_path=target_model_path,
            smg_revision=smg_revision,
            smg_options=smg_options,
            _renderer=renderer,
            last_turn_loss_only=last_turn_loss_only,
            min_loss_tokens=min_loss_tokens,
        )
        if is_preformatted:
            if "text" not in examples:
                raise ValueError(
                    f"Expected 'text' column for is_preformatted=True, but found columns: {list(examples.keys())}"
                )
            processed = preprocess_conversations(
                worker_tokenizer,
                examples["text"],
                template,
                max_length,
                is_preformatted=True,
                include_attention_mask=include_attention_mask,
                **backend_kwargs,
            )
        else:
            if "conversations" not in examples:
                raise ValueError(
                    f"Expected 'conversations' column for is_preformatted=False, but found columns: {list(examples.keys())}"
                )
            conversations = examples.pop("conversations")
            if "id" in examples:
                examples.pop("id")
            processed = preprocess_conversations(
                worker_tokenizer,
                conversations,
                template,
                max_length,
                is_preformatted=False,
                include_attention_mask=include_attention_mask,
                **backend_kwargs,
                **examples,
            )

        return processed

    # Explicit cache names must distinguish backend/assets/policy as well as rows.
    cache_digest = Hasher.hash(
        (
            "conversation-backend-v1",
            dataset._fingerprint,
            worker_tokenizer,
            renderer_signature,
            template.model_dump_json() if template is not None else None,
            max_length,
            is_preformatted,
            include_attention_mask,
            last_turn_loss_only,
            min_loss_tokens,
        )
    )
    load_from_cache_file = False
    cache_file_name = None
    # Process dataset only once
    if cache_dir and cache_key:
        load_from_cache_file = True
        os.makedirs(cache_dir, exist_ok=True)
        cache_file_name = os.path.join(cache_dir, f"{cache_key}-{cache_digest}.pkl")
        print(f"dataset is cached at {cache_file_name}")
    elif cache_dir is None and cache_key is None:
        load_from_cache_file = False
        cache_file_name = None
        print("dataset is not cached")
    else:
        warnings.warn("cache_dir and cache_key must be provided together to make caching work")

    batch_size = 1000
    dataset = dataset.map(
        preprocess_function,
        batched=True,
        num_proc=num_proc,
        batch_size=batch_size,
        remove_columns=original_cols,
        load_from_cache_file=load_from_cache_file,
        cache_file_name=cache_file_name,
    )

    dataset.set_format(type="torch")
    return dataset


# ==============================
# Offline Eagle3 Dataset
# ==============================
# modified from https://github.com/NickL77/BaldEagle/blob/master/train/modules/data/data.py
def list_local_files(path, suffixes=None):
    if suffixes is None:
        suffixes = [".ckpt"]
    datapaths = []
    for root, directories, files in os.walk(path):
        for file in files:
            file_path = os.path.join(root, file)
            datapaths.append(file_path)
    datapaths = [f for f in datapaths if any(f.endswith(s) for s in suffixes)]
    return datapaths


class OfflineEagle3Dataset(torch.utils.data.Dataset):
    def __init__(self, datapath, transform=None, max_len=2048):
        self.datapaths = datapath
        self.transform = transform
        self._epoch = 0
        self.max_len = max_len

    @staticmethod
    def process_data(data, max_len, transform=None):
        new_data = {}
        # Squeeze due to our data generation script adding a batch dimension
        hidden_states = data["aux_hidden_states"].squeeze(0)[:max_len][None, :]
        target = data["hidden_states"].squeeze(0)[:max_len][None, :]

        input_ids = data["input_ids"][:max_len][None, :]
        loss_mask = data["loss_mask"][:max_len][None, :]
        loss_mask[0, -1] = 0

        new_data["attention_mask"] = torch.ones_like(loss_mask, dtype=torch.long)
        new_data["loss_mask"] = loss_mask
        new_data["target"] = padding(target, left=False)
        new_data["hidden_states"] = hidden_states
        new_data["input_ids"] = padding(input_ids, left=False)
        if transform:
            new_data = transform(new_data)
        return new_data

    def __len__(self):
        return len(self.datapaths)

    def _open_file(self, index):
        return torch.load(self.datapaths[index], weights_only=False)

    def __getitem__(self, index):
        try:
            data = self._open_file(index)
        except Exception as e:
            logger.error("Failed to load %s: %s", self.datapaths[index], e)
            data = self._open_file(0)
        return self.process_data(data, self.max_len, self.transform)

    def set_epoch(self, epoch):
        self._epoch = epoch


def build_offline_eagle3_dataset(
    hidden_states_path: str,
    max_len: int = 2048,
) -> torch.utils.data.Dataset:
    return OfflineEagle3Dataset(
        list_local_files(hidden_states_path),
        max_len=max_len,
    )


def _count_token_frequencies(prompts: list) -> Counter:
    """Count token frequencies from tokenized prompts using packed_loss_mask."""

    @numba.njit(cache=True)
    def _histogram(ids, mask, counts):
        for i in range(len(ids)):
            if mask[i] == 1:
                counts[ids[i]] += 1

    all_ids = []
    all_masks = []
    for item in tqdm(prompts, desc="Preparing token data"):
        input_ids = item["input_ids"]
        ids_np = np.asarray(input_ids, dtype=np.int64).reshape(-1)

        packed = item.get("packed_loss_mask")
        if packed is not None:
            mask_np = unpack_loss_mask(packed).numpy().astype(np.int64)
        else:
            mask_np = np.ones_like(ids_np)

        all_ids.append(ids_np)
        all_masks.append(mask_np)

    flat_ids = np.concatenate(all_ids)
    flat_masks = np.concatenate(all_masks)

    counts = np.zeros(int(flat_ids.max()) + 1, dtype=np.int64)
    _histogram(flat_ids, flat_masks, counts)

    nonzero = np.nonzero(counts)[0]
    return Counter(dict(zip(nonzero.tolist(), counts[nonzero].tolist())))


def generate_vocab_mapping(
    prompts: list,
    target_vocab_size: int,
    draft_vocab_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate vocab mapping (d2t, t2d) from tokenized prompts.

    Args:
        prompts: List of dicts with input_ids and packed_loss_mask
                 (as returned by load_conversation_dataset).
        target_vocab_size: The target vocabulary size.
        draft_vocab_size: The draft vocabulary size.

    Returns:
        (d2t, t2d) tensor tuple for vocab pruning.
    """
    token_dict = _count_token_frequencies(prompts)
    print(f"Found {len(token_dict)} unique tokens from {sum(token_dict.values())} total tokens")

    return process_token_dict_to_mappings(
        token_dict,
        draft_vocab_size,
        target_vocab_size,
    )


def process_token_dict_to_mappings(
    token_dict: Counter,
    draft_vocab_size: int,
    target_vocab_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Process token_dict to create d2t and t2d mappings, with optional caching.

    Args:
        token_dict: A Counter object mapping token ids to their frequencies.
        draft_vocab_size: The size of the draft vocabulary.
        target_vocab_size: The size of the target vocabulary.

    Returns:
        A tuple containing:
            - d2t: A tensor mapping draft token ids to target token ids.
            - t2d: A tensor mapping target token ids to draft token ids.
    """
    if len(token_dict) < draft_vocab_size:
        existing_tokens = set(token_dict.keys())
        missing_tokens = set(range(draft_vocab_size)) - existing_tokens
        for token in missing_tokens:
            token_dict[token] = 0
            if len(token_dict) >= draft_vocab_size:
                break
        print(
            f"Added {draft_vocab_size - len(existing_tokens)} missing tokens to reach draft vocab size: {draft_vocab_size}"
        )
    else:
        warnings.warn(
            f"Unique tokens ({len(token_dict)}) exceed draft vocab size ({draft_vocab_size}). "
            f"{len(token_dict) - draft_vocab_size} tokens will be dropped from the vocab mapping."
        )
    total_frequency = sum(token_dict.values())
    top_N = token_dict.most_common(draft_vocab_size)
    top_N_frequency_sum = sum(freq for key, freq in top_N)

    if total_frequency == 0:
        print("Warning: Total token frequency is zero. All tokens will have zero ratio.")
        top_N_ratio = 0.0
    else:
        top_N_ratio = top_N_frequency_sum / total_frequency

    print(f"top {draft_vocab_size} token frequency ratio: {top_N_ratio:.2%}")
    used_tokens = sorted(key for key, freq in top_N if key < target_vocab_size)
    used_arr = torch.tensor(used_tokens, dtype=torch.long)

    d2t = used_arr - torch.arange(len(used_arr))
    t2d = torch.zeros(target_vocab_size, dtype=torch.bool)
    t2d[used_arr] = True

    return d2t, t2d
