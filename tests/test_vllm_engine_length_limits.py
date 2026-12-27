# Copyright (c) 2026 LightSeek Foundation
# MIT License

"""Length limits that ``VllmEngine`` passes to vLLM.

The other vLLM tests check the numbers TorchSpec computes. These check them against the
rules vLLM applies to them, with a fake ``LLM`` that enforces those rules.

Runs on CPU: ``pytest -p tests.mooncake_cpu_stubs tests/test_vllm_engine_length_limits.py``.
"""

import asyncio
import copy
import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from torchspec.controller.inference_manager import AsyncInferenceManager
from torchspec.data.utils import resolve_loss_mask
from torchspec.utils.logging import logger
from torchspec.utils.types import InferenceInput

# Without the stubs, the native extension cannot load on a machine without CUDA.
pytest.importorskip("mooncake.store", exc_type=ImportError)

from torchspec.inference.engine.vllm_engine import VllmEngine  # noqa: E402

MAX_SEQ_LENGTH = 8192


class VLLMValidationError(Exception):
    """Like the real one, not a ``ValueError``."""


class EngineDeadError(Exception):
    """What vLLM raises once its engine core process is gone."""


class FakeLLM:
    """Applies the length rules of vLLM 0.35.

    A text prompt has one token per character. ``I`` is an image: 100 tokens that cannot be split.
    """

    IMAGE_TOKENS = 100
    PREFILL_ONLY = False  # Whether vLLM has the prefill-only patch.

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.max_model_len = kwargs["max_model_len"]
        self.stored = []  # Lengths of the samples whose hidden states reached Mooncake.
        self.queue = {}  # Tokens of the unfinished requests by id, in order.
        self.dead = False
        self.image_cache_is_stale = False
        self.llm_engine = SimpleNamespace(abort_request=self._abort, vllm_config=SimpleNamespace())
        if self.PREFILL_ONLY:
            self.llm_engine.vllm_config.is_prefill_only = True
        budget = kwargs.get("max_num_batched_tokens")
        # SchedulerConfig.verify_max_model_len
        if (
            budget is not None
            and budget < self.max_model_len
            and not kwargs.get("enable_chunked_prefill", True)
        ):
            raise ValueError(
                f"max_num_batched_tokens ({budget}) is smaller than "
                f"max_model_len ({self.max_model_len})"
            )

    def _tokenize(self, prompt, tokenization_kwargs):
        if "prompt_token_ids" in prompt:
            tokens = list(prompt["prompt_token_ids"])
        else:
            tokens = []
            for char in prompt["prompt"]:
                tokens += [-1] * self.IMAGE_TOKENS if char == "I" else [ord(char)]
        limit = (tokenization_kwargs or {}).get("truncate_prompt_tokens")
        if limit is not None and "I" in prompt.get("prompt", "")[limit:]:
            # vLLM cuts the text before it expands the images. _matched_updates_from_result then
            # raises PromptUpdateMismatchError, a subclass, also after the image was marked as sent.
            self.image_cache_is_stale = True
            raise VLLMValidationError("Failed to apply prompt replacement for an image")
        if limit is not None and len(tokens) > limit:
            assert tokenization_kwargs["truncation_side"] == "right", "the dataset cuts at the end"
            if -1 in tokens[limit:]:
                # BaseRenderer._truncate_expanded_prompt, after the image was marked as sent.
                self.image_cache_is_stale = True
                raise VLLMValidationError("would split or drop an image")
            tokens = tokens[:limit]
        # InputProcessor._validate_prompt_len
        if len(tokens) > self.max_model_len - (not self.PREFILL_ONLY):
            raise VLLMValidationError(f"{len(tokens)} tokens, limit {self.max_model_len}")
        assert not (self.image_cache_is_stale and -1 in tokens), "expected a cached image"
        return tokens

    def _abort(self, request_ids, internal):
        for request_id in request_ids:
            self.queue.pop(request_id, None)

    def enqueue(self, prompts, sampling_params, use_tqdm=True, tokenization_kwargs=None):
        added = []
        try:
            for prompt in prompts:
                tokens = self._tokenize(prompt, tokenization_kwargs)
                if self.dead:
                    raise EngineDeadError("EngineCore encountered an issue")
                # The engine core runs in its own process and does not wait for the rest.
                self.stored.append(len(tokens))
                added.append(str(len(self.stored)))
                self.queue[added[-1]] = tokens
        except Exception:
            self._abort(added, internal=True)
            raise
        return added

    def wait_for_completion(self, use_tqdm=True):
        queue, self.queue = self.queue, {}
        return [
            SimpleNamespace(
                prompt_token_ids=tokens, kv_transfer_params={"mooncake_key": f"key_{len(tokens)}"}
            )
            for tokens in queue.values()
        ]

    def generate(self, prompts, sampling_params, use_tqdm=True, tokenization_kwargs=None):
        self.enqueue(prompts, sampling_params, use_tqdm, tokenization_kwargs)
        return self.wait_for_completion(use_tqdm)

    def reset_mm_cache(self):
        assert not self.queue, "a reset with requests in flight desyncs the caches"
        self.image_cache_is_stale = False


@pytest.fixture
def start_engine(monkeypatch):
    vllm = ModuleType("vllm")
    vllm.LLM = FakeLLM
    vllm.SamplingParams = lambda **kwargs: kwargs
    exceptions = ModuleType("vllm.exceptions")
    exceptions.VLLMValidationError = VLLMValidationError
    media = ModuleType("vllm.multimodal.utils")
    media.fetch_image = media.fetch_video = None
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.exceptions", exceptions)
    monkeypatch.setitem(sys.modules, "vllm.multimodal", ModuleType("vllm.multimodal"))
    monkeypatch.setitem(sys.modules, "vllm.multimodal.utils", media)

    def start(context_limit=None, **extra_args):
        args = SimpleNamespace(
            target_model_path="mock-model",
            max_seq_length=MAX_SEQ_LENGTH,
            inference_batch_size=2,
            vllm_extra_args=extra_args,
        )
        engine = VllmEngine(args, rank=0)
        engine.aux_hidden_state_layer_ids = [2, 4]
        engine._context_limit = context_limit
        engine._init_engine(tp_size=1, pp_size=1, nnodes=1, mem_fraction=0.5, dist_init_addr=None)
        return engine

    return start


@pytest.fixture
def logs(caplog):
    logger.addHandler(caplog.handler)
    yield caplog
    logger.removeHandler(caplog.handler)


@pytest.mark.parametrize(
    ("extra_args", "expected"),
    [
        pytest.param(
            {"enable_chunked_prefill": False, "max_num_batched_tokens": MAX_SEQ_LENGTH},
            MAX_SEQ_LENGTH + 1024,
            id="unchunked-budget-equals-max-seq-length",
        ),
        pytest.param(
            {"enable_chunked_prefill": False, "max_num_batched_tokens": 2 * MAX_SEQ_LENGTH},
            2 * MAX_SEQ_LENGTH,
            id="unchunked-larger-budget",
        ),
        pytest.param({"max_num_batched_tokens": 4096}, 4096, id="chunked-small-budget"),
        pytest.param(
            {"enable_chunked_prefill": True, "max_num_batched_tokens": MAX_SEQ_LENGTH},
            MAX_SEQ_LENGTH,
            id="chunked-budget-equals-max-seq-length",
        ),
        pytest.param({"enable_chunked_prefill": False}, None, id="unchunked-default-budget"),
    ],
)
def test_vllm_accepts_the_token_budget(start_engine, logs, extra_args, expected):
    """A budget that fits a full ``max_seq_length`` prompt must be enough to start."""
    given = copy.deepcopy(extra_args)
    with logs.at_level(logging.INFO):
        engine = start_engine(**extra_args)

    assert engine._engine.kwargs.get("max_num_batched_tokens") == expected
    assert engine.args.vllm_extra_args == given
    raised = expected != given.get("max_num_batched_tokens")
    assert ("raised max_num_batched_tokens" in logs.text) == raised


def test_a_budget_below_max_seq_length_keeps_the_vllm_error(start_engine):
    with pytest.raises(ValueError, match="is smaller than max_model_len"):
        start_engine(enable_chunked_prefill=False, max_num_batched_tokens=MAX_SEQ_LENGTH - 1)


@pytest.mark.parametrize("length", [MAX_SEQ_LENGTH - 1, MAX_SEQ_LENGTH])
@pytest.mark.parametrize("tokenized", [False, True])
def test_a_sample_that_fits_is_unchanged(start_engine, length, tokenized):
    if tokenized:
        inputs = {"input_ids_ref": [torch.arange(length)]}
        expected = list(range(length))
    else:
        inputs = {"formatted_prompts": ["x" * length]}
        expected = [ord("x")] * length

    (result,) = start_engine().generate(data_id=["a"], **inputs)

    assert result["input_ids_list"] == expected


@pytest.mark.parametrize(
    ("context_limit", "prefill_only", "expected"),
    [
        pytest.param(MAX_SEQ_LENGTH, False, MAX_SEQ_LENGTH - 1, id="no-room-for-padding"),
        pytest.param(MAX_SEQ_LENGTH, True, MAX_SEQ_LENGTH, id="no-room-but-prefill-only"),
        pytest.param(MAX_SEQ_LENGTH + 1, False, MAX_SEQ_LENGTH, id="room-for-one-token"),
    ],
)
@pytest.mark.parametrize("tokenized", [False, True])
def test_a_full_length_sample_survives_at_the_context_limit(
    start_engine, monkeypatch, logs, context_limit, prefill_only, expected, tokenized
):
    """Stock vLLM rejects a prompt that fills ``max_model_len``, which cannot be padded here."""
    monkeypatch.setattr(FakeLLM, "PREFILL_ONLY", prefill_only)
    if tokenized:
        inputs = {"input_ids_ref": [torch.arange(MAX_SEQ_LENGTH)]}
        tokens = list(range(MAX_SEQ_LENGTH))
    else:
        inputs = {"formatted_prompts": ["x" * MAX_SEQ_LENGTH]}
        tokens = [ord("x")] * MAX_SEQ_LENGTH
    # The last three tokens count towards the loss.
    mask = [f"{MAX_SEQ_LENGTH - 3},3"]

    (result,) = start_engine(context_limit=context_limit).generate(
        data_id=["a"], packed_loss_mask_list=mask, **inputs
    )

    assert result["input_ids_list"] == tokens[:expected]
    assert ("prompts are cut to" in logs.text) == (expected < MAX_SEQ_LENGTH)
    # The trainer fits the mask to the tokens it receives.
    loss_mask = resolve_loss_mask(
        {
            "packed_loss_mask": result["packed_loss_mask"],
            "input_ids": torch.tensor(result["input_ids_list"]),
        }
    )
    assert loss_mask.nonzero().flatten().tolist() == list(range(MAX_SEQ_LENGTH - 3, expected))


@pytest.mark.parametrize("above", [0, 1])
def test_a_limit_above_the_context_says_that_vllm_may_not_start(start_engine, logs, above):
    start_engine(context_limit=MAX_SEQ_LENGTH - above)

    assert ("vLLM may refuse to start" in logs.text) == bool(above)


@pytest.mark.parametrize("extra_tokens", [1, 1023, 1024, 5000])
def test_a_longer_prompt_is_cut_at_the_end(start_engine, extra_tokens):
    """With ``defer_tokenization`` nothing cuts a prompt before it reaches the engine."""
    engine = start_engine()
    prompt = "a" * MAX_SEQ_LENGTH + "b" * extra_tokens

    results = engine.generate(data_id=["short", "long"], formatted_prompts=["x" * 10, prompt])

    assert [result["data_id"] for result in results] == ["short", "long"]
    assert [result["seq_len"] for result in results] == [10, MAX_SEQ_LENGTH]
    assert set(results[1]["input_ids_list"]) == {ord("a")}
    assert engine._engine.stored == [10, MAX_SEQ_LENGTH]


@pytest.mark.parametrize(
    "text_tokens",
    [
        pytest.param(MAX_SEQ_LENGTH - 50, id="cut-through-the-image"),
        pytest.param(MAX_SEQ_LENGTH + 50, id="image-cut-away"),
    ],
)
def test_a_prompt_that_cannot_be_cut_does_not_cost_its_batch(start_engine, logs, text_tokens):
    """vLLM rejects the prompt before it stores anything."""
    engine = start_engine()
    uncuttable = "x" * text_tokens + "I"

    results = engine.generate(
        data_id=["a", "bad", "c"],
        formatted_prompts=["x" * 10, uncuttable, "Ixx"],
        packed_loss_mask_list=["0,10", "0,1", "0,102"],
        multimodal_inputs=[None, {"images": [object()]}, {"images": [object()]}],
    )

    assert results[1] is None
    kept = [results[0], results[2]]
    assert [(r["data_id"], r["seq_len"], r["packed_loss_mask"]) for r in kept] == [
        ("a", 10, "0,10"),
        ("c", 102, "0,102"),
    ]
    assert engine._engine.stored == [10, 102]
    assert "dropping data_id=bad" in logs.text
    # Nothing is left over for the next batch.
    assert [r["data_id"] for r in engine.generate(["d"], formatted_prompts=["x"])] == ["d"]


def test_a_batch_without_usable_prompts_returns_placeholders(start_engine):
    engine = start_engine()
    prompts = ["x" * MAX_SEQ_LENGTH + "I"] * 2
    images = [{"images": [object()]}] * 2

    results = engine.generate(["a", "b"], formatted_prompts=prompts, multimodal_inputs=images)

    assert results == [None, None]
    assert engine._engine.stored == []


def test_a_dead_engine_raises_instead_of_dropping_samples(start_engine):
    engine = start_engine()
    engine._engine.dead = True

    with pytest.raises(EngineDeadError):
        engine.generate(["a", "b"], formatted_prompts=["x", "x"])


@pytest.mark.parametrize("failing_call", ["enqueue", "wait_for_completion", "reset_mm_cache"])
def test_a_failed_batch_leaves_nothing_for_the_next(start_engine, monkeypatch, failing_call):
    """An error that is not about the prompt fails the batch, but only that batch."""
    engine = start_engine()
    llm = engine._engine
    prompts = {"formatted_prompts": ["x" * 10, "x" * MAX_SEQ_LENGTH + "I"]}
    prompts["multimodal_inputs"] = [None, {"images": [object()]}]
    original = getattr(llm, failing_call)
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        if failing_call == "enqueue" and len(calls) == 1:
            return original(*args, **kwargs)
        raise RuntimeError("not about the prompt")

    with monkeypatch.context() as patch:
        patch.setattr(llm, failing_call, fail)
        with pytest.raises(RuntimeError, match="not about the prompt"):
            engine.generate(["a", "b"], **prompts)

    results = engine.generate(["c", "d"], formatted_prompts=["x" * 3, "x" * 4])
    assert [(result["data_id"], result["seq_len"]) for result in results] == [("c", 3), ("d", 4)]


def test_the_manager_forwards_the_rest_of_the_batch(start_engine, monkeypatch, logs):
    """Two engines each return a batch in which one sample has no hidden states."""
    engines = [start_engine(), start_engine()]
    wait_for_completion = FakeLLM.wait_for_completion

    def lose_one(self, *args, **kwargs):
        outputs = wait_for_completion(self, *args, **kwargs)
        outputs[1].kv_transfer_params = None
        return outputs

    monkeypatch.setattr(FakeLLM, "wait_for_completion", lose_one)
    pushed = []

    def remote(function):
        async def call(*args, **kwargs):
            return function(*args, **kwargs)

        return SimpleNamespace(remote=call)

    # Another test module may have replaced ray.remote before this class was imported.
    metadata = getattr(AsyncInferenceManager, "__ray_metadata__", None)
    manager_class = metadata.modified_class if metadata else AsyncInferenceManager

    async def run():
        manager = manager_class(
            SimpleNamespace(defer_tokenization=True),
            SimpleNamespace(push_inference_results=remote(pushed.extend)),
            inference_engines=[
                SimpleNamespace(generate=remote(engine.generate)) for engine in engines
            ],
        )
        for batch in ("ab", "cd"):
            entries = [InferenceInput(data_id=i, formatted_prompt="x" * 10) for i in batch]
            await manager._forward_results(await manager._dispatch_batch(entries))
        return manager

    manager = asyncio.run(run())
    metrics = manager.flush_metrics()

    assert [result.data_id for result in pushed] == ["a", "c"]
    assert [len(engine._engine.stored) for engine in engines] == [2, 2]
    assert metrics["inference/dropped_samples"] == 2
    # A dropped sample does not count as throughput.
    assert [samples for samples, _, _ in manager._batch_times] == [1, 1]
    assert "data_id=d, dropping the sample (2 dropped so far)" in logs.text
