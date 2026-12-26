"""A damaged offline sample stops the job; other engine errors stay with their request."""

import asyncio
from argparse import Namespace
from types import SimpleNamespace

import pytest
from ray.exceptions import RayTaskError

from torchspec.controller.inference_manager import AsyncInferenceManager
from torchspec.offline.segment_format import SegmentFormatError
from torchspec.utils.types import InferenceInput


def _dispatch(error):
    """Dispatch one sample to an engine that raises ``error`` the way a Ray task does."""
    reported = []

    async def fail(**_kwargs):
        raise RayTaskError("generate", f"traceback: {error}", error).as_instanceof_cause()

    async def set_inference_error(message):
        reported.append(message)

    # Another test module may have replaced ray.remote before this class was imported.
    metadata = getattr(AsyncInferenceManager, "__ray_metadata__", None)
    manager_class = metadata.modified_class if metadata else AsyncInferenceManager
    manager = manager_class(
        Namespace(),
        SimpleNamespace(set_inference_error=SimpleNamespace(remote=set_inference_error)),
        inference_engines=[SimpleNamespace(generate=SimpleNamespace(remote=fail))],
    )
    manager._prepare_engine_inputs = lambda entries: dict.fromkeys(
        (
            "data_ids",
            "input_ids_ref",
            "packed_loss_mask_list",
            "formatted_prompts",
            "return_last_hidden_states",
            "return_logits",
            "multimodal_inputs",
        )
    )

    async def run():
        manager._running = True
        try:
            return await manager._dispatch_batch([InferenceInput(data_id="a")])
        except Exception as exc:
            return exc

    return manager, asyncio.run(run()), reported


def test_a_damaged_offline_sample_stops_the_job():
    manager, result, reported = _dispatch(SegmentFormatError("sample 'a' is damaged"))

    assert isinstance(result, SegmentFormatError)
    assert not manager._running
    assert len(reported) == 1 and "sample 'a' is damaged" in reported[0]


@pytest.mark.parametrize("error", [ValueError("bad prompt"), RuntimeError("engine")])
def test_other_engine_errors_stay_with_the_request(error):
    manager, result, reported = _dispatch(error)

    ((entry, failure),) = result
    assert entry.data_id == "a" and isinstance(failure, type(error))
    assert manager._running
    assert not reported
