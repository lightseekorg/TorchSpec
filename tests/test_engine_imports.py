import subprocess
import sys

import pytest

_SCRIPT = """
import importlib, sys
from tests import mooncake_cpu_stubs

mooncake_cpu_stubs.pytest_configure()
importlib.import_module(sys.argv[1])
print("torchspec.models.draft.llama3_eagle" in sys.modules)
"""


@pytest.mark.parametrize("engine", ["vllm_engine", "trtllm_engine", "hf_engine"])
def test_engines_do_not_load_the_draft_model(engine):
    # Loading it patches CUTLASS, which would also change the target model's kernels.
    command = [sys.executable, "-c", _SCRIPT, f"torchspec.inference.engine.{engine}"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.stdout.strip().splitlines()[-1:] == ["False"], result.stderr
