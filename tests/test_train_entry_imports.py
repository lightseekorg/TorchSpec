import subprocess
import sys

_SETTING = "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS"
_SCRIPT = f"""
import os, sys

class StopAtTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch":
            print(os.environ.get("{_SETTING}"), flush=True)
            os._exit(0)

os.environ.pop("{_SETTING}", None)
sys.meta_path.insert(0, StopAtTorch())
import torchspec.train_entry
"""


def test_train_entry_sets_the_gemm_backends_before_loading_torch():
    result = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True, text=True)
    assert result.stdout.strip() == "ATEN,TRITON", result.stderr
