"""tools/ci/dispatch_slurm.sh must submit a fixed image file, not a link that can move."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
REVISION = "rev"

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs GNU readlink")


def _dispatch(tmp_path: Path, image_name: str | None) -> tuple[subprocess.CompletedProcess, str]:
    images = tmp_path / "images"
    images.mkdir()
    for name in ("old.sqsh", "new.sqsh"):
        (images / name).touch()
    (images / "current.sqsh").symlink_to("new.sqsh")

    snapshot = tmp_path / "model" / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
        (snapshot / name).touch()

    # Record the sbatch arguments and report the job as finished.
    commands = {
        "sbatch": f'printf "%s\\n" "$@" > "{tmp_path}/sbatch-args"; echo 1',
        "squeue": "true",
        "sacct": "echo COMPLETED",
        "rsync": "true",
    }
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in commands.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)

    env = {k: v for k, v in os.environ.items() if not k.startswith(("TORCHSPEC_", "GITHUB_"))}
    env |= {
        "PATH": f"{bin_dir}:{env['PATH']}",
        "TORCHSPEC_SLURM_ROOT": str(tmp_path / "slurm"),
        "TORCHSPEC_CI_IMAGE": str(images / "current.sqsh"),
        "TORCHSPEC_CI_MODEL_CACHE_HOST": str(tmp_path / "model"),
        "TORCHSPEC_CI_MODEL_REVISION": REVISION,
        "GITHUB_RUN_ID": "1",
    }
    if image_name is not None:
        env["TORCHSPEC_CI_IMAGE_NAME"] = image_name
    result = subprocess.run(
        ["bash", str(REPO / "tools/ci/dispatch_slurm.sh"), str(REPO), str(tmp_path / "report")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    args = tmp_path / "sbatch-args"
    return result, args.read_text() if args.exists() else ""


@pytest.mark.parametrize(
    ("image_name", "submitted"),
    [
        pytest.param(None, "new.sqsh", id="link-target"),
        pytest.param("", "new.sqsh", id="empty-name"),
        pytest.param("old.sqsh", "old.sqsh", id="link-moved-after-lookup"),
    ],
)
def test_submits_fixed_image(tmp_path, image_name, submitted):
    result, args = _dispatch(tmp_path, image_name)
    assert result.returncode == 0, result.stderr
    assert f"TORCHSPEC_CI_IMAGE={tmp_path}/images/{submitted}," in args
    assert f"- CI image: `{submitted}`" in result.stdout


def test_missing_named_image_is_not_submitted(tmp_path):
    result, args = _dispatch(tmp_path, "gone.sqsh")
    assert result.returncode == 2
    assert "image is missing: gone.sqsh" in result.stderr
    assert args == ""
