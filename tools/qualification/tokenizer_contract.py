"""Required tokenizer gate. Any skipped/xfail/deselected case fails the run."""

import argparse
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

import pytest

from tests.tokenizer_contract.support import load_manifest, resolve_checkpoint


class RequiredCases:
    """Track skipped, xfailed or deselected cases; fail if any exist or none pass."""

    def __init__(self):
        self.invalid = []
        self.passed = 0

    def pytest_deselected(self, items):
        self.invalid.extend(item.nodeid for item in items)

    def pytest_runtest_logreport(self, report):
        if report.skipped or hasattr(report, "wasxfail"):
            self.invalid.append(report.nodeid)
        if report.when == "call" and report.passed:
            self.passed += 1

    def pytest_collectreport(self, report):
        if report.skipped:
            self.invalid.append(report.nodeid)

    def pytest_sessionfinish(self, session, exitstatus):
        if self.invalid or not self.passed:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["hf", "smg"], required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    manifest = load_manifest()
    versions = {name: importlib.metadata.version(name) for name in manifest["reference_versions"]}
    if versions != manifest["reference_versions"]:
        raise RuntimeError(
            f"Unqualified reference versions: {versions}; expected {manifest['reference_versions']}"
        )
    info = {
        "backend": args.backend,
        "platform": platform.platform(),
        "versions": versions,
        "profiles": manifest["profiles"],
    }
    files = ["tests/tokenizer_contract/test_reference.py"]
    if args.backend == "smg":
        # Only the smg backend needs SMG installed; the hf gate runs without it.
        from torchspec.data.renderers.smg import smg_version
        from torchspec.data.renderers.smg_tokenizer import SmgTokenizer

        info["versions"]["smg"] = smg_version()
        info["smg_fingerprints"] = {
            name: SmgTokenizer(resolve_checkpoint(name)).fingerprint
            for name in manifest["profiles"]
        }
        files.append("tests/tokenizer_contract/test_smg.py")
    plugin = RequiredCases()
    # Do not inherit caller flags that could select only passing cases.
    os.environ.pop("PYTEST_ADDOPTS", None)
    code = pytest.main(
        [
            *files,
            "-q",
            "-o",
            "addopts=",
            "--strict-markers",
            "--timeout=180",
            "--timeout-method=thread",
        ],
        plugins=[plugin],
    )
    info.update(exit_code=int(code), passed=plugin.passed, skipped_or_deselected=plugin.invalid)
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(info, indent=2) + "\n")
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
