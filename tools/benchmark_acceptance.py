#!/usr/bin/env python3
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

"""Measure a draft checkpoint's acceptance length in a real inference engine.

    python tools/benchmark_acceptance.py run \
        --checkpoint outputs/my_run/checkpoints/iter_0010000 \
        --convert-args "--config path/to/draft_config.json" \
        --target Qwen/Qwen3-8B --output-dir results/iter_0010000

    python tools/benchmark_acceptance.py compare results/a/result.json results/b/result.json

See docs/acceptance_benchmark.md for the definitions and the checks.
"""

import argparse
import contextlib
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]

DEFINITION = (
    "acceptance_length = 1 + accepted draft tokens / target verification steps, pooled over all "
    "requests. The 1 is the target's own token of each step. The first token of a response comes "
    "from the prefill and is not counted. Draft tokens accepted in a response's last step count "
    "even where they run past its end."
)

# Above this share of decoded tokens without a verification step, the counters do not describe
# the run.
MAX_UNCOVERED_FRACTION = 0.01
BOOTSTRAP_RESAMPLES = 10_000


class BenchmarkError(RuntimeError):
    """The run cannot give a trustworthy number."""


# ── Prompts ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Prompt:
    id: str
    source: str
    text: str


# The first 80 rows of each source, pinned by dataset commit and by a hash of the final prompts.
PROMPT_SET_NAME = "torchspec-acceptance-v1"
PROMPT_SET_SHA256 = "f4a5176bce2a908ead8ae1940754d7728a7f341c197d0234fcedc0db2c431d17"
PROMPTS_PER_SOURCE = 80
PROMPT_SOURCES = {
    "mtbench": {
        "path": "HuggingFaceH4/mt_bench_prompts",
        "name": None,
        "split": "train",
        "revision": "e3a795c5e9a82ee40611c416b8a7786c73198991",
    },
    "gsm8k": {
        "path": "openai/gsm8k",
        "name": "main",
        "split": "test",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
    },
    "humaneval": {
        "path": "openai/openai_humaneval",
        "name": None,
        "split": "test",
        "revision": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    },
}


def _prompt_text(source: str, row: dict) -> str:
    if source == "mtbench":
        return row["prompt"][0]  # first turn only, so that no prompt depends on a reply
    if source == "gsm8k":
        return row["question"]
    return f"Complete the following Python function.\n\n```python\n{row['prompt']}```"


def prompts_sha256(prompts: list[Prompt]) -> str:
    return hashlib.sha256(json.dumps([asdict(p) for p in prompts]).encode()).hexdigest()


def load_default_prompts() -> list[Prompt]:
    prompts = []
    for source, spec in PROMPT_SOURCES.items():
        rows = load_dataset(
            spec["path"], spec["name"], split=spec["split"], revision=spec["revision"]
        )
        for i in range(PROMPTS_PER_SOURCE):
            prompts.append(Prompt(f"{source}/{i}", source, _prompt_text(source, rows[i])))
    found = prompts_sha256(prompts)
    if found != PROMPT_SET_SHA256:
        raise BenchmarkError(
            f"{PROMPT_SET_NAME} has hash {found}, expected {PROMPT_SET_SHA256}: the prompts differ "
            "from the pinned set"
        )
    return prompts


def load_prompt_file(path: str) -> list[Prompt]:
    """JSONL rows with ``prompt`` and optional ``id`` and ``source``."""
    prompts = []
    with open(path) as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("prompt"), str) or not row["prompt"]:
                raise BenchmarkError(f"{path}:{number}: needs a non-empty string 'prompt'")
            prompts.append(
                Prompt(str(row.get("id", number)), str(row.get("source", "custom")), row["prompt"])
            )
    if not prompts:
        raise BenchmarkError(f"{path} has no prompts")
    if len({p.id for p in prompts}) != len(prompts):
        raise BenchmarkError(f"{path} has duplicate prompt ids")
    return prompts


def limit_per_source(prompts: list[Prompt], limit: int) -> list[Prompt]:
    kept: dict[str, int] = {}
    out = []
    for prompt in prompts:
        kept[prompt.source] = kept.get(prompt.source, 0) + 1
        if kept[prompt.source] <= limit:
            out.append(prompt)
    return out


# ── Draft checkpoint ─────────────────────────────────────────────────────────


def is_training_checkpoint(path: Path) -> bool:
    return (path / ".metadata").is_file() or (path / "model" / ".metadata").is_file()


def draft_files(path: Path) -> list[Path]:
    """The files that define a served draft."""
    config = path / "config.json"
    weights = sorted(path.glob("*.safetensors")) or sorted(path.glob("*.bin"))
    if not config.is_file() or not weights:
        raise BenchmarkError(
            f"{path} is neither a training checkpoint (.metadata) nor a serving checkpoint "
            "(config.json and *.safetensors or *.bin)"
        )
    return [config, *weights, *sorted(path.glob("*.npy"))]


def draft_sha256(path: Path) -> str:
    """Hash of the names and contents of the files the engine loads."""
    digest = hashlib.sha256()
    for file in draft_files(path):
        with open(file, "rb") as f:
            digest.update(f"{file.name}:{hashlib.file_digest(f, 'sha256').hexdigest()}\n".encode())
    return digest.hexdigest()


def resolve_checkpoint(checkpoint: str) -> Path:
    """A local directory as given, or the snapshot of a Hugging Face Hub repo."""
    path = Path(checkpoint)
    if path.is_dir():
        return path.resolve()
    if path.is_absolute() or checkpoint.startswith(".") or checkpoint.count("/") != 1:
        raise BenchmarkError(f"checkpoint {checkpoint} is not a directory")
    return Path(snapshot_download(checkpoint))


def convert_checkpoint(source: Path, output: Path, engine_args: list[str], extra: list[str]) -> str:
    """Run tools/convert_to_hf.py into the new, empty directory ``output``."""
    command = [sys.executable, str(ROOT / "tools" / "convert_to_hf.py")]
    command += ["--input-dir", str(source), "--output-dir", str(output), "--force"]
    command += [*engine_args, *extra]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    print(f"converting {source}", flush=True)
    if subprocess.run(command, env=env, check=False).returncode:
        raise BenchmarkError(f"checkpoint conversion failed: {shlex.join(command)}")
    return shlex.join(command)


# ── Engines ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Completion:
    prompt_token_ids: list[int]
    token_ids: list[int]
    finish_reason: str
    # histogram[j] counts the verification steps that accepted exactly j draft tokens. None when
    # the engine reported nothing for this request.
    histogram: Optional[list[int]]
    draft_tokens: int = 0
    verified_tokens: int = 0


@dataclass(frozen=True)
class Counters:
    """Totals of the whole server since it started."""

    steps: int
    draft_tokens: int
    accepted_tokens: int

    def since(self, before: "Counters") -> "Counters":
        return Counters(
            self.steps - before.steps,
            self.draft_tokens - before.draft_tokens,
            self.accepted_tokens - before.accepted_tokens,
        )


class Http:
    """JSON over HTTP, without the environment's proxies: servers are local or on the cluster."""

    def __init__(self, timeout: float):
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def text(self, url: str, body: Optional[dict] = None) -> str:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                return response.read().decode()
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            raise BenchmarkError(f"{url} returned {e.code}: {detail}") from e
        except OSError as e:
            raise BenchmarkError(f"{url} failed: {e}") from e

    def json(self, url: str, body: Optional[dict] = None) -> Any:
        return json.loads(self.text(url, body))


class Engine(ABC):
    """What the benchmark needs from an inference engine.

    To add one, implement these methods and register the class in ``ENGINES``. An engine that
    cannot report accepted tokens and verification steps per request cannot be used.
    """

    name: str
    # Extra tools/convert_to_hf.py flags for this engine's checkpoint format.
    convert_args: list[str] = []
    # Server flags that would change what is measured, so --engine-args cannot set them.
    reserved_args: tuple[str, ...] = ()

    @abstractmethod
    def check_architecture(self, config: dict) -> None:
        """Raise BenchmarkError when the engine cannot serve this draft architecture."""

    @abstractmethod
    def speculation(self, draft: Path, config: dict, num_tokens: Optional[int]) -> dict:
        """Server settings for this draft. Must contain ``num_speculative_tokens``.

        Raises BenchmarkError when the engine cannot serve the draft's architecture.
        """

    @abstractmethod
    def serve_command(
        self, target: str, revision: Optional[str], port: int, speculation: Optional[dict]
    ) -> list[str]:
        """Command of a server for ``target``, without speculation if ``speculation`` is None."""

    @abstractmethod
    def ready(self, http: Http, url: str) -> bool: ...

    @abstractmethod
    def version(self, http: Http, url: str) -> str: ...

    @abstractmethod
    def served_model(self, http: Http, url: str) -> tuple[str, str]:
        """The name to request and the model path or id behind it."""

    @abstractmethod
    def counters(self, http: Http, url: str) -> Optional[Counters]:
        """Server totals, or None if the server does not speculate."""

    @abstractmethod
    def generate(
        self, http: Http, url: str, model: str, prompt: str, seed: int, sampling: dict
    ) -> Completion: ...


class VllmEngine(Engine):
    """vLLM 0.35 or later, through its OpenAI-compatible server."""

    name = "vllm"
    convert_args = ["--vllm"]
    reserved_args = (
        "--host",
        "--port",
        "--spec-",  # --spec-model and the like
        "--speculative",
        "-sc",
        "--enable-prefix-caching",
        "--per-request-spec-decode-metrics",
        "--revision",  # --target-revision sets both
        "--tokenizer-revision",
    )

    METHODS = {
        "LlamaForCausalLMEagle3": "eagle3",
        "Eagle3DeepseekV2ForCausalLM": "eagle3",
        "DFlashDraftModel": "dflash",
        "DFlash2DraftModel": "dflash",
        "DSparkDraftModel": "dspark",
        "Qwen3DSparkModel": "dspark",
        "K3DSparkModel": "dspark",
    }
    DEFAULT_EAGLE3_TOKENS = 5
    _COUNTER = re.compile(
        r"^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total(?:\{.*\})?\s+(\S+)"
    )

    def check_architecture(self, config: dict) -> None:
        architecture = (config.get("architectures") or ["none"])[0]
        if architecture not in self.METHODS:
            raise BenchmarkError(
                f"vLLM cannot serve a {architecture} draft. Supported: {', '.join(self.METHODS)}"
            )

    def speculation(self, draft: Path, config: dict, num_tokens: Optional[int]) -> dict:
        self.check_architecture(config)
        architecture = config["architectures"][0]
        method = self.METHODS[architecture]
        if architecture == "DSparkDraftModel" and config.get("model_type") != "qwen3":
            raise BenchmarkError(
                "vLLM loads a DSparkDraftModel draft as DeepSeek-V4 unless its model_type is "
                f"qwen3, and this one has {config.get('model_type')}"
            )
        if method == "eagle3":
            num_tokens = num_tokens or self.DEFAULT_EAGLE3_TOKENS
        else:
            trained = self._trained_tokens(config, method)
            num_tokens = num_tokens or trained
            if num_tokens is None:
                raise BenchmarkError(
                    f"{draft / 'config.json'} does not record the block size. Pass "
                    "--num-speculative-tokens: training.dflash_block_size for DSpark, one less "
                    "for DFlash"
                )
            if trained is not None and num_tokens > trained:
                raise BenchmarkError(
                    f"--num-speculative-tokens {num_tokens} exceeds the {trained} tokens per "
                    "block this draft was trained for"
                )
        return {"method": method, "model": str(draft), "num_speculative_tokens": num_tokens}

    @staticmethod
    def _trained_tokens(config: dict, method: str) -> Optional[int]:
        """Draft tokens per trained block, None if the config does not record the block size.

        DFlash's first slot holds the last verified token, so a block drafts one token less than
        its size. DSpark, and DFlash with ``sample_from_anchor``, draft from that slot too.
        """
        nested = config.get("dflash_config") or {}
        block_size = nested.get("block_size", config.get("block_size"))
        if block_size is None:
            return None
        from_anchor = nested.get(
            "sample_from_anchor", config.get("sample_from_anchor", method == "dspark")
        )
        return int(block_size) - (0 if from_anchor else 1)

    def serve_command(
        self, target: str, revision: Optional[str], port: int, speculation: Optional[dict]
    ) -> list[str]:
        command = ["vllm", "serve", target, "--host", "127.0.0.1", "--port", str(port)]
        # A prompt whose prefix is cached starts with a step of placeholder drafts, which would
        # count as a rejected block.
        command += ["--no-enable-prefix-caching"]
        if revision:
            command += ["--revision", revision, "--tokenizer-revision", revision]
        if speculation:
            command += ["--speculative-config", json.dumps(speculation)]
            command += ["--per-request-spec-decode-metrics", "summary"]
        return command

    def ready(self, http: Http, url: str) -> bool:
        try:
            http.text(f"{url}/health")
        except BenchmarkError:
            return False
        return True

    def version(self, http: Http, url: str) -> str:
        return http.json(f"{url}/version")["version"]

    def served_model(self, http: Http, url: str) -> tuple[str, str]:
        model = http.json(f"{url}/v1/models")["data"][0]
        return model["id"], model.get("root") or model["id"]

    def counters(self, http: Http, url: str) -> Optional[Counters]:
        totals: dict[str, int] = {}
        for line in http.text(f"{url}/metrics").splitlines():
            if match := self._COUNTER.match(line):
                totals[match[1]] = totals.get(match[1], 0) + int(float(match[2]))
        if len(totals) != 3:
            return None
        return Counters(totals["drafts"], totals["draft_tokens"], totals["accepted_tokens"])

    def generate(
        self, http: Http, url: str, model: str, prompt: str, seed: int, sampling: dict
    ) -> Completion:
        # Every sampling field is explicit: a model's generation_config.json would otherwise fill
        # in its own defaults, such as a repetition penalty.
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": sampling["temperature"],
            "top_p": sampling["top_p"],
            "top_k": 0,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "max_completion_tokens": sampling["max_tokens"],
            "seed": seed,
            "return_token_ids": True,
        }
        if sampling["chat_template_kwargs"]:
            body["chat_template_kwargs"] = sampling["chat_template_kwargs"]
        response = http.json(f"{url}/v1/chat/completions", body)
        choice = response["choices"][0]
        if choice.get("token_ids") is None or response.get("prompt_token_ids") is None:
            raise BenchmarkError(
                "the server ignored return_token_ids: vLLM 0.35 or later is needed"
            )
        stats = (response.get("metrics") or {}).get("speculative_decoding")
        return Completion(
            prompt_token_ids=response["prompt_token_ids"],
            token_ids=choice["token_ids"],
            finish_reason=choice["finish_reason"],
            histogram=stats and stats["acceptance_histogram"],
            draft_tokens=stats["num_draft_tokens"] if stats else 0,
            verified_tokens=stats["num_verified_draft_tokens"] if stats else 0,
        )


ENGINES: dict[str, type[Engine]] = {"vllm": VllmEngine}


# ── Server ───────────────────────────────────────────────────────────────────


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _stop(process: subprocess.Popen) -> None:
    """Stop the server and the workers it started, which share its process group."""
    for sig, grace in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, sig)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(grace)


@contextlib.contextmanager
def launched_server(
    engine: Engine, command: list[str], port: int, log: Path, timeout: float
) -> Iterator[str]:
    url = f"http://127.0.0.1:{port}"
    if shutil.which(command[0]) is None:
        raise BenchmarkError(f"{command[0]} is not installed in this environment")
    print(f"starting {shlex.join(command)}\n  log: {log}", flush=True)
    probe = Http(timeout=5)
    with open(log, "wb") as output:
        process = subprocess.Popen(
            command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + timeout
            while not engine.ready(probe, url):
                if process.poll() is not None:
                    tail = "\n".join(log.read_text(errors="replace").splitlines()[-20:])
                    raise BenchmarkError(f"the server exited with {process.returncode}:\n{tail}")
                if time.monotonic() > deadline:
                    raise BenchmarkError(
                        f"the server was not ready after {timeout:.0f}s, see {log}"
                    )
                time.sleep(1)
            yield url
        finally:
            _stop(process)


# ── Measurement ──────────────────────────────────────────────────────────────


def _sha(token_ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(token_ids).encode()).hexdigest()


def generate_all(
    engine: Engine,
    http: Http,
    url: str,
    model: str,
    prompts: list[Prompt],
    sampling: dict,
    concurrency: int,
) -> list[tuple[Prompt, int, Completion]]:
    """One completion per prompt and sample, in prompt order. Any failure fails the run."""
    jobs = [(p, s) for p in prompts for s in range(sampling["samples_per_prompt"])]

    def run(job: tuple[Prompt, int]) -> tuple[Prompt, int, Completion]:
        prompt, sample = job
        seed = sampling["seed"] + sample
        try:
            return prompt, sample, engine.generate(http, url, model, prompt.text, seed, sampling)
        except BenchmarkError as e:
            raise BenchmarkError(f"prompt {prompt.id}: {e}") from e

    pool = ThreadPoolExecutor(concurrency)
    try:
        return list(pool.map(run, jobs))
    finally:
        pool.shutdown(cancel_futures=True)


def check_request(name: str, completion: Completion, num_tokens: int) -> None:
    """Raise unless the engine's counters can describe this response."""
    histogram, tokens = completion.histogram, len(completion.token_ids)
    if histogram is None:
        raise BenchmarkError(
            f"{name}: the engine returned no acceptance statistics. An attached vLLM server needs "
            "--per-request-spec-decode-metrics summary"
        )
    if len(histogram) != num_tokens + 1:
        raise BenchmarkError(
            f"{name}: the server drafts {len(histogram) - 1} tokens per step, not {num_tokens}"
        )
    steps = sum(histogram)
    if tokens > 1 and steps == 0:
        raise BenchmarkError(
            f"{name}: {tokens} tokens without a verification step, so speculation was not active"
        )
    # Only the last step can accept past the end of a response, and by at most its draft tokens.
    overrun = steps + sum(j * n for j, n in enumerate(histogram)) - (tokens - 1)
    if overrun > num_tokens:
        raise BenchmarkError(
            f"{name}: the counters claim {overrun} more tokens than the response has"
        )


def check_server_totals(
    engine: Engine, http: Http, url: str, before: Counters, expected: Counters, timeout: float
) -> None:
    """Raise unless the server's totals moved by exactly what the requests reported."""
    deadline = time.monotonic() + timeout
    while True:
        after = engine.counters(http, url)
        moved = after.since(before) if after else None
        if moved == expected:
            return
        if time.monotonic() > deadline:
            raise BenchmarkError(
                f"the server counted {moved} but the requests add up to {expected}: requests are "
                "missing from the counters, or the server had other traffic"
            )
        time.sleep(0.2)  # the server exports its totals shortly after the last response


def request_records(results: list[tuple[Prompt, int, Completion]]) -> list[dict]:
    return [
        {
            "prompt_id": prompt.id,
            "source": prompt.source,
            "sample": sample,
            "prompt_tokens": len(c.prompt_token_ids),
            "prompt_sha256": _sha(c.prompt_token_ids),
            "completion_tokens": len(c.token_ids),
            "completion_sha256": _sha(c.token_ids),
            "finish_reason": c.finish_reason,
            "steps": sum(c.histogram),
            "accepted_tokens": sum(j * n for j, n in enumerate(c.histogram)),
            "draft_tokens": c.draft_tokens,
            "verified_tokens": c.verified_tokens,
            "histogram": c.histogram,
        }
        for prompt, sample, c in results
    ]


# ── Statistics ───────────────────────────────────────────────────────────────


def _by_prompt(records: list[dict]) -> dict[str, tuple[str, float, float]]:
    """Source, verification steps and accepted tokens of each prompt, over its samples."""
    out: dict[str, tuple[str, float, float]] = {}
    for r in records:
        source, steps, accepted = out.get(r["prompt_id"], (r["source"], 0, 0))
        out[r["prompt_id"]] = (source, steps + r["steps"], accepted + r["accepted_tokens"])
    return out


def _bootstrap_sums(values: np.ndarray, strata: list[str]) -> np.ndarray:
    """Column sums of ``values`` with its rows, the prompts, resampled within each stratum.

    The mix of strata stays fixed, so the only prompt of a stratum is in every resample.
    """
    labels = np.array(strata)
    groups = [np.flatnonzero(labels == s) for s in dict.fromkeys(strata)]
    rng = np.random.default_rng(0)
    total = np.zeros((BOOTSTRAP_RESAMPLES, values.shape[1]))
    for group in groups:
        n = len(group)
        for start in range(0, BOOTSTRAP_RESAMPLES, 1000):
            size = min(1000, BOOTSTRAP_RESAMPLES - start)
            draws = rng.multinomial(n, np.full(n, 1 / n), size=size)
            total[start : start + size] += draws @ values[group]
    return total


def _can_resample(strata: list[str]) -> bool:
    return len(set(strata)) < len(strata)


def _interval(samples: np.ndarray) -> Optional[list[float]]:
    samples = samples[np.isfinite(samples)]
    return [float(x) for x in np.percentile(samples, [2.5, 97.5])] if len(samples) else None


def acceptance_length(records: list[dict]) -> Optional[float]:
    steps = sum(r["steps"] for r in records)
    return 1 + sum(r["accepted_tokens"] for r in records) / steps if steps else None


def per_position(records: list[dict]) -> dict[str, list[Optional[float]]]:
    """Acceptance of each draft position, over all steps and given that the ones before passed."""
    histogram = np.sum([r["histogram"] for r in records], axis=0)
    reached = np.cumsum(histogram[::-1])[::-1]  # reached[j]: steps that accepted at least j
    return {
        "per_step": [float(x / reached[0]) if reached[0] else None for x in reached[1:]],
        "given_prefix": [float(b / a) if a else None for a, b in zip(reached, reached[1:])],
    }


def summarize(records: list[dict]) -> dict:
    prompts = list(_by_prompt(records).values())
    steps = sum(r["steps"] for r in records)
    decoded = sum(max(r["completion_tokens"] - 1, 0) for r in records)
    uncovered = sum(
        max(r["completion_tokens"] - 1 - r["steps"] - r["accepted_tokens"], 0) for r in records
    )
    if steps == 0:
        raise BenchmarkError("no request had a verification step, so speculation was not active")
    if sum(r["draft_tokens"] for r in records) == 0:
        raise BenchmarkError("the draft proposed no tokens, so speculation was not active")
    if uncovered > MAX_UNCOVERED_FRACTION * decoded:
        raise BenchmarkError(
            f"{uncovered} of {decoded} decoded tokens came without a verification step, so the "
            "counters do not cover the run"
        )
    interval = None
    strata = [p[0] for p in prompts]
    if _can_resample(strata):
        sums = _bootstrap_sums(np.array([p[1:] for p in prompts], float), strata)
        with np.errstate(divide="ignore", invalid="ignore"):
            interval = _interval(1 + sums[:, 1] / sums[:, 0])
    sources = {}
    for source in dict.fromkeys(r["source"] for r in records):
        rows = [r for r in records if r["source"] == source]
        sources[source] = {
            "acceptance_length": acceptance_length(rows),
            "prompts": len(_by_prompt(rows)),
            "steps": sum(r["steps"] for r in rows),
        }
    return {
        "acceptance_length": acceptance_length(records),
        "ci95": interval,
        # What a client sees: accepted tokens past the end of a response do not count.
        "delivered_tokens_per_step": decoded / steps,
        "per_position": per_position(records),
        "sources": sources,
        "prompts": len(prompts),
        "requests": len(records),
        "steps": steps,
        "accepted_tokens": sum(r["accepted_tokens"] for r in records),
        "draft_tokens": sum(r["draft_tokens"] for r in records),
        "verified_tokens": sum(r["verified_tokens"] for r in records),
        "completion_tokens": sum(r["completion_tokens"] for r in records),
        "tokens_without_verification": uncovered,
    }


def compare_results(a: dict, b: dict) -> dict:
    """Difference B - A with a confidence interval over the prompts both runs share."""
    for key in ("schema_version", "sampling"):
        if a[key] != b[key]:
            raise BenchmarkError(f"the runs are not comparable: {key} is {a[key]} and {b[key]}")
    if a["prompts"]["sha256"] != b["prompts"]["sha256"]:
        raise BenchmarkError("the runs are not comparable: they use different prompts")
    if a["target"]["model"] != b["target"]["model"]:
        raise BenchmarkError("the runs are not comparable: they use different targets")

    def tokens(result: dict) -> dict:
        found = {(r["prompt_id"], r["sample"]): r["prompt_sha256"] for r in result["requests"]}
        if len(found) != len(result["requests"]):
            raise BenchmarkError("the runs are not comparable: a result has duplicate samples")
        return found

    tokens_a, tokens_b = tokens(a), tokens(b)
    if tokens_a.keys() != tokens_b.keys():
        raise BenchmarkError("the runs are not comparable: they have different samples")
    if tokens_a != tokens_b:
        raise BenchmarkError(
            "the runs are not comparable: the prompts were tokenized differently, so the chat "
            "template or the tokenizer changed"
        )
    differences = {
        name: [x, y]
        for name, x, y in (
            ("target revision", a["target"]["revision"], b["target"]["revision"]),
            ("engine", a["engine"]["name"], b["engine"]["name"]),
            ("engine version", a["engine"]["version"], b["engine"]["version"]),
            ("engine arguments", a["engine"]["extra_args"], b["engine"]["extra_args"]),
            ("concurrency", a["concurrency"], b["concurrency"]),
            ("GPUs", a["gpus"], b["gpus"]),
            (
                "draft tokens per step",
                a["draft"]["num_speculative_tokens"],
                b["draft"]["num_speculative_tokens"],
            ),
        )
        if x != y
    }

    def paired(rows_a: list[dict], rows_b: list[dict]) -> dict:
        per_a, per_b = _by_prompt(rows_a), _by_prompt(rows_b)
        values = np.array([[*per_a[p][1:], *per_b[p][1:]] for p in per_a], float)
        interval = None
        strata = [source for source, *_ in per_a.values()]
        if _can_resample(strata):
            sums = _bootstrap_sums(values, strata)
            with np.errstate(divide="ignore", invalid="ignore"):
                interval = _interval(sums[:, 3] / sums[:, 2] - sums[:, 1] / sums[:, 0])
        length_a, length_b = acceptance_length(rows_a), acceptance_length(rows_b)
        known = length_a is not None and length_b is not None
        return {
            "a": length_a,
            "b": length_b,
            "difference": length_b - length_a if known else None,
            "ci95": interval if known else None,
            "prompts": len(values),
        }

    rows_a, rows_b = a["requests"], b["requests"]
    return {
        "a": a["draft"],
        "b": b["draft"],
        "overall": paired(rows_a, rows_b),
        "sources": {
            source: paired(
                [r for r in rows_a if r["source"] == source],
                [r for r in rows_b if r["source"] == source],
            )
            for source in dict.fromkeys(r["source"] for r in rows_a)
        },
        "other_differences": differences,
    }


def compare_outputs(expected: list[list[int]], actual: list[list[int]]) -> dict:
    """How many responses are token-for-token equal, and where the others first differ."""
    divergence = [
        next((i for i, (x, y) in enumerate(zip(e, a)) if x != y), min(len(e), len(a)))
        for e, a in zip(expected, actual, strict=True)
        if e != a
    ]
    return {
        "responses": len(expected),
        "identical": len(expected) - len(divergence),
        "median_first_difference": float(np.median(divergence)) if divergence else None,
    }


# ── Output ───────────────────────────────────────────────────────────────────


def _number(value: Optional[float], digits: int = 3, sign: bool = False) -> str:
    return "-" if value is None else f"{value:{'+' if sign else ''}.{digits}f}"


def _range(interval: Optional[list[float]], sign: bool = False) -> str:
    if interval is None:
        return "-"
    return f"[{_number(interval[0], sign=sign)}, {_number(interval[1], sign=sign)}]"


def format_run(result: dict) -> str:
    summary, draft = result["summary"], result["draft"]
    lines = [
        f"draft      {draft['checkpoint']} ({draft['architecture']}, "
        f"{draft['num_speculative_tokens']} tokens per step)",
        f"target     {result['target']['model']}",
        f"engine     {result['engine']['name']} {result['engine']['version']}",
        "",
        f"{'prompts':<12}{'count':>7}{'steps':>9}{'accept_len':>12}  95% CI",
        f"{'all':<12}{summary['prompts']:>7}{summary['steps']:>9}"
        f"{summary['acceptance_length']:>12.3f}  {_range(summary['ci95'])}",
    ]
    for source, row in summary["sources"].items():
        lines.append(
            f"{source:<12}{row['prompts']:>7}{row['steps']:>9}"
            f"{_number(row['acceptance_length']):>12}"
        )
    positions = summary["per_position"]
    lines += [
        "",
        "position           "
        + "".join(f"{i:>7}" for i in range(1, len(positions["per_step"]) + 1)),
        "accepted           " + "".join(f"{_number(x):>7}" for x in positions["per_step"]),
        "  if all before are" + "".join(f"{_number(x):>7}" for x in positions["given_prefix"]),
    ]
    if parity := result["parity"]:
        lines.append("")
        for label, row in (
            ("speculation and baseline", parity["speculative_vs_baseline"]),
            ("two baseline runs", parity["baseline_vs_baseline"]),
        ):
            where = row["median_first_difference"]
            suffix = "" if where is None else f", others differ from token {where:.0f} (median)"
            lines.append(f"same output, {label}: {row['identical']}/{row['responses']}{suffix}")
    if summary["verified_tokens"] < summary["draft_tokens"]:
        lines.append(
            f"\nWARNING: the target verified {summary['verified_tokens']} of "
            f"{summary['draft_tokens']} draft tokens. The server skips some, for example with "
            "adaptive verification, which lowers the acceptance length."
        )
    if summary["accepted_tokens"] == 0:
        lines.append(
            "\nWARNING: no draft token was ever accepted. Check that the draft belongs to this "
            "target and that its feature layers are the ones it was trained on."
        )
    return "\n".join(lines)


def format_comparison(comparison: dict) -> str:
    lines = [
        f"A  {comparison['a']['checkpoint']}",
        f"B  {comparison['b']['checkpoint']}",
        "",
        f"{'prompts':<12}{'count':>7}{'A':>9}{'B':>9}{'B - A':>9}  95% CI (paired by prompt)",
    ]
    for source, row in {"all": comparison["overall"], **comparison["sources"]}.items():
        lines.append(
            f"{source:<12}{row['prompts']:>7}{_number(row['a']):>9}{_number(row['b']):>9}"
            f"{_number(row['difference'], sign=True):>9}  {_range(row['ci95'], sign=True)}"
        )
    for name, (x, y) in comparison["other_differences"].items():
        lines.append(f"WARNING: {name} also differs: {x} and {y}")
    return "\n".join(lines)


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1) + "\n")
    os.replace(temporary, path)


# ── Commands ─────────────────────────────────────────────────────────────────


def _command_output(command: list[str]) -> Optional[str]:
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=True, cwd=ROOT)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def resolve_target_revision(target: str, revision: Optional[str]) -> Optional[str]:
    """The commit of a Hub target, so that the server loads and the result records the same one."""
    if Path(target).is_dir():
        return None
    try:
        return HfApi().model_info(target, revision=revision).sha
    except Exception as e:  # offline, gated or mirrored: the server may still have it cached
        print(f"WARNING: could not resolve the commit of {target}: {e}", file=sys.stderr)
        return revision


def check_engine_args(engine: Engine, extra_args: list[str]) -> None:
    for arg in extra_args:
        name = arg.split("=")[0].replace("_", "-")
        for reserved in engine.reserved_args:
            # argparse also accepts a shortened flag. --tokenizer is a flag of its own.
            shortened = len(name) > 3 and reserved.startswith(name) and name != "--tokenizer"
            if name.startswith(reserved) or shortened:
                hint = ". Use --target-revision" if "revision" in reserved else ""
                raise BenchmarkError(
                    f"--engine-args cannot set {arg}: the benchmark controls it{hint}"
                )


def training_config(source: Path, convert_args: list[str]) -> Path:
    """The config the converter will read for a training checkpoint."""
    parser = argparse.ArgumentParser(add_help=False)
    for flag in ("--config", "--input-dir", "--output-dir"):
        parser.add_argument(flag)
    given, _ = parser.parse_known_args(convert_args)
    if given.input_dir is not None or given.output_dir is not None:
        raise BenchmarkError("--convert-args cannot set --input-dir or --output-dir")
    path = Path(given.config) if given.config else source / "config.json"
    if not path.is_file():
        # The converter could make one up from the target, but only for EAGLE-3.
        raise BenchmarkError(
            f"{path} does not exist. Pass the config the draft was trained with: "
            '--convert-args "--config path/to/draft_config.json"'
        )
    return path


def run(args: argparse.Namespace) -> dict:
    exports: list[Path] = []
    try:
        return _run(args, exports)
    except BaseException:
        for export in exports:  # made by this run, and several GB each
            shutil.rmtree(export, ignore_errors=True)
        raise


def _run(args: argparse.Namespace, exports: list[Path]) -> dict:
    engine = ENGINES[args.engine]()
    http = Http(args.request_timeout)
    extra_args = shlex.split(args.engine_args)
    sampling = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "samples_per_prompt": args.samples_per_prompt,
        "chat_template_kwargs": json.loads(args.chat_template_kwargs),
    }
    if args.temperature == 0 and args.samples_per_prompt > 1:
        raise BenchmarkError("--samples-per-prompt needs --temperature above 0")
    if args.check_parity and args.temperature != 0:
        raise BenchmarkError("--check-parity compares greedy outputs, so it needs --temperature 0")
    if args.base_url and extra_args:
        raise BenchmarkError("--engine-args only applies to a server this tool starts")
    if args.check_parity and bool(args.base_url) != bool(args.baseline_url):
        raise BenchmarkError("--check-parity with --base-url needs --baseline-url, and vice versa")
    check_engine_args(engine, extra_args)

    output = Path(args.output_dir)
    result_path = output / "result.json"
    if result_path.exists() and not args.force:
        raise BenchmarkError(f"{result_path} exists. Use --force to replace it")

    prompts = load_prompt_file(args.prompts) if args.prompts else load_default_prompts()
    if args.limit_per_source:
        prompts = limit_per_source(prompts, args.limit_per_source)

    source = resolve_checkpoint(args.checkpoint)
    convert = is_training_checkpoint(source)
    convert_args = shlex.split(args.convert_args)
    if convert:
        engine.check_architecture(json.loads(training_config(source, convert_args).read_text()))

    output.mkdir(parents=True, exist_ok=True)
    conversion = None
    draft = source
    if convert:
        # A new directory each time: nothing is overwritten and no stale export is measured.
        draft = Path(tempfile.mkdtemp(prefix="draft_hf_", dir=output))
        exports.append(draft)
        conversion = convert_checkpoint(source, draft, engine.convert_args, convert_args)
    draft = draft.resolve()
    checksum = draft_sha256(draft)
    config = json.loads((draft / "config.json").read_text())
    speculation = engine.speculation(draft, config, args.num_speculative_tokens)
    num_tokens = speculation["num_speculative_tokens"]
    revision = args.target_revision
    if not args.base_url:
        revision = resolve_target_revision(args.target, revision)

    commands = []
    logs = []
    started = datetime.now(timezone.utc)

    @contextlib.contextmanager
    def server(attached: Optional[str], spec: Optional[dict], name: str) -> Iterator[str]:
        if attached:
            yield attached.rstrip("/")
            return
        port = _free_port()
        command = engine.serve_command(args.target, revision, port, spec) + extra_args
        commands.append(shlex.join(command))
        # One log per run, so that a kept result keeps its own.
        log = output / f"{name}_{started:%Y%m%dT%H%M%S%f}.log"
        logs.append(log.name)
        with launched_server(engine, command, port, log, args.server_timeout) as url:
            yield url

    def generate(url: str) -> list[tuple[Prompt, int, Completion]]:
        model, root = engine.served_model(http, url)
        if args.target not in (model, root):
            raise BenchmarkError(f"{url} serves {root}, not {args.target}")
        return generate_all(engine, http, url, model, prompts, sampling, args.concurrency)

    with server(args.base_url, speculation, "server") as url:
        version = engine.version(http, url)
        before = engine.counters(http, url)
        if before is None:
            raise BenchmarkError(
                f"{url} exports no speculation counters: speculation is off, or the server runs "
                "with --disable-log-stats"
            )
        results = generate(url)
        for prompt, _, completion in results:
            check_request(f"prompt {prompt.id}", completion, num_tokens)
        records = request_records(results)
        expected = Counters(
            sum(r["steps"] for r in records),
            sum(r["draft_tokens"] for r in records),
            sum(r["accepted_tokens"] for r in records),
        )
        check_server_totals(engine, http, url, before, expected, timeout=10)
    summary = summarize(records)

    parity = None
    if args.check_parity:
        with server(args.baseline_url, None, "baseline") as url:
            if engine.counters(http, url) is not None:
                raise BenchmarkError(f"the baseline server at {url} speculates too")
            baseline, repeat = generate(url), generate(url)
        inputs = [[c.prompt_token_ids for _, _, c in rows] for rows in (results, baseline, repeat)]
        if inputs[0] != inputs[1] or inputs[1] != inputs[2]:
            raise BenchmarkError(
                "the baseline server tokenized the prompts differently, so its chat template or "
                "tokenizer is not the same"
            )
        outputs = [[c.token_ids for _, _, c in rows] for rows in (results, baseline, repeat)]
        parity = {
            "speculative_vs_baseline": compare_outputs(outputs[1], outputs[0]),
            "baseline_vs_baseline": compare_outputs(outputs[1], outputs[2]),
        }

    result = {
        "schema_version": 1,
        "created": started.isoformat(timespec="seconds"),
        "definition": DEFINITION,
        "torchspec": {
            "version": (ROOT / "version.txt").read_text().strip(),
            "commit": _command_output(["git", "rev-parse", "HEAD"]),
        },
        "draft": {
            "checkpoint": args.checkpoint,
            "sha256": checksum,
            "architecture": config["architectures"][0],
            "num_speculative_tokens": num_tokens,
            "conversion": conversion,
        },
        "target": {"model": args.target, "revision": revision},
        "engine": {
            "name": engine.name,
            "version": version,
            # An attached server's draft and flags are the caller's word, not checked here.
            "attached": bool(args.base_url),
            "commands": commands,
            "extra_args": extra_args,
            "logs": logs,
        },
        "gpus": None
        if args.base_url
        else _command_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
        ),
        "sampling": sampling,
        "concurrency": args.concurrency,
        "prompts": {
            "name": args.prompts or PROMPT_SET_NAME,
            "sha256": prompts_sha256(prompts),
            "sources": None if args.prompts else PROMPT_SOURCES,
        },
        "summary": summary,
        "parity": parity,
        "requests": records,
    }
    write_json(result_path, result)
    exports.clear()  # the saved result refers to the export
    print(f"\n{format_run(result)}\n\nwrote {result_path}")
    return result


def compare(args: argparse.Namespace) -> dict:
    a, b = (json.loads(Path(path).read_text()) for path in (args.a, args.b))
    comparison = compare_results(a, b)
    if args.output:
        write_json(Path(args.output), comparison)
    print(format_comparison(comparison))
    return comparison


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("run", help="benchmark one draft checkpoint")
    p.set_defaults(func=run)
    p.add_argument(
        "--checkpoint",
        required=True,
        help="Training checkpoint (converted first), exported draft directory, or Hub repo",
    )
    p.add_argument("--target", required=True, help="Target model, a Hub id or a local path")
    p.add_argument("--target-revision", help="Hub revision of the target (default: main)")
    p.add_argument("--output-dir", required=True, help="Directory for result.json and server logs")
    p.add_argument("--force", action="store_true", help="Replace an existing result.json")
    p.add_argument("--engine", choices=sorted(ENGINES), default="vllm")
    p.add_argument(
        "--num-speculative-tokens",
        type=_positive,
        help="Draft tokens per step (default: the trained block, or "
        f"{VllmEngine.DEFAULT_EAGLE3_TOKENS} for EAGLE-3)",
    )
    p.add_argument("--engine-args", default="", help="Extra server flags, as one quoted string")
    p.add_argument(
        "--convert-args", default="", help="Extra convert_to_hf.py flags, as one quoted string"
    )
    p.add_argument("--base-url", help="Use this running server instead of starting one")
    p.add_argument("--server-timeout", type=float, default=1800, help="Seconds to wait for a start")
    p.add_argument("--request-timeout", type=float, default=600, help="Seconds per request")
    p.add_argument("--concurrency", type=_positive, default=16)

    g = p.add_argument_group("prompts and sampling")
    g.add_argument("--prompts", help="JSONL file with 'prompt' and optional 'id' and 'source'")
    g.add_argument("--limit-per-source", type=_positive, help="First N prompts of each source")
    g.add_argument("--max-tokens", type=_positive, default=512)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--top-p", type=float, default=1.0)
    g.add_argument("--samples-per-prompt", type=_positive, default=1)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument(
        "--chat-template-kwargs", default="{}", help="JSON, such as '{\"enable_thinking\": false}'"
    )

    g = p.add_argument_group("greedy parity")
    g.add_argument(
        "--check-parity",
        action="store_true",
        help="Also run the target without speculation and count identical outputs",
    )
    g.add_argument("--baseline-url", help="Server without speculation, for use with --base-url")

    p = commands.add_parser("compare", help="paired difference of two results")
    p.set_defaults(func=compare)
    p.add_argument("a", help="result.json of the reference")
    p.add_argument("b", help="result.json of the candidate")
    p.add_argument("--output", help="Also write the comparison as JSON")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except BenchmarkError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
