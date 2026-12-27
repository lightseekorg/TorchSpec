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


import argparse
import json
import os
import shutil
import stat
import sys
import threading
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tests.fake_vllm_server import FakeVllm
from tools import benchmark_acceptance as bench

PROMPTS = [("a", "x"), ("a", "xy"), ("a", "xyz"), ("b", "pq"), ("b", "pqr"), ("b", "p")]


@pytest.fixture
def draft(tmp_path):
    path = tmp_path / "draft"
    path.mkdir()
    write_config(path, "LlamaForCausalLMEagle3")
    save_file({"w": torch.zeros(2)}, path / "model.safetensors")
    return path


@pytest.fixture
def prompt_file(tmp_path):
    path = tmp_path / "prompts.jsonl"
    rows = [{"id": str(i), "source": s, "prompt": p} for i, (s, p) in enumerate(PROMPTS)]
    path.write_text("\n".join(map(json.dumps, rows)))
    return path


@pytest.fixture
def serve():
    servers = []

    def start(**kwargs):
        server = FakeVllm(**kwargs)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def fake_vllm_binary(tmp_path, monkeypatch):
    """A ``vllm`` command on PATH that starts the fake server."""
    binary = tmp_path / "bin" / "vllm"
    binary.parent.mkdir()
    script = Path(__file__).with_name("fake_vllm_server.py")
    binary.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{binary.parent}{os.pathsep}{os.environ['PATH']}")


def write_config(path, architecture, **fields):
    (path / "config.json").write_text(json.dumps({"architectures": [architecture], **fields}))


def run_args(draft, prompt_file, output, *extra):
    return [
        "run",
        *("--checkpoint", str(draft)),
        *("--target", "target"),
        *("--prompts", str(prompt_file)),
        *("--output-dir", str(output)),
        *("--num-speculative-tokens", "3"),
        *extra,
    ]


def run(draft, prompt_file, output, *extra):
    assert bench.main(run_args(draft, prompt_file, output, *extra)) == 0
    return json.loads((output / "result.json").read_text())


def fails(capsys, draft, prompt_file, output, *extra):
    assert bench.main(run_args(draft, prompt_file, output, *extra)) == 1
    assert not (output / "result.json").exists()
    return capsys.readouterr().err


# ── A whole run ──────────────────────────────────────────────────────────────


def test_attached_run_reports_the_engines_raw_counts(draft, prompt_file, serve, tmp_path, capsys):
    server = serve()
    result = run(draft, prompt_file, tmp_path / "out", "--base-url", server.url)

    histogram = [0] * 4
    for _, text in PROMPTS:
        for i in range(8 + len(text) % 3):
            histogram[i % 4] += 1
    steps = sum(histogram)
    accepted = sum(j * n for j, n in enumerate(histogram))
    summary = result["summary"]
    assert summary["steps"] == steps
    assert summary["accepted_tokens"] == accepted
    assert summary["acceptance_length"] == pytest.approx(1 + accepted / steps)
    assert summary["ci95"][0] <= summary["acceptance_length"] <= summary["ci95"][1]
    assert summary["per_position"]["per_step"] == pytest.approx(
        [sum(histogram[j:]) / steps for j in (1, 2, 3)]
    )
    assert summary["per_position"]["given_prefix"] == pytest.approx(
        [sum(histogram[j:]) / sum(histogram[j - 1 :]) for j in (1, 2, 3)]
    )
    assert summary["prompts"] == summary["requests"] == len(PROMPTS)
    assert set(summary["sources"]) == {"a", "b"}

    assert result["draft"]["sha256"] == bench.draft_sha256(draft)
    assert result["engine"]["version"] == "0.35.0"
    assert result["engine"]["attached"] is True
    assert "1 + accepted draft tokens" in result["definition"]
    assert f"{summary['acceptance_length']:.3f}" in capsys.readouterr().out

    body = server.bodies[0]
    assert body["model"] == "served"
    assert (body["temperature"], body["repetition_penalty"]) == (0.0, 1.0)


def test_totals_before_the_run_are_not_counted(draft, prompt_file, serve, tmp_path):
    server = serve()
    server.totals = [1000, 3000, 500]
    run(draft, prompt_file, tmp_path / "out", "--base-url", server.url)


def test_sampling_uses_one_seed_per_sample(draft, prompt_file, serve, tmp_path):
    server = serve()
    extra = ["--temperature", "0.8", "--samples-per-prompt", "2", "--seed", "5"]
    result = run(draft, prompt_file, tmp_path / "out", "--base-url", server.url, *extra)
    assert result["summary"]["requests"] == 2 * result["summary"]["prompts"]
    assert sorted(b["seed"] for b in server.bodies) == [5] * 6 + [6] * 6


def test_launched_run_with_parity(draft, prompt_file, fake_vllm_binary, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "resolve_target_revision", lambda target, revision: "abc123")
    result = run(draft, prompt_file, tmp_path / "out", "--check-parity")
    speculative, baseline = result["engine"]["commands"]
    assert "--per-request-spec-decode-metrics summary" in speculative
    assert "--no-enable-prefix-caching" in speculative and "--revision abc123" in speculative
    assert "speculative" not in baseline
    assert result["target"]["revision"] == "abc123"
    parity = result["parity"]
    assert parity["baseline_vs_baseline"]["identical"] == len(PROMPTS)
    assert parity["speculative_vs_baseline"]["responses"] == len(PROMPTS)

    logs = result["engine"]["logs"]
    assert len(logs) == 2 and all((tmp_path / "out" / log).is_file() for log in logs)
    again = run(draft, prompt_file, tmp_path / "out", "--force")
    assert not set(logs) & set(again["engine"]["logs"])
    assert all((tmp_path / "out" / log).is_file() for log in logs)


def test_server_that_exits_is_reported(draft, prompt_file, fake_vllm_binary, tmp_path, capsys):
    extra = ["--target-revision", "x", "--engine-args", "--fault crash"]
    # A local target needs no Hub lookup.
    (tmp_path / "model").mkdir()
    args = run_args(draft, prompt_file, tmp_path / "out", *extra)
    args[args.index("--target") + 1] = str(tmp_path / "model")
    assert bench.main(args) == 1
    err = capsys.readouterr().err
    assert "the server exited with 1" in err and "out of memory" in err


def test_launched_server_is_stopped_after_a_failure(tmp_path, fake_vllm_binary):
    engine, port = bench.VllmEngine(), bench._free_port()
    command = engine.serve_command("target", None, port, None)
    with pytest.raises(RuntimeError, match="boom"):
        with bench.launched_server(engine, command, port, tmp_path / "log", 60) as url:
            assert engine.ready(bench.Http(5), url)
            raise RuntimeError("boom")
    assert not engine.ready(bench.Http(5), url)


# ── Faults ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "fault, message",
    [
        ("no_metrics", "returned no acceptance statistics"),
        ("one_missing", "returned no acceptance statistics"),
        ("inactive", "speculation was not active"),
        ("no_drafts", "proposed no tokens"),
        ("uncovered", "without a verification step"),
        ("overcounted", "more tokens than the response has"),
        ("lost_counter", "missing from the counters"),
        ("http_error", "prompt too long"),
    ],
)
def test_untrustworthy_runs_fail(
    draft, prompt_file, serve, tmp_path, capsys, monkeypatch, fault, message
):
    check = bench.check_server_totals
    monkeypatch.setattr(bench, "check_server_totals", lambda *a, timeout: check(*a, timeout=0.1))
    url = serve(fault=fault).url
    assert message in fails(capsys, draft, prompt_file, tmp_path / "out", "--base-url", url)


def test_server_without_speculation_fails(draft, prompt_file, serve, tmp_path, capsys):
    err = fails(capsys, draft, prompt_file, tmp_path / "out", "--base-url", serve(k=0).url)
    assert "exports no speculation counters" in err


def test_server_with_other_settings_fails(draft, prompt_file, serve, tmp_path, capsys):
    err = fails(capsys, draft, prompt_file, tmp_path / "o1", "--base-url", serve(k=4).url)
    assert "drafts 4 tokens per step, not 3" in err
    err = fails(capsys, draft, prompt_file, tmp_path / "o2", "--base-url", serve(model="m").url)
    assert "serves m, not target" in err


def test_never_accepting_is_a_result_with_a_warning(draft, prompt_file, serve, tmp_path, capsys):
    url = serve(fault="never_accepts").url
    result = run(draft, prompt_file, tmp_path / "out", "--base-url", url)
    assert result["summary"]["acceptance_length"] == 1.0
    assert "no draft token was ever accepted" in capsys.readouterr().out


def test_parity_reports_different_outputs(draft, prompt_file, serve, tmp_path):
    speculative, baseline = serve(), serve(k=0)
    extra = ["--base-url", speculative.url, "--check-parity", "--baseline-url", baseline.url]
    result = run(draft, prompt_file, tmp_path / "out", *extra)
    assert result["parity"]["speculative_vs_baseline"]["identical"] < len(PROMPTS)
    assert bench.compare_outputs([[1, 2, 3], [1, 2]], [[1, 9, 3], [1, 2]]) == {
        "responses": 2,
        "identical": 1,
        "median_first_difference": 1.0,
    }


def test_parity_rejects_a_speculating_baseline(draft, prompt_file, serve, tmp_path, capsys):
    extra = ["--base-url", serve().url, "--check-parity", "--baseline-url", serve().url]
    err = fails(capsys, draft, prompt_file, tmp_path / "out", *extra)
    assert "speculates too" in err


def test_parity_rejects_other_prompt_tokens(draft, prompt_file, serve, tmp_path, capsys):
    baseline = serve(k=0, fault="other_template")
    extra = ["--base-url", serve().url, "--check-parity", "--baseline-url", baseline.url]
    err = fails(capsys, draft, prompt_file, tmp_path / "out", *extra)
    assert "tokenized the prompts differently" in err


def test_existing_result_is_kept_without_force(draft, prompt_file, serve, tmp_path, capsys):
    url = serve().url
    run(draft, prompt_file, tmp_path / "out", "--base-url", url)
    args = run_args(draft, prompt_file, tmp_path / "out", "--base-url", url)
    assert bench.main(args) == 1
    assert "--force" in capsys.readouterr().err
    assert bench.main([*args, "--force"]) == 0

    result = tmp_path / "out" / "result.json"
    before = result.read_bytes()
    write_config(draft, "DFlashDraftModel")
    i = args.index("--num-speculative-tokens")
    assert bench.main([*args[:i], *args[i + 2 :], "--force"]) == 1
    assert "does not record the block size" in capsys.readouterr().err
    assert result.read_bytes() == before


# ── Drafts ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("architecture", ["LlamaForCausalLMEagle4", "SomethingElse"])
def test_unsupported_draft_fails_before_the_server(
    draft, prompt_file, tmp_path, capsys, architecture
):
    write_config(draft, architecture)
    err = fails(capsys, draft, prompt_file, tmp_path / "out")
    assert f"vLLM cannot serve a {architecture} draft" in err


@pytest.mark.parametrize(
    "architecture, fields, requested, method, tokens",
    [
        ("LlamaForCausalLMEagle3", {}, None, "eagle3", 5),
        ("LlamaForCausalLMEagle3", {}, 3, "eagle3", 3),
        ("DFlashDraftModel", {"block_size": 16}, None, "dflash", 15),
        ("DFlashDraftModel", {}, 15, "dflash", 15),
        ("DFlash2DraftModel", {"dflash_config": {"block_size": 8}}, None, "dflash", 7),
        ("Qwen3DSparkModel", {"block_size": 7}, None, "dspark", 7),
        ("Qwen3DSparkModel", {"block_size": 7}, 4, "dspark", 4),
        ("DSparkDraftModel", {"block_size": 7, "model_type": "qwen3"}, None, "dspark", 7),
    ],
)
def test_speculation_settings(tmp_path, architecture, fields, requested, method, tokens):
    config = {"architectures": [architecture], **fields}
    spec = bench.VllmEngine().speculation(tmp_path, config, requested)
    assert (spec["method"], spec["num_speculative_tokens"]) == (method, tokens)


def test_generic_dspark_name_needs_the_qwen3_type(tmp_path):
    config = {"architectures": ["DSparkDraftModel"], "block_size": 7, "model_type": "other"}
    with pytest.raises(bench.BenchmarkError, match="as DeepSeek-V4 unless"):
        bench.VllmEngine().speculation(tmp_path, config, None)


def test_block_drafts_need_a_known_block(tmp_path):
    engine = bench.VllmEngine()
    with pytest.raises(bench.BenchmarkError, match="does not record the block size"):
        engine.speculation(tmp_path, {"architectures": ["DFlashDraftModel"]}, None)
    config = {"architectures": ["Qwen3DSparkModel"], "block_size": 7}
    with pytest.raises(bench.BenchmarkError, match="exceeds the 7 tokens"):
        engine.speculation(tmp_path, config, 8)


def test_draft_hash_follows_the_weights(draft):
    before = bench.draft_sha256(draft)
    assert bench.draft_sha256(draft) == before
    save_file({"w": torch.ones(2)}, draft / "model.safetensors")
    assert bench.draft_sha256(draft) != before


def test_draft_with_bin_weights(tmp_path):
    write_config(tmp_path, "LlamaForCausalLMEagle3")
    with pytest.raises(bench.BenchmarkError, match="neither a training checkpoint"):
        bench.draft_sha256(tmp_path)
    (tmp_path / "pytorch_model.bin").write_bytes(b"x")
    assert [f.name for f in bench.draft_files(tmp_path)] == ["config.json", "pytorch_model.bin"]


def test_training_checkpoint_is_converted_first(draft, prompt_file, serve, tmp_path, monkeypatch):
    checkpoint = tmp_path / "iter_1"
    (checkpoint / "model").mkdir(parents=True)
    (checkpoint / "model" / ".metadata").touch()
    # What training records: a model type the engine does not know. The converter renames it.
    write_config(checkpoint, "DSparkDraftModel", model_type="qwen3_dspark", block_size=3)
    write_config(draft, "DSparkDraftModel", model_type="qwen3", block_size=3)
    earlier = tmp_path / "out" / "draft_hf"
    earlier.mkdir(parents=True)
    (earlier / "keep").touch()
    commands = []

    def convert(command, **kwargs):
        commands.append(command)
        shutil.copytree(draft, command[command.index("--output-dir") + 1], dirs_exist_ok=True)
        return argparse.Namespace(returncode=0)

    monkeypatch.setattr(bench.subprocess, "run", convert)
    monkeypatch.setattr(bench, "_command_output", lambda command: None)
    extra = ["--base-url", serve().url, "--convert-args", "--dtype bfloat16"]
    result = run(checkpoint, prompt_file, tmp_path / "out", *extra)
    assert commands[0][1].endswith("convert_to_hf.py")
    assert commands[0][-3:] == ["--vllm", "--dtype", "bfloat16"]
    assert result["draft"]["checkpoint"] == str(checkpoint)
    assert "--input-dir" in result["draft"]["conversion"]

    run(checkpoint, prompt_file, tmp_path / "out", *extra, "--force")
    outputs = [c[c.index("--output-dir") + 1] for c in commands]
    assert len(set(outputs)) == 2 and all(Path(o).is_dir() for o in outputs)
    assert (earlier / "keep").exists()


def test_training_checkpoint_needs_its_config(prompt_file, tmp_path, capsys):
    # The files checkpoint.save writes: no config.json.
    checkpoint = tmp_path / "iter_1"
    (checkpoint / "model").mkdir(parents=True)
    (checkpoint / "model" / ".metadata").touch()
    (checkpoint / "meta.json").write_text("{}")
    # The converter would invent an EAGLE-3 config from the target, whatever the draft is.
    for convert_args in ("", "--target-model-path target"):
        err = fails(
            capsys, checkpoint, prompt_file, tmp_path / "out", "--convert-args", convert_args
        )
        assert '--convert-args "--config' in err
    # With an empty --output-dir the converter would write next to the checkpoint.
    for option in ("--output-dir x", "--output-dir=", "--input-dir="):
        err = fails(capsys, checkpoint, prompt_file, tmp_path / "out", f"--convert-args={option}")
        assert "cannot set --input-dir or --output-dir" in err


def test_unsupported_training_checkpoint_is_not_converted(
    prompt_file, tmp_path, capsys, monkeypatch
):
    checkpoint = tmp_path / "iter_1"
    (checkpoint / "model").mkdir(parents=True)
    (checkpoint / "model" / ".metadata").touch()
    write_config(tmp_path, "LlamaForCausalLMEagle4")
    monkeypatch.setattr(bench, "convert_checkpoint", None)
    extra = ["--convert-args", f"--config {tmp_path / 'config.json'}"]
    err = fails(capsys, checkpoint, prompt_file, tmp_path / "out", *extra)
    assert "cannot serve a LlamaForCausalLMEagle4 draft" in err


def test_failed_run_removes_only_its_own_export(
    draft, prompt_file, serve, tmp_path, capsys, monkeypatch
):
    checkpoint = tmp_path / "iter_1"
    (checkpoint / "model").mkdir(parents=True)
    (checkpoint / "model" / ".metadata").touch()
    write_config(checkpoint, "LlamaForCausalLMEagle3")
    earlier = tmp_path / "out" / "draft_hf_earlier"
    earlier.mkdir(parents=True)

    def convert(source, output, *args):
        shutil.copytree(draft, output, dirs_exist_ok=True)
        return "convert"

    monkeypatch.setattr(bench, "convert_checkpoint", convert)
    url = serve(fault="no_metrics").url
    fails(capsys, checkpoint, prompt_file, tmp_path / "out", "--base-url", url)
    assert list((tmp_path / "out").glob("draft_hf_*")) == [earlier]
    assert checkpoint.exists()

    # A saved result keeps its draft, even if printing the table fails.
    def broken_table(result):
        raise UnicodeEncodeError("ascii", "é", 0, 1, "not in the terminal's encoding")

    monkeypatch.setattr(bench, "format_run", broken_table)
    with pytest.raises(UnicodeEncodeError):
        run(checkpoint, prompt_file, tmp_path / "out", "--base-url", serve().url)
    assert (tmp_path / "out" / "result.json").is_file()
    assert len(list((tmp_path / "out").glob("draft_hf_*"))) == 2


@pytest.mark.parametrize(
    "flag",
    [
        "--speculative-config={}",
        "--speculative_config={}",
        "-sc {}",
        "--spec-model x",
        "--enable-prefix-caching",
        "--enable-prefix",
        "--port 1",
        "--revision main",
        "--tokenizer-revision main",
        "--tokenizer-rev main",
    ],
)
def test_engine_args_cannot_change_the_measurement(draft, prompt_file, tmp_path, capsys, flag):
    err = fails(capsys, draft, prompt_file, tmp_path / "out", f"--engine-args={flag}")
    assert "the benchmark controls it" in err
    assert ("--target-revision" in err) == ("rev" in flag)


def test_ordinary_engine_args_are_allowed():
    args = (
        "--tensor-parallel-size 4 --gpu-memory-utilization=0.8 --enforce-eager --max-model-len -1"
        " --tokenizer x --tokenizer-mode auto --specialize-active-lora"
    )
    bench.check_engine_args(bench.VllmEngine(), args.split())


# ── Statistics and comparison ────────────────────────────────────────────────


def record(prompt, steps, accepted, source="s"):
    return {
        "prompt_id": prompt,
        "sample": 0,
        "prompt_sha256": prompt,
        "source": source,
        "steps": steps,
        "accepted_tokens": accepted,
    }


def test_interval_is_clustered_by_prompt():
    rows = [record(str(i), 10, i % 5 * 5) for i in range(20)]
    values = [[r["steps"], r["accepted_tokens"]] for r in rows]

    def width(rows):
        prompts = bench._by_prompt(rows)
        sums = bench._bootstrap_sums(
            bench.np.array([p[1:] for p in prompts.values()], float), ["s"] * len(prompts)
        )
        low, high = bench._interval(1 + sums[:, 1] / sums[:, 0])
        return high - low

    # Four copies of every sample carry no new information about the prompts.
    assert width(rows * 4) == pytest.approx(width(rows))
    # Matches the analytic standard error of a ratio with equal weights.
    rates = bench.np.array([a / s for s, a in values])
    assert width(rows) == pytest.approx(2 * 1.96 * rates.std() / len(rates) ** 0.5, rel=0.05)


@pytest.fixture
def two_results(draft, prompt_file, serve, tmp_path):
    extra = ["--base-url", serve().url]
    a = run(draft, prompt_file, tmp_path / "a", *extra)
    b = run(draft, prompt_file, tmp_path / "b", "--base-url", serve(shift=1).url)
    return a, b


def test_compare_pairs_by_prompt(two_results, tmp_path, capsys):
    a, b = two_results
    out = tmp_path / "comparison.json"
    paths = [str(tmp_path / x / "result.json") for x in "ab"]
    assert bench.main(["compare", *paths, "--output", str(out)]) == 0
    overall = json.loads(out.read_text())["overall"]
    expected = b["summary"]["acceptance_length"] - a["summary"]["acceptance_length"]
    assert expected != 0
    assert overall["difference"] == pytest.approx(expected)
    assert overall["ci95"][0] <= expected <= overall["ci95"][1]
    assert "paired by prompt" in capsys.readouterr().out

    same = bench.compare_results(a, a)["overall"]
    assert (same["difference"], same["ci95"]) == (0.0, [0.0, 0.0])


def test_pairing_removes_the_spread_between_prompts():
    a = [record(str(i), 100, 20 * i) for i in range(10)]
    b = [record(str(i), 100, 20 * i + 10) for i in range(10)]
    shared = {
        "schema_version": 1,
        "prompts": {"sha256": "p"},
        "sampling": {},
        "target": {"model": "t", "revision": None},
        "engine": {"name": "vllm", "version": "1", "extra_args": []},
        "draft": {"num_speculative_tokens": 3},
        "concurrency": 1,
        "gpus": None,
    }
    overall = bench.compare_results({**shared, "requests": a}, {**shared, "requests": b})["overall"]
    assert overall["ci95"] == pytest.approx([0.1, 0.1])


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r["prompts"].update(sha256="x"), "different prompts"),
        (lambda r: r["sampling"].update(max_tokens=1), "sampling is"),
        (lambda r: r["target"].update(model="x"), "different targets"),
        (lambda r: r["requests"][0].update(prompt_sha256="x"), "tokenized differently"),
        (lambda r: r["requests"].pop(), "different samples"),
        (lambda r: r["requests"].append(r["requests"][0]), "duplicate samples"),
    ],
)
def test_compare_refuses_unpaired_runs(two_results, change, message):
    a, b = two_results
    change(b)
    with pytest.raises(bench.BenchmarkError, match=message):
        bench.compare_results(a, b)


def test_compare_checks_every_sample(draft, prompt_file, serve, tmp_path):
    extra = ["--base-url", serve().url, "--temperature", "1", "--samples-per-prompt", "2"]
    a = run(draft, prompt_file, tmp_path / "a", *extra)
    b = json.loads(json.dumps(a))
    first = b["requests"][0]
    assert first["sample"] == 0
    first["prompt_sha256"] = "x"
    with pytest.raises(bench.BenchmarkError, match="tokenized differently"):
        bench.compare_results(a, b)


def test_compare_accepts_the_same_prompts_from_another_path(two_results):
    a, b = two_results
    b["prompts"]["name"] = "/elsewhere/prompts.jsonl"
    assert bench.compare_results(a, b)["overall"]["prompts"] == len(PROMPTS)


def test_interval_keeps_the_mix_of_sources():
    # Sources differ a lot, prompts within the only larger source do not.
    values = bench.np.array([[10, 0], [10, 0], [10, 30]], float)
    assert set(bench._bootstrap_sums(values, ["a", "a", "b"])[:, 1]) == {30.0}
    assert bench._can_resample(["a", "a", "b"])
    assert not bench._can_resample(["a", "b"])


def test_compare_names_other_differences(two_results):
    a, b = two_results
    b["engine"]["version"] = "0.36.0"
    comparison = bench.compare_results(a, b)
    assert comparison["other_differences"] == {"engine version": ["0.35.0", "0.36.0"]}
    assert "WARNING: engine version also differs" in bench.format_comparison(comparison)


# ── Prompts ──────────────────────────────────────────────────────────────────


def test_default_prompts_are_pinned(monkeypatch):
    def rows(path, name, split, revision):
        assert len(revision) == 40
        row = {"prompt": ["first", "second"], "question": "q"}
        if "humaneval" in path:
            row = {"prompt": "def f():\n"}
        return [row] * bench.PROMPTS_PER_SOURCE

    monkeypatch.setattr(bench, "load_dataset", rows)
    with pytest.raises(bench.BenchmarkError, match="differ from the pinned set"):
        bench.load_default_prompts()


def test_prompt_file_is_checked(tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text('{"prompt": "a", "id": 1}\n{"prompt": "b", "id": 1}\n')
    with pytest.raises(bench.BenchmarkError, match="duplicate"):
        bench.load_prompt_file(str(path))
    path.write_text('{"text": "a"}\n')
    with pytest.raises(bench.BenchmarkError, match="p.jsonl:1"):
        bench.load_prompt_file(str(path))


def test_limit_is_per_source(prompt_file):
    prompts = bench.limit_per_source(bench.load_prompt_file(str(prompt_file)), 2)
    assert [p.source for p in prompts] == ["a", "a", "b", "b"]
