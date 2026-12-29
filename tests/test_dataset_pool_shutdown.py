"""The tokenizer pool of ``load_conversation_dataset`` ends inside a process that catches SIGTERM.

A run can hang right after "Tokenizing dataset" reaches 100%. The dataset
loads inside the training controller, a Ray actor, which has a SIGTERM handler.
A forked pool worker inherits that handler, so the signal ``Pool.terminate``
sends does not end a worker that waits on the task queue's read lock, and
``Pool.__exit__`` (which always calls ``terminate``) waits in ``join`` forever.
Whether a worker is left waiting there is a race: ``_help_stuff_finish`` takes
the read lock, never releases it, and drains the inqueue, end-of-work sentinels
included.

Each test runs the real ``load_conversation_dataset`` in a child process that
first installs a SIGTERM handler that returns without raising (what the forked
workers inherit), on a fork pool (stated explicitly, so the test means the same
on macOS and on Pythons whose default start method is not fork), with the stub
character renderer of ``test_renderer_registry``. Anything that can hang runs
under a timeout, and the child's process group is killed afterwards.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not hasattr(os, "fork") or sys.platform == "win32", reason="needs fork and POSIX signals"
)

REPO = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent

CHILD = textwrap.dedent(
    r"""
    import json, multiprocessing as mp, os, signal, sys, time
    from types import SimpleNamespace

    mode, data, cache, num_proc, repeats = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])

    # What a Ray actor's forked pool worker inherits: a SIGTERM handler that returns.
    signal.signal(signal.SIGTERM, lambda signum, frame: None)

    from torchspec.data import dataset
    from torchspec.data.renderers import RENDERER_REGISTRY
    from test_renderer_registry import StubRenderer, StubTokenizer

    RENDERER_REGISTRY.register("stub", StubRenderer, override=True)
    dataset.load_tokenizer = lambda *_a, **_k: StubTokenizer()

    fork = mp.get_context("fork")
    pools = []

    def emit(**fields):
        print(json.dumps(fields), flush=True)

    def fork_pool(*args, **kwargs):  # the default context's Pool, made a fork pool everywhere
        pool = fork.Pool(*args, **kwargs)
        pools.append(pool)
        terminate = pool.terminate

        def recorded_terminate():  # Pool.__exit__ calls this: how many workers are still running?
            emit(event="terminate", alive=sum(worker.exitcode is None for worker in pool._pool))
            terminate()

        pool.terminate = recorded_terminate
        return pool

    dataset.mp = SimpleNamespace(Pool=fork_pool, get_context=mp.get_context)

    if mode == "sigterm":
        real_tqdm = dataset.tqdm

        def after_tokenizing(iterable, **kwargs):
            yield from real_tqdm(iterable, **kwargs)
            # Every result is in and the workers are idle on the task queue.
            victim = pools[-1]._pool[0]
            os.kill(victim.pid, signal.SIGTERM)
            deadline = time.monotonic() + 5.0
            while victim.exitcode is None and time.monotonic() < deadline:
                time.sleep(0.05)
            emit(event="victim", exitcode=victim.exitcode)
            # The victim may have held the queue's read lock, which its death leaves
            # locked, so this pool cannot shut down. The test has its answer: stop here.
            emit(event="done")
            os._exit(0)

        def hooked(iterable=None, *args, **kwargs):
            if kwargs.get("desc") == "Tokenizing dataset":
                return after_tokenizing(iterable, **kwargs)
            return real_tqdm(iterable, *args, **kwargs)

        dataset.tqdm = hooked

    if mode == "raise":
        def planted(item):
            raise ValueError("planted worker failure")

        dataset._tokenize_single = planted

    if mode == "early":
        real_init = dataset._init_pool_worker

        def slow_init(*initargs):  # the load fails while the workers are still here
            time.sleep(1.0)
            real_init(*initargs)

        dataset._init_pool_worker = slow_init

    def args(index):
        return SimpleNamespace(
            train_data_path=data, target_model_path="stub-tokenizer", renderer="stub",
            prompt_key="missing" if mode == "early" else "conversations", max_seq_length=64, num_proc=num_proc,
            cache_dir=os.path.join(cache, str(index)),
        )

    for index in range(repeats):
        try:
            prompts = dataset.load_conversation_dataset(args(index))
        except Exception as exc:
            emit(event="raised", index=index, error=f"{type(exc).__name__}: {exc}")
            continue
        emit(event="loaded", index=index, samples=len(prompts))
    blocked = signal.SIGTERM in signal.pthread_sigmask(signal.SIG_BLOCK, set())
    emit(event="done", sigterm_blocked=blocked)
    """
)


def _data(tmp_path: Path, rows: int = 40) -> Path:
    path = tmp_path / "conversations.jsonl"
    with path.open("w") as f:
        for i in range(rows):
            conversation = [
                {"role": "user", "content": f"question {i}"},
                {"role": "assistant", "content": f"answer {i} " + "x" * (i % 7)},
            ]
            f.write(json.dumps({"id": f"row-{i}", "conversations": conversation}) + "\n")
    return path


def _run(
    tmp_path: Path, mode: str, *, num_proc: int, repeats: int, timeout: float
) -> tuple[list[dict], bool]:
    """Run the child; return its JSON events and whether it timed out (its process group is killed)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO), str(TESTS)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")  # macOS: fork after torch import
    out_path = tmp_path / f"{mode}.out"
    with out_path.open("w") as out:
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                CHILD,
                mode,
                str(_data(tmp_path)),
                str(tmp_path / "cache"),
                str(num_proc),
                str(repeats),
            ],
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            child.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            try:
                os.killpg(child.pid, signal.SIGKILL)  # the child, and any pool worker left behind
            except ProcessLookupError:
                pass
            child.wait()
    events = []
    for line in out_path.read_text().splitlines():
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return events, timed_out


def test_pool_worker_ends_on_sigterm_under_an_inherited_handler(tmp_path):
    """Deterministic: an idle pool worker sent SIGTERM ends (the worker initializer restores the default action).

    Without the fix the worker keeps the handler it inherited, ignores the
    signal and is still alive 5 s later; ``Pool.terminate`` relies on that
    signal to end a worker left waiting on the queue lock.
    """
    events, timed_out = _run(tmp_path, "sigterm", num_proc=2, repeats=1, timeout=60)
    victim = [e for e in events if e["event"] == "victim"]
    assert victim, f"no result from the child (timed out: {timed_out}); events {events}"
    assert victim[0]["exitcode"] == -signal.SIGTERM, victim
    assert not timed_out and events[-1]["event"] == "done", events


def test_dataset_loads_repeatedly_without_hanging_under_an_inherited_handler(tmp_path):
    """The real loader, 20 times in one process with a returning SIGTERM handler, 8 fork workers: every load ends.

    And the normal path needs no signal: when ``Pool.__exit__`` calls
    ``terminate``, every worker has already left on its sentinel
    (``close`` + ``join``). Without that, all 8 are still running there.
    """
    repeats = 20
    events, timed_out = _run(tmp_path, "load", num_proc=8, repeats=repeats, timeout=120)
    loaded = [e for e in events if e["event"] == "loaded"]
    terminations = [e for e in events if e["event"] == "terminate"]
    assert terminations and terminations[0]["alive"] == 0, (
        f"workers still running at terminate: {terminations[:1]}"
    )
    assert not timed_out, f"hung after {len(loaded)} of {repeats} loads; events {events[-3:]}"
    assert [e["samples"] for e in loaded] == [40] * repeats, events
    assert [e["alive"] for e in terminations] == [0] * repeats, terminations


def test_failure_before_worker_init_is_raised_not_hung(tmp_path):
    """Deterministic: a wrong ``prompt_key`` fails the load before the workers have run their initializer.

    The SIGTERM from ``terminate`` must stay pending until the default action is
    restored. If the inherited handler takes it, the worker waits forever.
    """
    events, timed_out = _run(tmp_path, "early", num_proc=2, repeats=1, timeout=20)
    raised = [e for e in events if e["event"] == "raised"]
    assert raised and not timed_out, f"timed out: {timed_out}; events {events}"
    assert "Expected conversation format" in raised[0]["error"]
    assert events[-1] == {"event": "done", "sigterm_blocked": False}, events


def test_worker_error_is_raised_not_hung_under_an_inherited_handler(tmp_path):
    """A worker function that raises: every load returns the error to the caller; none hangs in ``terminate``."""
    repeats = 10
    events, timed_out = _run(tmp_path, "raise", num_proc=8, repeats=repeats, timeout=120)
    raised = [e for e in events if e["event"] == "raised"]
    assert not timed_out, (
        f"hung after {len(raised)} of {repeats} failed loads; events {events[-3:]}"
    )
    assert len(raised) == repeats, events
    assert all(e["error"] == "ValueError: planted worker failure" for e in raised), raised


INIT_ERROR_CHILD = textwrap.dedent(
    r"""
    import functools, multiprocessing as mp, os, sys
    from torchspec.data import dataset

    initializer = {"exception": (os.chdir, "/nonexistent/torchspec-pool-test"), "exit": (sys.exit, "boom")}
    pool = mp.get_context("spawn").Pool(1, initializer=dataset._init_pool_worker, initargs=initializer[sys.argv[1]])
    try:
        next(pool.imap(functools.partial(dataset._run_pool_task, abs), [-1]))
    except BaseException as exc:
        print("RAISED", type(exc).__name__, exc, flush=True)
    pool.terminate()
    """
)


@pytest.mark.parametrize(
    "case, expected",
    [
        # An Exception reaches the parent as itself.
        ("exception", "RAISED FileNotFoundError"),
        # Outside Exception (as a PyO3 panic is): reported, not raised as is.
        ("exit", "RAISED RuntimeError Dataset worker failed to start: SystemExit: boom"),
    ],
)
def test_worker_initializer_error_reaches_the_parent(case, expected):
    """A worker whose initializer raises reports it on its first task; the pool would restart it forever."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    child = subprocess.Popen(
        [sys.executable, "-c", INIT_ERROR_CHILD, case],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        output, _ = child.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)  # the child, and the workers it keeps restarting
        output, _ = child.communicate()
        pytest.fail(f"the pool kept restarting a worker whose initializer failed: {output[-500:]}")
    assert expected in output, output[-2000:]
