# Contributing to TorchSpec

Thank you for your interest in contributing to TorchSpec! This guide will help you get started.

## Development Setup

Source installs compile the bundled tokenizer. Install [Rust/rustup](https://rustup.rs/)
and the pinned toolchain before running the environment installer:

```bash
rustup toolchain install 1.98.0 --profile minimal
```

1. Clone the repository and create the conda environment:

```bash
git clone https://github.com/torchspec-project/TorchSpec.git
cd torchspec
./tools/build_conda.sh
micromamba activate torchspec
```

Or install into your current environment:

```bash
./tools/build_conda.sh current
```

2. Install the dev dependencies:

```bash
pip install -e ".[dev]"
```

The native SMG extension is bundled automatically. See
[installation details](docs/smg-tokenization.md#installation) for wheel builds
and the explicit `dataset.rendering_backend=huggingface` runtime fallback.

3. (Optional) Install Flash Attention for full feature support:

```bash
pip install -e ".[fa]"
```

## Code Style

We use [Ruff](https://docs.astral.sh/ruff/) for linting and formatting. Pre-commit hooks enforce this automatically:

```bash
pre-commit install
```

Key style rules:
- Line length: 100 characters
- Python 3.12+
- Absolute imports only (no relative imports)
- Imports sorted with `isort` (via Ruff)

Run the linter manually:

```bash
ruff check .
ruff format --check .
```

### Comments and docstrings

These apply to new and changed code. Please don't open PRs that only trim existing comments.

- Comment on why, not what: constraints, units, ordering and workarounds.
- Use a one-line docstring by default. Add `Args`, `Returns` or `Raises` only when names and
  types don't make them clear.
- Keep history and test results in the PR, not in the code.

## Running Tests

Run the full test suite:

```bash
./tools/run_all_tests.sh
```

Or run individual tests with pytest:

```bash
pytest tests/test_eagle3_loss.py -v
```

## Pull Requests

1. Fork the repository and create a feature branch from `main`.
2. Make your changes and ensure all tests pass.
3. Run `ruff check .` and `ruff format .` before committing.
4. Describe the problem, the change and how you tested it. Aim for under 150 words on a small fix.
5. Link any related issues.

## Reporting Issues

When filing a bug report, please include:
- Python version and OS
- GPU type and driver version
- Steps to reproduce the issue
- Full error traceback
