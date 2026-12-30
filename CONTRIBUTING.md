# Contributing to `dspy-gate`

Thanks for contributing!

## Development Setup

```bash
git clone https://github.com/Abhinav3499/dspy-gate.git
cd dspy-gate
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running Tests & Build Checks

All unit and CLI tests run offline with zero API keys using [`FakeLM`](tests/conftest.py):

```bash
pytest -v
python -m pip install build twine
python -m build
twine check dist/*
```

## Pull Request Guidelines

- Keep changes focused, readable, and consistent with the acyclic module order (`models` -> `config` -> `utils` -> `loader` -> `artifacts` -> `attribution` -> `runner` -> `optimizers` -> `reporter` -> `cli`).
- Add or update offline tests under `tests/` for any behavior change.
- Never commit API keys, secrets, or local `.dspy_gate/` scratch output.
- External PRs automatically run the offline test matrix (`Python 3.10–3.13`) and package build check in [`.github/workflows/dspy-gate.yml`](.github/workflows/dspy-gate.yml).
