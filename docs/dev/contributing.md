# Contributing to BirdNET Edge

How to set up a development environment and what a contribution needs.

## Getting Started

1. Fork the repository and clone your fork.
2. Create a virtual environment and install dependencies:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   pre-commit install
   ```

3. Create a feature branch from `master`:

   ```bash
   git checkout -b my-feature
   ```

## Development Workflow

### Language

All code, comments, documentation, and commit messages must be in **American
English**.

### Code Style

- We use [Ruff](https://docs.astral.sh/ruff/) for linting and formatting.
- Run `ruff check .` and `ruff format --check .` before committing.
- Pre-commit hooks enforce this automatically.

### Documentation

- Add docstrings to all public functions and classes.
- Update the pages under `docs/` when behavior changes. Every `train` option
  needs a row in the argument table of `docs/training.md`
  (`tests/test_cli_defaults.py` checks it).
- Preview the docs with `pip install -e ".[docs]"` and `mkdocs serve`
  (`http://127.0.0.1:8000`).

The README and the pages outside `docs/dev/` are for users who run or train a
model:

- Say what a thing does and how to use it, in short sentences and short
  paragraphs. Plain technical English, American spelling.
- Put numbers in tables. Published metrics have three decimals. The text
  around a table is one or two sentences.
- The README says what the project is, how to try it and where to read on. It has
  no model table, no timings and no facts about one platform.
- Keep the model tables to what a user compares. `docs/pretrained-models.md` has
  the one table with all models and `docs/benchmarks.md` all scores.
- State a limitation once, in one sentence, where the user needs it.
- The history of a release, the reasons for a design and experiment results
  belong in `docs/changelog.md`; link to it. Do not describe what changed between
  versions anywhere else.
- Say each thing once and link to it from other pages. Facts about a chip go
  into the section of its platform (`docs/platforms/`).
- When a page moves, add its old address to `redirect_maps` in `mkdocs.yml`.
- Developer material goes into `docs/dev/` or `AGENTS.md`: release
  procedure, naming rules, gates, internal conventions.
- No host names, local paths or names of internal datasets, runs and tools.

### Testing

- Add tests for new functionality in `tests/`.
- Run the test suite: `pytest`
- Write unit tests for public APIs and integration tests for end-to-end
  workflows (train, convert, evaluate).

### Commits

- **One semantic unit per commit.** Do not mix unrelated changes.
- **One-line commit messages** in imperative mood:
  - Good: `Add lme pooling to evaluation pipeline`
  - Good: `Fix channel alignment in hybrid frontend`
  - Bad: `Updated some stuff`
  - Bad: `WIP`

### Pull Requests

1. Run the tests and the linter; both must pass.
2. Write a clear PR description explaining *what* and *why*.
3. Reference any related issues (e.g., `Closes #42`).
4. Keep PRs focused; split large changes into smaller PRs.

### AI-Assisted Contributions

AI-assisted contributions are welcome under these rules:

- **Keep PRs small and focused.** Each PR should address one specific task.
  Do not submit large AI-generated dumps spanning many unrelated changes.
- **Review before submitting.** You are responsible for every line in your PR.
  Read and understand the generated code before opening a pull request.
- **Test everything.** AI-generated code must pass the existing test suite and
  include tests for new functionality.
- **Attribute honestly.** If a PR is substantially AI-generated, mention it in
  the PR description.

## Reporting Issues

- Use GitHub Issues for bugs, feature requests, and questions.
- Include reproduction steps, expected vs. actual behavior, and environment
  details (OS, Python version, TF version, hardware).

Conventions for release names and release gates are in
[AGENTS.md](https://github.com/birdnet-team/birdnet-stm32/blob/master/AGENTS.md)
and [Release Process](release-process.md).

## Code of Conduct

This project follows the [Contributor Covenant](https://github.com/birdnet-team/birdnet-stm32/blob/master/.github/CODE_OF_CONDUCT.md). Please
read it before participating.
