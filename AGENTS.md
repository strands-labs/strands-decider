# Agent Development Guide - Strands Decider

This document guides AI agents working in this repository. For human contributor guidelines, see
[CONTRIBUTING.md](CONTRIBUTING.md). It is organized by task: understanding the repository, writing
code, running experiments, and opening PRs.

## Context

### Where the "why" lives

Read the relevant context before you change a subsystem. It holds the reasoning the code doesn't:

- **`designs/`** — how the model and inference work (`architecture.md`, `inference.md`,
  `images.md`, `naming.md`). Find the design doc before you touch a major subsystem.
- **`research/`** — why the recipe is what it is: `history.md` for what moved the benchmark and
  what didn't, `preregistrations/` for each run's predictions and outcome.
- **`data/sources.md`** — every input of the recipe, with its revision, licence and attribution.
- **`evaluation/README.md`** and **`evaluation/results.md`** — the current results and how they
  are measured.

## Writing Code

- **Set up and check** as in [CONTRIBUTING.md, Development](CONTRIBUTING.md#development):
  `pip install -e ".[dev]"`, then `pytest -q`, `ruff check .` and `mypy ./src`. CI runs the
  tests on Python 3.11 and 3.12 and on an Apple-silicon runner with the `mlx` extra; it does not
  run `pytest -q -m distributed`, so run that yourself when you touch multi-process training.
- **Keep the import boundaries.** `strands_decider.core`, `strands_decider.decision` and
  `strands_decider.backends.llama_cpp` import without torch or transformers, and the base package
  never imports `strands_decider.vllm`. Tests guard each one (`tests/test_core_prompt.py`,
  `tests/test_decision_imports.py`, `tests/test_vllm_import_quarantine.py`). Don't add a module-level heavy import to these.
- **Optional dependencies go behind an extra** (`train`, `mlx`, `cuda`, `quantization`, `vllm`,
  `benchmark`). Read the comments in `pyproject.toml` before you add or move a dependency: most
  pins record why they exist.
- **Commits**: [Conventional Commits](https://www.conventionalcommits.org/), enforced by the
  commitizen `commit-msg` hook and the PR-title check (`.github/workflows/pr-title.yml`). Keep
  mechanical changes (moves, renames, formatting) and functional changes in separate commits.
- **Comments state only what can't be inferred from the code** — a constraint, an invariant, a
  non-obvious why. Reasoning that defends a change to its reviewer belongs in the PR description.
  Never narrate how the code changed ("improved", "previously", "used to").
- **No test checks the documents.** When you move a file or rename a heading, search the markdown
  and the code comments for the old path or heading and fix every reference. When you add, move
  or rename a page under `docs/`, update `docs/site-manifest.json` to match.

## Experiments and Training

- **A change to the recipe, the data or the model is an experiment**, and experiments are
  preregistered ([research/README.md](research/README.md)). Open an issue first, then commit the
  preregistration and its config under `configs/experiments/` before you train. Rank the result
  on JevBench, not on the repository's own held-out sets.
- **Don't change the model inputs, the calibration or the training behaviour** in a PR that says
  it does something else.
- **Never modify the benchmark**, and never change a script to make a check pass.
- **Spend is the user's decision.** GPU hosts and capacity reservations cost money. Before you run
  or operate training, read [training/AGENTS.md](training/AGENTS.md) and follow its ground rules.

## Creating PRs

Use the [PR template](.github/PULL_REQUEST_TEMPLATE.md). If you are opening a PR on behalf of a
contributor, the human is the author and is accountable for everything you submit
([CONTRIBUTING.md, Using AI Tools](CONTRIBUTING.md#using-ai-tools)).

- **Understand before you submit.** The contributor must be able to explain why every line works
  and defend the design. If you produced code you cannot explain plainly, simplify it first.
- **Every PR must have a Human Overview.** The human should write it in their own words: a short
  overview of why the change exists and what they asked for. Ask them for it before you open the
  PR. In the absence of one from the human, fall back to a `### Human Intent` sub-section that
  starts with `_Summarized by an agent from the human's prompts._` and summarizes the human's
  intent from only the prompts behind the changes in this PR. The summary MUST NOT be longer than
  the human's prompts combined, and MUST remove private, confidential, or sensitive information
  (names, internal URLs, ticket or account IDs, credentials, customer data, unreleased plans). It
  MUST NOT mention anything security related; for a security change, leave
  `_No human overview provided._` and follow the [security policy](SECURITY.md). Capture what the
  human wanted and why, not what you did — the work belongs in Description. The human still owns
  and is accountable for whatever the PR contains.
- **Keep it small and focused.** One logical change per PR. No drive-by reformatting, unrelated
  refactors, or speculative abstractions.
- **Verify before opening.** Run the checks above and make sure they pass. Don't open a PR with
  known lint, type, or test failures.
- **Actually exercise the change.** Checks confirm the code is valid, not that it works. Run the
  behaviour end to end — the CLI, the server, an example — and say in the PR what you ran. If you
  can't exercise it (it needs a GPU, say), state that rather than implying it was tested.
- **Security issues never go in a public issue or PR.** Follow [SECURITY.md](SECURITY.md).

## Working with the Community

When helping someone contribute, you are a guide, not a substitute author. Point real questions and
design discussion to people: the [Discord](https://discord.gg/Wa4CQrxsP) and the
[issues](https://github.com/strands-labs/strands-decider/issues). Assume good faith, keep replies
warm, plain and short, and explain the why.
