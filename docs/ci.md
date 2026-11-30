# CI with GitHub Actions

[`.github/workflows/eval.yml`](../.github/workflows/eval.yml) is a working example that runs
the bundled suite in this repository. Copy it and change `SUITE` and `BASELINE`.

## The pattern

| Event | Judge | Cache | Secrets | Cost |
| --- | --- | --- | --- | --- |
| Pull request (including forks) | your judge | `replay-only`, restored from main | none | $0 |
| Push to `main`, manual dispatch | your judge | `read-write`, saved for PRs | yes | capped by `--max-judge-calls` / `--max-cost-usd` |
| Same-repo PR labelled `run-live-evals` | your judge | `read-write` | yes | capped |

In `replay-only` mode every verdict must come from the cache, so a pull request costs nothing
and needs no API key. When a PR changes an agent's output, those cases have no recorded
verdict. They are reported as `not judged: cache miss in replay-only mode` and the run exits 2.
A maintainer then reviews the change and adds the `run-live-evals` label, or runs the
workflow manually.

Deterministic assertions still run on every PR, so most regressions are caught without any
judge call.

## Setup

1. Add your judge's key as a repository secret (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY` or
   `OPENAI_API_KEY`).
2. Add a repository variable `LLM_AGENT_EVAL_JUDGE`, for example `gemini/gemini-3.5-flash-lite`.
   Without it the workflow uses the key-free `mock` judge.
3. Record a baseline from a known-good run and commit it:
   `llm-agent-eval run evals/suite.eval.yaml --save-baseline evals/baseline.json`.
4. Push to `main` once, so the live job fills the judge cache that later PRs replay.

The job summary shows a Markdown table (`--md "$GITHUB_STEP_SUMMARY"`), and the HTML report is
uploaded as an artifact.

## Where the cache lives: actions/cache vs committing it

The example stores `.llm-agent-eval-cache/` with `actions/cache`.

- **actions/cache (default).**
  - Pros: no repository bloat. Fork PRs can restore caches created on the base branch.
  - Cons: entries expire after 7 days unused and count against the repository cache quota, so
    a quiet project may need a fresh live run.
- **Committing the cache.**
  - Pros: verdicts are versioned with the code and always available.
  - Cons: the SQLite file is binary, so diffs are not reviewable, and it grows over time. It
    also contains agent inputs and outputs, so only commit it if they are safe to publish.

Run `llm-agent-eval cache stats` to see what the cache holds, and `llm-agent-eval cache clear` to
start over.

## Security notes

- Never use `pull_request_target` for evals. It runs untrusted PR code with your secrets.
- The example pins every action to a commit SHA, and the workflow token is read-only
  (`permissions: contents: read`).
- Budget flags are a guard, not a billing limit. Also set a spending cap with your provider.
