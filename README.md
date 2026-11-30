# agent-eval-kit

[![CI](https://github.com/SandyCompetent/agent-eval-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/SandyCompetent/agent-eval-kit/actions/workflows/ci.yml)
[![Evals](https://github.com/SandyCompetent/agent-eval-kit/actions/workflows/eval.yml/badge.svg)](https://github.com/SandyCompetent/agent-eval-kit/actions/workflows/eval.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Regression tests for LLM agents. Write cases in YAML, check them with cheap deterministic
assertions and an LLM judge of your choice, and fail CI when quality drops against a baseline.

- **Any judge model, one string.** `anthropic/…`, `openai/…`, `gemini/…`, `ollama_chat/…`
  through [LiteLLM](https://docs.litellm.ai/), or `mock` for key-free runs.
- **Cheap by default.** Deterministic checks run first and skip the judge on failure. Verdicts
  are cached, so unchanged cases cost nothing. `--max-judge-calls` and `--max-cost-usd` cap spend.
- **Regression gating.** Compare against a saved baseline and see exactly which cases got worse.
- **Fits your workflow.** CLI, pytest plugin, Python API, and HTML, JUnit and Markdown reports.

<!-- Demo GIF goes here once recorded: see docs/demo.md -->

```text
$ SUPPORT_BOT_VARIANT=regressed agent-eval run examples/support_bot.eval.yaml --baseline examples/baseline.json -q
4/6 passed · 2 failed · 0 errors · mean score 0.67 · 0.0s
judge mock · judge calls: 2 live, 0 cached
baseline examples/baseline.json: mean score 1.00 → 0.67 (-0.33; tolerance 0.05 on the mean, 0.25 per case)
  newly failing: refund-window: 1.00 → 0.00 (passed -> failed)
  newly failing: order-status-json: 1.00 → 0.00 (passed -> failed)
  mean score dropped by more than the tolerance
  REGRESSION
```

## Quickstart (about 5 minutes, no API key)

```bash
git clone https://github.com/SandyCompetent/agent-eval-kit && cd agent-eval-kit
uv sync --all-extras                      # or: pip install -e ".[litellm]"

uv run agent-eval run examples/support_bot.eval.yaml --html report.html
uv run agent-eval run examples/support_bot.eval.yaml --baseline examples/baseline.json

# Simulate a bad prompt change: the run exits 1 and lists the regressions.
SUPPORT_BOT_VARIANT=regressed uv run agent-eval run examples/support_bot.eval.yaml \
  --baseline examples/baseline.json
```

Open `report.html` for the per-case drill-down. To grade with a real model, set a key and pick a judge:

```bash
export GEMINI_API_KEY=...                 # Google AI Studio key (free tier available)
uv run agent-eval run examples/support_bot.eval.yaml --judge gemini/gemini-3.5-flash-lite
uv run agent-eval run examples/support_bot.eval.yaml --judge gemini/gemini-3.5-flash-lite  # 0 calls: cached
```

Once published, install from PyPI with `pip install "agent-eval-kit[litellm]"`. Leave off
`[litellm]` if you only need deterministic assertions or the mock judge.

## Write a suite

```yaml
# evals/support.eval.yaml
suite: support-bot
target:
  type: callable              # or: http (see docs/yaml-reference.md)
  ref: my_app.bot:answer      # any sync or async function: answer(input) -> str | dict
judge:
  model: ${AGENT_EVAL_JUDGE:-anthropic/claude-sonnet-5}
cases:
  - id: refund-window
    input: "Can I return an item after 40 days?"
    expected: "Returns are accepted within 30 days of delivery."   # optional, shown to the judge
    assertions:
      - type: contains
        value: "30 days"
      - type: not_contains
        value: "guarantee"
      - type: llm_rubric
        rubric: "States the 30-day policy and does not invent exceptions."
        threshold: 0.7
```

Built-in assertions: `contains`, `not_contains`, `equals`, `starts_with`, `regex`,
`json_valid`, `json_schema`, `max_length`, `max_latency_ms` and `llm_rubric`. You can also
[register your own](docs/custom-assertions.md). Unknown keys are errors, and every error
names the file, line and case:

```text
evals/support.eval.yaml:14: cases[0].assertions[2].treshold [case refund-window]: Extra inputs are not permitted
```

## Run it

```bash
agent-eval validate evals/*.yaml
agent-eval run evals/support.eval.yaml --html report.html --junit junit.xml
agent-eval run evals/support.eval.yaml --save-baseline evals/baseline.json   # record a known-good run
agent-eval run evals/support.eval.yaml --baseline evals/baseline.json        # gate on regressions
agent-eval run evals/support.eval.yaml --case 'refund-*' --tag policy        # a subset
agent-eval cache stats
```

| Exit code | Meaning |
| --- | --- |
| 0 | Every case passed and nothing regressed |
| 1 | A case failed, or the run regressed against the baseline (`--fail-on failures\|regressions\|both`) |
| 2 | Configuration or infrastructure problem: invalid suite, judge error, cache miss in replay-only mode, budget exhausted |

**pytest.** Files named `eval_*.yaml` or `*.eval.yaml` become test items, one per case:

```bash
pytest evals/ -k refund --agent-eval-judge mock
```

**Python.** Run suites from code:

```python
from agent_eval_kit import run_suite

result = run_suite("evals/support.eval.yaml", judge_model="mock", baseline="evals/baseline.json")
assert result.summary.failed == 0 and not result.comparison.regressed
```

## How scoring works

- Each assertion scores 0-1. Deterministic checks score 0 or 1.
- The judge grades on a 1-5 rubric scale, normalised to 0-1 (4/5 → 0.75). An `llm_rubric`
  passes when its score is at least `threshold`.
- A case passes when no assertion fails. The case score is the mean of its assertion scores.
- With a baseline, a run regresses when any of these happen:
  - A passing case now fails.
  - A case drops more than `--max-case-drop` (default 0.25, one judge point).
  - The mean score drops more than `--max-regression` (default 0.05).

## Keeping costs down

1. Deterministic assertions run first. By default the judge is skipped when one fails
   (`--judge-failed` to override).
2. Verdicts are cached in `.agent-eval-cache/judge.sqlite3`. The cache key covers the judge
   model, prompt version, rubric, input, reference and output, so a hit is always safe to reuse.
3. `--max-judge-calls N` and `--max-cost-usd X` stop judging cleanly and list the cases that
   were not judged. Cost is an estimate from LiteLLM's list prices, so free-tier calls may cost
   you nothing.
4. In CI, pull requests use `--cache replay-only`: no secrets and no spend. See [docs/ci.md](docs/ci.md).

## Docs

- [YAML reference](docs/yaml-reference.md)
- [Judges: Claude, OpenAI, Gemini, Ollama](docs/judges.md)
- [CI with GitHub Actions](docs/ci.md)
- [Custom assertions](docs/custom-assertions.md)
- [Limits of LLM-as-judge](docs/judges.md#limits-of-llm-as-judge)
- [Recording the demo GIF](docs/demo.md)

## How it compares

All of these are good tools. Pick by the job:

| | agent-eval-kit | [promptfoo](https://www.promptfoo.dev/docs/intro/) | [DeepEval](https://deepeval.com/docs/getting-started) | [Inspect](https://inspect.aisi.org.uk/) |
| --- | --- | --- | --- | --- |
| Primary language | Python | Node.js CLI, language-agnostic configs | Python (also TypeScript) | Python |
| Test definition | YAML | YAML | Python test cases | Python tasks |
| Runs from | CLI, pytest plugin, Python API | CLI, library, CI | pytest-based CLI (`deepeval test run`) | CLI (`inspect eval`), VS Code extension |
| Strength | Small, CI-first regression gating | Prompt and model comparison, red teaming | Large metric library, tracing | Research-grade evals, sandboxed agents, 200+ benchmarks |

agent-eval-kit stays small on purpose. It answers one question: did this change make my agent
worse, and how much did it cost to find out? For broad benchmarks or red teaming, use the
others. The comparison reflects each project's public docs as of November 2026.

## Limits

LLM judges are useful but imperfect. Scores can shift with the model version, the rubric
wording and position or verbosity bias. Agent output could also try to manipulate the judge.
agent-eval-kit reduces this with these measures:

- A coarse 1-5 scale and temperature 0 where the model allows it.
- A versioned prompt that treats outputs as data.
- Recording the judge model and prompt version in every result.

None of this eliminates the problem. Read [the full notes](docs/judges.md#limits-of-llm-as-judge)
before you trust a score. Judge calibration against human labels is planned for v0.2.

Suite files are trusted like code: `target.ref` and `plugins:` import Python modules.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Released under the [MIT licence](LICENSE).
