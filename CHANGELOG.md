# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

First release as `llm-agent-eval-kit` (PyPI package and GitHub repo), with the import name
`llm_agent_eval_kit` and the `llm-agent-eval` command.

### Added

- YAML suites with strict validation, line-numbered errors and `${VAR:-default}` interpolation.
- Targets: Python callables (sync or async) and HTTP endpoints with retries and JSON-path output.
- Deterministic assertions: `contains`, `not_contains`, `equals`, `starts_with`, `regex`,
  `json_valid`, `json_schema`, `max_length`, `max_latency_ms`, plus a registry for custom ones.
- `llm_rubric` assertions graded by any LiteLLM model (Anthropic, OpenAI, Gemini, Ollama, ...)
  or the key-free `mock` judge.
- SQLite judge response cache with `read-write`, `replay-only` and `off` modes.
- Budget guard: `--max-judge-calls` and `--max-cost-usd`.
- Baselines and regression gating: `--baseline`, `--max-regression`, `--fail-on`.
- Reports: console, JSON, self-contained HTML, JUnit XML and Markdown.
- pytest plugin that collects `eval_*.yaml` and `*.eval.yaml` files.
- GitHub Actions workflows for CI, evals and trusted publishing.
