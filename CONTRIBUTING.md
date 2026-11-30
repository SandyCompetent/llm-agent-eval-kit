# Contributing

Thanks for helping. Issues and pull requests are welcome.

## Setup

```bash
uv sync --all-extras
uv run pytest                 # unit tests (no network)
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

Live judge tests are opt-in and use your own keys:

```bash
GEMINI_API_KEY=... LLM_AGENT_EVAL_LIVE_GEMINI_MODEL=gemini/gemini-3.5-flash-lite uv run pytest -m live -k gemini
OLLAMA_API_BASE=http://my-ollama:11434 uv run pytest -m live -k ollama
```

## Guidelines

- Keep the core small. New providers belong in LiteLLM, and niche checks belong in custom
  assertion plugins.
- Add a test with every behaviour change. Tests must not need network access unless they are
  marked `live`.
- Never print or store secrets. Route error text through `llm_agent_eval_kit.redact.redact`.
- Pin exact versions for new dev dependencies. Runtime dependencies use a tested lower bound and
  a major-version ceiling.
- If you change the judge prompt, bump `PROMPT_VERSION` so caches and baselines notice.
- Update `CHANGELOG.md` under "Unreleased".

## Releasing (maintainers)

1. Bump `__version__` in `src/llm_agent_eval_kit/__init__.py` and date the changelog entry.
2. Dry run: Actions → Release → Run workflow (publishes to TestPyPI).
3. Tag `vX.Y.Z` and push the tag. The release workflow publishes to PyPI through Trusted
   Publishing after the `pypi` environment approval.
