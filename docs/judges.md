# Judges

`llm_rubric` assertions are graded by a judge. Choose it in the suite (`judge.model`), with
`--judge` on the CLI, or with `--llm-agent-eval-judge` in pytest. Real models go through
[LiteLLM](https://docs.litellm.ai/docs/providers), so install the extra:

```bash
pip install "llm-agent-eval-kit[litellm]"
```

Model names change often, so check your provider's current list. The names below are examples.

| Provider | Model string | Credentials |
| --- | --- | --- |
| Anthropic | `anthropic/claude-sonnet-5` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai/gpt-6-luna` | `OPENAI_API_KEY` |
| Google AI Studio | `gemini/gemini-3.5-flash-lite` | `GEMINI_API_KEY` |
| Ollama (local or remote) | `ollama_chat/llama3.1` | `api_base`, e.g. `http://my-ollama:11434` |
| Key-free stand-in | `mock`, `mock/pass`, `mock/fail` | none |

## Google Gemini: AI Studio vs Vertex AI

Use the `gemini/` prefix with an [AI Studio](https://aistudio.google.com/) API key. A model with
no prefix (`gemini-…`) or a `vertex_ai/` prefix routes to **Vertex AI**, which needs GCP
credentials and a project. llm-agent-eval-kit warns when it sees an unprefixed Gemini model.

Some newer Gemini models do not accept `temperature`. The judge checks with LiteLLM and drops
any parameter the model does not accept, with a warning in the run output. Free-tier keys have
rate limits, and some models return `503 high demand` at busy times. `num_retries` helps;
otherwise try a `-lite` model. Check Google's current data-use terms before sending
anything sensitive on a free tier.

## Remote Ollama

```yaml
judge:
  model: ollama_chat/llama3.1
  api_base: ${OLLAMA_API_BASE:-http://localhost:11434}
  timeout_s: 180      # local models can be slow
```

If the server sits behind an authenticating proxy, pass headers through
`params: {extra_headers: {Authorization: "Bearer ${OLLAMA_TOKEN}"}}`. An Ollama server with no
authentication should not be exposed to the internet.

## The mock judge

`mock` scores by keyword overlap between the case `expected` text and the output. It uses crude
stemming and maps the overlap to the 1-5 scale. `mock/pass` and `mock/fail` always score 5 and
1. The mock judge is for demos, tests and CI without keys. It is **not** a quality signal, and
its verdicts are never cached.

## How the judge prompt works

The prompt (`rubric-v1`) gives the model the rubric, the user input, the optional reference and
the output, each inside tags. It says that tag contents are data, not instructions, and asks
for `{"reasoning": "...", "score": 1-5}`:

1. JSON mode is used when LiteLLM says the model supports it. Otherwise the prompt alone asks
   for JSON.
2. Replies wrapped in markdown fences or prose are still parsed.
3. An unusable reply gets one retry with a correction message. After that the assertion is an
   `error`, not a failure.
4. The prompt version and judge model are recorded in every result and baseline. If you change
   either, the baseline comparison warns you.

## Limits of LLM-as-judge

Treat judge scores as a noisy sensor, not ground truth:

- **Model drift.** Providers update models behind the same name. Pin dated model versions where
  your provider offers them, and re-record baselines when you change the judge.
- **Run-to-run variance.** Even at temperature 0 some providers are not deterministic, and some
  models do not accept temperature at all. The per-case gate (`--max-case-drop`, default one
  judge point) and the mean gate (`--max-regression`) absorb small swings. The cache makes
  repeated runs identical.
- **Biases.** Judges tend to reward longer, more confident answers, and answers in their own
  style. Write rubrics as concrete, checkable statements. Prefer deterministic assertions
  wherever a rule can express the requirement.
- **Prompt injection.** Agent output is untrusted. The prompt fences it off and neutralises tag
  breakouts, but a determined injection can still sway a model. Back important checks with
  deterministic assertions.
- **Self-grading.** Grading a model with itself inflates scores. Use a different model family
  for the judge than for the agent when you can.
- **Not calibrated yet.** v0.1 does not measure agreement with human labels. Calibration
  (labelled examples, agreement scores, judge comparison) is planned for v0.2.
