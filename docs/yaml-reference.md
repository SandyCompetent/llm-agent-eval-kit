# YAML reference

A suite is one YAML file. Every mapping rejects unknown keys, so typos fail at load time.
Check files without running them with `llm-agent-eval validate FILE...`.

## Top level

| Key | Type | Default | Notes |
| --- | --- | --- | --- |
| `suite` | string | required | Name shown in reports |
| `description` | string | none | |
| `target` | mapping | required | The agent under test, see [Targets](#targets) |
| `judge` | mapping | none | Needed when any case uses `llm_rubric`, unless you pass `--judge` |
| `concurrency` | int 1-64 | 4 | Cases run in parallel (`--concurrency` overrides) |
| `plugins` | list of module names | `[]` | Imported before validation, used to register [custom assertions](custom-assertions.md) |
| `cases` | list | required | At least one case |

## Environment variables

Any string value can use `${VAR}` or `${VAR:-default}`. A missing variable without a default is
a load error, and an empty value falls back to the default. Write `$${` for a literal `${`.

```yaml
judge:
  model: ${LLM_AGENT_EVAL_JUDGE:-mock}
  api_base: ${OLLAMA_API_BASE:-}
```

## Targets

### `callable`

```yaml
target:
  type: callable
  ref: my_app.agent:answer   # module path : attribute path
  timeout_s: 30
```

The function receives the case `input` (a string or a mapping) and may be sync or async.
Sync functions run in a worker thread, so cases still overlap. A `dict` or `list` return value
is serialised to JSON text for the assertions. Modules are imported from the working
directory first, then from the suite file's folder. If the function raises an exception or
times out, that case is recorded as an `error` and the run continues.

### `http`

```yaml
target:
  type: http
  url: https://agent.internal/chat
  method: POST                  # or PUT
  headers:
    Authorization: "Bearer ${AGENT_TOKEN}"
  body:                         # JSON template; "{{input}}" is replaced by the case input
    message: "{{input}}"
    channel: eval
  output_path: reply.text       # dotted path into the JSON response; null = raw text body
  timeout_s: 30
  retries: 1                    # retried on timeouts, connection errors, 5xx and 429
  retry_backoff_s: 0.5          # doubles each attempt
```

Header values are kept out of reprs, logs and reports, and credential-like headers are masked
in error messages. URLs appear in errors without their query string. List indices work in
`output_path`, for example `choices.0.message.content`.

## Judge

```yaml
judge:
  model: anthropic/claude-sonnet-5   # any LiteLLM model string, or mock, mock/pass, mock/fail
  temperature: 0                     # dropped with a warning if the model does not accept it
  max_tokens: 512
  api_base: null                     # e.g. a remote Ollama URL
  timeout_s: 60
  num_retries: 2                     # LiteLLM retries for rate limits and transient errors
  params: {}                         # passed straight to litellm.acompletion()
```

See [judges.md](judges.md) for provider setup.

## Cases

| Key | Type | Notes |
| --- | --- | --- |
| `id` | string | Unique. Letters, digits, `_`, `.`, `-`; used for baselines and `--case` globs |
| `input` | string or mapping | Passed to the target |
| `expected` | string | Optional reference answer, shown to the judge |
| `tags` | list of strings | Filter with `--tag`, or `-k` in pytest |
| `assertions` | list | At least one |
| `metadata` | mapping | Free-form, kept for your own tooling |

## Assertions

| Type | Fields | Passes when |
| --- | --- | --- |
| `contains` | `value`, `case_sensitive` (true) | output contains `value` |
| `not_contains` | `value`, `case_sensitive` (false) | output does not contain `value` |
| `equals` | `value`, `strip` (true), `case_sensitive` (true) | output equals `value` |
| `starts_with` | `value`, `strip` (true), `case_sensitive` (true) | output starts with `value` |
| `regex` | `pattern`, `ignore_case` (false) | `re.search` finds a match; invalid patterns fail at load time |
| `json_valid` | none | output parses as JSON |
| `json_schema` | `schema` | output is JSON matching the schema; the schema itself is validated at load time |
| `max_length` | `value` | `len(output) <= value` characters |
| `max_latency_ms` | `value` | the target answered within `value` ms (retries included for HTTP) |
| `llm_rubric` | `rubric`, `threshold` (0.7) | judge score ≥ threshold |

`not_contains` is case-insensitive by default because forbidden words usually are.
