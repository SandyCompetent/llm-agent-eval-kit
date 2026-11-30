# Custom assertions

A custom assertion has two parts: a config model and a check function.

```python
# my_checks.py
from typing import Literal

from llm_agent_eval_kit import AssertionContext, register_assertion
from llm_agent_eval_kit.schema import AssertionConfig


class MaxWords(AssertionConfig):
    type: Literal["max_words"]
    value: int


@register_assertion("max_words", MaxWords)
def check_max_words(config: MaxWords, ctx: AssertionContext):
    words = len(ctx.output.split())
    return words <= config.value, f"{words} words (limit {config.value})"
```

The check function receives the validated config and an `AssertionContext` with `output`,
`latency_ms`, `input` and `case`. It may return any of these:

- `bool`
- `(bool, reason)`
- an `AssertionOutcome`, when you need a partial score between 0 and 1

If the function raises an exception, that assertion is recorded as an `error` and the rest of
the run continues.

## Loading it

**Per suite.** List the module under `plugins:`. Plugins are imported from the working
directory or the suite's folder:

```yaml
plugins: [my_checks]
cases:
  - id: short-answer
    input: "Summarise our refund policy"
    assertions:
      - type: max_words
        value: 40
```

**Per package.** Expose a module or a `register(registry)` function through the
`llm_agent_eval_kit.assertions` entry point group:

```toml
[project.entry-points."llm_agent_eval_kit.assertions"]
my_checks = "my_package.checks"
```

Config models forbid unknown keys like the built-ins, so YAML typos are reported with file and
line numbers. Plugins run arbitrary Python, so treat suite files as code.
