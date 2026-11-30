# Recording the demo GIF

The demo shows a passing run, a bad prompt change that fails against the baseline, and the fix.
It uses the bundled rule-based bot and the mock judge, so it needs no API key and is
reproducible.

## Option A: VHS (scripted, re-recordable)

Install [VHS](https://github.com/charmbracelet/vhs) (`brew install vhs`), then from the repo root:

```bash
uv sync --all-extras
vhs docs/demo.tape          # writes docs/demo.gif
```

Edit `docs/demo.tape` to change timing, theme or size.

## Option B: asciinema + agg

```bash
asciinema rec demo.cast     # run the commands below, then Ctrl+D
agg demo.cast docs/demo.gif
```

Commands to run:

```bash
agent-eval run examples/support_bot.eval.yaml --baseline examples/baseline.json
SUPPORT_BOT_VARIANT=regressed agent-eval run examples/support_bot.eval.yaml --baseline examples/baseline.json
agent-eval run examples/support_bot.eval.yaml --baseline examples/baseline.json -q
```

## After recording

1. Replace the `<!-- Demo GIF goes here -->` comment in `README.md` with
   `![agent-eval demo](docs/demo.gif)`.
2. Keep the GIF under about 5 MB so it loads quickly on GitHub and LinkedIn.
3. For a real-judge screenshot, run once with `--judge gemini/gemini-3.5-flash-lite`, then show
   the second, fully cached run ("judge calls: 0 (all cached)").
