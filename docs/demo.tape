# VHS script for the README demo. Run from the repo root: vhs docs/demo.tape
Output docs/demo.gif

Set Shell "bash"
Set FontSize 16
Set Width 1600
Set Height 820
Set Theme "GitHub Dark"
Set TypingSpeed 35ms
Set Padding 20

Hide
Type "source .venv/bin/activate && unset LLM_AGENT_EVAL_JUDGE SUPPORT_BOT_VARIANT && clear"
Enter
Sleep 1s
Show

# Each "Sleep 500ms" lets the prompt render before typing starts.
Sleep 500ms
Type "# 1. A known-good agent passes against its baseline"
Enter
Sleep 500ms
Type "llm-agent-eval run examples/support_bot.eval.yaml --baseline examples/baseline.json -q"
Enter
Sleep 3s

Type "# 2. Ship a bad prompt change..."
Enter
Sleep 500ms
Type "SUPPORT_BOT_VARIANT=regressed llm-agent-eval run examples/support_bot.eval.yaml --baseline examples/baseline.json"
Enter
Sleep 6s

Type "echo exit code: $?"
Enter
Sleep 2s

Type "# 3. Revert, and CI is green again"
Enter
Sleep 500ms
Type "llm-agent-eval run examples/support_bot.eval.yaml --baseline examples/baseline.json -q"
Enter
Sleep 4s
