# VHS script for the README demo. Run from the repo root: vhs docs/demo.tape
Output docs/demo.gif

Set Shell "bash"
Set FontSize 18
Set Width 1200
Set Height 720
Set Theme "GitHub Dark"
Set TypingSpeed 40ms
Set Padding 20

Hide
Type "source .venv/bin/activate && unset AGENT_EVAL_JUDGE SUPPORT_BOT_VARIANT && clear"
Enter
Show

Type "# 1. A known-good agent passes against its baseline"
Enter
Type "agent-eval run examples/support_bot.eval.yaml --baseline examples/baseline.json -q"
Enter
Sleep 3s

Type "# 2. Ship a bad prompt change..."
Enter
Type "SUPPORT_BOT_VARIANT=regressed agent-eval run examples/support_bot.eval.yaml --baseline examples/baseline.json"
Enter
Sleep 6s

Type "echo exit code: $?"
Enter
Sleep 2s

Type "# 3. Revert, and CI is green again"
Enter
Type "agent-eval run examples/support_bot.eval.yaml --baseline examples/baseline.json -q"
Enter
Sleep 4s
