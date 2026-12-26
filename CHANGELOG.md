# Changelog

## 0.1.0

- Naive Bayes intent classifier with seven intents: chat, code, explain, math, summarize,
  translate, write. Clarification below a confidence threshold.
- Safe arithmetic evaluator (AST whitelist, no `eval`) and English phrase handling.
- Extractive offline summary.
- Optional Anthropic Messages API backend, configured with `ANTHROPIC_API_KEY`.
- CLI: one-shot, interactive, and `--eval` modes.
- Tests, CI (lint, tests, evaluation, smoke test), architecture notes.
