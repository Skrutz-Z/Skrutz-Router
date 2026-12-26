# Architecture

## Overview

Skrutz Router separates two decisions:

1. **What kind of request is this?** A classifier answers this from the text alone.
2. **How should it be answered?** Each intent has its own handler. A handler either uses a
   deterministic tool (arithmetic, extractive summary, canned chat) or a language model.

Keeping these apart means the cheap, predictable parts run offline, and the expensive
part (the language model) runs only when it is needed and configured.

## Modules

| Module | Responsibility |
|---|---|
| `dataset.py` | Labelled examples. `TRAIN` fits the classifier, `TEST` is held out. |
| `classifier.py` | Multinomial Naive Bayes with Laplace smoothing. `tokenize`, `IntentClassifier`, `evaluate`. |
| `tools.py` | Safe arithmetic (`evaluate`, `evaluate_text`) and extractive `summarize`. |
| `backends.py` | `AnthropicBackend`: a stdlib HTTP client for the Messages API. |
| `agent.py` | `Agent.run` routes a prompt to a handler and returns an `Answer`. `build_agent` trains the default model. |
| `cli.py` | Argument parsing, one-shot mode, interactive mode, `--eval`. |

## Request flow

```
Agent.run(prompt)
 ├─ blank prompt                      → clarify
 ├─ classifier.predict(prompt)
 │    confidence < threshold (0.2)   → clarify
 ├─ intent == chat                    → _chat_reply (rule)
 ├─ intent == math
 │    evaluate_text(prompt)           → number (rule)
 │    CalcError and no backend        → explain failure (offline)
 │    CalcError and backend           → backend.complete (llm)
 ├─ intent == summarize, no backend   → summarize(text after ":") (rule)
 ├─ no backend                        → offline message (offline)
 └─ backend.complete(SYSTEM_PROMPTS[intent], prompt)   (llm)
```

Each `Answer` records its `source` (`rule`, `llm`, `offline`, or `clarify`). The CLI prints
it, so it is always visible whether an answer came from a tool, a model, or a fallback.

## Classifier

- Tokens are lowercase words, numbers, and single symbols, plus word bigrams. Symbols matter:
  `+` and `=` are strong signals for math.
- Words never seen in training are skipped at prediction time. Smoothing alone would let them
  push the scores around.
- The posterior is normalised with a softmax over log scores. Scores are not calibrated; see
  the README for how the threshold was chosen.

## Arithmetic

`evaluate` parses the expression with `ast.parse(mode="eval")` and walks the tree. Only numeric
constants, `+ - * / % **`, unary `+`/`-`, and single-argument `sqrt`/`abs` are evaluated.
Exponents above 1000 are refused. Division by zero becomes a `CalcError`.

`evaluate_text` rewrites English phrases (`times`, `plus`, `percent of`, `squared`,
`square root of`) into operators. It then takes the candidate spans that contain a digit and an
operator, does not start with an operator, and tries them from longest to shortest.

## Extension points

- **New intent:** add labelled examples to `dataset.py`, add a system prompt to
  `SYSTEM_PROMPTS` in `agent.py`, and add a branch to `Agent.run` if it needs a tool.
- **Different model provider:** implement `complete(system, user) -> str` and pass the object
  to `build_agent`. The `Backend` protocol is the only interface the agent depends on.
- **Better classifier:** replace `IntentClassifier` with any object that has `predict` returning
  a `Prediction`. The agent and CLI do not depend on how it is trained.
