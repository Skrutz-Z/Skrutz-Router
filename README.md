# Skrutz Router

A small agent that works like a mini Claude. It reads a request, works out what kind of help
it needs (code, math, explanation, summary, translation, writing, or just chat), and answers
accordingly. It is built to be read and understood, not to be large.

> Scope: this is a learning project and a router, not a replacement for a full language model.
> The intent model is trained on a small hand-written set. The language model is optional and
> is only used when an API key is set.

## How it works

```
prompt ──▶ intent classifier (Naive Bayes, trained on labelled examples)
              │
              ├─ confidence < 0.2 ───────────────▶ ask a clarifying question
              ├─ chat ───────────────────────────▶ canned reply
              ├─ math ──▶ safe arithmetic (no eval) ──▶ answer
              │             └─ parse fails ──▶ language model (if configured)
              ├─ summarize ─▶ extractive summary (offline) or language model
              └─ code / explain / translate / write ─▶ language model
                            └─ none configured ──▶ honest offline message
```

The full design is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Quick start

```bash
pip install -e ".[dev]"

skrutz "what is 17 times 23"                # 391 (offline)
skrutz "hello"                              # greeting (offline)
skrutz "write a python function to reverse a string"   # needs a model, see below
skrutz                                      # interactive session
skrutz --eval                               # classifier accuracy
```

To get full answers for code, explanations, translation and writing, set an API key:

```bash
export ANTHROPIC_API_KEY=your-key
export SKRUTZ_MODEL=claude-haiku-5-5        # optional; this is the default
skrutz "explain how photosynthesis works"
```

Without a key the router still runs, and it says clearly when a request needs a model instead
of making something up.

## Example output

```
$ skrutz "what is 17 times 23"
[math · 0.99 · rule]
391

$ skrutz "zzz qqq"
[clarify · 0.17 · clarify]
I am not sure what you need. I can answer questions, write or fix code, do arithmetic, ...
```

## Evaluation

| Check | Result | Notes |
|---|---|---|
| Held-out set (`dataset.TEST`, 26 examples) | 100% | Optimistic. I read its misses, then added training examples for them, so this set is no longer clean. |
| Fresh set (`examples/fresh_eval.py`, 17 examples) | 94.1% | Written after the tuning, never used for it. One miss: "can you make a script to rename all jpg files" was labelled chat. |

Run the fresh check with `python examples/fresh_eval.py`. Both sets were written by hand, so they
measure generalisation to new phrasings of the same intents, not accuracy on real user traffic.

## Design notes

- **Naive Bayes, standard library only.** It is quick to train, and every decision can be
  traced to the words that caused it.
- **Uncalibrated confidence.** Naive Bayes scores are often extreme (short greetings score
  about 0.3, long code requests score about 1.0). The clarify threshold of 0.2 was chosen
  because a prompt with no known words scores about 1/7 = 0.14.
- **No `eval()`.** Arithmetic goes through an AST whitelist. Operators and two functions are
  allowed, exponents are capped, and anything else is rejected.
- **Honest fallbacks.** Missing API keys and failed calculations produce specific messages,
  not guesses.

## Limitations

- The classifier knows only the intents it was trained on. A request that fits none of them is
  routed to the nearest one or to clarification.
- The offline summary is extractive: it picks the most central sentences. It does not rewrite.
- Arithmetic covers `+ - * / % **`, `sqrt`, `abs`, percentages and a few English phrases.
  It does not handle factorials or variables.
- The language-model backend calls the Anthropic Messages API directly with `urllib`. No
  streaming, no tool use, no conversation memory between prompts.

## Development

```bash
ruff check src tests && ruff format --check src tests
pytest -q
```

CI runs lint, tests, the classifier evaluation, and a smoke test.

## License

MIT. See [LICENSE](LICENSE).
