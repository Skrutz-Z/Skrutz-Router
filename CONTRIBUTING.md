# Contributing

1. `pip install -e ".[dev]"`
2. Make the change, with tests where behaviour changes.
3. Run `ruff check src tests`, `ruff format src tests`, `pytest -q`, and `skrutz --eval`.
4. If you add training examples, put them in `dataset.TRAIN`. Do not move examples from
   `dataset.TEST` into training. Add a fresh set to `examples/` instead.
