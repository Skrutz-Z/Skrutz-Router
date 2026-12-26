"""Multinomial Naive Bayes intent classifier, implemented with the standard library.

The model is small on purpose: it is trained in milliseconds, its decisions can be
inspected word by word, and it needs no numeric dependencies.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z]+|\d+|[^\sa-z\d]")


def tokenize(text: str) -> list[str]:
    """Split text into lowercase words, numbers and symbols, plus word bigrams.

    Symbols are kept on purpose: operators such as ``+`` and ``=`` are strong
    signals for the math intent.
    """
    words = _TOKEN.findall(text.lower())
    bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
    return words + bigrams


@dataclass(frozen=True)
class Prediction:
    intent: str
    confidence: float
    scores: dict[str, float]


class IntentClassifier:
    """Naive Bayes with Laplace smoothing. Words never seen in training are ignored."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.intents: list[str] = []
        self._log_prior: dict[str, float] = {}
        self._log_like: dict[str, dict[str, float]] = {}
        self._default_log_like: dict[str, float] = {}
        self._vocab: set[str] = set()

    def fit(self, examples: Iterable[tuple[str, str]]) -> IntentClassifier:
        docs = [(tokenize(text), label) for text, label in examples]
        if not docs:
            raise ValueError("no training examples")
        label_counts: Counter[str] = Counter(label for _, label in docs)
        word_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for tokens, label in docs:
            word_counts[label].update(tokens)
            self._vocab.update(tokens)

        self.intents = sorted(label_counts)
        vocab_size = len(self._vocab)
        for label in self.intents:
            self._log_prior[label] = math.log(label_counts[label] / len(docs))
            total = sum(word_counts[label].values())
            denom = total + self.alpha * vocab_size
            self._log_like[label] = {
                word: math.log((count + self.alpha) / denom)
                for word, count in word_counts[label].items()
            }
            self._default_log_like[label] = math.log(self.alpha / denom)
        return self

    def predict(self, text: str) -> Prediction:
        if not self.intents:
            raise RuntimeError("classifier is not fitted")
        tokens = [t for t in tokenize(text) if t in self._vocab]
        log_post: dict[str, float] = {}
        for label in self.intents:
            likes = self._log_like[label]
            default = self._default_log_like[label]
            log_post[label] = self._log_prior[label] + sum(
                likes.get(token, default) for token in tokens
            )
        top = max(log_post.values())
        exps = {label: math.exp(value - top) for label, value in log_post.items()}
        norm = sum(exps.values())
        probs = {label: value / norm for label, value in exps.items()}
        best = max(probs, key=probs.__getitem__)
        return Prediction(intent=best, confidence=probs[best], scores=probs)


def evaluate(classifier: IntentClassifier, examples: list[tuple[str, str]]) -> dict:
    """Return overall accuracy, per-intent recall and the list of mistakes."""
    if not examples:
        raise ValueError("no evaluation examples")
    gold_counts: Counter[str] = Counter()
    hit_counts: Counter[str] = Counter()
    mistakes: list[tuple[str, str, str]] = []
    for text, gold in examples:
        predicted = classifier.predict(text).intent
        gold_counts[gold] += 1
        if predicted == gold:
            hit_counts[gold] += 1
        else:
            mistakes.append((text, gold, predicted))
    correct = sum(hit_counts.values())
    return {
        "accuracy": correct / len(examples),
        "per_intent": {label: hit_counts[label] / gold_counts[label] for label in gold_counts},
        "mistakes": mistakes,
    }
