import pytest

from skrutz_router.classifier import IntentClassifier, evaluate, tokenize
from skrutz_router.dataset import TEST, TRAIN

INTENTS = {"chat", "code", "explain", "math", "summarize", "translate", "write"}


def test_tokenize_keeps_operators_and_adds_bigrams():
    tokens = tokenize("What is 2 + 2?")
    assert "+" in tokens
    assert "what_is" in tokens


def test_fit_learns_every_training_intent():
    clf = IntentClassifier().fit(TRAIN)
    assert set(clf.intents) == INTENTS


def test_prediction_scores_are_probabilities():
    clf = IntentClassifier().fit(TRAIN)
    pred = clf.predict("write a python function to reverse a string")
    assert pred.intent == "code"
    assert abs(sum(pred.scores.values()) - 1) < 1e-9
    assert 0 < pred.confidence <= 1


def test_unknown_words_give_low_confidence():
    clf = IntentClassifier().fit(TRAIN)
    assert clf.predict("zzz qqq vvv").confidence < 0.2


def test_held_out_accuracy_meets_floor():
    clf = IntentClassifier().fit(TRAIN)
    result = evaluate(clf, TEST)
    assert result["accuracy"] >= 0.8


def test_fit_requires_examples():
    with pytest.raises(ValueError):
        IntentClassifier().fit([])


def test_predict_requires_fit():
    with pytest.raises(RuntimeError):
        IntentClassifier().predict("hello")
