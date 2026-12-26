"""Skrutz Router: a small intent-routing agent.

It classifies a request's intent with a Naive Bayes model, then answers with a
deterministic tool (arithmetic, extractive summary, chat) or with an optional
language model.
"""

from .agent import Agent, Answer, build_agent
from .classifier import IntentClassifier, Prediction, evaluate
from .tools import CalcError, evaluate_text, summarize

__all__ = [
    "Agent",
    "Answer",
    "CalcError",
    "IntentClassifier",
    "Prediction",
    "build_agent",
    "evaluate",
    "evaluate_text",
    "summarize",
]
__version__ = "0.1.0"
