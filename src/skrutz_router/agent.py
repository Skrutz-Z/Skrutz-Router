"""The router agent: classify the intent, then act on it.

Flow for every prompt:
1. Empty input or low confidence -> ask a clarifying question.
2. chat    -> canned reply.
3. math    -> safe arithmetic; if that fails and a backend exists, ask the backend.
4. summarize -> extractive summary offline, language model when available.
5. code, explain, translate, write -> language model when available, otherwise
   an honest offline message.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .backends import Backend
from .classifier import IntentClassifier
from .dataset import TRAIN
from .tools import CalcError, evaluate_text, summarize

# Naive Bayes confidences are not calibrated. A prompt with no known words scores about
# 1/7 (0.14) across the seven intents, so anything below 0.2 is treated as "not sure".
DEFAULT_THRESHOLD = 0.2

SYSTEM_PROMPTS = {
    "code": (
        "You are a careful software engineer. Answer with working code in a fenced block, "
        "then a short explanation of the key decisions. Do not invent APIs."
    ),
    "explain": (
        "You are a patient teacher. Explain the concept clearly, start with the core idea, "
        "and use a short example if it helps. Keep it under 250 words."
    ),
    "summarize": (
        "Summarize the user's text faithfully. Keep the key facts and numbers, and do not add "
        "anything the text does not say."
    ),
    "translate": (
        "Translate the user's text accurately and naturally. Return only the translation, "
        "then one line of notes if there is an ambiguity."
    ),
    "write": (
        "You are a skilled writer. Produce the requested piece in the requested tone and "
        "length. Return only the piece itself."
    ),
    "math": (
        "You are a careful mathematics tutor. Solve the problem step by step and state the "
        "final answer on its own line."
    ),
}

CLARIFY_MESSAGE = (
    "I am not sure what you need. I can answer questions, write or fix code, do arithmetic, "
    "summarize text, translate, and draft writing. Could you say which one you want?"
)


@dataclass(frozen=True)
class Answer:
    intent: str
    confidence: float
    response: str
    source: str  # "rule", "llm", "offline" or "clarify"


def _payload(prompt: str) -> str:
    """Text to summarize: whatever follows the first colon, or the whole prompt."""
    if ":" in prompt:
        return prompt.split(":", 1)[1].strip().strip("\"'")
    return prompt


def _chat_reply(text: str) -> str:
    lowered = text.lower()
    if re.search(r"thank", lowered):
        return "You are welcome! Ask me anything whenever you are ready."
    if re.search(r"\b(bye|good night|goodbye)\b", lowered):
        return "Goodbye! Come back any time."
    return (
        "Hi! I can answer questions, write or fix code, do arithmetic, summarize text, "
        "translate, and draft writing. What would you like to do?"
    )


def _format_number(value: float) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def _offline_message(intent: str) -> str:
    return (
        f"I read this as a {intent} request, but no language model is configured. "
        "Set ANTHROPIC_API_KEY to get a full answer. Offline I can handle chat, arithmetic "
        "and extractive summaries."
    )


class Agent:
    def __init__(
        self,
        classifier: IntentClassifier,
        backend: Backend | None = None,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        self.classifier = classifier
        self.backend = backend
        self.threshold = threshold

    def run(self, prompt: str) -> Answer:
        text = prompt.strip()
        if not text:
            return Answer("clarify", 0.0, CLARIFY_MESSAGE, "clarify")

        prediction = self.classifier.predict(text)
        intent, confidence = prediction.intent, prediction.confidence
        if confidence < self.threshold:
            return Answer("clarify", confidence, CLARIFY_MESSAGE, "clarify")

        if intent == "chat":
            return Answer(intent, confidence, _chat_reply(text), "rule")

        if intent == "math":
            try:
                value = evaluate_text(text)
                return Answer(intent, confidence, _format_number(value), "rule")
            except CalcError as exc:
                if self.backend is None:
                    message = (
                        f"I could not work out that calculation ({exc}). "
                        "Set ANTHROPIC_API_KEY for step-by-step help."
                    )
                    return Answer(intent, confidence, message, "offline")

        if intent == "summarize" and self.backend is None:
            return Answer(intent, confidence, summarize(_payload(text)), "rule")

        if self.backend is None:
            return Answer(intent, confidence, _offline_message(intent), "offline")

        reply = self.backend.complete(SYSTEM_PROMPTS[intent], text)
        return Answer(intent, confidence, reply, "llm")


def build_agent(backend: Backend | None = None, threshold: float = DEFAULT_THRESHOLD) -> Agent:
    """Train the intent classifier on the bundled examples and wrap it in an Agent."""
    classifier = IntentClassifier().fit(TRAIN)
    return Agent(classifier, backend=backend, threshold=threshold)
