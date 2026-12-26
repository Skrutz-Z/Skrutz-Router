"""Command-line interface.

skrutz "what is 17 times 23"        one-shot answer
skrutz                              interactive session
skrutz --eval                       classifier accuracy on the held-out set
"""

from __future__ import annotations

import argparse
import json
import sys

from .agent import DEFAULT_THRESHOLD, Agent, build_agent
from .backends import AnthropicBackend, BackendError
from .classifier import IntentClassifier, evaluate
from .dataset import TEST, TRAIN


def _answer_dict(answer) -> dict:
    return {
        "intent": answer.intent,
        "confidence": round(answer.confidence, 4),
        "source": answer.source,
        "response": answer.response,
    }


def _run_once(agent: Agent, prompt: str, as_json: bool) -> None:
    try:
        answer = agent.run(prompt)
    except BackendError as exc:
        answer = None
        message = f"The language model call failed: {exc}"
        print(json.dumps({"error": message}) if as_json else message)
        return
    if as_json:
        print(json.dumps(_answer_dict(answer), ensure_ascii=False))
    else:
        print(f"[{answer.intent} · {answer.confidence:.2f} · {answer.source}]")
        print(answer.response)


def _interactive(agent: Agent) -> int:
    print("Skrutz Router. Type a request, or 'exit' to quit.")
    while True:
        try:
            prompt = input("you> ")
        except EOFError:
            print()
            return 0
        if prompt.strip().lower() in {"exit", "quit"}:
            return 0
        _run_once(agent, prompt, as_json=False)


def _print_eval() -> None:
    classifier = IntentClassifier().fit(TRAIN)
    result = evaluate(classifier, TEST)
    print(f"Held-out accuracy: {result['accuracy']:.1%} on {len(TEST)} examples")
    for label, recall in sorted(result["per_intent"].items()):
        print(f"  {label:<10} recall {recall:.0%}")
    for text, gold, predicted in result["mistakes"]:
        print(f"  miss: {text!r} expected {gold}, got {predicted}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="skrutz", description=__doc__.splitlines()[0])
    parser.add_argument("prompt", nargs="*", help="the request to answer")
    parser.add_argument("--json", action="store_true", help="print the answer as JSON")
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD, help="clarify below this"
    )
    parser.add_argument("--eval", action="store_true", help="report classifier accuracy")
    args = parser.parse_args(argv)

    if args.eval:
        _print_eval()
        return 0

    backend = AnthropicBackend.from_env()
    agent = build_agent(backend=backend, threshold=args.threshold)
    if args.prompt:
        _run_once(agent, " ".join(args.prompt), as_json=args.json)
        return 0
    if sys.stdin.isatty():
        return _interactive(agent)
    for line in sys.stdin:
        if line.strip():
            _run_once(agent, line, as_json=args.json)
    return 0
