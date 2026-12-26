"""Fresh, unseen phrasings for an honest accuracy check.

Written after the classifier was tuned on dataset.TEST, so it was never used for tuning.
Run with:  python examples/fresh_eval.py
"""

from skrutz_router.classifier import IntentClassifier, evaluate
from skrutz_router.dataset import TRAIN

FRESH = [
    ("write a function in rust that sums a vector", "code"),
    ("my sql join returns duplicate rows, why", "code"),
    ("can you make a script to rename all jpg files", "code"),
    ("what's 250 divided by 5", "math"),
    ("compute 12 times 12 minus 4", "math"),
    ("what is 3 plus 9 times 2", "math"),
    ("why do leaves change color in autumn", "explain"),
    ("what is a black hole", "explain"),
    ("how do airplanes stay in the air", "explain"),
    ("summarize the story below in two lines: once upon a time a fox", "summarize"),
    ("give me a quick summary of this report", "summarize"),
    ("how do I say good luck in spanish", "translate"),
    ("translate this line into german", "translate"),
    ("write a short birthday toast for my dad", "write"),
    ("draft a message declining a meeting invite", "write"),
    ("good afternoon!", "chat"),
    ("thanks, that's all", "chat"),
]

if __name__ == "__main__":
    result = evaluate(IntentClassifier().fit(TRAIN), FRESH)
    print(f"Fresh accuracy: {result['accuracy']:.1%} on {len(FRESH)} examples")
    for text, gold, predicted in result["mistakes"]:
        print(f"  miss: {text!r} expected {gold}, got {predicted}")
