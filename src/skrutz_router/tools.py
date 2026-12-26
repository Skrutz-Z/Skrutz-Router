"""Deterministic tools: a safe arithmetic evaluator and an extractive summarizer.

Nothing here calls eval(). Expressions are parsed into an AST and only a small
set of operators and functions is evaluated.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections import Counter

MAX_EXPONENT = 1000

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {"sqrt": math.sqrt, "abs": abs}
_STOPWORDS = frozenset(
    "a an the and or of to in on for is are was were be it this that with as at by from "
    "i you we they he she my your me".split()
)


class CalcError(ValueError):
    """Raised when an expression cannot be parsed or evaluated safely."""


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left = _eval(node.left)
        right = _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalcError("exponent is too large")
        try:
            return _BINARY[type(node.op)](left, right)
        except ZeroDivisionError:
            raise CalcError("division by zero") from None
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and len(node.args) == 1
        and not node.keywords
    ):
        return _FUNCTIONS[node.func.id](_eval(node.args[0]))
    raise CalcError("unsupported expression")


def evaluate(expression: str) -> float:
    """Evaluate an arithmetic expression such as ``"2 + 3 * 4"`` without eval()."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError:
        raise CalcError("could not parse expression") from None
    try:
        return _eval(tree)
    except (ValueError, OverflowError) as exc:
        if isinstance(exc, CalcError):
            raise
        raise CalcError(str(exc)) from None


_NUMBER = r"\d+(?:\.\d+)?"
_OPERATOR_WORDS = [
    (r"\bdivided by\b", "/"),
    (r"\bmultiplied by\b", "*"),
    (r"\bto the power of\b", "**"),
    (r"\btimes\b", "*"),
    (r"\bplus\b", "+"),
    (r"\bminus\b", "-"),
]


def normalize(text: str) -> str:
    """Rewrite common English math phrases into operators the evaluator understands."""
    s = text.lower()
    s = re.sub(rf"({_NUMBER})\s*percent of\s*({_NUMBER})", r"(\1/100)*\2", s)
    s = re.sub(rf"square root of\s*({_NUMBER})", r"sqrt(\1)", s)
    s = re.sub(rf"({_NUMBER})\s*squared", r"\1**2", s)
    s = re.sub(rf"({_NUMBER})\s*cubed", r"\1**3", s)
    for pattern, replacement in _OPERATOR_WORDS:
        s = re.sub(pattern, replacement, s)
    return s


def _candidates(normalized: str) -> list[str]:
    raw = re.findall(r"sqrt\([^()]*\)|[\d\.\+\-\*/\(\)\s]+", normalized)
    usable = []
    for chunk in raw:
        chunk = chunk.strip()
        if not chunk or chunk[0] in "+*/":
            continue  # a leading operator usually means the operand was a variable
        if not re.search(r"\d", chunk):
            continue
        if not re.search(r"[\+\-\*/]|sqrt", chunk):
            continue
        usable.append(chunk)
    return sorted(usable, key=len, reverse=True)


def evaluate_text(text: str) -> float:
    """Find and evaluate the arithmetic in a sentence such as "what is 17 times 23"."""
    for candidate in _candidates(normalize(text)):
        try:
            return evaluate(candidate)
        except CalcError:
            continue
    raise CalcError("no arithmetic expression found")


def summarize(text: str, max_sentences: int = 2) -> str:
    """Pick the most central sentences by word frequency, kept in their original order."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    def words(s: str) -> list[str]:
        return [w for w in re.findall(r"[a-z']+", s.lower()) if w not in _STOPWORDS]

    frequency = Counter(w for s in sentences for w in words(s))
    scores = []
    for index, sentence in enumerate(sentences):
        tokens = words(sentence)
        average = sum(frequency[w] for w in tokens) / len(tokens) if tokens else 0.0
        scores.append((-average, index))
    keep = sorted(index for _, index in sorted(scores)[:max_sentences])
    return " ".join(sentences[i] for i in keep)
