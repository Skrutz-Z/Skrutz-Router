import pytest

from skrutz_router.tools import CalcError, evaluate, evaluate_text, summarize


def test_arithmetic_respects_precedence():
    assert evaluate("2 + 3 * 4") == 14


def test_power_and_unary_minus():
    assert evaluate("2**10") == 1024
    assert evaluate("-2**2") == -4


def test_division_by_zero_is_a_calc_error():
    with pytest.raises(CalcError, match="division by zero"):
        evaluate("1/0")


@pytest.mark.parametrize("bad", ["__import__('os').system('ls')", "open('x')", "x + 1"])
def test_rejects_anything_that_is_not_arithmetic(bad):
    with pytest.raises(CalcError):
        evaluate(bad)


def test_exponent_guard_blocks_huge_powers():
    with pytest.raises(CalcError, match="exponent"):
        evaluate("2**100000")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("what is 17 times 23", 391),
        ("calculate 15 percent of 240", 36.0),
        ("what is the square root of 144", 12.0),
        ("what's 9 squared", 81),
        ("what is 14 plus 58", 72),
        ("what is 1000 divided by 8 plus 3", 128),
    ],
)
def test_text_extraction(text, expected):
    assert evaluate_text(text) == expected


def test_variables_are_not_guessed():
    with pytest.raises(CalcError):
        evaluate_text("solve 2x + 5 = 13")


def test_summary_keeps_original_order_and_only_source_sentences():
    sentences = [
        "Cats sleep a lot.",
        "Dogs bark at strangers.",
        "Cats also groom themselves often.",
        "The weather was nice.",
        "Cats sleep in sunbeams.",
    ]
    out = summarize(" ".join(sentences), max_sentences=2)
    picked = [s for s in sentences if s in out]
    assert len(picked) == 2
    assert out == " ".join(picked)
    assert picked == sorted(picked, key=sentences.index)


def test_short_text_is_returned_unchanged():
    assert summarize("One sentence only.") == "One sentence only."
