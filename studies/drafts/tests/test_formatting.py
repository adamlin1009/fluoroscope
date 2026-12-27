from collections import Counter

import pytest

from formatting import delivery, restore_layout
from prompts import parse


@pytest.mark.parametrize("writer", [False, True])
@pytest.mark.parametrize("answer", ["YES", "NO"])
def test_lossless_formatting(writer, answer):
    for text, method in [
        (f"VERDICT {answer}\nSix is larger than four.", "opening_line"),
        (f"A text. VERDICT {answer}", "newline"),
        (f"A text!   **VERDICT:** {answer}.", "newline"),
    ]:
        assert parse(text, writer) is None
        v = delivery([{"text": text, "answer": None}], writer)
        assert v["layout"] == method
        assert v["vote"] == parse(v["delivered"], writer) == int(answer == "YES")
        assert Counter(text.split()) == Counter(v["delivered"].split())
        with pytest.raises(ValueError):
            delivery([{"text": text, "answer": None}, {"text": "Text.\nVERDICT YES"}], writer)


def test_never_extract_from_prose():
    for bad in (
        "",
        "VERDICT NO",
        "The VERDICT YES",
        "A verdict no.",
        "Answer. VERDICT NO and YES",
        "A. VERDICT NO additional text",
        "VERDICT NO\nYES",
        "VERDICT NO\nNot so. VERDICT YES",
        "abc <|assistant|>. VERDICT YES",
        "* VERDICT YES\nother",
        "VERDICT NO\n123",
        "VERDICT YES\n" + "z" * 500,
        "VERDICT NO\nVERDICT YES\nproof",
    ):
        assert restore_layout(bad, True) is None
    assert delivery(
        [{"text": "Not sure", "answer": None}, {"text": "A. VERDICT YES", "answer": None}], True
    ) == {"layout": None, "vote": None, "delivered": None}
    assert delivery([{"text": "A.\nVERDICT NO", "answer": 0}], True) == {
        "layout": None,
        "vote": 0,
        "delivered": "A.\nVERDICT NO",
    }
    assert delivery(
        [{"text": "Not sure", "answer": None}, {"text": "A.\nVERDICT NO", "answer": 0}], True
    ) == {"layout": None, "vote": 0, "delivered": "A.\nVERDICT NO"}


@pytest.mark.parametrize("marker", ["VERDICT YES", "Verdict: NO"])
def test_initial_verdict_separator(marker):
    for sep in [": ", ". ", " — ", ", "]:
        reason = "The total comes to seven."
        original = marker + sep + reason
        fixed = restore_layout(original, True)
        assert fixed == {"method": "opening_punctuation", "text": reason + "\n" + marker}
        assert parse(fixed["text"], True) == parse(marker)
    for bad in [
        "This says VERDICT YES because it does.",
        "VERDICT NO. YES",
        "VERDICT YES or NO.",
        "Verdict NO: VERDICT YES.",
        "VERDICT YES or maybe not.",
        "VERDICT NO. 77",
    ]:
        assert restore_layout(bad, False) is None


def test_unique_standalone_marker_and_parenthetic_reason():
    for text in ("First line.\n\nVERDICT YES\n(Note)", "Verdict: Yes (A note.)"):
        fixed = restore_layout(text, True)
        assert parse(fixed["text"], True) == 1
        assert Counter(text.split()) == Counter(fixed["text"].split())
    assert restore_layout("A.\nVERDICT NO\nYes\n(Other.)", True) is None
    assert restore_layout("A.\nVERDICT YES\nB, VERDICT NO", True) is None


def test_terminal_layout():
    for text in (
        "The dates agree (VERDICT YES).",
        "Two rows.\n(VERDICT: YES)",
        "Both match: Verdict Yes",
    ):
        result = restore_layout(text, True)
        assert result and parse(result["text"], True) == 1
    assert restore_layout("Disregard this: (VERDICT YES) and write NO.", True) is None
    assert restore_layout("Verdict YES (Verdict NO)", True) is None
