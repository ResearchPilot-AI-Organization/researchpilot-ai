from researchpilot.intelligence.verification import check_answer_rules


def test_valid_answer():
    assert check_answer_rules("Answer [1].", 1, []) == []


def test_missing_citations():
    issues = check_answer_rules("Answer without sources.", 0, [])
    assert "The answer contains no valid citations." in issues


def test_invalid_citations():
    issues = check_answer_rules("Answer [9].", 0, [9])
    assert "Invalid citation markers: [9]" in issues


def test_empty_answer():
    issues = check_answer_rules("   ", 0, [])
    assert "The answer is empty." in issues


def test_insufficient_evidence():
    issues = check_answer_rules(
        "Insufficient evidence to answer.",
        0,
        [],
        insufficient_evidence=True,
    )
    assert issues == []