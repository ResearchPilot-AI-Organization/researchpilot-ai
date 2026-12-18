"""Hybrid answer verification for ResearchPilot AI."""


def check_answer_rules(
    answer: str,
    citation_count: int,
    invalid_citation_markers: list[int],
    insufficient_evidence: bool = False,
) -> list[str]:
    """Return structural problems detected in an answer."""

    issues = []

    if not answer.strip():
        issues.append("The answer is empty.")

    if citation_count == 0 and not insufficient_evidence:
        issues.append("The answer contains no valid citations.")

    if invalid_citation_markers:
        issues.append(
            f"Invalid citation markers: {invalid_citation_markers}"
        )

    return issues
    