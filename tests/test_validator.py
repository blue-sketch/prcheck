"""Unit tests for deterministic finding validation, deduplication, and formatting."""

from __future__ import annotations

from pr_agent.nodes import format_inline_comment, validate_findings
from pr_agent.schemas import FileDiff, ReviewFinding


def _sample_file_diff() -> FileDiff:
    return FileDiff(
        filename="src/auth.py",
        status="modified",
        patch="@@ -10,2 +10,3 @@\n def login(u):\n+    token = 'hardcoded'\n     return u",
        valid_right_lines=[10, 11, 12],
        numbered_patch="[L10]  def login(u):\n[L11] +    token = 'hardcoded'\n[L12]      return u",
    )


def test_validator_separates_inline_and_unanchored_findings() -> None:
    file_diff = _sample_file_diff()
    valid_finding = ReviewFinding(
        file_path="src/auth.py",
        line=11,
        severity="CRITICAL",
        category="SECURITY",
        title="Hardcoded secret token",
        explanation="Credentials must be loaded from environment or secret manager.",
        suggestion_code="    token = os.environ['AUTH_TOKEN']",
        agent_name="security_auditor",
    )
    hallucinated_finding = ReviewFinding(
        file_path="src/auth.py",
        line=99,
        severity="MEDIUM",
        category="BUG",
        title="Unchecked return value",
        explanation="Line 99 is outside the diff hunk.",
        agent_name="bug_and_test_auditor",
    )

    validated = validate_findings(
        raw_findings=[hallucinated_finding, valid_finding],
        files=[file_diff],
        head_sha="abc1234",
    )

    assert len(validated.inline_findings) == 1
    assert validated.inline_findings[0].line == 11
    assert len(validated.unanchored_findings) == 1
    assert validated.unanchored_findings[0].line == 99
    assert "<!-- pr-review-agent:sha=abc1234 -->" in validated.summary_markdown
    assert "src/auth.py:99" in validated.summary_markdown
    assert "Additional Findings (Outside Inline Diff Hunks)" in validated.summary_markdown


def test_validator_deduplicates_keeping_highest_severity() -> None:
    file_diff = _sample_file_diff()
    low_finding = ReviewFinding(
        file_path="src/auth.py",
        line=11,
        severity="LOW",
        category="SECURITY",
        title="Static string assignment",
        explanation="Low severity duplicate.",
        agent_name="bug_and_test_auditor",
    )
    critical_finding = ReviewFinding(
        file_path="src/auth.py",
        line=11,
        severity="CRITICAL",
        category="SECURITY",
        title="Hardcoded credential",
        explanation="Critical severity duplicate.",
        agent_name="security_auditor",
    )

    validated = validate_findings(
        raw_findings=[low_finding, critical_finding],
        files=[file_diff],
        head_sha="sha-dedup",
    )

    assert len(validated.inline_findings) == 1
    assert validated.inline_findings[0].severity == "CRITICAL"
    assert validated.inline_findings[0].title == "Hardcoded credential"


def test_format_inline_comment_includes_github_suggestion_block() -> None:
    finding = ReviewFinding(
        file_path="src/auth.py",
        line=11,
        severity="HIGH",
        category="BUG",
        title="Missing None check",
        explanation="Guard against None input before accessing attribute.",
        suggestion_code="```python\n    if user is None:\n        return None\n```",
        agent_name="bug_and_test_auditor",
    )

    # Validator strips accidental markdown fences before formatting
    assert finding.suggestion_code == "    if user is None:\n        return None"

    payload = format_inline_comment(finding)

    assert payload["path"] == "src/auth.py"
    assert payload["line"] == 11
    assert payload["side"] == "RIGHT"
    assert "```suggestion\n    if user is None:\n        return None\n```" in payload["body"]


def test_zero_findings_summary_badge() -> None:
    validated = validate_findings(
        raw_findings=[],
        files=[_sample_file_diff()],
        head_sha="clean-sha",
    )

    assert validated.inline_findings == []
    assert validated.unanchored_findings == []
    assert "No blocking issues found." in validated.summary_markdown
    assert "<!-- pr-review-agent:sha=clean-sha -->" in validated.summary_markdown
