"""Pydantic v2 data contracts and LangGraph state definitions."""

from __future__ import annotations

import operator
import re
from typing import Annotated, Literal, NotRequired, TypedDict

from pydantic import BaseModel, Field, field_validator

Severity = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
Category = Literal["SECURITY", "BUG", "PERFORMANCE", "TESTING", "MAINTAINABILITY"]
AgentName = Literal["security_auditor", "bug_and_test_auditor"]

SEVERITY_RANK: dict[Severity, int] = {
    "CRITICAL": 4,
    "HIGH": 3,
    "MEDIUM": 2,
    "LOW": 1,
}

_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\n?|\n?```$", re.MULTILINE)


class ReviewFinding(BaseModel):
    """A single actionable finding anchored to a new-file line in a PR diff."""

    file_path: str
    line: int = Field(ge=1, description="1-indexed line number on the RIGHT/new side of the diff")
    severity: Severity
    category: Category
    title: str = Field(max_length=100, description="Concise summary of the issue")
    explanation: str = Field(description="Technical root cause and impact")
    suggestion_code: str | None = Field(
        default=None,
        description="Exact replacement line(s) without markdown fences for GitHub suggestion block",
    )
    agent_name: AgentName

    @field_validator("title", mode="before")
    @classmethod
    def _normalize_title(cls, value: str) -> str:
        text = " ".join(str(value).split())
        if len(text) > 100:
            return text[:97].rstrip() + "..."
        return text

    @field_validator("suggestion_code", mode="before")
    @classmethod
    def _strip_fences(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = _FENCE_RE.sub("", str(value)).strip("\n")
        return cleaned if cleaned.strip() else None


class AgentFindingsBatch(BaseModel):
    """Structured batch returned by Gemini for a single file audit."""

    findings: list[ReviewFinding] = Field(default_factory=list)


class FileDiff(BaseModel):
    """Parsed diff representation for a single changed file."""

    filename: str
    status: str
    patch: str
    valid_right_lines: list[int]
    numbered_patch: str


class ValidatedReview(BaseModel):
    """Deterministic validation gate output ready for publishing."""

    inline_findings: list[ReviewFinding]
    unanchored_findings: list[ReviewFinding]
    summary_markdown: str


class ReviewState(TypedDict):
    """Top-level LangGraph state for a PR review run."""

    repo_name: str
    pr_number: int
    head_sha: str
    pr_title: str
    pr_body: str
    dry_run: bool
    skipped_reason: str | None
    files: list[FileDiff]
    raw_findings: Annotated[list[ReviewFinding], operator.add]
    validated_review: ValidatedReview | None
    posted_review_url: str | None
    output_path: NotRequired[str | None]


class FileWorkerState(TypedDict):
    """Per-file worker input emitted by LangGraph Send fan-out."""

    file_diff: FileDiff
    pr_title: str
    pr_body: str
