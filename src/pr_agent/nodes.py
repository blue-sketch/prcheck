"""LangGraph nodes: ingestion, parallel auditors, validation gate, and review publisher."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from langgraph.graph import END
from langgraph.types import Send
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pr_agent.diff_parser import build_file_diffs
from pr_agent.github_client import GitHubPRClient, idempotency_marker
from pr_agent.llm import generate_structured
from pr_agent.schemas import (
    SEVERITY_RANK,
    AgentFindingsBatch,
    FileDiff,
    FileWorkerState,
    ReviewFinding,
    ReviewState,
    ValidatedReview,
)

logger = logging.getLogger(__name__)

SECURITY_SYSTEM_PROMPT = """You are a principal application security engineer auditing a PR diff.
Inspect ONLY the provided `[L<num>]`-annotated unified diff for concrete security vulnerabilities:
- SQL injection / NoSQL injection
- Cross-site scripting (XSS)
- Command / shell / code injection
- Hardcoded secrets, tokens, private keys, or credentials
- Broken authentication, authorization, or access control
- Insecure deserialization, path traversal, or SSRF

Strict Rules:
1. You MUST cite exact `[L<num>]` line numbers visible in the annotated diff
   (use integer line numbers, e.g., 42 for `[L42]`).
2. Never invent line numbers outside `[L<num>]` annotations or comment on `[DEL]` lines.
3. Set `agent_name` to `"security_auditor"` and `file_path` to the exact filename provided.
4. Provide `suggestion_code` ONLY when a concise, unambiguous fix applies directly to that
   line/block, strictly without markdown code fences.
5. Anti-nitpick rule: If no genuine security flaws exist in this diff, return `{"findings": []}`.
   Do NOT report style preferences or speculative issues."""

BUG_AND_TEST_SYSTEM_PROMPT = """You are a staff software reliability engineer auditing a PR diff.
Inspect ONLY the provided `[L<num>]`-annotated unified diff for concrete correctness bugs
and critical missing tests:
- Null / None / undefined dereferences
- Race conditions, concurrency bugs, or missing locks/atomicity
- Unhandled exceptions or swallowed errors on failure paths
- Off-by-one errors, incorrect boundary checks, or infinite loops
- Resource leaks (unclosed files, connections, streams)
- Critical missing edge-case tests for newly introduced risky logic

Strict Rules:
1. You MUST cite exact `[L<num>]` line numbers visible in the annotated diff
   (use integer line numbers, e.g., 42 for `[L42]`).
2. Never invent line numbers outside `[L<num>]` annotations or comment on `[DEL]` lines.
3. Set `agent_name` to `"bug_and_test_auditor"` and `file_path` to the exact filename provided.
4. When a single-line or compact fix is unambiguous, provide `suggestion_code` as exact
   replacement code strictly without markdown fences.
5. Anti-nitpick rule: Do NOT comment on formatting, naming preferences, or clean well-typed
   refactors. If no genuine bugs or critical test gaps exist, return `{"findings": []}`."""


def _build_worker_user_prompt(state: FileWorkerState) -> str:
    file_diff = state["file_diff"]
    pr_title = state.get("pr_title") or "(untitled)"
    pr_body = state.get("pr_body") or "(no description)"
    return (
        f"PR Title: {pr_title}\n"
        f"PR Description: {pr_body}\n"
        f"File: {file_diff.filename} (status: {file_diff.status})\n"
        f"Valid commentable RIGHT-side lines: {file_diff.valid_right_lines}\n\n"
        f"Annotated Diff:\n{file_diff.numbered_patch}"
    )


def ingest_pr(state: ReviewState) -> dict[str, Any]:
    """Ingest PR metadata and files from GitHub, or pass through pre-parsed local diffs."""
    existing_files = state.get("files") or []
    if existing_files:
        return {"skipped_reason": state.get("skipped_reason")}

    repo_name = state.get("repo_name", "")
    pr_number = state.get("pr_number", 0)
    if not repo_name or pr_number <= 0:
        return {
            "files": [],
            "skipped_reason": state.get("skipped_reason") or "No reviewable diff files provided.",
        }

    client = GitHubPRClient()
    ctx = client.fetch_pr_context(repo_name=repo_name, pr_number=pr_number)

    if ctx.already_reviewed:
        return {
            "head_sha": ctx.head_sha,
            "pr_title": ctx.pr_title,
            "pr_body": ctx.pr_body,
            "files": [],
            "skipped_reason": f"Already reviewed commit {ctx.head_sha}",
        }

    parsed_files = build_file_diffs(ctx.files)
    skipped = None if parsed_files else "No reviewable source files changed in this PR."
    return {
        "head_sha": ctx.head_sha,
        "pr_title": ctx.pr_title,
        "pr_body": ctx.pr_body,
        "files": parsed_files,
        "skipped_reason": skipped,
    }


def route_after_ingest(state: ReviewState) -> list[Send] | str:
    """Fan out in parallel to security and bug/test auditors for every reviewable file."""
    if state.get("skipped_reason") or not state.get("files"):
        return END

    pr_title = state.get("pr_title", "")
    pr_body = state.get("pr_body", "")
    sends: list[Send] = []
    for file_diff in state["files"]:
        worker_payload: FileWorkerState = {
            "file_diff": file_diff,
            "pr_title": pr_title,
            "pr_body": pr_body,
        }
        sends.append(Send("security_auditor", worker_payload))
        sends.append(Send("bug_and_test_auditor", worker_payload))
    return sends


def _run_auditor(
    state: FileWorkerState,
    system_prompt: str,
    agent_name: str,
) -> dict[str, list[ReviewFinding]]:
    file_diff = state["file_diff"]
    user_prompt = _build_worker_user_prompt(state)
    batch = generate_structured(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_model=AgentFindingsBatch,
    )
    normalized = [
        finding.model_copy(update={"file_path": file_diff.filename, "agent_name": agent_name})
        for finding in batch.findings
    ]
    return {"raw_findings": normalized}


def security_auditor(state: FileWorkerState) -> dict[str, list[ReviewFinding]]:
    """Parallel worker node auditing a single file diff for security vulnerabilities."""
    return _run_auditor(state, SECURITY_SYSTEM_PROMPT, "security_auditor")


def bug_and_test_auditor(state: FileWorkerState) -> dict[str, list[ReviewFinding]]:
    """Parallel worker node auditing a single file diff for bugs and missing edge-case tests."""
    return _run_auditor(state, BUG_AND_TEST_SYSTEM_PROMPT, "bug_and_test_auditor")


def deduplicate_findings(findings: list[ReviewFinding]) -> list[ReviewFinding]:
    """Deduplicate findings by (file_path, line, category), keeping highest severity."""
    best_by_key: dict[tuple[str, int, str], ReviewFinding] = {}
    for finding in findings:
        key = (finding.file_path, finding.line, finding.category)
        existing = best_by_key.get(key)
        if existing is None:
            best_by_key[key] = finding
            continue

        new_rank = SEVERITY_RANK[finding.severity]
        old_rank = SEVERITY_RANK[existing.severity]
        if new_rank > old_rank or (
            new_rank == old_rank and finding.suggestion_code and not existing.suggestion_code
        ):
            best_by_key[key] = finding

    return list(best_by_key.values())


def _sort_key(finding: ReviewFinding) -> tuple[int, str, int]:
    return (-SEVERITY_RANK[finding.severity], finding.file_path, finding.line)


def render_summary_markdown(
    head_sha: str,
    inline_findings: list[ReviewFinding],
    unanchored_findings: list[ReviewFinding],
) -> str:
    """Render the PR review summary markdown with idempotency marker and severity table."""
    all_findings = [*inline_findings, *unanchored_findings]
    counts = {sev: 0 for sev in ("CRITICAL", "HIGH", "MEDIUM", "LOW")}
    for finding in all_findings:
        counts[finding.severity] += 1

    lines: list[str] = [
        idempotency_marker(head_sha or "local"),
        "## Autonomous PR Review",
        "",
    ]

    if not all_findings:
        lines.extend(
            [
                "> **Status:** No blocking issues found.",
                "",
                "| Severity | Count |",
                "| --- | ---: |",
                "| CRITICAL | 0 |",
                "| HIGH | 0 |",
                "| MEDIUM | 0 |",
                "| LOW | 0 |",
            ]
        )
        return "\n".join(lines)

    lines.extend(
        [
            "| Severity | Count |",
            "| --- | ---: |",
            f"| CRITICAL | {counts['CRITICAL']} |",
            f"| HIGH | {counts['HIGH']} |",
            f"| MEDIUM | {counts['MEDIUM']} |",
            f"| LOW | {counts['LOW']} |",
            "",
            f"Posted **{len(inline_findings)}** inline comment(s) "
            f"and **{len(unanchored_findings)}** summary-level finding(s).",
        ]
    )

    if unanchored_findings:
        lines.extend(
            [
                "",
                "### Additional Findings (Outside Inline Diff Hunks)",
                "",
            ]
        )
        for finding in unanchored_findings:
            lines.append(
                f"- **[{finding.severity}] [{finding.category}]** "
                f"`{finding.file_path}:{finding.line}` — **{finding.title}** "
                f"({finding.agent_name})\n\n  {finding.explanation}"
            )
            if finding.suggestion_code:
                lines.append(f"\n  ```text\n  {finding.suggestion_code}\n  ```")

    return "\n".join(lines)


def validate_findings(
    raw_findings: list[ReviewFinding],
    files: list[FileDiff],
    head_sha: str = "local",
) -> ValidatedReview:
    """Deterministic validation gate ensuring zero unanchored GitHub 422 comments."""
    valid_lines_by_file: dict[str, set[int]] = {
        file_diff.filename: set(file_diff.valid_right_lines) for file_diff in files
    }
    deduped = deduplicate_findings(raw_findings)

    inline_findings: list[ReviewFinding] = []
    unanchored_findings: list[ReviewFinding] = []

    for finding in deduped:
        valid_lines = valid_lines_by_file.get(finding.file_path, set())
        if finding.line in valid_lines:
            inline_findings.append(finding)
        else:
            unanchored_findings.append(finding)

    inline_findings.sort(key=_sort_key)
    unanchored_findings.sort(key=_sort_key)

    summary_markdown = render_summary_markdown(
        head_sha=head_sha,
        inline_findings=inline_findings,
        unanchored_findings=unanchored_findings,
    )
    return ValidatedReview(
        inline_findings=inline_findings,
        unanchored_findings=unanchored_findings,
        summary_markdown=summary_markdown,
    )


def validate_and_aggregate(state: ReviewState) -> dict[str, ValidatedReview]:
    """Fan-in gate verifying all findings against diff hunks and ranking them."""
    validated = validate_findings(
        raw_findings=state.get("raw_findings", []),
        files=state.get("files", []),
        head_sha=state.get("head_sha") or "local",
    )
    return {"validated_review": validated}


def format_inline_comment(finding: ReviewFinding) -> dict[str, Any]:
    """Format a validated inline finding into a GitHub PR Review comment payload."""
    parts = [
        f"**[{finding.severity}] {finding.category}: {finding.title}**",
        "",
        finding.explanation,
    ]
    if finding.suggestion_code:
        parts.extend(
            [
                "",
                "```suggestion",
                finding.suggestion_code,
                "```",
            ]
        )
    parts.extend(["", f"_Reported by `{finding.agent_name}`_"])
    return {
        "path": finding.file_path,
        "line": finding.line,
        "side": "RIGHT",
        "body": "\n".join(parts),
    }


def _print_dry_run_report(state: ReviewState, validated: ValidatedReview) -> None:
    console = Console()
    console.print(
        Panel.fit(
            f"[bold]Dry-Run Review Report[/bold]\n"
            f"Repo: {state.get('repo_name') or 'local'} | "
            f"PR: #{state.get('pr_number', 0)} | "
            f"SHA: {state.get('head_sha') or 'local'}",
            border_style="cyan",
        )
    )

    all_findings = [*validated.inline_findings, *validated.unanchored_findings]
    if not all_findings:
        console.print("[green]No blocking issues found.[/green]")
        return

    table = Table(title="Validated Review Findings", show_lines=True)
    table.add_column("Anchor", style="magenta", no_wrap=True)
    table.add_column("Severity", style="bold", no_wrap=True)
    table.add_column("Category", no_wrap=True)
    table.add_column("Location", style="cyan")
    table.add_column("Title & Details")

    for finding in validated.inline_findings:
        details = f"{finding.title}\n{finding.explanation}"
        if finding.suggestion_code:
            details += f"\nSuggestion:\n{finding.suggestion_code}"
        table.add_row(
            "INLINE",
            finding.severity,
            finding.category,
            f"{finding.file_path}:{finding.line}",
            details,
        )

    for finding in validated.unanchored_findings:
        details = f"{finding.title}\n{finding.explanation}"
        table.add_row(
            "SUMMARY",
            finding.severity,
            finding.category,
            f"{finding.file_path}:{finding.line}",
            details,
        )

    console.print(table)


def publish_review(state: ReviewState) -> dict[str, Any]:
    """Print dry-run output or post the validated review to GitHub."""
    validated = state.get("validated_review")
    if validated is None:
        return {"posted_review_url": None}

    if state.get("dry_run", False):
        _print_dry_run_report(state, validated)
        output_path = state.get("output_path")
        if output_path:
            payload = {
                "repo_name": state.get("repo_name", ""),
                "pr_number": state.get("pr_number", 0),
                "head_sha": state.get("head_sha", "local"),
                "validated_review": validated.model_dump(),
            }
            Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {"posted_review_url": None}

    comments = [format_inline_comment(finding) for finding in validated.inline_findings]
    client = GitHubPRClient()
    url = client.post_review(
        repo_name=state["repo_name"],
        pr_number=state["pr_number"],
        commit_id=state["head_sha"],
        body=validated.summary_markdown,
        comments=comments,
    )
    return {"posted_review_url": url}
