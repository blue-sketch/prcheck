"""Precision/recall benchmark evaluating the PR review graph on synthetic diffs."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

from pr_agent.config import get_settings
from pr_agent.diff_parser import parse_raw_unified_diff
from pr_agent.graph import build_review_graph
from pr_agent.schemas import ReviewState


@dataclass(frozen=True)
class EvalCase:
    """Expected behavior for a synthetic diff fixture."""

    fixture_name: str
    expected_categories: set[str]
    expect_zero_blocking: bool = False


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        fixture_name="sql_injection.diff",
        expected_categories={"SECURITY"},
        expect_zero_blocking=False,
    ),
    EvalCase(
        fixture_name="race_condition_null.diff",
        expected_categories={"BUG"},
        expect_zero_blocking=False,
    ),
    EvalCase(
        fixture_name="clean_refactor.diff",
        expected_categories=set(),
        expect_zero_blocking=True,
    ),
]


def run_benchmark() -> int:
    """Execute the LangGraph pipeline in dry-run mode across all eval fixtures."""
    console = Console()
    settings = get_settings()
    if not settings.gemini_api_key:
        console.print(
            "[yellow]GEMINI_API_KEY is not set. Skipping live LLM eval benchmark.[/yellow]"
        )
        return 0

    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    graph = build_review_graph()

    table = Table(title="PR Review Agent Benchmark", show_lines=True)
    table.add_column("Fixture", style="cyan")
    table.add_column("Expected", style="white")
    table.add_column("Detected (Inline / Unanchored)", style="magenta")
    table.add_column("Gate Pass Rate", style="green")
    table.add_column("Status", style="bold")

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for case in EVAL_CASES:
        diff_text = (fixtures_dir / case.fixture_name).read_text(encoding="utf-8")
        files = parse_raw_unified_diff(diff_text)
        initial_state: ReviewState = {
            "repo_name": "eval/synthetic",
            "pr_number": 0,
            "head_sha": "eval-sha",
            "pr_title": f"Eval: {case.fixture_name}",
            "pr_body": "",
            "dry_run": True,
            "skipped_reason": None,
            "files": files,
            "raw_findings": [],
            "validated_review": None,
            "posted_review_url": None,
        }
        result = graph.invoke(initial_state)
        validated = result["validated_review"]
        assert validated is not None

        inline_count = len(validated.inline_findings)
        unanchored_count = len(validated.unanchored_findings)
        total_count = inline_count + unanchored_count
        gate_rate = f"{(inline_count / total_count * 100):.0f}%" if total_count else "100%"

        all_findings = [*validated.inline_findings, *validated.unanchored_findings]
        detected_cats = {f.category for f in all_findings}
        blocking = [f for f in all_findings if f.severity in {"CRITICAL", "HIGH"}]

        if case.expect_zero_blocking:
            passed = len(blocking) == 0
            total_fp += len(blocking)
            expected_label = "0 CRITICAL/HIGH"
        else:
            tp = len(case.expected_categories & detected_cats)
            fn = len(case.expected_categories - detected_cats)
            total_tp += tp
            total_fn += fn
            passed = fn == 0
            expected_label = ", ".join(sorted(case.expected_categories))

        detected_label = (
            f"{inline_count} inline / {unanchored_count} unanchored "
            f"({', '.join(sorted(detected_cats)) or 'none'})"
        )
        status_label = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
        table.add_row(case.fixture_name, expected_label, detected_label, gate_rate, status_label)

    console.print(table)
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 1.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 1.0
    console.print(f"[bold]Precision:[/bold] {precision:.2%} | [bold]Recall:[/bold] {recall:.2%}")
    return 0 if total_fn == 0 and total_fp == 0 else 1


if __name__ == "__main__":
    sys.exit(run_benchmark())
