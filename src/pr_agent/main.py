"""CLI entrypoint supporting live GitHub PR mode and local --dry-run modes."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from rich.console import Console

from pr_agent.config import get_settings
from pr_agent.diff_parser import parse_raw_unified_diff
from pr_agent.graph import build_review_graph
from pr_agent.schemas import ReviewState


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="pr-agent",
        description="Autonomous GitHub PR Review & Auto-Fix Agent powered by LangGraph & Gemini.",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default="",
        help="GitHub repository in 'owner/name' format.",
    )
    parser.add_argument(
        "--pr",
        type=int,
        default=0,
        help="Pull Request number to review.",
    )
    parser.add_argument(
        "--diff-file",
        type=str,
        default="",
        help="Path to a local unified diff file for offline review.",
    )
    parser.add_argument(
        "--git-diff",
        type=str,
        default="",
        help="Git revision or range to diff locally (e.g., HEAD~1 or main...HEAD).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run review without posting comments to GitHub.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional JSON file path to write review output when using --dry-run.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def _load_local_diff(diff_file: str, git_diff_ref: str) -> tuple[str, str]:
    if diff_file:
        path = Path(diff_file)
        if not path.is_file():
            raise FileNotFoundError(f"Diff file not found: {diff_file}")
        return path.read_text(encoding="utf-8"), f"Local diff: {path.name}"

    proc = subprocess.run(
        ["git", "diff", git_diff_ref],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout, f"Local git diff ({git_diff_ref})"


def cli(argv: list[str] | None = None) -> int:
    """Run the PR review CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    has_live_target = bool(args.repo and args.pr > 0)
    has_local_target = bool(args.diff_file or args.git_diff)

    if args.diff_file and args.git_diff:
        parser.error("Use either --diff-file or --git-diff, not both.")
    if not has_live_target and not has_local_target:
        parser.error("Provide either (--repo OWNER/NAME --pr NUMBER), --diff-file, or --git-diff.")
    if (args.repo and args.pr <= 0) or (args.pr > 0 and not args.repo):
        parser.error("Both --repo and --pr (> 0) are required for live GitHub PR mode.")

    settings = get_settings()
    dry_run = bool(args.dry_run or settings.dry_run or has_local_target)

    initial_files = []
    pr_title = ""
    head_sha = "local"
    if has_local_target:
        diff_text, pr_title = _load_local_diff(args.diff_file, args.git_diff)
        initial_files = parse_raw_unified_diff(diff_text)

    initial_state: ReviewState = {
        "repo_name": args.repo,
        "pr_number": args.pr,
        "head_sha": head_sha,
        "pr_title": pr_title,
        "pr_body": "",
        "dry_run": dry_run,
        "skipped_reason": None,
        "files": initial_files,
        "raw_findings": [],
        "validated_review": None,
        "posted_review_url": None,
        "output_path": args.output or None,
    }

    graph = build_review_graph()
    final_state = graph.invoke(initial_state)

    console = Console()
    if final_state.get("skipped_reason"):
        console.print(f"[yellow]Skipped:[/yellow] {final_state['skipped_reason']}")
    elif final_state.get("posted_review_url"):
        console.print(f"[green]Posted review:[/green] {final_state['posted_review_url']}")

    return 0


if __name__ == "__main__":
    sys.exit(cli())
