"""Unit tests for the pr-agent CLI argument parsing and local diff-file execution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pr_agent.main import cli
from pr_agent.schemas import AgentFindingsBatch


def test_cli_requires_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["pr-agent"])
    with pytest.raises(SystemExit) as exc_info:
        cli([])
    assert exc_info.value.code == 2


def test_cli_diff_file_dry_run_writes_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diff_path = tmp_path / "sample.diff"
    diff_path.write_text(
        "\n".join(
            [
                "diff --git a/src/example.py b/src/example.py",
                "--- a/src/example.py",
                "+++ b/src/example.py",
                "@@ -1,1 +1,2 @@",
                " def ping() -> str:",
                "+    return 'pong'",
            ]
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "out.json"

    monkeypatch.setattr(
        "pr_agent.nodes.generate_structured",
        lambda *args, **kwargs: AgentFindingsBatch(findings=[]),
    )

    exit_code = cli(
        [
            "--diff-file",
            str(diff_path),
            "--dry-run",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["validated_review"]["inline_findings"] == []
    assert "No blocking issues found." in payload["validated_review"]["summary_markdown"]
