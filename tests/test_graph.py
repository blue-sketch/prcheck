"""End-to-end LangGraph integration tests with mocked LLM and GitHub client."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from github import GithubException

from pr_agent.github_client import GitHubPRClient, PRContext
from pr_agent.graph import build_review_graph
from pr_agent.schemas import AgentFindingsBatch, ReviewFinding, ReviewState


def test_end_to_end_graph_parallel_fanout_and_github_post(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = MagicMock()
    mock_client.fetch_pr_context.return_value = PRContext(
        repo_name="acme/webapp",
        pr_number=42,
        head_sha="deadbeef123",
        pr_title="Add user lookup",
        pr_body="Implements search endpoint",
        already_reviewed=False,
        files=[
            {
                "filename": "app/api.py",
                "status": "modified",
                "patch": (
                    "@@ -1,1 +1,3 @@\n"
                    " def query(u):\n"
                    "+    sql = f'SELECT * FROM t WHERE u={u}'\n"
                    "+    return sql"
                ),
            },
            {
                "filename": "app/utils.py",
                "status": "modified",
                "patch": "@@ -10,1 +10,2 @@\n def parse(x):\n+    return x.strip()",
            },
        ],
    )
    mock_client.post_review.return_value = "https://github.com/acme/webapp/pull/42#pullrequestreview-1"

    monkeypatch.setattr("pr_agent.nodes.GitHubPRClient", lambda: mock_client)

    llm_calls: list[str] = []

    def fake_generate_structured(system_prompt: str, user_prompt: str, response_model: type):
        llm_calls.append(user_prompt)
        is_security = "principal application security engineer" in system_prompt
        if "app/api.py" in user_prompt and is_security:
            return AgentFindingsBatch(
                findings=[
                    ReviewFinding(
                        file_path="app/api.py",
                        line=2,
                        severity="CRITICAL",
                        category="SECURITY",
                        title="SQL injection via f-string",
                        explanation="User input is interpolated directly into SQL.",
                        suggestion_code="    sql = 'SELECT * FROM t WHERE u = ?'",
                        agent_name="security_auditor",
                    )
                ]
            )
        if "app/utils.py" in user_prompt and not is_security:
            return AgentFindingsBatch(
                findings=[
                    ReviewFinding(
                        file_path="app/utils.py",
                        line=999,  # Out-of-hunk line must be downgraded, not posted inline
                        severity="HIGH",
                        category="BUG",
                        title="Possible None dereference",
                        explanation="x could be None at runtime.",
                        agent_name="bug_and_test_auditor",
                    )
                ]
            )
        return AgentFindingsBatch(findings=[])

    monkeypatch.setattr("pr_agent.nodes.generate_structured", fake_generate_structured)

    graph = build_review_graph()
    initial_state: ReviewState = {
        "repo_name": "acme/webapp",
        "pr_number": 42,
        "head_sha": "",
        "pr_title": "",
        "pr_body": "",
        "dry_run": False,
        "skipped_reason": None,
        "files": [],
        "raw_findings": [],
        "validated_review": None,
        "posted_review_url": None,
    }

    final_state = graph.invoke(initial_state)

    # 2 files x 2 parallel auditors = 4 LLM calls
    assert len(llm_calls) == 4
    assert final_state["posted_review_url"] == "https://github.com/acme/webapp/pull/42#pullrequestreview-1"

    mock_client.post_review.assert_called_once()
    call_kwargs = mock_client.post_review.call_args.kwargs
    assert call_kwargs["repo_name"] == "acme/webapp"
    assert call_kwargs["pr_number"] == 42
    assert call_kwargs["commit_id"] == "deadbeef123"
    assert "<!-- pr-review-agent:sha=deadbeef123 -->" in call_kwargs["body"]
    assert "app/utils.py:999" in call_kwargs["body"]

    inline_comments = call_kwargs["comments"]
    assert len(inline_comments) == 1
    assert inline_comments[0]["path"] == "app/api.py"
    assert inline_comments[0]["line"] == 2
    assert inline_comments[0]["side"] == "RIGHT"
    assert "```suggestion" in inline_comments[0]["body"]


def test_graph_skips_when_already_reviewed(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = MagicMock()
    mock_client.fetch_pr_context.return_value = PRContext(
        repo_name="acme/webapp",
        pr_number=42,
        head_sha="same_sha",
        pr_title="Existing PR",
        pr_body="",
        already_reviewed=True,
        files=[],
    )
    monkeypatch.setattr("pr_agent.nodes.GitHubPRClient", lambda: mock_client)

    llm_mock = MagicMock()
    monkeypatch.setattr("pr_agent.nodes.generate_structured", llm_mock)

    graph = build_review_graph()
    final_state = graph.invoke(
        {
            "repo_name": "acme/webapp",
            "pr_number": 42,
            "head_sha": "",
            "pr_title": "",
            "pr_body": "",
            "dry_run": False,
            "skipped_reason": None,
            "files": [],
            "raw_findings": [],
            "validated_review": None,
            "posted_review_url": None,
        }
    )

    assert final_state["skipped_reason"] == "Already reviewed commit same_sha"
    llm_mock.assert_not_called()
    mock_client.post_review.assert_not_called()


def test_graph_dry_run_writes_json_without_github_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pr_agent.diff_parser import parse_raw_unified_diff

    diff_text = "\n".join(
        [
            "diff --git a/src/calc.py b/src/calc.py",
            "--- a/src/calc.py",
            "+++ b/src/calc.py",
            "@@ -1,1 +1,2 @@",
            " def add(a: int, b: int) -> int:",
            "+    return a + b",
        ]
    )
    files = parse_raw_unified_diff(diff_text)
    monkeypatch.setattr(
        "pr_agent.nodes.generate_structured",
        lambda *args, **kwargs: AgentFindingsBatch(findings=[]),
    )
    github_mock = MagicMock()
    monkeypatch.setattr("pr_agent.nodes.GitHubPRClient", github_mock)

    output_file = tmp_path / "review.json"
    graph = build_review_graph()
    final_state = graph.invoke(
        {
            "repo_name": "",
            "pr_number": 0,
            "head_sha": "local",
            "pr_title": "Local dry run",
            "pr_body": "",
            "dry_run": True,
            "skipped_reason": None,
            "files": files,
            "raw_findings": [],
            "validated_review": None,
            "posted_review_url": None,
            "output_path": str(output_file),
        }
    )

    assert final_state["posted_review_url"] is None
    github_mock.assert_not_called()
    written = json.loads(output_file.read_text(encoding="utf-8"))
    assert written["validated_review"]["inline_findings"] == []


def test_github_client_422_fallback_and_auth_token(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_auth: list[object] = []
    mock_pr = MagicMock()
    mock_pr.html_url = "https://github.com/acme/repo/pull/1"

    fallback_review = MagicMock()
    fallback_review.html_url = "https://github.com/acme/repo/pull/1#pullrequestreview-99"

    def create_review_side_effect(*args, **kwargs):
        if kwargs.get("comments"):
            raise GithubException(422, {"message": "Unprocessable Entity"}, None)
        return fallback_review

    mock_pr.create_review.side_effect = create_review_side_effect

    mock_repo = MagicMock()
    mock_repo.get_pull.return_value = mock_pr
    mock_repo.get_commit.return_value = MagicMock()

    mock_github_instance = MagicMock()
    mock_github_instance.get_repo.return_value = mock_repo

    def fake_github(*args, **kwargs):
        captured_auth.append(kwargs.get("auth"))
        return mock_github_instance

    monkeypatch.setattr("pr_agent.github_client.Github", fake_github)

    client = GitHubPRClient(token="ghp_test_token")
    url = client.post_review(
        repo_name="acme/repo",
        pr_number=1,
        commit_id="sha123",
        body="Summary body",
        comments=[{"path": "a.py", "line": 5, "side": "RIGHT", "body": "Fix me"}],
    )

    assert len(captured_auth) == 1
    assert captured_auth[0] is not None
    assert url == "https://github.com/acme/repo/pull/1#pullrequestreview-99"
    assert mock_pr.create_review.call_count == 2
    second_call_kwargs = mock_pr.create_review.call_args_list[1].kwargs
    assert "comments" not in second_call_kwargs
    assert "a.py:5" in second_call_kwargs["body"]
