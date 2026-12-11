"""PyGithub client for fetching PR diffs, SHA idempotency checks, and posting reviews."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from github import Auth, Github, GithubException

from pr_agent.config import get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T")

MAX_ATTEMPTS = 3
BASE_BACKOFF_SECONDS = 1.0
RETRYABLE_GITHUB_STATUSES = {429, 500, 502, 503, 504}


def idempotency_marker(head_sha: str) -> str:
    """Return the hidden HTML comment used to avoid duplicate reviews on the same commit."""
    return f"<!-- pr-review-agent:sha={head_sha} -->"


@dataclass(slots=True)
class PRContext:
    """Fetched PR metadata and changed files."""

    repo_name: str
    pr_number: int
    head_sha: str
    pr_title: str
    pr_body: str
    already_reviewed: bool
    files: list[dict[str, str]]


def _with_retry(operation_name: str, func: Callable[[], T]) -> T:
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return func()
        except GithubException as exc:
            last_error = exc
            is_rate_limit = exc.status == 403 and "rate limit" in str(exc.data or "").lower()
            retryable = exc.status in RETRYABLE_GITHUB_STATUSES or is_rate_limit
            if attempt >= MAX_ATTEMPTS or not retryable:
                raise
            delay = BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
            logger.warning(
                "GitHub %s failed (status=%s, attempt %d/%d). Retrying in %.1fs...",
                operation_name,
                exc.status,
                attempt,
                MAX_ATTEMPTS,
                delay,
            )
            time.sleep(delay)
        except (TimeoutError, ConnectionError, OSError) as exc:
            last_error = exc
            if attempt >= MAX_ATTEMPTS:
                raise
            delay = BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
            logger.warning(
                "Network error during GitHub %s (attempt %d/%d): %s. Retrying in %.1fs...",
                operation_name,
                attempt,
                MAX_ATTEMPTS,
                exc,
                delay,
            )
            time.sleep(delay)

    raise RuntimeError(
        f"GitHub {operation_name} failed after {MAX_ATTEMPTS} attempts: {last_error}"
    )


class GitHubPRClient:
    """Wrapper around PyGithub using non-deprecated Auth.Token authentication."""

    def __init__(self, token: str | None = None) -> None:
        resolved_token = token if token is not None else get_settings().github_token
        if not resolved_token:
            raise RuntimeError(
                "GITHUB_TOKEN is missing. Set GITHUB_TOKEN in your environment or .env file."
            )
        self._client = Github(auth=Auth.Token(resolved_token))

    def fetch_pr_context(self, repo_name: str, pr_number: int) -> PRContext:
        """Fetch PR metadata, commit SHA, idempotency status, and changed files."""

        def _fetch() -> PRContext:
            repo = self._client.get_repo(repo_name)
            pr = repo.get_pull(pr_number)
            head_sha = pr.head.sha
            marker = idempotency_marker(head_sha)

            already_reviewed = any(
                marker in (review.body or "") for review in pr.get_reviews()
            ) or any(marker in (comment.body or "") for comment in pr.get_issue_comments())

            raw_files: list[dict[str, str]] = []
            if not already_reviewed:
                for pr_file in pr.get_files():
                    raw_files.append(
                        {
                            "filename": pr_file.filename,
                            "status": pr_file.status,
                            "patch": pr_file.patch or "",
                        }
                    )

            return PRContext(
                repo_name=repo_name,
                pr_number=pr_number,
                head_sha=head_sha,
                pr_title=pr.title or "",
                pr_body=pr.body or "",
                already_reviewed=already_reviewed,
                files=raw_files,
            )

        return _with_retry("fetch_pr_context", _fetch)

    def post_review(
        self,
        repo_name: str,
        pr_number: int,
        commit_id: str,
        body: str,
        comments: list[dict[str, Any]],
    ) -> str:
        """Post a PR review with inline comments, falling back to summary-only on HTTP 422."""

        def _post_with_comments(inline_comments: list[dict[str, Any]], review_body: str) -> str:
            repo = self._client.get_repo(repo_name)
            pr = repo.get_pull(pr_number)
            commit = repo.get_commit(commit_id)
            if inline_comments:
                review = pr.create_review(
                    commit=commit,
                    body=review_body,
                    event="COMMENT",
                    comments=inline_comments,
                )
            else:
                review = pr.create_review(
                    commit=commit,
                    body=review_body,
                    event="COMMENT",
                )
            return getattr(review, "html_url", None) or pr.html_url

        try:
            return _with_retry(
                "post_review",
                lambda: _post_with_comments(comments, body),
            )
        except GithubException as exc:
            if exc.status != 422 or not comments:
                raise
            logger.warning(
                "GitHub returned HTTP 422 for inline comments; falling back to summary-only review."
            )
            fallback_section = "\n\n### Inline Comments (Summary Fallback)\n" + "\n".join(
                f"- `{c['path']}:{c['line']}`\n\n{c['body']}" for c in comments
            )
            return _with_retry(
                "post_review_fallback",
                lambda: _post_with_comments([], body + fallback_section),
            )
