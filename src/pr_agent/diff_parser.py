"""Deterministic unified diff parser, hunk line-range extractor, and file filter."""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable
from pathlib import PurePosixPath

from pr_agent.config import get_settings
from pr_agent.schemas import FileDiff

HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")

IGNORED_LOCKFILES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "uv.lock",
        "cargo.lock",
        "gemfile.lock",
        "composer.lock",
    }
)

IGNORED_DIR_SEGMENTS: frozenset[str] = frozenset(
    {
        "dist",
        "build",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
    }
)

IGNORED_SUFFIXES: tuple[str, ...] = (
    ".min.js",
    ".min.css",
    ".min.mjs",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".svg",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".zip",
    ".tar",
    ".gz",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".pyc",
    ".pyo",
    ".bin",
)

TRUNCATION_NOTICE = "\n... [TRUNCATED: patch exceeded MAX_PATCH_CHARS limit]"


def should_ignore_file(
    filename: str,
    patch: str | None = None,
    extra_ignore_globs: Iterable[str] = (),
) -> bool:
    """Return True if a file should be excluded from LLM review."""
    if not patch or not patch.strip():
        return True

    normalized = filename.replace("\\", "/").lstrip("./")
    lower_path = normalized.lower()
    posix_path = PurePosixPath(lower_path)
    basename = posix_path.name

    if basename in IGNORED_LOCKFILES:
        return True

    if any(part in IGNORED_DIR_SEGMENTS for part in posix_path.parts[:-1]):
        return True

    if lower_path.endswith(IGNORED_SUFFIXES):
        return True

    for pattern in extra_ignore_globs:
        if fnmatch.fnmatch(normalized, pattern) or fnmatch.fnmatch(basename, pattern):
            return True

    return False


def parse_unified_patch(
    patch: str,
    max_patch_chars: int | None = None,
) -> tuple[list[int], str]:
    """Parse unified diff hunks into (valid_right_lines, numbered_patch).

    Every added (`+`) and context (` `) line inside a hunk is annotated with
    `[L<num>]` on the RIGHT/new side of the diff. Deleted (`-`) lines are tagged
    `[DEL]` without advancing the new-file line counter.
    """
    if max_patch_chars is None:
        max_patch_chars = get_settings().max_patch_chars

    valid_lines: list[int] = []
    annotated_lines: list[str] = []
    current_line: int | None = None

    for raw_line in patch.splitlines():
        hunk_match = HUNK_HEADER_RE.match(raw_line)
        if hunk_match:
            current_line = int(hunk_match.group(1))
            annotated_lines.append(raw_line)
            continue

        if current_line is None:
            # Header lines prior to the first @@ hunk (e.g., --- / +++ / index)
            continue

        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            valid_lines.append(current_line)
            annotated_lines.append(f"[L{current_line}] {raw_line}")
            current_line += 1
        elif raw_line.startswith(" "):
            valid_lines.append(current_line)
            annotated_lines.append(f"[L{current_line}] {raw_line}")
            current_line += 1
        elif raw_line.startswith("-") and not raw_line.startswith("---"):
            annotated_lines.append(f"[DEL] {raw_line}")
        elif raw_line.startswith("\\ No newline at end of file"):
            annotated_lines.append(raw_line)
        elif raw_line.startswith("+++") or raw_line.startswith("---"):
            # Unified diff file header encountered between hunks; ignore cleanly
            continue
        else:
            annotated_lines.append(raw_line)

    numbered_patch = "\n".join(annotated_lines)
    if len(numbered_patch) > max_patch_chars:
        budget = max(0, max_patch_chars - len(TRUNCATION_NOTICE))
        truncated = numbered_patch[:budget]
        if "\n" in truncated:
            truncated = truncated.rsplit("\n", 1)[0]
        numbered_patch = truncated + TRUNCATION_NOTICE

    return sorted(set(valid_lines)), numbered_patch


def build_file_diffs(
    raw_files: Iterable[dict[str, str]],
    max_files: int | None = None,
    max_patch_chars: int | None = None,
) -> list[FileDiff]:
    """Filter raw file dicts (`filename`, `status`, `patch`) and build FileDiff models."""
    settings = get_settings()
    if max_files is None:
        max_files = settings.max_files_per_pr
    if max_patch_chars is None:
        max_patch_chars = settings.max_patch_chars

    results: list[FileDiff] = []
    for entry in raw_files:
        if len(results) >= max_files:
            break
        filename = entry["filename"]
        status = entry.get("status", "modified")
        patch = entry.get("patch") or ""

        if status == "removed" or should_ignore_file(filename, patch):
            continue

        valid_lines, numbered_patch = parse_unified_patch(patch, max_patch_chars=max_patch_chars)
        if not valid_lines:
            continue

        results.append(
            FileDiff(
                filename=filename,
                status=status,
                patch=patch,
                valid_right_lines=valid_lines,
                numbered_patch=numbered_patch,
            )
        )
    return results


def _strip_diff_prefix(path: str) -> str:
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def parse_raw_unified_diff(
    diff_text: str,
    max_files: int | None = None,
    max_patch_chars: int | None = None,
) -> list[FileDiff]:
    """Parse a full multi-file `git diff` output into filtered FileDiff objects."""
    if not diff_text.strip():
        return []

    raw_files: list[dict[str, str]] = []
    sections = re.split(r"(?=^diff --git )", diff_text, flags=re.MULTILINE)

    # Fallback if the diff starts directly with --- a/... without `diff --git`
    if len(sections) == 1 and not sections[0].lstrip().startswith("diff --git "):
        sections = re.split(r"(?=^--- )", diff_text, flags=re.MULTILINE)

    for section in sections:
        if not section.strip():
            continue
        lines = section.splitlines()
        filename = ""
        status = "modified"
        hunk_start_idx: int | None = None

        for idx, line in enumerate(lines):
            if line.startswith("diff --git "):
                parts = line.split()
                if len(parts) >= 4:
                    filename = _strip_diff_prefix(parts[3])
            elif line.startswith("new file mode"):
                status = "added"
            elif line.startswith("deleted file mode"):
                status = "removed"
            elif line.startswith("rename from "):
                status = "renamed"
            elif line.startswith("--- /dev/null"):
                status = "added"
            elif line.startswith("+++ /dev/null"):
                status = "removed"
            elif line.startswith("+++ ") and not filename:
                candidate = line[4:].strip()
                if candidate != "/dev/null":
                    filename = _strip_diff_prefix(candidate)
            elif line.startswith("+++ "):
                candidate = line[4:].strip()
                if candidate != "/dev/null":
                    filename = _strip_diff_prefix(candidate)
            elif HUNK_HEADER_RE.match(line):
                hunk_start_idx = idx
                break

        if not filename or hunk_start_idx is None:
            continue

        patch = "\n".join(lines[hunk_start_idx:])
        raw_files.append({"filename": filename, "status": status, "patch": patch})

    return build_file_diffs(raw_files, max_files=max_files, max_patch_chars=max_patch_chars)
