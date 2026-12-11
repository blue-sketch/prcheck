"""Unit tests for deterministic unified diff parsing and file filtering."""

from __future__ import annotations

from pr_agent.diff_parser import (
    TRUNCATION_NOTICE,
    build_file_diffs,
    parse_raw_unified_diff,
    parse_unified_patch,
    should_ignore_file,
)


def test_parse_multi_hunk_patch_line_numbers() -> None:
    patch = "\n".join(
        [
            "@@ -10,4 +10,5 @@ def alpha():",
            " context_10 = 1",
            "-old_11 = 2",
            "+new_11 = 3",
            "+added_12 = 4",
            " context_13 = 5",
            "@@ -40,2 +41,3 @@ def beta():",
            " before_41 = True",
            "+inserted_42 = False",
            "\\ No newline at end of file",
            " after_43 = None",
        ]
    )

    valid_lines, numbered = parse_unified_patch(patch, max_patch_chars=5000)

    assert valid_lines == [10, 11, 12, 13, 41, 42, 43]
    assert "[L10]  context_10 = 1" in numbered
    assert "[DEL] -old_11 = 2" in numbered
    assert "[L11] +new_11 = 3" in numbered
    assert "[L12] +added_12 = 4" in numbered
    assert "[L13]  context_13 = 5" in numbered
    assert "[L41]  before_41 = True" in numbered
    assert "[L42] +inserted_42 = False" in numbered
    assert "\\ No newline at end of file" in numbered
    assert "[L43]  after_43 = None" in numbered


def test_parse_unified_patch_truncation() -> None:
    lines = ["@@ -1,1 +1,40 @@"] + [f"+line_value_{i} = {i}" for i in range(1, 41)]
    patch = "\n".join(lines)

    valid_lines, numbered = parse_unified_patch(patch, max_patch_chars=220)

    assert valid_lines == list(range(1, 41))
    assert numbered.endswith(TRUNCATION_NOTICE)
    assert len(numbered) <= 220


def test_should_ignore_non_reviewable_files() -> None:
    sample_patch = "@@ -1,1 +1,1 @@\n+foo"
    assert should_ignore_file("package-lock.json", sample_patch) is True
    assert should_ignore_file("backend/uv.lock", sample_patch) is True
    assert should_ignore_file("frontend/yarn.lock", sample_patch) is True
    assert should_ignore_file("static/app.min.js", sample_patch) is True
    assert should_ignore_file("dist/bundle.js", sample_patch) is True
    assert should_ignore_file("src/__pycache__/main.cpython-311.pyc", sample_patch) is True
    assert should_ignore_file("assets/logo.png", sample_patch) is True
    assert should_ignore_file("docs/spec.pdf", sample_patch) is True
    assert should_ignore_file("src/app.py", "") is True
    assert should_ignore_file("src/app.py", "   \n") is True
    assert should_ignore_file("src/app.py", sample_patch) is False


def test_build_file_diffs_enforces_max_files_and_skips_removed() -> None:
    raw_files = [
        {"filename": "deleted.py", "status": "removed", "patch": "@@ -1,1 +0,0 @@\n-old"},
        {"filename": "poetry.lock", "status": "modified", "patch": "@@ -1,1 +1,1 @@\n+x"},
        {"filename": "a.py", "status": "modified", "patch": "@@ -1,1 +1,2 @@\n a\n+b"},
        {"filename": "b.py", "status": "added", "patch": "@@ -0,0 +1,1 @@\n+c"},
        {"filename": "c.py", "status": "modified", "patch": "@@ -1,1 +1,1 @@\n+d"},
    ]

    result = build_file_diffs(raw_files, max_files=2, max_patch_chars=1000)

    assert [f.filename for f in result] == ["a.py", "b.py"]
    assert result[0].valid_right_lines == [1, 2]
    assert result[1].valid_right_lines == [1]


def test_parse_raw_unified_diff_multi_file() -> None:
    diff_text = "\n".join(
        [
            "diff --git a/package-lock.json b/package-lock.json",
            "index 111..222 100644",
            "--- a/package-lock.json",
            "+++ b/package-lock.json",
            "@@ -1,1 +1,1 @@",
            "+{}",
            "diff --git a/src/service.py b/src/service.py",
            "new file mode 100644",
            "index 000..333",
            "--- /dev/null",
            "+++ b/src/service.py",
            "@@ -0,0 +1,3 @@",
            "+def greet(name: str) -> str:",
            "+    return f'Hello {name}'",
            "+",
        ]
    )

    files = parse_raw_unified_diff(diff_text)

    assert len(files) == 1
    assert files[0].filename == "src/service.py"
    assert files[0].status == "added"
    assert files[0].valid_right_lines == [1, 2, 3]
