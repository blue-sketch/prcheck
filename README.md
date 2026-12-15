# prcheck — Autonomous GitHub PR Review & Auto-Fix Agent

A production-grade, multi-agent Pull Request review system built with **Python 3.11+**, **LangGraph**, **Pydantic v2**, **PyGithub**, and the official **Google GenAI SDK (`google-genai`)**.

It audits Pull Requests in parallel across specialized Security and Bug/Test agents, validates every finding against exact unified-diff line numbers to prevent GitHub `422` errors, and posts actionable inline comments with one-click GitHub ```` ```suggestion ```` fixes.

---

## Architecture

```text
                       +-----------------------+
                       |       ingest_pr       |
                       |  - Fetch PR & SHA     |
                       |  - Idempotency check  |
                       |  - Filter & parse     |
                       +-----------+-----------+
                                   |
                        route_after_ingest
                       /                   \
          (skip / empty)                    (Send per file_diff)
                 |                         /                    \
                 v                        v                      v
               [END]        +-------------------+    +----------------------+
                            | security_auditor  |    | bug_and_test_auditor |
                            | (parallel worker) |    |   (parallel worker)  |
                            +---------+---------+    +----------+-----------+
                                       \                       /
                                        v                     v
                                  +---------------------------------+
                                  |     validate_and_aggregate      |
                                  |  - Verify line in diff hunks    |
                                  |  - Downgrade unanchored lines   |
                                  |  - Deduplicate & rank severity  |
                                  +----------------+----------------+
                                                   |
                                                   v
                                  +---------------------------------+
                                  |         publish_review          |
                                  |  - Dry-run Rich report / JSON   |
                                  |  - GitHub Review + suggestions  |
                                  |  - HTTP 422 safe fallback       |
                                  +----------------+----------------+
                                                   |
                                                   v
                                                 [END]
```

### Key Reliability Guarantees

- **Zero Unanchored 422 Errors:** Every unified diff is parsed deterministically (`src/pr_agent/diff_parser.py`) to extract exact `RIGHT`-side commentable line numbers and annotate patches with `[L<num>]` markers. Any finding whose line falls outside diff hunks is automatically downgraded into the summary body instead of failing the GitHub Review API.
- **Commit-SHA Idempotency:** Reviews embed `<!-- pr-review-agent:sha=<head_sha> -->` so re-runs on the same commit are cleanly skipped.
- **Parallel Multi-Agent Fan-Out:** Uses LangGraph `Send` to audit each changed file concurrently across `security_auditor` and `bug_and_test_auditor`, aggregated via `Annotated[list[ReviewFinding], operator.add]`.
- **Token & Rate-Limit Guardrails:** Ignores lockfiles, minified assets, binaries, and build directories; caps files per PR (`MAX_FILES_PER_PR=15`) and patch size (`MAX_PATCH_CHARS=12000`); and retries transient Gemini/GitHub errors with exponential backoff (max 3 attempts).

---

## Repository Structure

```text
.
├── .github/workflows/ai-review.yml   # GitHub Actions PR trigger
├── evals/
│   ├── fixtures/                     # Synthetic diffs (SQLi, null/race, clean refactor)
│   └── run_eval.py                   # Precision/recall & validation-gate benchmark
├── src/pr_agent/
│   ├── config.py                     # Pydantic BaseSettings & .env loading
│   ├── schemas.py                    # Pydantic v2 models & LangGraph state definitions
│   ├── diff_parser.py                # Unified diff hunk parser & file filter
│   ├── llm.py                        # google-genai structured output wrapper
│   ├── github_client.py              # PyGithub client, SHA check, 422 fallback
│   ├── nodes.py                      # Graph nodes & deterministic validation gate
│   ├── graph.py                      # LangGraph StateGraph compilation
│   └── main.py                       # CLI entrypoint (`pr-agent`)
├── tests/                            # Unit & end-to-end mocked graph tests
├── .env.example
└── pyproject.toml
```

---

## Setup

```bash
git clone https://github.com/blue-sketch/prcheck.git
cd prcheck
python -m venv .venv
```

Activate the virtual environment and install dependencies:

- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  pip install -e ".[dev]"
  cp .env.example .env
  ```
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pip install -e ".[dev]"
  Copy-Item .env.example .env
  ```

### Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | `""` | Google Gemini API key (required for LLM review) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model ID used for structured output |
| `GITHUB_TOKEN` | `""` | GitHub token (`pull-requests: write`, required for live PR mode) |
| `MAX_FILES_PER_PR` | `15` | Maximum reviewable files per PR |
| `MAX_PATCH_CHARS` | `12000` | Maximum characters per annotated file patch |
| `DRY_RUN` | `false` | Force dry-run mode globally when `true` |
| `ENABLE_TEST_REPAIR` | `false` | Flag reserved for test-repair workflows |

---

## Usage

### Local Offline Review (`--dry-run`)

Review a unified diff file without touching GitHub:

```bash
pr-agent --diff-file evals/fixtures/sql_injection.diff --dry-run
```

Review a local git diff against `HEAD~1` and export structured JSON:

```bash
pr-agent --git-diff HEAD~1 --dry-run --output review.json
```

### Live GitHub PR Review

Preview a live PR in the terminal without posting comments:

```bash
pr-agent --repo owner/repository --pr 42 --dry-run
```

Post the review and inline ```` ```suggestion ```` comments to GitHub:

```bash
pr-agent --repo owner/repository --pr 42
```

### GitHub Actions

`.github/workflows/ai-review.yml` runs automatically on `pull_request` (`opened`, `synchronize`, `reopened`) with minimal permissions (`contents: read`, `pull-requests: write`) and per-PR concurrency cancellation.

Add `GEMINI_API_KEY` in **Settings -> Secrets and variables -> Actions** (`GITHUB_TOKEN` is supplied automatically by GitHub Actions).

---

## Development & Verification

```bash
ruff check src tests evals
pytest -v
python evals/run_eval.py
```
o/p 
<img width="1802" height="958" alt="image" src="https://github.com/user-attachments/assets/55a3748c-7826-4c76-b825-f24daaddb18c" />

