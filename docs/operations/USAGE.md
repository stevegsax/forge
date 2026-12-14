# Submitting Tasks

This guide covers how to submit tasks to Forge.

## Prerequisites

Before submitting tasks, start the Temporal worker in a separate terminal:

```bash
forge worker
```

The worker must be running for tasks to execute. It connects to the Temporal server (default `localhost:7233`) and polls for queued workflows.

## Code Development Tasks

Code development is the default domain. Forge assembles context from your repository, calls the LLM to generate or modify source files, and validates the output with ruff lint and format checks.

### Single-step (inline)

For focused changes to one or a few files:

```bash
forge run \
    --task-id add-retry-logic \
    --description "Add exponential backoff retry logic to the HTTP client" \
    --target-file src/myapp/http_client.py \
    --context-file src/myapp/config.py
```

- `--task-id` — A unique identifier for this task. Used in worktree branch names and workflow IDs.
- `--description` — What the task should produce. Be specific about the desired behavior.
- `--target-file` — File to create or modify. Repeatable for multiple files.
- `--context-file` — Additional files the LLM should see. Repeatable. Forge also discovers imports automatically.

The LLM produces search/replace edits for existing files and full content for new files. Output is validated with ruff, and the result is committed to a worktree branch.

### Planned multi-step

For larger changes that span multiple files or require ordered steps, use `--plan`. A planner LLM decomposes the task into ordered steps, each of which executes independently and commits on success:

```bash
forge run \
    --task-id add-auth \
    --description "Add user authentication with password hashing and JWT tokens" \
    --plan
```

When `--plan` is set, `--target-file` is optional — the planner determines which files each step should touch.

### Fan-out with sub-tasks

The planner may decompose steps into parallel sub-tasks when work is independent. Each sub-task runs in its own git worktree. Results are gathered, merged, and validated by the parent step. This happens automatically during planning when the planner identifies parallelizable work.

Control fan-out depth with `--max-fan-out-depth`:

```bash
forge run \
    --task-id add-tests \
    --description "Add unit tests for the models, api, and utils modules" \
    --plan \
    --max-fan-out-depth 2
```

- `--max-fan-out-depth 1` (default) — Flat fan-out only (sub-tasks cannot nest further).
- `--max-fan-out-depth 2+` — Allow recursive fan-out (sub-tasks can themselves fan out).

### JSON task file

For repeatable or complex task definitions, use a JSON file:

```bash
forge run --task-file task.json
```

Example `task.json`:

```json
{
    "task_id": "add-auth",
    "description": "Add user authentication with password hashing to the API.",
    "domain": "code_generation",
    "target_files": [
        "src/myapp/auth.py",
        "src/myapp/models.py"
    ],
    "context_files": [
        "src/myapp/models.py",
        "src/myapp/api.py"
    ],
    "base_branch": "main",
    "validation": {
        "auto_fix": true,
        "run_ruff_lint": true,
        "run_ruff_format": true,
        "run_tests": false
    },
    "context": {
        "auto_discover": true,
        "include_dependencies": false,
        "token_budget": 100000,
        "max_import_depth": 2
    }
}
```

The JSON file and inline CLI options are mutually exclusive.

### Enabling test validation

By default, only ruff lint and format checks run. To also run tests:

```bash
forge run \
    --task-id fix-parser \
    --description "Fix the off-by-one error in the CSV parser" \
    --target-file src/myapp/parser.py \
    --run-tests \
    --test-command "pytest tests/test_parser.py -x"
```

`--test-command` implies `--run-tests`.

## Research Tasks

Research tasks produce markdown files instead of source code. Code linting and formatting checks are disabled. The LLM is prompted as a research assistant and outputs findings as markdown.

### Single-step research

```bash
forge run \
    --task-id analyze-deps \
    --description "Analyze the dependency graph and identify modules with high coupling" \
    --domain research \
    --target-file reports/dependency-analysis.md \
    --context-file src/myapp/api.py \
    --context-file src/myapp/models.py
```

### Planned research

For multi-part research with ordered deliverables:

```bash
forge run \
    --task-id security-audit \
    --description "Conduct a security review of the authentication and authorization modules. Identify vulnerabilities, assess severity, and recommend mitigations." \
    --domain research \
    --plan
```

The planner decomposes the research into steps, each producing markdown files. Fan-out works the same as with code tasks — independent research threads run in parallel and results are gathered.

### Research JSON task file

```json
{
    "task_id": "api-comparison",
    "description": "Compare REST vs GraphQL for our public API. Evaluate performance, developer experience, and migration effort.",
    "domain": "research",
    "target_files": [
        "reports/api-comparison.md"
    ],
    "context_files": [
        "src/myapp/api.py",
        "src/myapp/routes.py"
    ]
}
```

## Other Domains

Three additional domains are available, all producing markdown output with no code validation:

- `--domain code_review` — The LLM acts as a code review assistant, producing review comments and suggestions.
- `--domain documentation` — The LLM acts as a documentation assistant, producing guides and reference material.
- `--domain generic` — A general-purpose domain for tasks that don't fit other categories.

```bash
forge run \
    --task-id review-api \
    --description "Review the API module for error handling gaps and naming consistency" \
    --domain code_review \
    --target-file reviews/api-review.md \
    --context-file src/myapp/api.py
```

## Domain Comparison

| Behavior | `code_generation` | `research` | `code_review` | `documentation` | `generic` |
| ---------- | ------------------- | ------------ | --------------- | ----------------- | ----------- |
| LLM role | Code generation assistant | Research assistant | Code review assistant | Documentation assistant | General-purpose assistant |
| Output format | `files` (new) + `edits` (search/replace) | `files` (markdown) | `files` (markdown) | `files` (markdown) | `files` (markdown) |
| Ruff lint | On | Off | Off | Off | Off |
| Ruff format | On | Off | Off | Off | Off |
| Auto-fix | On | Off | Off | Off | Off |
| Tests | Off (opt-in) | Off | Off | Off | Off |

## Context and Exploration Options

These options apply to all domains:

| Option | Default | Description |
| -------- | --------- | ------------- |
| `--no-auto-discover` | off | Disable automatic import graph analysis |
| `--include-deps` | off | Include dependency file contents in upfront context |
| `--token-budget` | `100000` | Token budget for assembled context |
| `--max-import-depth` | `2` | How deep to trace imports |
| `--max-exploration-rounds` | `10` | Max rounds of LLM-guided context exploration |
| `--no-explore` | off | Disable LLM-guided context exploration |

By default, Forge uses progressive disclosure: only target file contents and a repository map are assembled upfront. The LLM can request additional context on demand (file reads, code search, symbol lookups, import graphs, test files, git history, past run results, and playbooks). Use `--include-deps` to include dependency contents upfront instead.

## Retry Configuration

| Option | Default | Description |
| -------- | --------- | ------------- |
| `--max-attempts` | `2` | Task-level retry limit |
| `--max-step-attempts` | `2` | Retry limit per step (planning mode) |
| `--max-sub-task-attempts` | `2` | Retry limit per sub-task (fan-out) |

When a step fails validation and retries, the retry prompt includes the validation error output with code context around error locations, so the LLM can fix the problem rather than retrying blind.

## Model Routing

Override which models handle each capability tier. Only the `anthropic:`
provider is supported; the prefix is validated when the command is parsed (a
bare name with no prefix defaults to `anthropic:`).

```bash
forge run \
    --task-id my-task \
    --description "..." \
    --target-file src/app.py \
    --reasoning-model "anthropic:claude-opus-4-8" \
    --generation-model "anthropic:claude-sonnet-5"
```

| Tier | Default Model | Used For |
| ------ | --------------- | ---------- |
| `--reasoning-model` | Claude Opus 4.8 | Planning, conflict resolution |
| `--generation-model` | Claude Sonnet 5 | Code/content generation |
| `--summarization-model` | Claude Sonnet 5 | Knowledge extraction |
| `--classification-model` | Claude Haiku 4.5 | Context exploration |

Defaults come from the `sax_platform.llm.tiers` registry.

## Extended Thinking

In planning mode (`--plan`), the planner, sanity-check, and conflict-resolution
calls use extended thinking by default. Set the effort with `--effort` (one of
`low`, `medium`, `high` (default), `xhigh`, `max`) or turn thinking off with
`--no-thinking`:

```bash
forge run --task-id my-task --description "..." --plan --effort max
forge run --task-id my-task --description "..." --plan --no-thinking
```

Both flags affect planning mode only — single-step mode has no
thinking-configurable LLM call (generation always runs thinking-disabled), and
passing either flag without `--plan` prints a warning.

## Async Submission

Submit without waiting for the result:

```bash
forge run \
    --task-id background-task \
    --description "Refactor the validation pipeline" \
    --target-file src/myapp/validate.py \
    --no-wait
```

This prints the Temporal workflow ID and exits immediately. Check results with:

```bash
forge status --workflow-id forge-task-background-task
```

## Starting Arbitrary Workflows

The `forge start` command launches any registered Temporal workflow by name, without needing a Python script. The worker's `pydantic_data_converter` handles deserialization into the correct Pydantic model on the receiving end. It targets `forge-task-queue` by default, so it can start any workflow the forge worker registers — `ExportPlaybookWorkflow`, `ManualPlaybookWorkflow`, `ForgeTaskWorkflow`, `ForgeSubTaskWorkflow`. Pass `--task-queue` to reach a workflow registered on another worker's queue.

### Start and return immediately

```bash
forge start ExportPlaybookWorkflow --input-file input.json
```

Prints the workflow ID and exits immediately. The workflow runs to completion on the worker. Add `--wait` to block until it finishes.

### Input from file

```bash
forge start ExportPlaybookWorkflow --input-file input.json --id my-export
```

### OCR workflows run on their own queue

OCR is a separate workspace app with its own worker on `ocr-task-queue` and its own CLI — use that rather than `forge start`:

```bash
uv run --package ocr ocr submit /data/doc.pdf   # start-only; echoes the workflow id
uv run --package ocr ocr list                   # table, one row per submission; marked documents left out
uv run --package ocr ocr list --json            # the same rows as JSON, with every field and the total
uv run --package ocr ocr list marked            # only rows marked for removal
uv run --package ocr ocr list all               # marked and unmarked rows together
uv run --package ocr ocr export <document_id>   # write text + images to disk
uv run --package ocr ocr mark <document_id>     # mark for removal (deletes nothing by itself)
uv run --package ocr ocr unmark <document_id>   # clear the mark
uv run --package ocr ocr purge --dry-run        # per document, what a purge would delete
uv run --package ocr ocr purge --yes            # delete every marked document, irreversibly
uv run --package ocr ocr diagnose               # read-only report of rows no document leads to
```

`ocr submit` returns immediately with the workflow id; the workflow submits and polls its own Mistral batch to completion on its own (up to a ~26h execution ceiling).

Marking a document deletes nothing by itself: it hides the document from plain `ocr list` and stops it counting as a duplicate at submit, and `ocr unmark` undoes it. `ocr purge --yes` is what deletes. An administrator runs it on demand; nothing runs it on a schedule. It is irreversible: for every document marked at that moment it deletes the text row and any leftover chunk text rows, the job lines (chunk ids included), the image and source rows, and the stored files — the original upload, the extracted images and the request copies. `ocr purge --dry-run` makes the same reads, deletes nothing and reports the same per-document counts; its stored-file counts are what the database records, not files confirmed present in S3. `ocr purge` with neither flag, or with both, is a usage error and starts nothing. Only one real purge runs at a time. Exit codes: `0` when no document failed (skipped documents count); `1` when the run completed but at least one document failed — a failed document keeps all its rows and stays marked, so the next purge retries it; `2` when the workflow could not start, a purge is already running, or the flags are a usage error. The printed account shows each document's file path and counts; add `--json` for the full account. The ocr worker log records each purged document's file path, counts and stored-file keys, written before the files are deleted and again after the rows commit (a dry run writes one such record per document). A failed deletion is logged at ERROR level with the stored file that failed and how far the deletion got: the keys already deleted and the keys not attempted. On the dev lane: `uv run --package ocr ocr --env dev purge --dry-run`.

`ocr diagnose` reports rows that do not belong to a findable document, and changes nothing. It runs six checks: source rows with no document id; image rows with an empty document id; image or source rows, and succeeded job lines, whose document (after the chunk rule) has no text row; chunk text rows left beside their parent's text row; and stored-file keys named by rows of more than one document, or of a document and of no document. Per check it reports the total and the first 100 rows (table, row id, document id, stored-file key). The purge never removes a row with no document id; this report is how such rows are found. It reads the database only, so stored files that no row names, and rows whose stored file is missing from S3, are not checked. A finding is a snapshot taken at the time shown, since an in-flight job can look like a leftover, so confirm by running the command again. `--json` prints the full report; `--output PATH` also writes it to a file. Exit codes: `0` with no finding, `1` with any finding, `2` when the workflow could not run or the file could not be written.

To hand-drive an OCR workflow through `forge start` anyway, add `--task-queue ocr-task-queue`.

### Options

| Option | Default | Description |
| -------- | --------- | ------------- |
| `--input-file PATH` | — | Read JSON input from a file instead of the argument |
| `--id TEXT` | auto-generated | Custom workflow ID (`{name_lower}-{uuid[:8]}` by default) |
| `--task-queue TEXT` | `forge-task-queue` | Temporal task queue |
| `--wait` | off | Wait for completion and print result as JSON |
| `--timeout FLOAT` | `48` | Execution timeout in hours |
| `--temporal-address TEXT` | `localhost:7233` | Temporal server address (env: `FORGE_TEMPORAL_ADDRESS`) |

## Output Formats

- Default: Human-readable summary with status, validation results, and worktree path.
- `--json`: Full `TaskResult` as JSON for programmatic consumption.
- `--verbose`: Detailed output including LLM stats, token counts, latency, and interaction history.
