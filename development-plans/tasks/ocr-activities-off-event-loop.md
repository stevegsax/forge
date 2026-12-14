# OCR activities run on a thread pool, not the worker's event loop

**Status:** IN PROGRESS
**Phase:** none — owner directive, outside the migration queue
**Repos:** forge (`libs/sax-platform`, `apps/ocr`)
**Depends on:** nothing. Touches no workflow code and no activity name, so
it is not replay-breaking; it serializes against
`ocr-retain-source-blob` only because both edit `apps/ocr/src/ocr/activities.py`
**Last updated:** 2026-09-14

## Problem

Every ocr activity is declared `async def` and runs synchronous I/O in its
body — file reads, S3 puts, SQLAlchemy queries against a sync engine. The
Temporal Python SDK runs an `async def` activity on the worker's event loop
thread, the same thread that must answer every workflow task within the
10-second workflow-task timeout. A blocking read inside an activity freezes
that thread for its whole duration.

On 2026-09-14 a submission run of a few thousand documents from the Box
cloud-storage mount (`~/Library/CloudStorage/Box-Box/…`) made this visible:
a first read of any file on that mount costs about 1.3 s (measured in a shell;
`shasum` of three untouched PDFs, 65 KB–288 KB, each 1.30–1.32 s), and
`check_ocr_duplicate` took 9.2 s in the worker under load (workflow
`ocr-submit-a4dff538`, dev lane, events 8–10). With activities dispatched back
to back the loop was blocked nearly continuously; every workflow task crossed
the 10 s timeout (`Workflow task not found` at 60–120 per minute in the dev
worker log), Temporal rescheduled each at the back of a matching backlog of
2,900–3,700 tasks, and accepted workflow-task throughput fell to zero from
09:30 UTC. A full scan of the 3,800 running dev workflows at 09:45 UTC found
1,779 with no task ever answered, 1,300 waiting on a retry, and 702 that had
passed the duplicate check and then timed out on the next task. The tracker
Schedule's run on the same worker timed out at its 5-minute execution limit
for the first time ever. A py-spy dump of the worker caught the loop thread
inside `compute_file_hash` under `_handle_start_activity_task`.

The pattern predates the run — it is at HEAD and in production — but local
files hash in milliseconds, so it never registered. Adding worker processes
does not help: each has its own loop with the same fault.

Owner ruling, 2026-09-14: approved a thread-pool activity executor with a
20-activity cap in the shared worker scaffold, ocr's activities converted to
plain `def`, the dev worker restarted on the fix, and the backlog allowed to
drain without resubmission.

## Background and Detailed Explanation

A Temporal worker process does two jobs. It runs *workflow tasks*, which are
the deterministic decision steps that advance a workflow's state, and it runs
*activities*, which are the steps that touch the outside world — disk, S3,
the database, an API. The Python SDK runs workflow tasks on the process's
single asyncio event loop. Where it runs an activity depends on how the
activity is declared: an `async def` activity runs on that same loop, on the
assumption that it will `await` any slow operation and give the loop back
meanwhile; a plain `def` activity runs on a thread pool the worker is given at
construction, its `activity_executor`.

Ocr's activities are declared `async def` but never `await` anything. Their
bodies call ordinary blocking helpers: open a file and hash it, put bytes to
S3 with boto3, run a query on a synchronous SQLAlchemy engine. Each such call
holds the loop until it returns. While it holds the loop, no workflow task
can be answered. Temporal gives a worker ten seconds to answer a workflow task
it has picked up; past that the server declares the task timed out, discards
whatever the worker eventually sends, and schedules a fresh attempt. That
fresh attempt goes to the back of the queue. When the queue is long and every
attempt is answered late, the workflow makes no progress at all, however many
times it is retried — the shape observed on 2026-09-14.

The fix is to declare these activities as plain `def` and give the worker a
`ThreadPoolExecutor` to run them on. The activity bodies do not change: they
already are synchronous code, and a thread blocked on a Box read releases the
interpreter lock, so twenty of them can wait in parallel while the loop thread
stays free for workflow tasks. Two knobs then govern I/O load and must agree:
`max_concurrent_activities` (how many activities the worker accepts from
Temporal at once) and the pool's `max_workers` (how many can execute at
once). If the pool is smaller, accepted activities queue inside the process
while their start-to-close timers already run. The scaffold sizes the pool
from `max_concurrent_activities` so they cannot disagree. The shared default
stays at 8; ocr passes 20, the owner's figure, because its activities are
I/O-bound and not subprocess-spawning.

The payoff is that slow I/O makes a run slow rather than dead: a burst of
cloud-mount reads costs thread time, not workflow-task time. The hazard to
know: a plain `def` activity must not touch asyncio primitives, and any
activity that genuinely needs to `await` stays `async def` — in ocr none does.
Forge and pbook carry the same pattern (21 and 32 `async def` activities on
sync engines); they gain the executor from the scaffold change but keep their
declarations until their own conversion, which this task records as a
follow-up and does not perform.

## Scope

1. `libs/sax-platform/src/sax_platform/temporal/worker.py` — `worker_kwargs`
   gains `activity_executor: concurrent.futures.ThreadPoolExecutor` built
   with `max_workers=max_concurrent_activities`; `run_worker` constructs it,
   owns its lifetime (shutdown in the `finally` after the drain), and passes
   it through. The pure `worker_kwargs` shape stays unit-testable without a
   live client.
2. `apps/ocr/src/ocr/activities.py` — all 16 `@activity.defn` methods become
   plain `def` (bodies unchanged; none awaits today). Activity names are
   unchanged, so the by-name mocks in `apps/ocr/tests` and the committed
   replay histories are untouched.
3. `apps/ocr/src/ocr/worker.py` — the `_run_worker` call passes
   `max_concurrent_activities=20`.
4. Follow-up recorded, not performed: forge's 21 and pbook's 32 activities
   convert to `def` in their own change-sets. (Reconciled 2026-09-14: the real
   counts are **35 and 34**, all of them `async def`, derived by an AST survey
   of `activity.defn`-decorated functions — command in the Development Notes.
   The 21/32 figures in this line and in Background are wrong; the follow-up is
   correspondingly larger.)

Out of scope: the workflow-task timeout (stays at the SDK default), a
dedicated I/O task queue (defense in depth the owner declined for now), any
change to workflow code or `forge/presets.py`.

## Acceptance Criteria

- [x] `worker_kwargs` returns an `activity_executor` whose `_max_workers`
  equals the `max_concurrent_activities` it was given, pinned by a unit test
  in `libs/sax-platform/tests/test_temporal_worker.py`. Met by splitting the
  sizing rule into `build_activity_executor` (see the design note below):
  `TestBuildActivityExecutor` pins `_max_workers == n`, `TestWorkerKwargs` pins
  the passthrough, and `TestRunWorkerActivityExecutor` pins that the pool the
  `Worker` receives is sized from the accept limit. Falsified F1, F2.
- [x] Every `@activity.defn` in `apps/ocr/src/ocr/activities.py` is a plain
  `def`; a test asserts none is a coroutine function, so a future `async def`
  regression is caught. **Amended at pickup: thirteen of sixteen.** The three
  that await `MistralOcr` stay `async def`, and
  `apps/ocr/tests/test_activity_declarations.py` pins the partition by name in
  both directions plus the completeness of the classification. Falsified F4, F5.
- [x] ocr's worker passes `max_concurrent_activities=20`; pinned by test
  (`apps/ocr/tests/test_worker.py::TestRunWorker::test_composition_root_wires_and_forwards`).
  Falsified F6.
- [x] Activity tests that called the bound methods as `async` are updated to
  call them synchronously; ocr suite green at its 85% gate (326 passed,
  coverage 96.99%). 22 call sites de-awaited in `test_activities.py`; the six
  that await the three Mistral activities keep their `await`.
  `apps/ocr/tests/test_ocr_e2e.py` also had to build its own executor — it is
  the one test that registers `activity_methods(store)` on a `Worker` it drives
  itself, and a sync activity without an executor is a `ValueError` at
  construction.
- [x] `make gates` EXIT=0, recorded in the Development Notes with the four
  suite counts.
- [x] Verification names its separation tier (ADR-0017/ADR-0025): the tests
  are authored by an agent other than the code's author, from this file's
  requirements; the runner reports verbatim. **Tier achieved: ADR-0017's floor
  (same model, different agent).** The runner role was NOT separated — the code
  author ran the suites and the gates. Named, not papered over.
- [x] Ops close-out (owner-run or session-run after the code lands): dev ocr
  worker restarted on the fix; the dev `ocr-task-queue` workflow backlog
  observed falling to zero and running `OcrSubmitWorkflow` count falling
  without resubmission; `Workflow task not found` no longer appearing in the
  dev worker log. Recorded with the commands and figures. Done 2026-09-14
  10:18–10:25 UTC — see the "Ops close-out" Development Note. One clause
  downgraded: the running `OcrSubmitWorkflow` count cannot fall within the
  observation window, because a submit workflow completes only when its
  Mistral batch returns hours later; the observed progress signal is instead
  store children spawned (0 → 1,191) and the workflow-task backlog (3,758 →
  0).

## References

- Temporal Python SDK: `Worker(activity_executor=…)` — required for sync
  activities; async activities run on the event loop.
- `libs/sax-platform/src/sax_platform/temporal/worker.py` (scaffold),
  `apps/ocr/src/ocr/worker.py:289` (call site).
- Dev-lane evidence, 2026-09-14: workflow `ocr-submit-a4dff538` on
  `127.0.0.1:7236` namespace `forge-dev`; dev worker log
  `~/.local/state/forge/logs/dev-ocr-worker.log` from the 09:29:38 UTC restart.
- Sibling in-flight change: `ocr-retain-source-blob.md` (same file,
  uncommitted at the time of writing).

## Plan

Pickup reconciliation changed one premise before any code was written. The
Scope and Background both say ocr has 16 `@activity.defn` methods and that
"none awaits today". Sixteen is right; "none awaits" is wrong. Three of them
await the genuinely-async `sax_platform.ocr.MistralOcr`, which is built on the
Mistral SDK's `*_async` methods:

| Activity | Awaited call |
| --- | --- |
| `submit_ocr_batch` | `MistralOcr.submit_batch` |
| `fetch_and_store_ocr_result` | `MistralOcr.fetch_batch_results` |
| `sweep_mistral_batches` | `MistralOcr.list_batch_statuses` |

A plain `def` activity runs on a worker thread with no event loop, so it
cannot await; converting those three would mean either driving the Mistral
async client from a fresh per-call loop or rewriting it sync — both design
changes outside this task. The task file's own hazard note already rules the
case: "any activity that genuinely needs to `await` stays `async def`". So the
plan converts **13 of 16** and leaves those three async, and the coroutine-ness
test pins the exact partition rather than "none is a coroutine" — a future
`async def` regression in any of the 13 goes red, and so does a silent
conversion of the three.

The residue that leaves is named in Development Notes as a follow-up, not
fixed here: two of the three async activities still run blocking I/O on the
loop (`submit_ocr_batch` does an S3 `get` before its await;
`fetch_and_store_ocr_result` runs the whole DB + S3 store after its await).
They are not what the 2026-09-14 incident was made of — `check_ocr_duplicate`,
`read_and_store_file_content` and the other Box-mount readers are all in the
converted 13 — but they remain loop-blocking by the same mechanism.

Scaffold shape. `run_worker` builds the pool and owns its lifetime, per Scope
item 1; the sizing rule lives in a new pure `build_activity_executor(n)` so
the "pool is sized from `max_concurrent_activities`" invariant is unit-testable
without a live client, which is what the first acceptance criterion asks for.
`worker_kwargs` stays pure — it takes the executor as a keyword and assembles
it into the dict; it does not mint a resource nobody owns.

## Sub-tasks

- [x] ST1. `sax_platform.temporal.worker`: add `build_activity_executor`;
  `worker_kwargs` gains the `activity_executor` keyword; `run_worker` builds
  the pool, passes it through, and shuts it down in a `finally` after the drain.
- [x] ST2. `ocr.activities`: 13 `@activity.defn` methods `async def` → `def`;
  the three Mistral-awaiting ones stay async; class docstring records the split.
- [x] ST3. `ocr.worker`: pass `max_concurrent_activities=20`.
- [x] ST4. ocr tests: drop `await` at the converted bound-method call sites;
  give `test_ocr_e2e.py`'s real `Worker` an `activity_executor` (it registers
  `activity_methods(store)`, so sync activities make the executor mandatory at
  construction).
- [x] ST5. New pins authored by a separate agent from this file's requirements
  (ADR-0017 separation); falsification run on each.
- [x] ST6. `make gates` from the root; record EXIT and the four suite counts.

## Development Notes

### 2026-09-14 — pickup reconciliation: two premises in this file were false

**1. "None awaits today" is wrong for three of the sixteen.** `submit_ocr_batch`,
`fetch_and_store_ocr_result` and `sweep_mistral_batches` each await
`sax_platform.ocr.MistralOcr`, which is built on the Mistral SDK's `*_async`
methods (`libs/sax-platform/src/sax_platform/ocr.py` — `files.upload_async`,
`batch.jobs.create_async`, `batch.jobs.list_async`, `files.download_async`). A
plain `def` activity runs on a worker thread with no event loop and cannot
await, so converting them would mean driving that async client from a fresh
per-call loop or rewriting it sync — a design change this task does not
authorize. They stay `async def`, which is what this file's own Background
already rules for the case ("any activity that genuinely needs to `await` stays
`async def`"). **Thirteen of sixteen converted.**

Derivation (AST, not grep — a decorator-plus-next-line grep miscounts):

```bash
cd /Users/stevengreenberg/repos-sax/forge && uv run python - <<'PY'
import ast, pathlib
for root in ("src/forge", "apps/pbook/src/pbook", "apps/ocr/src/ocr"):
    sync = asyn = 0
    for f in pathlib.Path(root).rglob("*.py"):
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and any(
                ast.unparse(d).startswith("activity.defn") for d in n.decorator_list
            ):
                asyn += isinstance(n, ast.AsyncFunctionDef)
                sync += isinstance(n, ast.FunctionDef)
    print(root, "async", asyn, "sync", sync)
PY
```

Output after this change: `src/forge async 35 sync 0`, `apps/pbook/src/pbook
async 34 sync 0`, `apps/ocr/src/ocr async 3 sync 13`.

**2. The follow-up's size is understated.** Scope item 4 says forge has 21 and
pbook 32 activities to convert. The survey above says 35 and 34, all async. The
scope line carries a dated correction; the Background sentence is left as
written rather than silently rewritten.

### 2026-09-14 — residue this change does NOT fix

Two of the three activities that stay `async def` still run blocking I/O on the
event loop, by the same mechanism this task exists to remove:

- `submit_ocr_batch` — `self._blobs.get(s3_key)` (a boto3 GET) runs on the loop
  before the await.
- `fetch_and_store_ocr_result` — `execute_store_ocr_result(...)` (the whole DB
  write plus S3 image puts) runs on the loop after the await.

Neither is what the 2026-09-14 incident was made of: the Box-mount readers
(`check_ocr_duplicate` → `compute_file_hash`, `read_and_store_file_content`,
`split_file_into_chunks`) are all in the converted thirteen, and the py-spy dump
caught the loop inside `compute_file_hash`. But a batch fetch that stores a
large multi-page result will still hold the loop for the duration of that store.
The fix is an `asyncio.to_thread` wrap around each blocking segment of those two
bodies — deliberately not done here, because this task's scope says "bodies
unchanged" and forge already has precedent for that shape (T1.4 wrapped
`subprocess.run` and validation the same way). **Recorded as a second follow-up
alongside the forge/pbook conversion.**

### 2026-09-14 — what was measured, and the counterfactual that was watched fail

The mechanism claim ("plain `def` activities run off the loop thread, in
parallel, while the loop stays free") is not taken on faith from the SDK docs.
Two probes were run against a real `WorkflowEnvironment.start_local()` server,
scripts under the session scratchpad, constructing the worker through
`worker_kwargs` + `build_activity_executor` exactly as `run_worker` does. Four
activities, each `time.sleep(1.0)`, executed concurrently:

| Activity declared | Threads used | Wall clock |
| --- | --- | --- |
| plain `def` (this change) | `activity_0`…`activity_3` | 1.02 s |
| `async def` (the shape before) | `MainThread` ×4 | 4.04 s |

The counterfactual is the falsification: with `async def` the four blocking
bodies serialized on the loop thread — the defect, reproduced on demand. The
no-executor guard was observed too: registering a plain `def` activity on a real
client without one raises at construction, `ValueError: Activity sync_activity
is not async so an activity_executor must be present`. That is why
`apps/ocr/tests/test_ocr_e2e.py` — the one test that registers
`activity_methods(store)` on a `Worker` it drives itself — had to build its own
executor; it is `e2e`-marked and excluded from default runs, so no suite would
have caught it.

### 2026-09-14 — design note: who builds the pool

Acceptance criterion 1 reads as though `worker_kwargs` mints the executor, while
Scope item 1 says `run_worker` constructs it and passes it through. They are
reconciled by splitting the sizing rule out: a new pure
`build_activity_executor(n)` owns `max_workers=n` and is unit-testable with no
client, and `run_worker` calls it, hands the result to `worker_kwargs` as a
keyword, and shuts it down in a `finally` after the drain. `worker_kwargs` stays
pure — it assembles, it does not mint a resource that would then have no owner.

`shutdown(wait=True)` joins the pool's threads, so a sync activity that ignores
cancellation and blocks forever holds up process exit. That hazard is not
introduced here: `ThreadPoolExecutor` registers its own interpreter-exit join,
so those threads were always going to be waited on. Waiting explicitly after the
drain is where it shows up honestly rather than at exit.

### 2026-09-14 — verification separation and falsification

**Separation tier achieved: ADR-0017's floor — same model, different agent.**
Code author and test author are different agents; both run Opus. No calibration
probe was run for a different-model candidate, so no ADR-0025 tier is claimed.
The test runner role is **not** separated: the code author ran the suites and
the gates. Both weaknesses are named rather than papered over.

Tests were authored from this file's Acceptance Criteria plus the
reconciliation finding above, handed over as requirements; the author was
instructed not to read the implementation diff and to edit no file under
`src/`. It returned more than was asked for — a `threading.Barrier` proof that
the pool really runs `n` tasks at once (independent of the `_max_workers`
private attribute), and two `run_worker` lifecycle tests against a fake
`Worker` that pin both "the pool is sized from the accept limit" and "the pool
is shut down after the drain" (observable as a refused `submit`).

Every pin was then falsified — each mutation applied to the source, the test
watched go red, the mutation reverted, and all three source files verified
byte-identical to their pre-mutation `shasum -a 256`:

| # | Mutation | Went red |
| --- | --- | --- |
| F1 | `build_activity_executor`: `max_workers=n` → `max_workers=1` | 6 tests, incl. the Barrier proof and the `run_worker` sizing test |
| F2 | `worker_kwargs`: drop the `"activity_executor"` entry | 3 tests (key set, both lifecycle tests) |
| F3 | `run_worker`: remove `activity_executor.shutdown(wait=True)` | `test_pool_is_shut_down_after_the_drain` |
| F4 | `check_ocr_duplicate` back to `async def` | `test_blocking_activities_are_sync[check_ocr_duplicate]` |
| F5 | add an unclassified `@activity.defn def probe_new_activity` | 3 tests (classification, count, registration) |
| F6 | ocr `_MAX_CONCURRENT_ACTIVITIES` 20 → 8 | `test_composition_root_wires_and_forwards` |

**Process hazard, for the next task that splits code and test authorship:** the
code author and the test author shared one working tree. The test author
recorded a sax-platform run of `6 failed, 649 passed` that never reproduced in
16 further runs; the failure count and the named test match falsification F1
exactly, so its run landed while F1's `max_workers=1` mutation was applied. No
verdict was corrupted — the anomaly was caught and chased rather than filed as a
flake — but a concurrent test author and a mutation-based falsification pass do
not belong on the same tree. Sequence them, or give the test author a worktree.

The falsification table above was therefore re-run in full against the *final*
test files, after the test author's last edit (it refined `_FakeWorker` into a
per-call factory, removing class-level state that leaked across tests). All six
mutations went red again, and the three sources verified byte-identical to
baseline afterward.

Known weakness in the pins: `test_activity_declarations.py` reads
`temporalio.activity._Definition`, a private SDK name, to recover each
activity's *registered* name. If the SDK renames it the test breaks loudly with
an `AttributeError` rather than silently passing, so it is a maintenance cost,
not a correctness hole. Separately, `TestRunWorkerActivityExecutor`
monkeypatches the module-level `Worker` symbol rather than injecting a
`Protocol`-typed seam (ADR-0032's preferred shape); making `run_worker` take
such a seam was judged a design change outside this task's scope.

### 2026-09-14 — gates

`make gates` from the repo root, exit code captured unpiped
(`out=$(make gates 2>&1); code=$?`):

**`make gates` EXIT=0.** Suite counts and coverage, from each tool's own
summary line, in the Makefile's `test` order (forge, pbook, ocr, sax-platform):

- forge — 1578 passed, 7 deselected; coverage 91.53%
- pbook — 386 passed; coverage 87.71%
- ocr — 326 passed, 3 deselected; coverage 96.99%
- sax-platform — 655 passed; coverage 97.47%
- ruff check: all passed; `ruff format --check`: 308 files already formatted
- mypy ×4: no issues in 70 / 18 / 40 / 34 source files
- import-linter: 6 contracts kept, 0 broken
- lint-sql: squawk-cli@2.61.0, clean

The 17 replay histories under `tests/replay/` were **not** regenerated and are
unchanged (`git status --short tests/replay/` is empty) — this change touches no
workflow code and no activity name, so no command shape moved.

One gate failure was worked, not waived: the first `make gates` run exited 2 at
`ruff format --check` on `apps/ocr/tests/test_activities.py`. Cause: dropping
`await` from two `record_tracker_heartbeat` calls let them fit on one line.
`ruff format --diff` was read first to confirm the formatter's change was
confined to those two lines before applying it — that file also carries the
sibling task's uncommitted work.

### 2026-09-14 — out of scope, needs the session's attention

`CLAUDE.md:102` (Test Patterns) now states something false: "Activity tests
construct the activity class with injected fakes and call the bound method
directly as a plain async function … `OcrStoreActivities(engine, blobs)` in
ocr". Thirteen of ocr's sixteen are called synchronously now, and the
constructor has taken three arguments since T4.2. Not edited here — CLAUDE.md
is status-of-record and belongs to the handoff sweep.

### 2026-09-14 — Ops close-out (session-run, dev lane)

Baseline at 09:56 UTC on the pre-fix worker, and the same probes at 10:24 UTC
six minutes after `make dev-worker-restart WORKER=ocr` (exit 0; worker logged
`OCR schema verified at 004` and polls as `dev-ocr-worker@3335bb8-dirty`).
The submitter (`parallel` loop) had already ended before the restart, so no
new submissions entered during the window.

| Probe | 09:56 (before) | 10:24 (after) |
| --- | --- | --- |
| `ocr-task-queue` workflow backlog / oldest age | 3,758 / 26 min | 0 / 0 s |
| `ocr-task-queue` activity backlog / oldest age | 0 | 2,696 / 1 min |
| `Workflow task not found` in the dev worker log | 78–91 per minute | 0 since restart |
| Running `OcrStoreWorkflow` children | 0 | 1,191 |
| `Reading and storing file` lines since restart | — | 3,503 |
| Failed workflows since restart | — | 1 |

Commands (`TEMPORAL_ADDRESS=127.0.0.1:7236 TEMPORAL_NAMESPACE=forge-dev`):
`temporal task-queue describe --task-queue ocr-task-queue`;
`temporal workflow count --query 'WorkflowType="OcrStoreWorkflow" AND ExecutionStatus="Running"'`;
`rg -c 'Task not found'` over `~/.local/state/forge/logs/dev-ocr-worker.log`
from the last `schema verified at 004` line.

The activity backlog is the expected shape after the fix: I/O work now queues
for the 20-wide pool instead of freezing the loop, and its oldest age held
near one minute rather than growing. The one failed workflow
(`ocr-submit-661e59e5`) failed on a bad input — `[Errno 2] No such file or
directory` for a path ending in `/FILE` — not on the fix. Eleven
`check_ocr_duplicate` attempt-1 cancellations (`CancelledError` inside the
file read) clustered in the first two minutes after restart; every one
retried under `_IO_RETRY` and the sampled owner (`ocr-submit-b5fdc2e9`) was at
its fourth activity by 10:22. Their cause was not established — the worker
process was at 71% CPU and 1.76 GB RSS at 10:24 with 1,191 live children,
which is named here as unchecked, not as a finding.

Not verified in this close-out: end-to-end completion of any submit workflow
(needs the Mistral batch round trip), and the production lane, which still
runs `12c0efd` with the old declarations and is unaffected until the next
`make prod-deploy`.

### 2026-09-14 — Production deploy

Committed as `7e8b143` (on top of `f78a59b`, the retain-source-blob
change-set it shares two files with; the split was verified by rebuilding
the sibling-only tree in a worktree — ocr 306 passed, ruff and mypy clean —
and the first commit is byte-identical to it). Deployed to production the
same day after sax-datastores applied request 0002 (`make prod-deploy
REF=7e8b143`, 0 in-flight workflows, all three pollers at `@7e8b143`, ocr
schema verified at 004, no warnings in the startup logs). Status stays IN
PROGRESS pending the PROCESS.md close-out (CHANGELOG row, handoff sweep,
CLAUDE.md Test Patterns correction).
