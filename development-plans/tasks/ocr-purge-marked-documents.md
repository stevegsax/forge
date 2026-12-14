# OCR purge: delete everything held for the marked documents

**Status:** IMPLEMENTED 2026-12-14 — gates green; close-out owed (see the last Development Note)
**Phase:** none — owner directive, outside the migration queue
**Repos:** forge (`apps/ocr`, `deploy/prod-ocr` usage text, `docs/operations/USAGE.md`)
**Depends on:** nothing landed. Adds one workflow and new activities to the
ocr worker, so it serializes against any other in-flight ocr worker change
**Last updated:** 2026-12-14

## Problem

`ocr mark <document_id>` sets `ocr_results.marked_for_removal` and nothing
acts on it. A cleanup task was opened on 2026-12-02 and withdrawn on
2026-12-03 ([ocr-marked-document-cleanup.md](ocr-marked-document-cleanup.md)).
On 2026-12-13 the owner asked for an on-demand purge command with a
`--dry-run` flag and ruled what it deletes
([the brief](../../docs/reviews/ocr-purge-marked-scope-brief-2026-12-13.md),
Ruling section): everything ocr holds for a marked document — every database
row and every stored file, the 2026-12-02 ban on deleting from S3 consciously
reversed for a purged document.

Grounding data, derived 2026-12-13 against production (checkout `5e4dc3c`):
`deploy/prod-ocr list marked --limit 5000 --json` returned 996 documents, all
status `succeeded`, all with a retained source blob.

## Background and Detailed Explanation

ocr keeps four kinds of database row and three kinds of stored file for each
document. The rows are the extracted text (`ocr_results`, which also carries
the mark), one job line per submission (`ocr_job_status`, what `ocr list`
prints), one pointer row per extracted picture (`ocr_images`) and one pointer
row for the retained original upload (`ocr_file_content_blobs`). The stored
files live in S3: the original upload, the extracted pictures, and the
*request copy* — the JSON body sent to the OCR provider, which contains the
whole upload base64-encoded. No row points at the request copy; its name is
built from the job's request id (`ocr-request-<request_id>`), so the job line
is the only way to find it.

Marking is a soft delete. This task adds the hard delete as a command the
administrator runs on purpose: `ocr purge` deletes everything above for every
document that is marked at the moment it runs. There is no schedule. A mark
therefore still costs nothing and can be undone with `ocr unmark` at any time
before a purge is run.

Three things make this more than a loop over a table. First, the database and
S3 share no transaction, so the order of operations decides what a crash
leaves behind. Deleting rows first strands stored files under random names
that nothing can find again; the two existing delete helpers
(`delete_file_content`, `delete_ocr_images_by_document`) have that order and
the purge must not inherit it. The purge deletes stored files first and the
rows that point at them afterwards, with the marked text row last, so an
interrupted purge leaves a document that is still marked and still names
every file — the next run finds it and finishes. Deleting a stored file that
is already gone succeeds in S3, which is what makes the retry safe.

Second, the operation is irreversible, so the window between "is this
document marked?" and "its files are gone" matters. An `ocr unmark` that
lands in that window would otherwise be honoured in the database while the
files were already deleted. The purge closes the window by locking the marked
text row for the whole of one document's purge; an unmark waits for the lock
and then finds no row.

Third, the account the command prints is the only record of what was
destroyed. Every document that was due is accounted for with a typed outcome
— purged with counts, skipped with a reason, or failed with a reason — and
one document's failure never stops the rest. `--dry-run` produces the same
account from the same reads and deletes nothing; its stored-file counts are
the files the database implies exist, not files confirmed present in S3.

Left untouched, by the brief's stated default: forge's `batch_jobs` ledger
row for the job (forge's own table, ids and status only), the workflow
engine's thirty-day run history, and whatever the OCR provider retains.

## Design

- **Routing (Architecture Principle 8).** The CLI starts a workflow on
  `ocr-task-queue`; all reads and deletes happen in activities.
- **Workflow.** A new module `apps/ocr/src/ocr/workflow_purge.py` holds one
  workflow. It calls a listing activity for the marked document ids (ordered,
  so the workflow is deterministic), then one activity call per document with
  bounded concurrency. An activity that fails after its retries becomes that
  document's failed outcome; it never fails the workflow. The workflow
  returns the full account.
- **One purge at a time.** A real purge uses a fixed workflow id so a second
  concurrent purge is refused by the workflow engine. A dry run uses an
  auto-generated id and may run at any time.
- **Per-document purge, in this order, inside one activity:**
    1. Lock the document's `ocr_results` row (`SELECT … FOR UPDATE`). No row:
       skipped, not found. Row not marked: skipped, not marked.
    2. Collect what the document holds: its job lines (the document id and any
       `<id>__chunk_N` id, by the existing chunk rule), the request-copy key
       for each job line's request id, its image rows and keys, its source
       rows and keys.
    3. Refuse if any collected key is also named by a row belonging to a
       different document: failed, shared stored file; nothing deleted.
    4. Delete the stored files.
    5. Delete the image rows, the source rows, the job lines, then the
       `ocr_results` row, and commit — still under the step 1 lock.
- **Dry run.** The same workflow with `dry_run=True` calls a read-only
  activity that performs steps 1 to 3 without the lock's side effects and
  returns the counts as a planned outcome.
- **Outcomes are typed (ADR-0016).** Per document, a closed tagged union:
  planned, purged, skipped, failed. Skip and failure reasons are closed
  enums defined once, each with one prose renderer. Counts by kind ride as
  typed fields. Totals are derived when rendering, never stored in the result.
- **CLI.** `ocr purge [--dry-run]`, following `ocr list`'s output convention
  (human summary by default, the full account behind `--json`). Exit status
  is zero only when every due document was purged (or, for a dry run, when
  the plan completed); any failed document makes the exit status non-zero,
  using the CLI's existing exit-code constants.
- **Confirmation (owner directive 2026-12-13).** A real purge requires
  `--yes`. `ocr purge` with neither `--yes` nor `--dry-run` starts no
  workflow, deletes nothing, says that `--dry-run` shows what would go and
  `--yes` performs it, and exits non-zero as a usage error. `--yes` together
  with `--dry-run` is a usage error too. The check is in the CLI, before any
  connection is made.
- **Text that says nothing is deleted** is corrected: the `ocr mark` help,
  the `workflow_mark_removal.py` module docstring, the nushell wrapper's
  comment (which also gains a `purge` wrapper), `docs/operations/USAGE.md`,
  and the usage header of `deploy/prod-ocr`.
- **No schema change.** No new column, table or index.
- **Durable record in the worker log (owner directive 2026-12-13).** The
  purge activity logs, per document, the document id, its file path
  (`ocr_results.file_path`), the counts by kind and every stored-file key.
  It logs twice: an intent line before the first stored file is deleted,
  naming everything about to go, and a completion line after the rows
  commit. The intent line is what survives a crash in between. The dry-run
  activity logs one line with the same fields. The file path also rides in
  the planned and purged outcomes, so the printed account names the file.
  The stored-file keys are logged only: they never enter an activity result,
  the workflow result or the workflow history. The pure core returns the
  values; only the activity shell logs (ADR-0016).
- **Error record when a deletion fails (owner directive 2026-12-13).** When
  a stored-file delete raises, the activity logs one record at ERROR level
  before the error propagates: the document id, the file path, the key whose
  delete failed, the keys already deleted in this attempt, the keys not
  attempted, and the cause (exception type, plus the provider's error code
  or errno symbol when it has one). When the row deletes or the commit fail
  after the stored files are gone, it logs one ERROR record saying so: every
  stored file deleted, no row deleted. The core raises a typed exception
  carrying these fields, chained from the cause; the activity shell logs it
  and re-raises it unchanged, so the retry policy and the workflow's failed
  outcome behave as before (ADR-0028).
- **No `dev-ocr` wrapper.** None exists; the dev lane reaches the command as
  `uv run --package ocr ocr --env dev purge`.

## Acceptance Criteria

- [x] AC1. `ocr purge` with no marked documents deletes nothing, reports an
  empty account and exits zero.
- [x] AC2. For a marked document, a purge deletes its `ocr_results` row, every
  `ocr_job_status` row for it (chunk ids included), every `ocr_images` row,
  every `ocr_file_content_blobs` row linked to it, and the stored upload,
  every stored image and every request copy.
- [x] AC3. A purge deletes nothing belonging to an unmarked document — no
  row and no stored file.
- [x] AC4. Stored files are deleted before any row, and the `ocr_results`
  row is deleted last. If a stored-file delete raises, no row of that
  document is deleted and the document is still marked.
- [x] AC5. Re-running a purge after an interrupted one completes the
  interrupted document; deleting an already-absent stored file is not an
  error.
- [x] AC6. A document unmarked before its turn is skipped with the
  not-marked reason and keeps everything. The mark check and the deletes of
  one document run under one row lock.
- [x] AC7. One document's failure does not prevent the others being purged,
  and the failed document appears in the account with a reason from the
  closed enum.
- [x] AC8. A stored-file key also named by a row of a different document
  fails that document with the shared-stored-file reason and deletes nothing
  of it.
- [x] AC9. `--dry-run` deletes no row and no stored file, and reports per
  document the same counts a real purge of the same state then reports as
  deleted.
- [x] AC10. Every document that was marked when the listing ran appears in
  the account exactly once.
- [x] AC11. The CLI exits zero when all due documents were purged or
  planned, and non-zero when any document failed.
- [x] AC12. The worker registers the new workflow and activities; no existing
  workflow's code changes.
- [x] AC13. `ocr mark --help`, the mark module docstring, the nushell
  wrapper, `USAGE.md` and `deploy/prod-ocr`'s usage text no longer say that
  nothing deletes a marked document.
- [x] AC14. `make gates` exits zero.
- [x] AC15. `ocr purge` with neither `--yes` nor `--dry-run` starts no
  workflow and exits non-zero; `ocr purge --yes --dry-run` starts no workflow
  and exits non-zero; `ocr purge --yes` starts the real purge; `ocr purge
  --dry-run` starts the dry run.
- [x] AC16. Purging a marked document writes a worker-log record before any
  stored file is deleted and another after its rows commit; each carries the
  document id, the file path, the counts by kind, and every stored-file key
  the purge deletes. When a stored-file delete raises, the intent record has
  already been written and no completion record is. A dry run writes one
  record with the same fields and deletes nothing.
- [x] AC17. The planned and purged outcomes carry the document's file path,
  and the account the CLI prints shows it. No stored-file key appears in any
  outcome or in the workflow result.
- [x] AC18. When a stored-file delete raises, exactly one ERROR-level record
  is written for that attempt, carrying the document id, the file path, the
  failing key, the keys already deleted, the keys not attempted and the
  cause's exception type; the error still propagates, no row is deleted and
  the document stays marked. When the row deletes fail after the stored
  files are gone, one ERROR-level record says every stored file was deleted
  and no row was. A purge with no failure writes no ERROR record.

## References

- [The 2026-12-13 brief and ruling](../../docs/reviews/ocr-purge-marked-scope-brief-2026-12-13.md)
- [The withdrawn cleanup task](ocr-marked-document-cleanup.md) and
  [its brief](../../docs/reviews/ocr-cleanup-deletion-scope-brief-2026-12-02.md)
- `apps/ocr/src/ocr/store.py` — the tables; the two rows-first delete helpers
- `apps/ocr/src/ocr/activities.py` — `execute_build_request_blob` (the
  request-copy key), `source_lookup_ids` (the chunk rule)
- `apps/ocr/src/ocr/workflow_mark_removal.py`, `apps/ocr/src/ocr/cli.py`
  (`mark_cmd`, `list_cmd`), `apps/ocr/src/ocr/worker.py`
- `libs/sax-platform/src/sax_platform/contracts/s3_blobs.py` — `S3Blobs.delete`

## Plan

Planning stays in the main session; work is dispatched in three separated
roles (ADR-0017 floor; forge has no role wrapper, so the sandboxed
three-role form of ADR-0025 is not available and is not claimed).

1. The code writer (`implementation-driver`) implements the Design in
   `apps/ocr/src/ocr/`, the text changes, and only the registry-style edits
   to existing tests that the new registrations force. It writes no new
   test.
2. A test author (a separate agent that did not write the code) writes the
   tests for AC1 to AC12 from this file, against the public interface.
3. The planning session runs the gates, relays failures to the code writer,
   and falsifies the load-bearing tests (AC3, AC4, AC6, AC9) by breaking the
   behaviour and watching each go red.

## Sub-tasks

- [x] ST1. Models, store functions, activities, workflow, worker
  registration
- [x] ST2. CLI command, nushell wrapper, help and docstring corrections,
  `USAGE.md`, `deploy/prod-ocr` usage text
- [x] ST3. Tests authored from the acceptance criteria by the test author
- [x] ST4. Gates, falsification, results recorded below
- [ ] ST5. Close-out per PROCESS.md (owner commits; deploy is a separate
  owner decision)

## Development Notes

### 2026-12-13 — Task opened

Opened by owner request and ruling the same day. Not derived at opening: how
many image rows the 996 marked production documents have (the dry run
reports it); whether the production bucket has versioning enabled (if it
does, `deploy/s3/lifecycle.json` expires a deleted file's old version after
30 days; if not, deletion is immediate). This file is not listed in
TASKS.md, following the other `ocr-*.md` task files, none of which is.

The house guideline pointers did not resolve at opening: the sax-process
plugin cache directory named in the global instructions does not exist on
this host, and neither does `~/.claude/python-guidelines.md`, which the
`implementation-driver` definition names. The copies read instead were
`~/repos-sax/sax-process/docs/agent-guidelines.md` and
`~/repos-sax/sax-process/base/docs/python-guidelines.md`.

### 2026-12-13 — Owner directive: a real purge requires `--yes`

Owner, verbatim: "add a --yes confirmation to the real purge". Added as the
Design's Confirmation bullet and AC15. The owner did not say what the command
does without the flag; refusing outright (no interactive prompt) and treating
`--yes` with `--dry-run` as a usage error are the planning session's reading,
chosen so the command behaves the same from a terminal and from a script.

### 2026-12-13 — Code writer's first hand-back

The code writer (`implementation-driver`, Opus) reported the Design and the
`--yes` amendment implemented, with no new tests, and these results as its
own report (not re-run by the planning session): `apps/ocr` pytest EXIT=0,
747 passed, coverage 86.91% with `workflow_purge.py` at 44%; ruff check,
ruff format check, mypy (19 files) and lint-imports all exit 0. `make gates`
was not run. One existing test was edited as a registry change:
`test_activity_declarations.py` (three activity names added, expected count
16 to 19).

Findings from that report, and the planning session's disposition:

- **Leftover chunk text rows.** A chunk's `ocr_results` row survives only if
  reassembly crashed between saving the parent row and deleting the chunk
  rows; the first implementation left such rows after a purge. Disposition:
  the owner's ruling is "everything associated with that document", so the
  purge deletes them. Sent back to the code writer.
- **Exit codes collide.** The CLI had no code for "some inputs failed", so a
  failed document, a workflow that never started and a usage error all
  exited 2. Disposition: a failed document gets its own exit code, distinct
  from the infrastructure and usage codes (ADR-0028: an incomplete run and a
  finding do not share a code). Sent back to the code writer. This is the
  planning session's choice, not an owner ruling.
- **The environment guard runs before the flag check**, so a bare `ocr
  purge` with no `FORGE_ENV` exits 78, not the usage error. No connection is
  made either way. Accepted.
- **Retry blind spot.** If a document's purge commits but the activity's
  completion is lost, the retry reports the document as skipped, not found,
  and its deleted counts are missing from the account. No data effect.
  Accepted and documented; not fixed.
- **Stored files the purge cannot find.** A request copy whose job line was
  never written (submit crashed between the two) and a chunk upload whose
  delete failed (its row has no document id) are named by nothing the purge
  reads. Not fixable without a schema change. Open; outside this task.
- **The row lock does nothing on SQLite.** AC6's lock can only be shown on
  Postgres; the test author is asked for a `postgres`-marked test.
- **Account size.** The account is one workflow result, capped by the
  workflow engine at 2 MB. The 996 production documents fit; several
  thousand would not. Open; outside this task.
- **The nushell module does not load** on the installed nu (a pre-existing
  error: `export def export` is a reserved name), so the new `purge` wrapper
  was never run. Open; pre-existing.
- The shared-stored-file refusal is defensive: keys derive from primary keys
  and cannot collide by construction.

### 2026-12-13 — Second hand-back, tests, gates and falsification

**Code writer, second round** (its own report): leftover chunk text rows are
deleted and counted (`OcrPurgeCounts.chunk_result_rows`), and a run with a
failed document exits `EXIT_PURGE_INCOMPLETE` (1).

**Test author** (a separate agent, general-purpose on the session model;
the code writer ran on Opus): three new files, 118 tests —
`apps/ocr/tests/test_purge.py` (48, one of them `postgres`-marked),
`test_workflow_purge.py` (28), `test_cli_purge.py` (42). It reported no
failing test and no disagreement between code and spec.

**Gates, run by the planning session** on the tree at HEAD `8a75714` plus
this change-set, exit codes captured unpiped:

- `make gates` EXIT=0 — ruff clean; mypy clean on all four packages (70, 19,
  40 and 34 files); import contracts 6 kept, 0 broken; lint-sql ran; forge
  1578 passed, coverage 91.53%; pbook 386 passed, 87.71%; ocr 864 passed,
  96.41%; sax-platform 655 passed, 97.47%.
- `cd apps/ocr && uv run pytest -m postgres --no-cov` EXIT=0 — 2 passed (the
  row-lock test and the existing migration test), on `forge_test`.
- Replay: no existing workflow changed, so no history was regenerated; the
  forge replay suite ran inside `make gates`.

**Falsification, run by the planning session** after the gates. Each row is
one deliberate break of the shipped code; the purge tests were then run and
the file restored (checksums of `activities.py`, `store.py` and `cli.py`
equal before and after, so the gate results above still describe the tree).
Runner: a scratch script, not committed.

| Break | Pins | Result |
| --- | --- | --- |
| Stored files deleted after the rows | AC4 | red, 7 tests |
| Chunk rule loosened to a prefix match | AC3 | red, 5 tests |
| Dry run deletes the stored files | AC9 | red, 2 tests |
| `FOR UPDATE` never applied (Postgres) | AC6 | red, 1 test |
| Mark check skipped | AC6, AC3 | red, 3 tests |
| Text row deleted first among the rows | AC4 | red, 1 test |
| Bare `ocr purge` allowed to run | AC15 | red, 3 tests |
| Request copies not deleted | AC2 | red, 15 tests |

**Separation achieved:** code and tests by different agents on different
models of the same vendor (Opus wrote the code; the session model wrote the
tests and ran the gates and the falsification). No calibration probe was run
for either role, and the test runner was the planning session, not an
isolated role, so this is claimed at ADR-0017's floor, not as ADR-0025
adversarial verification.

**Acceptance criteria** are checked on this evidence: AC1 to AC12 and AC15
by the passing tests; AC13 by `rg -n -i 'nothing is deleted|nothing
deletes|no workflow acts|flag only'` over `apps/ocr/src`, `apps/ocr/scripts`,
`docs/operations/USAGE.md` and `deploy/prod-ocr`, whose only match is an
unrelated comment in `workflow_submit.py`; AC14 by the gate run.

**Not verified, and not falsified:**

- The purge has never run on a real worker, against real S3, or on either
  lane. No dry run has been made against dev or production.
- AC1, AC5, AC7, AC8, AC10, AC11 and AC12 pass but were not watched failing.
- The lock test cannot tell a lock taken at the mark check from one taken
  later but before the first stored-file delete.
- Untested paths: a per-document activity failure that is not an
  application error (a timeout), `workflow_purge.py` lines 67 to 72; a
  failure of the listing activity; a bare `ocr purge` with no `FORGE_ENV`.
- The nushell `purge` wrapper was never run (the module fails to load on the
  installed nu for a pre-existing reason).

**Open questions raised by the test author, not ruled:**

- Image and source rows filed under a chunk id (`<id>__chunk_N`) are swept
  by the code; the Design names the chunk rule for job lines only. No test
  pins either behaviour.
- Whether a stored-file key also named by a row with no document id counts
  as "a different document" for the shared-file refusal.

### 2026-12-13 — Owner directive: file path, counts and S3 keys in the log

Asked whether purged files are noted in the logs. As built they were not in
any useful way: the worker logged the document id and the outcome kind only,
and neither the log nor the account carried the file path, so after the
workflow engine's thirty-day history expired nothing tied a purged id to a
file. Owner, verbatim: "yes, add the file path, counts and S3 keys to the
log". Added as the Design's durable-record bullet and AC16 and AC17.

The planning session's readings, not owner rulings: logging an intent line
before the deletes as well as a completion line after; putting the file path
in the account too (it was part of the proposal the owner answered "yes"
to); and keeping the keys out of every workflow payload, because of the
2 MB result cap noted above.

### 2026-12-13 — Code writer's third hand-back; owner directive on errors

**Third hand-back** (the code writer's own report): the durable log record is
built — event names `ocr_purge_planned`, `ocr_purge_intent`,
`ocr_purge_completed`, `ocr_purge_skipped`, `ocr_purge_failed` on logger
`ocr.activities` — and the planned and purged outcomes carry `file_path`.
Findings:

- The worker's file handler prints only the message
  (`sax_platform.logging.LOG_FORMAT`), so `extra` fields never reach the log
  file. Each record's message is therefore the event name followed by a JSON
  object holding every field.
- The log is a bounded record: the file handler rotates at 10 MB and keeps 5
  backups. Whether the launchd log rotates was not checked. Open; outside
  this task.
- Making `file_path` required broke the test author's files as expected
  (`test_cli_purge.py` at collection; 20 tests in `test_workflow_purge.py`).
  Returned to the test author as a requirement change. The gate results in
  the previous note describe the tree before this change and no longer hold.
- A pre-existing test-isolation hazard: an earlier CLI test leaves a console
  handler on the `ocr` logger pointing at a closed stream. Open;
  pre-existing.

**Owner directive.** Owner, verbatim: "Can we log an error when the file
deletion fails?" Added as the Design's error-record bullet and AC18. The
planning session's readings, not owner rulings: the record lists which keys
were already deleted and which were not attempted; a failure of the row
deletes after the files are gone gets an ERROR record too; and the outcome
reason stays `activity_failed`, with the new exception's type as its
`error_type`.

### 2026-12-13 — Fourth hand-back; a contradiction in the spec resolved

**Fourth hand-back** (the code writer's own report): one typed exception,
`OcrPurgeDeleteError`, with a closed stage enum `OcrPurgeDeleteStage`
(`stored_files`, `rows`), raised from the cause and re-raised unchanged by
the activity after it logs one ERROR record, event
`ocr_purge_delete_failed`. The exception's message carries no stored-file
key, so none reaches the workflow through the failure. Its results: ocr
pytest exit 1 with 900 passed and 2 failed; ruff, mypy and lint-imports
exit 0. Not checked by it: a real worker's retry, a real botocore error,
Postgres, `make gates`. Residual risk it named: the workflow engine also
records the *cause's* own message in the run history, so a provider error
message that itself quoted a key would carry it there.

**The two red tests are a contradiction in this file, not a code defect.**
AC17 says no stored-file key appears in any outcome. The first
implementation of the shared-stored-file refusal put the shared keys in the
failed outcome (`OcrPurgeFailed.shared_keys`), and the test author's AC8
test asserted them there while its AC17 test asserted their absence. AC8's
own text never required the keys in the outcome. Resolution by the planning
session, as the author of both criteria and not as an owner ruling: AC17
stands without exception. `shared_keys` leaves the outcome; the
`ocr_purge_failed` log record keeps the shared keys, so the operator reads
them in the worker log like every other key. Sent to both agents.

### 2026-12-13 — Final hand-backs, gates and falsification on the final tree

This note supersedes the gate and falsification results of the earlier note
of the same day, which described the tree before the logging changes.

**Code writer, fifth round** (its own report): `shared_keys` removed from
`OcrPurgeFailed`; the shared keys reach the `ocr_purge_failed` log record
through a second observer (`on_shared`, value `OcrPurgeSharedFiles`).

**Test author, second round** (its own report): a fourth file,
`apps/ocr/tests/test_purge_record.py` (59 tests), and updates to its other
three; 186 passing across its four files. Assertions it altered beyond
adding `file_path`: the AC8 test now asserts no key in the outcome and reads
the shared keys from the log record; one `shared_keys == ()` assertion was
removed with the field.

**Gates, run by the planning session** at HEAD `8a75714` plus this
change-set, exit codes captured unpiped, source and test checksums equal
before and after the run:

- `make gates` EXIT=0 — ruff clean; mypy clean on all four packages; import
  contracts 6 kept, 0 broken; lint-sql ran; forge 1578 passed, coverage
  91.53%; pbook 386 passed, 87.71%; ocr 933 passed, 96.40%; sax-platform 655
  passed, 97.47%.
- `cd apps/ocr && uv run pytest -m postgres --no-cov` EXIT=0 — 2 passed.
- Replay: no existing workflow changed; no history regenerated.

**Falsification, run by the planning session** after the gates: eighteen
deliberate breaks, one at a time, the four purge test files run against
each, the file restored and every checksum re-verified equal afterwards.
All eighteen went red.

| Break | Pins | Red tests |
| --- | --- | --- |
| Stored files deleted after the rows | AC4 | 12 |
| Chunk rule loosened to a prefix match | AC3 | 5 |
| Dry run deletes the stored files | AC9 | 5 |
| `FOR UPDATE` never applied (Postgres) | AC6 | 1 |
| Mark check skipped | AC6, AC3 | 8 |
| Text row deleted first among the rows | AC4 | 1 |
| Bare `ocr purge` allowed to run | AC15 | 3 |
| Request copies not deleted | AC2 | 32 |
| Intent record written after the deletes | AC16 | 17 |
| Source keys missing from the log record | AC16 | 16 |
| File path missing from the log record | AC16 | 14 |
| No completion record | AC16 | 16 |
| No ERROR record on a failed deletion | AC18 | 17 |
| Failure logged at INFO, not ERROR | AC18 | 14 |
| `deleted_keys` includes the failing key | AC18 | 10 |
| Failure logged but not re-raised | AC18 | 20 |
| Keys leak into the planned outcome | AC17 | 3 |
| Row-stage failure never typed | AC18 | 3 |

**Separation achieved:** unchanged from the earlier note — different agents
on different models of one vendor, no calibration probe, the planning
session as runner; claimed at ADR-0017's floor.

**Not verified, and not falsified:**

- The purge has never run on a real worker, against real S3, or on either
  lane. No log line has been read from a real worker's log file.
- AC1, AC5, AC7, AC8, AC10, AC11 and AC12 pass but were not watched failing;
  nor were the account's file-path rendering (part of AC17), the errno and
  provider-code cases, or the control-character case.
- AC16 to AC18 ran on SQLite only.
- One ERROR record per retry is pinned by calling the activity twice, not by
  a real worker retrying.
- The workflow engine's run history was not inspected for stored-file keys;
  it records the cause's own message, which a provider could fill with a key.
- What the purge does if the log handler itself raises is not tested.
- The earlier open items stand: the lock test's limit, `workflow_purge.py`
  lines 67 to 72, a listing-activity failure, the nushell wrapper, the two
  unruled questions (chunk-id image and source rows; a shared key named by a
  row with no document id), the stored files nothing names, the 2 MB account
  cap, and the bounded log retention.

### 2026-12-13 — Owner rulings on the two open questions

Recorded verbatim in the brief's Ruling section. For this task:

- **Chunks go with the document.** Image rows, source rows and job lines
  filed under a chunk id of the marked document are purged with it. The code
  already did this; a test now has to pin it.
- **A row with no document id is never removed.** The code already leaves
  such rows alone. For the shared-stored-file refusal the planning session
  reads the ruling this way: a key that a no-document-id row also names
  counts as shared, so the document is refused and nothing is deleted —
  otherwise the purge would delete the file out from under a row it must not
  remove. A test now has to pin that too.
- The diagnose command is a separate task,
  [ocr-diagnose-command.md](ocr-diagnose-command.md).

### 2026-12-14 — Rulings pinned; final gates and falsification

This note supersedes the earlier gate results; the tree now also carries the
diagnose command ([ocr-diagnose-command.md](ocr-diagnose-command.md)).

**Rulings pinned.** The test author added
`apps/ocr/tests/test_purge_rulings.py` (23 tests): rows and stored files
under a document's chunk ids go with it; rows with a NULL or empty document
id are untouched and uncounted; a key also named by such a row refuses the
document. The code writer confirmed, by reading and by a scratch probe, that
the code already behaved so; no purge code changed.

**Gates, run by the planning session** at HEAD `8a75714` plus the whole
uncommitted change-set, exit codes unpiped, checksums of every ocr source
and test file equal before and after:

- `make gates` EXIT=0 — ruff clean; mypy clean on all four packages (ocr 20
  files); import contracts 6 kept, 0 broken; lint-sql ran; forge 1578
  passed, coverage 91.53%; pbook 386 passed, 87.71%; ocr 1013 passed,
  96.53%; sax-platform 655 passed, 97.47%.
- `cd apps/ocr && uv run pytest -m postgres --no-cov` EXIT=0 — 3 passed.
- Replay: no existing workflow changed; no history regenerated.

**Falsification of the rulings**, after the gates, whole ocr suite run
against each break, files restored and checksums re-verified:

| Break | Pins | Red tests |
| --- | --- | --- |
| Rows under chunk ids not purged with the document | ruling 1 | 46 |
| Key shared with a no-id source row not refused | ruling 2 | 12 |
| Key shared with an empty-id image row not refused | ruling 2 | 6 |

The eighteen breaks of the previous note were not re-run on this tree; the
purge code they target did not change after them (the only later source
edits were the diagnose additions), but that is an inference from the code
writer's report and the green suite, not a re-measurement.

**Not verified:** unchanged from the previous note's list, less the two
questions the owner has now ruled.

**Close-out still owed** (ST5): the Background section's as-shipped revisit
and the handoff sweep. No changelog row is added, following the other
`ocr-*.md` task files, none of which has one.

### 2026-12-14 — Committed, pushed, deployed; first runs on the dev lane

By owner direction ("Commit, push, deploy, and perform a dry-run against
dev"). This note is written after the commit, so it is not in `e7b1884`.

- **Commit** `e7b1884` on `main`, pushed; `git rev-parse` gave `e7b1884` for
  both `HEAD` and `origin/main` after the push.
- **Pre-deploy in-flight check:** `temporal workflow count --query
  'ExecutionStatus="Running"'` on `127.0.0.1:7243` namespace `forge-prod`
  returned 0.
- **Deploy:** `make prod-deploy REF=e7b1884` EXIT=0. Afterwards the prod
  checkout was at `e7b1884` with a clean status, three worker processes ran
  from it, both task queues listed pollers at `prod-<role>@e7b1884` with no
  `-dirty`, and the ocr worker logged "OCR schema verified at 004". The
  `@5e4dc3c` pollers still listed were the drained workers' entries ageing
  out (their last-access age matched the time since the restart).
- **Dev lane:** `make dev-worker-restart WORKER=ocr`; the queue then listed
  `dev-ocr-worker@e7b1884-dirty` (dirty by design: the lane runs the live
  tree, which holds an unrelated untracked file).
- **Dry run on dev:** `uv run --package ocr ocr --env dev purge --dry-run`
  EXIT=0 — "0 document(s) marked — planned 0, purged 0, skipped 0, failed
  0". Dev had no marked document (`list marked` total 0, of 4141 job
  lines), so this run exercised the CLI, the workflow start and the listing
  activity on a real worker, and **no per-document path**: no plan
  activity, no log record, no count.
- **Diagnose on dev:** `uv run --package ocr ocr --env dev diagnose` exited
  1 with one finding: a source row with no document id
  (`ocr_file_content_blobs` id `1eb04ad1-16aa-46dd-9c68-b08f49910f09`). The
  dev worker log carried the run's summary line. First real run of that
  command; the finding itself has not been investigated.

**Still never exercised on a real worker:** the per-document plan and purge
activities, the intent, completion and error log records, any stored-file
delete, and every production path. Nothing has been purged anywhere.

### 2026-12-14 — Dry run on dev with one marked document

By owner direction ("go ahead. The data in dev is disposable and can be
recreated."). Dev worker `dev-ocr-worker@e7b1884-dirty`.

- `ocr --env dev mark 7535aae8-00d9-460c-8df9-74a10e934cbd` — found. The
  document is a 21-chunk PDF; `list marked` then returned 21 job lines, all
  of that one document.
- `ocr --env dev purge --dry-run --json` EXIT=0 — one `planned` outcome
  carrying the file path, with counts: 21 job lines, 1 image row, 1 source
  row, 21 request copies, 1 image file, 1 source file, 0 chunk text rows.
  The 21 job lines agree with the independent `list marked` count, which is
  the chunk rule working on real data.
- The dev worker log gained one `ocr_purge_planned` line. Its JSON parsed
  and carried the document id, the file path, the same counts, 21
  request-copy keys, 1 image key and 1 source key. The log holds no
  `ocr_purge_intent`, `ocr_purge_completed` or `ocr_purge_delete_failed`
  line (searched with `rg`), so nothing was deleted.
- `ocr --env dev unmark` — found; `list marked` total back to 0 and `list
  all` total still 4141.

This is the first run of the per-document plan activity and of a purge log
record on a real worker. Still never run on a real worker: the real purge
(`--yes`), every stored-file delete, the intent, completion and error
records, and anything on production.

### 2026-12-14 — First real purge: one document on dev

By owner direction ("run a real purge of one marked document on dev"). Dev
worker `dev-ocr-worker@e7b1884-dirty`; the dev bucket is
`saxcapital-forge-blobs-dev` on the local MinIO (`localhost:9000`), not AWS.

**Before.** `list marked` total 0; marked
`7535aae8-00d9-460c-8df9-74a10e934cbd` (21 chunks); `list marked` then
showed 21 job lines, all of that document. A dry run planned 21 job lines,
1 image row, 1 source row, 21 request copies, 1 image file, 1 source file.
A read-only HEAD of each of the 23 keys named by the dry run's log record
found all 23 present.

**Purge.** `ocr --env dev purge --yes --json` EXIT=0 — one `purged`
outcome with the file path and the same counts as the dry run.

**After.**

- Worker log: one `ocr_purge_intent` and one `ocr_purge_completed` line,
  both INFO, both parsing as JSON with the document id, file path, counts
  and 23 keys. The intent line's key set equals the dry run's.
- Bucket: the same HEAD probe found 0 of the 23 keys present, 23 missing,
  no other error.
- Database, through the CLI only: `list all` total 4141 to 4120 (the 21 job
  lines), none listed for the document; `list marked` total 0; a second
  `purge --yes` found 0 marked documents, so the marked text row is gone.
  `ocr diagnose` reported the same single finding as before the purge and
  nothing new, so no image row, source row or stored job line was left
  behind without a text row.

**What this does and does not show.** The happy path of a real purge works
end to end on a real worker, Postgres and an S3-compatible store, for a
chunked document. Not exercised: a failure (no `ocr_purge_delete_failed`
record has been produced outside the tests), a retry, a skip, a
shared-file refusal, more than one document in a run, leftover chunk text
rows, AWS S3 itself (MinIO is not AWS), and production. The image and
source rows were not read directly; their removal is inferred from the
counts and from diagnose staying clean.

### 2026-12-14 — Dry run against production

By owner direction ("run the purge dry-run against production"). Prod
worker `prod-ocr-worker@e7b1884`. Nothing was deleted.

- `deploy/prod-ocr purge --dry-run --json` EXIT=0 in 41 seconds: 996
  outcomes, all `planned`, 996 distinct documents, every one with a file
  path. No skip, no failure, no shared-file refusal.
- Summed counts: 996 job lines, 996 source rows, 996 request copies, 996
  source files, 0 image rows, 0 image files, 0 chunk text rows. Each
  document is therefore one job line, one upload and one request copy;
  none is chunked and none has an image row.
- Account size: the JSON was 424,836 bytes for 996 documents, about 427
  bytes each. This is the first measurement behind the 2 MB note: at that
  size the cap is near 4,900 documents. The JSON is the CLI's indented
  rendering, not the workflow payload itself, so the figure is approximate.
- Worker log: 996 new lines, all `ocr_purge_planned`, all parsing, all
  `dry_run: true`, 1,992 keys in total; no WARNING or ERROR line, and no
  intent, completion or delete-failed record.
- `list marked` total 996 before and after.

Not shown by a dry run: any stored-file delete on AWS S3 (the dry run
makes no S3 call, so it does not show the 1,992 files exist), any row
delete on production, and the real run's duration.

### 2026-12-14 — The marked documents' stored files exist on S3

By owner request. A read-only probe (one HEAD per key, the production
profile's credentials, default AWS endpoint, bucket
`201bdb3c-39fa-4d8d-b14c-1c0abe8c8a3a`) over the 1,992 keys named by the
production dry run's 996 `ocr_purge_planned` log records:

- 996 of 996 request copies present; 996 of 996 original uploads present;
  none missing, no other error, none zero bytes; about 862 MB in total.
- Control: a made-up key was reported `missing`, so the probe can tell
  absent from present.
- Bucket versioning: never enabled (`GetBucketVersioning`). A purged file
  is therefore gone at once, with no earlier version to recover. This
  settles the "bucket versioning unverified" item above.

Limits: the probe checks the keys the database implies, so it cannot see a
stored file that no row names; it checks existence and size, not content;
and it is a snapshot.

### 2026-12-14 — Production purge of the 996 marked documents

By owner direction ("run the real purge against production"), after the
owner had been told the bucket keeps no earlier versions. Prod worker
`prod-ocr-worker@e7b1884`.

**Before.** 0 running workflows; `list marked` total 996 of 3,071 job
lines; a second dry run planned the same 996 documents as the one whose
1,992 keys were checked on S3; `ocr diagnose` reported 0 findings.

**Purge.** `deploy/prod-ocr purge --yes --json` EXIT=0 in 81 seconds: 996
outcomes, all `purged`, 996 distinct documents; summed counts 996 job
lines, 996 source rows, 996 request copies, 996 source files, 0 image or
chunk rows. No skip, no failure, no refusal.

**After.**

- Worker log: 1,992 new lines — 996 `ocr_purge_intent` and 996
  `ocr_purge_completed`, each set covering 996 distinct documents with a
  file path on every record and 1,992 keys; no WARNING or ERROR line. The
  intent records' key set equals the set checked on S3 beforehand. The log
  had not rotated (one `ocr-worker.log`, no backup file).
- Bucket: the same read-only probe found 0 of the 1,992 keys present.
- Database, through the CLI: `list marked` total 0; `list all` total 3,071
  to 2,075; `ocr diagnose` 0 findings; a second `purge --yes` found 0
  marked documents; 0 running workflows.

**Not checked.** The source rows and text rows were not read directly;
their removal is inferred from the counts, the second purge finding
nothing, and diagnose staying clean. A stored file that no row named
cannot be seen by any of these checks. The Temporal run history was not
inspected.

**Durable record.** The only lasting map from a purged document id to its
file path and keys is the worker log's 1,992 lines, which the rotation
will eventually push out.

### 2026-12-14 — Owner ruling: log rotation stays at 5 backups

Owner, verbatim: "keep 5 backups". The question left open on 2026-12-13
(5 backups in the code, 6 in the owner's approval) is closed with no code
change. Recorded in the ruling brief,
[ocr-purge-marked-scope-brief-2026-12-13.md](../../docs/reviews/ocr-purge-marked-scope-brief-2026-12-13.md).

### 2026-12-14 — Correction: the purge records are in two log files

The handoff sweep found, and the planning session confirmed by counting,
that the notes above name the wrong file when they speak of rotation.

- `~/.local/state/forge/logs/ocr-worker.log` is the launchd log of the
  production ocr worker. It holds 996 intent and 996 completion records
  (production only). Nothing in the repo rotates it.
- `~/.local/state/ocr/ocr.log` is the Python file handler's log, shared by
  both lanes. It holds 997 of each (production plus the one dev document)
  and is the file the 10 MB, 5-backup rotation applies to; one backup
  (`ocr.log.1`) exists.

So "the worker log … which the rotation will eventually push out" is true
of `ocr.log` and not of the launchd log, whose retention is unbounded and
unmanaged instead. Both remain host-local files with no offsite copy.

### 2026-12-14 — The launchd log now rotates too

The correction note above says of `ocr-worker.log` that "Nothing in the
repo rotates it" and that its retention is unbounded. That was true when
written and is no longer: since `9f13833`
([launchd-worker-log-rotation.md](launchd-worker-log-rotation.md)) the
launchd log rolls over at 10 MB with 5 backups, like `ocr.log`. Both
copies of the purge records are therefore now bounded by rotation, and
neither has an offsite copy.
