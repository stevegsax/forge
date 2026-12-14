# OCR diagnose: report rows that do not belong to a findable document

**Status:** IMPLEMENTED 2026-12-14 — gates green; close-out owed (see the last Development Note)
**Phase:** none — owner directive, outside the migration queue
**Repos:** forge (`apps/ocr`, `docs/operations/USAGE.md`, `deploy/prod-ocr` usage text)
**Depends on:** [ocr-purge-marked-documents.md](ocr-purge-marked-documents.md)
(same files; built on top of it)
**Last updated:** 2026-12-14

## Problem

`ocr purge` finds what a document holds through the document id on each row.
A row with no document id, or with the id of a document that no longer
exists, is invisible to it, and nothing else reports such rows. Owner
directive, 2026-12-13, verbatim: "Do not remove rows with no document ID. We
should add a "diagnose" command that looks for issues like rows without a
document ID in the database and writes a report."

## Background and Detailed Explanation

Every ocr row is supposed to lead back to one document: the text row is the
document, and the job lines, image rows and source rows carry its id (or the
id of one of its chunks, `<id>__chunk_N`). The pipeline can leave rows that
break this. A chunk upload row is written with no document id by design and
is deleted as soon as its batch is submitted; if that delete fails the row
and its stored file stay, named by nothing. A crash between two steps can
leave an image row or a succeeded job line whose document has no text row,
or chunk text rows that reassembly should have removed.

The purge deliberately leaves all of these alone: the owner ruled that a row
with no document id is never removed by it. The diagnose command is the other
half of that ruling. It reads the four tables, classifies what it finds
against a fixed list of checks, and writes a report. It changes nothing: no
row, no stored file. What to do about a finding is a separate decision.

Two limits follow from what ocr can see. The command reads the database
only, so a stored file that no row names at all (a request copy whose job
line was never written) is not found; that needs a listing of the bucket,
which ocr's blob client does not offer. And a finding is a snapshot: a job
that is mid-flight while the command runs can look like a leftover for a
moment, so the report says when it was taken and a finding is confirmed by
running the command again.

## Design

- **Routing (Architecture Principle 8).** `ocr diagnose` starts a workflow on
  `ocr-task-queue`; one read-only activity does the reads in one transaction.
- **Checks — a closed enum, one prose renderer:**
    1. A source row (`ocr_file_content_blobs`) with no document id.
    2. An image row (`ocr_images`) with an empty document id.
    3. An image row or a source row whose document — after the chunk rule —
       has no text row.
    4. A job line with status `succeeded` whose document — after the chunk
       rule — has no text row.
    5. A chunk text row (`<id>__chunk_N` in `ocr_results`) whose parent text
       row exists.
    6. A stored-file key named by rows of more than one document, or by a
       row with a document id and a row without one.
- **Report.** Per check: the total number of rows found and the first rows
  (a fixed cap per check, so the report stays far below the workflow
  engine's 2 MB result limit), each with its table, row id, document id and
  stored-file key. Plus the time the snapshot was taken and the list of
  things not checked.
- **Read-only.** No delete, update or insert; no stored-file call of any kind.
- **CLI.** `ocr diagnose [--json] [--output PATH]`. Human summary by default,
  the full report behind `--json`; `--output` also writes the report to a
  file (path made absolute client-side). Exit status 0 with no finding, a
  distinct non-zero code when there is any finding, the infrastructure code
  when the workflow could not run.
- **Outcomes typed (ADR-0016);** the core is pure and does not log.

## Acceptance Criteria

- [x] D1. On a store with none of the six conditions, the report has zero
  findings and the command exits zero.
- [x] D2. Each of the six checks reports a row seeded to break it, with the
  right check, table, row id, document id and key, and reports nothing for
  the healthy neighbours seeded beside it (including a chunk row of an
  existing document, a failed or in-progress job line with no text row, and
  two rows of one document sharing a key).
- [x] D3. The command changes nothing: no row is written and the blob client
  is never called.
- [x] D4. A check with more rows than the cap reports the true total and
  exactly the cap's worth of rows.
- [x] D5. The CLI exits zero with no finding, with the findings code when
  there is one, and with the infrastructure code when the workflow cannot
  start; `--json` prints the report; `--output` writes the same report to
  the named file.
- [x] D6. The worker registers the workflow and the activity.
- [x] D7. `make gates` exits zero.

## References

- `apps/ocr/src/ocr/store.py`, `activities.py` (`source_lookup_ids`, the
  purge's `belongs_to_document`), `cli.py`, `worker.py`
- [ocr-purge-marked-documents.md](ocr-purge-marked-documents.md)

## Plan

Same three separated roles as the purge task: the code writer implements,
a different agent authors the tests from D1 to D6, the planning session runs
the gates and falsifies.

## Sub-tasks

- [x] ST1. Models, store reads, activity, workflow, worker registration, CLI,
  help and `USAGE.md`
- [x] ST2. Tests authored from the acceptance criteria by the test author
- [x] ST3. Gates, falsification, results recorded below

## Development Notes

### 2026-12-13 — Task opened

Opened by owner directive. The owner named one issue ("rows without a
document ID") and said "issues like" it; checks 3 to 6, the report's shape,
the cap, `--output` and the exit codes are the planning session's reading,
not owner rulings. Not in scope and stated in the report: stored files no
row names, and rows whose stored file is missing.

### 2026-12-13 — Code writer's hand-back

The code writer's own report: `OcrDiagnoseWorkflow`, one read-only activity
`diagnose_ocr_store`, the six checks as `OcrDiagnoseCheck`, a cap constant
`DIAGNOSE_ROWS_PER_CHECK = 100`, and `ocr diagnose [--json] [--output PATH]`
with `EXIT_DIAGNOSE_FINDINGS = 1`. Its checks: ocr pytest exit 0 (957
passed), ruff, mypy (20 files), lint-imports and markdownlint exit 0. One
registry edit to an existing test (`test_activity_declarations.py`, expected
count 19 to 20).

Its readings, accepted by the planning session:

- **"Succeeded" is the stored status `stored`.** The job-line column holds
  `stored`, `failed`, `submitted` or `processing`; "succeeded" is the display
  name derived from `stored` alone. Check 4 tests `stored`.
- **Check 6** assigns each row to its document after the chunk rule. Two
  no-document-id rows sharing a key are reported by checks 1 or 2, not 6.
- **One row can appear under two checks**; totals are per check.
- **Checks 1 and 2 treat NULL and empty alike**, and such rows are left out
  of check 3.
- Rows are ordered by table name, then primary key.

Not checked by it: Postgres (including whether the read-only repeatable-read
snapshot takes effect), a real worker or CLI run, the `--output` failure
path, and memory and time on a production-sized store — the snapshot reads
the id columns of every row of four tables inside a 30-second activity
timeout. The nushell wrapper was not run (the module does not load, a
pre-existing fault).

### 2026-12-14 — Tests, gates and falsification

**Test author** (a different agent from the code writer, on the session
model): `apps/ocr/tests/test_diagnose.py` (33 tests, one `postgres`-marked)
and `test_cli_diagnose.py` (24). It reported nothing red. Points it left
unpinned because this file is silent: the row id of a check-5 row; whether
any check should report a chunk text row whose parent is absent (it pins
only that check 5 does not); an image or source row filed under a chunk id
whose parent is absent.

**Gates, run by the planning session**: recorded in the purge task file's
note of the same date — `make gates` EXIT=0 with ocr at 1013 passed and
96.53%; the `postgres`-marked ocr suite EXIT=0 with 3 passed, one of them
the diagnose test, which asks Postgres itself whether the transaction is
read-only.

**Falsification, run by the planning session** after the gates; whole ocr
suite against each break, files restored, checksums re-verified:

| Break | Pins | Red tests |
| --- | --- | --- |
| Check 1 never reports | D2 | 11 |
| Check 2 never reports | D2 | 6 |
| Check 3 ignores the chunk rule | D2 | 19 |
| Check 4 reports job lines of any status | D2 | 19 |
| Check 5 reports a chunk row with no parent | D2 | 1 |
| Check 6 treats an own chunk row as another document | D2 | 19 |
| Total capped along with the rows | D4 | 4 |
| Cap not applied to the rows | D4 | 4 |
| Diagnose writes to the database | D3 | 2 |
| CLI exits 0 despite findings | D5 | 5 |
| Rows not ordered by table then key | D4 | 21 |

**Separation achieved:** different agents on different models of one
vendor, no calibration probe, the planning session as runner — ADR-0017's
floor.

**Not verified, and not falsified:** a real worker or CLI run; time and
memory on a production-sized store within the 30-second activity timeout; a
consistent snapshot under concurrent writes; `--json`, `--output` and the
infrastructure exit code (pass, not watched failing); D1 and D6 (pass, not
watched failing); the nushell wrapper.

**Close-out still owed:** the Background section's as-shipped revisit and
the handoff sweep.
