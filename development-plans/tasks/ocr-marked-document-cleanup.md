# OCR deletes the documents marked for removal

**Status:** WITHDRAWN 2026-12-03 by owner ruling — nothing was built (see
the 2026-12-03 Development Note). Originally: NOT STARTED — blocked on three
owner rulings (see "Open questions")
**Phase:** none — owner directive, outside the migration queue
**Repos:** forge (`apps/ocr`); a schema-change request to sax-datastores only
if question 2 is ruled toward a waiting period
**Depends on:** nothing landed. Adds one workflow, one Schedule and new
activities to the ocr worker, so it serializes against any other in-flight
ocr worker change
**Last updated:** 2026-12-02

## Problem

`ocr mark <document_id>` sets `ocr_results.marked_for_removal` and its help
text promises that "a periodic workflow deletes it"
(`apps/ocr/src/ocr/cli.py`, `mark_cmd`; the same sentence is in
`apps/ocr/src/ocr/workflow_mark_removal.py`). No such workflow exists. The
flag has three writers and readers in total: the mark and unmark store
functions, the two duplicate-detection lookups at submit
(`find_ocr_result_by_file_path`, `find_ocr_result_by_hash`), and — since
`53c750e` — the `ocr list marked` filter. Nothing deletes a marked row or any
object belonging to it, and the only Schedule the worker installs is
`ocr-batch-tracker`.

Grounding data, derived 2026-12-02 against production (`forge-prod`
namespace, checkout `53c750e`): 996 documents are marked, by 996 completed
`OcrMarkForRemovalWorkflow` runs with no unmark run; `ocr list marked` returns
all 996, each a single-chunk document with status `succeeded` and a retained
source blob.

Owner directive, 2026-12-02: "build the cleanup task that deletes marked
records."

## Background and Detailed Explanation

ocr keeps several things for every document it processes. The extracted text
is one row in `ocr_results`. Each picture found on a page is a row in
`ocr_images` plus an object in S3. Since the 2026-09-13 retention change the
original upload is kept too, as a row in `ocr_file_content_blobs` plus an S3
object — that change was made so the source PDF could always be retrieved
later. A fourth copy of the document's bytes exists that no table points at:
the *request blob*, the JSON body sent to the OCR provider, which contains the
whole file base64-encoded and is written to S3 under a key derived from the
job's request id. Finally there is one `ocr_job_status` row per submitted
batch, which is what `ocr list` prints.

Marking is a soft delete: it flips one boolean on the `ocr_results` row and
touches nothing else. Its only effect today is that submitting the same file
again runs OCR afresh instead of matching the old result. The design always
intended a second, separate step that performs the real deletion later, so
that a mark made by mistake can be undone with `ocr unmark` before anything is
lost. That second step is what this task builds.

Three things make it more than a loop over a table. First, deletion is spread
over a database and an object store that share no transaction, so the order
of operations decides what a crash leaves behind: deleting the rows first
strands S3 objects nothing points at any more, while deleting the objects
first leaves rows whose bytes are gone but which a retry can still find. The
existing delete helpers (`delete_file_content`, `delete_ocr_images_by_document`)
delete rows first; the cleanup must not inherit that order. Second, the
operation is irreversible and runs unattended, so what it reports — per
document, what was deleted and what was not — is the only account anyone will
have of it. Third, it changes what "marked" means for an operator: today a
mark costs nothing and can sit for months; once a deleter runs on a schedule,
a mark is a deletion with a delay, and how long that delay is becomes a
property someone has to be able to rely on.

The request blob is the buried item. An operator who marks a document and
later sees it gone from every listing would reasonably believe its bytes are
gone. Unless the cleanup removes the request blob as well, a complete copy of
the file stays in the bucket indefinitely — no lifecycle rule expires current
objects (`deploy/s3/lifecycle.json`).

## Design

Settled by the existing architecture, not open:

- A Temporal Schedule on `ocr-task-queue` drives a short, stateless workflow,
  installed and reconciled at worker startup by the existing
  `_ensure_schedule`, on the pattern of `ocr-batch-tracker` (Architecture
  Principle 8: application writes route through workflows and activities).
- The workflow lists the documents due for deletion, then deletes them one
  activity call per document, so one document's failure cannot abort the rest
  and a retry redoes at most one document.
- Per document the delete is idempotent and ordered objects-first: S3 objects,
  then the rows that point at them, with the `ocr_results` row — the row that
  carries the mark — deleted last, so an interrupted delete is found again by
  the next run.
- The outcome of each document is a typed value (deleted with counts, or
  failed with a reason from a closed enum), and the run returns the full
  account: every due document is accounted for.
- forge's `batch_jobs` ledger rows are not touched. They belong to forge, ocr
  reads them read-only, and the rows written for ocr jobs carry ids and status
  only — no document content.

### Open questions

Each is a file, asked one at a time; the ruling is appended to that file and
summarized here.

1. **What a deletion removes** —
   [docs/reviews/ocr-cleanup-deletion-scope-brief-2026-12-02.md](../../docs/reviews/ocr-cleanup-deletion-scope-brief-2026-12-02.md).
   Not yet ruled.
2. **Whether a mark must age before it is acted on** (no column records when a
   document was marked, so a waiting period needs a schema-change request).
   Brief not yet written; asked after question 1.
3. **How often it runs, and how the first production run over the 996
   already-marked documents is released.** Brief not yet written; asked after
   question 2.

Disposition, 2026-12-03 (the items above are left as written):

- Question 1 — closed by the owner's rulings appended to its brief: nothing is
  deleted from S3, and the task is withdrawn.
- Question 2 — obsolete: no deleter exists for a mark to wait on. Never asked.
- Question 3 — obsolete for the same reason. Never asked.

## Scope

Pending the rulings above. Expected surface: `apps/ocr/src/ocr/` — `models.py`,
`store.py`, `activities.py`, a new workflow module, `worker.py`; the `mark`
help text; `docs/operations/USAGE.md`.

## Acceptance Criteria

Pending the rulings above; written before the Plan.

## References

- `apps/ocr/src/ocr/workflow_mark_removal.py` — the mark/unmark workflows and
  the unfulfilled "periodic workflow" sentence
- `apps/ocr/src/ocr/worker.py` — `_ensure_schedule`, the tracker Schedule
- `apps/ocr/src/ocr/workflow_tracker.py` — the stateless scheduled-run pattern
- `apps/ocr/src/ocr/store.py` — the tables and the existing delete helpers
- `apps/ocr/src/ocr/activities.py` — `execute_build_request_blob` (the request
  blob's key), `source_lookup_ids` (the chunk-to-parent rule)
- [ocr-retain-source-blob.md](ocr-retain-source-blob.md) — the 2026-09-13
  retention directive this task is the counterpart of
- `deploy/s3/lifecycle.json` — no rule expires current objects

## Plan

To be written after the rulings.

## Sub-tasks

To be written after the rulings.

## Development Notes

### 2026-12-02 — Task opened

Opened by owner directive after `ocr list marked` (`53c750e`) made the 996
marked production documents visible. Production state above was derived with
`temporal workflow count` over `OcrMarkForRemovalWorkflow` and
`OcrClearRemovalMarkWorkflow` in `forge-prod`, `temporal schedule list`, and
`deploy/prod-ocr list marked --limit 5000`. Not verified: whether the
production bucket has versioning enabled (the lifecycle file's
noncurrent-version rule suggests it was intended, which would make an S3
delete recoverable for 30 days); what the OCR provider retains on its side.

### 2026-12-03 — Withdrawn by owner ruling

The owner's concern behind the directive was that a copy of each submitted
file sat in the database. Reading the schema and the pipeline showed none
does: every copy of a file's bytes is in S3 and the database holds pointer
rows (evidence in the brief's Ruling section). The owner then ruled "Do not
delete anything from S3" and, the same sitting, "withdraw the cleanup task and
fix the mark help text."

What was done: the three places that promised a deletion now say the mark is a
flag only — the `ocr mark` help text (`apps/ocr/src/ocr/cli.py`), the module
docstring of `apps/ocr/src/ocr/workflow_mark_removal.py`, and the comment in
`apps/ocr/scripts/nushell/ocr.nu`. No workflow, Schedule, activity or schema
change was made.

What remains true and is not addressed by this task: the 996 production
documents stay marked (`ocr unmark` clears one at a time); the request copy
of every submitted file stays in S3 with no row pointing at it and no expiry
rule; and `marked_for_removal` now has no deleting consumer, so its only
effects are the `ocr list marked` filter and the duplicate check at submit.

### 2026-12-13 — Superseded in part by a new owner request

The owner asked for an on-demand purge command and ruled its scope the same
day, consciously reversing the "Do not delete anything from S3" rule for a
purged document. That work is a new task,
[ocr-purge-marked-documents.md](ocr-purge-marked-documents.md); this file's
status and its withdrawn schedule-driven design are left as written.
