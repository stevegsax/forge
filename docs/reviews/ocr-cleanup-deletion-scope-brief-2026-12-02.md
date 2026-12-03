# Brief: what the OCR cleanup deletes for a marked document

**Date:** 2026-12-02
**For:** owner ruling
**Rules on:**
[development-plans/tasks/ocr-marked-document-cleanup.md](../../development-plans/tasks/ocr-marked-document-cleanup.md),
open question 1
**Status:** ruled 2026-12-03 — task withdrawn (see "Ruling")

## The question

When the cleanup task removes a document that was marked for removal, does it
delete everything ocr holds for that document — including the stored copy of
the original PDF — or only the text and images that OCR produced from it?

## What the things are

For each document it processes, ocr keeps five things.

1. **The extracted text.** One database row holding the markdown that OCR
   produced.
2. **The extracted images.** One database row and one stored file per picture
   found on a page.
3. **The original PDF.** One database row and one stored file: the upload
   exactly as it was submitted.
4. **The request copy.** A stored file holding the message that was sent to
   the OCR provider. That message contains the entire PDF. No database row
   points at it; its name is built from the job's id. Nothing ever deletes it.
5. **The job line.** One database row per submission. It is what `ocr list`
   prints: the file path, the document id and a status such as "succeeded".

Marking a document sets one flag on item 1 and changes nothing else. Unmarking
clears the flag. A cleanup task is the step that later deletes for real.

Two further records mention a document and are outside this question. The
orchestrator's own batch log has a line per job with ids and a status and no
document content; it belongs to forge, not ocr. The workflow engine keeps the
history of each run for thirty days.

## What was decided before

- On 2026-09-13 you directed that the original PDF be kept after OCR: "I want
  the PDF copy kept after OCR. I want the database to retain the S3 ID of the
  blob so it can be retrieved later." Before that date the PDF was deleted as
  soon as it had been sent to the provider.
- On 2026-09-13, in two follow-up rulings, you directed that every
  per-document status message name the stored PDF, the mark and unmark
  messages included.
- The mark command has said since it was written that "a periodic workflow
  deletes" a marked document. What that deletion covers was never written
  down. It happened by omission: the deleter was never built, so the question
  never came up.
- On 2026-12-02 you marked 996 documents and described it as marking "files
  for deletion", then directed: "build the cleanup task that deletes marked
  records."

Nothing recorded says whether the keep-the-PDF rule of 2026-09-13 has an
exception for documents you mark.

## What changes under each answer

**Answer A — delete everything ocr holds.** Items 1 to 5 all go. After a
cleanup the document is absent from every ocr listing, cannot be exported, and
no copy of its bytes remains in ocr's storage. Submitting the same file again
runs OCR from scratch. The keep-the-PDF rule gains an explicit exception: a
PDF is kept until you mark its document.

**Answer B — delete the content, keep the job line.** Items 1 to 4 go; item 5
stays. `ocr list` still shows that the file was once processed. The job line
would need a new status, for example "removed", because its current status
would otherwise go on saying "succeeded" for a document that can no longer be
exported. That is extra work in the listing and its status vocabulary.

**Answer C — delete only what OCR produced.** Items 1 and 2 go; the PDF, the
request copy and the job line stay. The keep-the-PDF rule stands without
exception, and a marked document can be re-run later from the stored PDF. The
bytes of every marked file stay in storage twice, indefinitely, and the job
line has the same misleading-status problem as in answer B.

Under every answer: the orchestrator's batch log line and the thirty-day run
history are untouched, and whatever the OCR provider keeps on its own servers
is untouched.

## Recommendation

Answer A.

- You described the act as marking files for deletion. A cleanup that leaves
  two full copies of each file in storage does not do what the word says.
- The request copy is invisible in every listing. Leaving it is the outcome
  most likely to be mistaken for a completed deletion.
- A job line with no document behind it reports a success that cannot be
  acted on. Removing it is simpler and more honest than inventing a status
  for it. The orchestrator's batch log still records that the job ran.
- The keep-the-PDF rule was made so a document could be checked and re-run
  later. Marking is the explicit statement that this document is not wanted
  later.

## What each choice costs

- **A** is irreversible for the PDF. If a document is marked by mistake and
  the cleanup runs before it is unmarked, the only copy ocr had is gone and
  the file must be found again at its source. How long a mark waits before
  the cleanup acts is the next question, asked separately.
- **B** costs a new status value and listing logic, on top of A's cost.
- **C** costs storage for every marked file, twice, with no end date, and
  leaves the misleading status in place.

## What this ruling forecloses

Ruling A or B fixes the delete order and the report the task produces; ruling
C makes the task small and leaves the PDF and request copies for a later
decision. Any answer can be widened later by a second cleanup pass. Only A and
B destroy something that cannot be rebuilt from what remains. A reason to
revisit: a need to prove later what a deleted document contained.

## A check you can run before ruling

Run `deploy/prod-ocr list marked --limit 5` and read one row's
`source_content_id` and `source_s3_key`: that is the stored PDF this ruling
either deletes (A, B) or keeps (C).

## Evidence

- **Items 1, 2, 3, 5** are the tables `ocr_results`, `ocr_images`,
  `ocr_file_content_blobs` and `ocr_job_status` in
  `apps/ocr/src/ocr/store.py`.
- **Item 4** is written by `execute_build_request_blob` in
  `apps/ocr/src/ocr/activities.py`, under the key `ocr-request-<request_id>`,
  with the file base64-encoded in the body. `rg -n 'blobs\.delete\('
  apps/ocr/src` (run 2026-12-02) returns two sites, both in `store.py`: the
  file-content delete and the image delete. Neither targets a request key.
- **No expiry.** `deploy/s3/lifecycle.json` holds two rules: abort incomplete
  multipart uploads after 7 days, expire noncurrent versions after 30. Neither
  removes a current object.
- **The 2026-09-13 directive and its two amendments** are quoted in
  `development-plans/tasks/ocr-retain-source-blob.md` (Problem; "Amendment";
  "Second amendment").
- **The mark sentence** is in `apps/ocr/src/ocr/cli.py` (`mark_cmd`) and
  `apps/ocr/src/ocr/workflow_mark_removal.py`. A search of
  `development-plans/tasks/ocr-*.md`, `development-plans/TASKS.md`,
  `docs/DECISIONS.md` and `docs/operations/USAGE.md` for the deleter's design
  (run 2026-12-02) found none. The session transcripts were not searched.
- **Production state.** `deploy/prod-ocr list marked --limit 5000` (run
  2026-12-02, checkout `53c750e`) returned 996 rows: all single-chunk, all
  with a non-null `source_content_id`, created 2026-12-01 to 2026-12-02.
- **The batch log carries no content.** The rows ocr writes are
  `PersistBatchSubmission(request_id, batch_id, workflow_id, provider)` and
  `PersistBatchOutcome(request_id, status, error_message)`
  (`apps/ocr/src/ocr/workflow_submit.py`, `workflow_store.py`).
- **Not verified.** Whether the production bucket has versioning enabled. If
  it does, a deleted file stays recoverable for 30 days under the lifecycle
  rule above; if it does not, deletion is immediate and final. What the OCR
  provider retains was not checked either.

## Ruling

### 2026-12-02 — owner's answer, not yet mapped to the five items

Owner, verbatim: "When removing marked documents, we want to keep the document
level metadata and link to S3, but remove the chunks and local backup copy of
the PDF."

This is none of A, B or C as written, and three of its terms do not have a
single referent in ocr's storage, so it is recorded here as received and
clarification was asked the same sitting:

- "the chunks" — ocr's per-chunk files are already deleted at submit, and none
  of the 996 marked documents was split (each is one PNG screenshot under
  `~/.local/share/page-turner/screenshots/`, derived from
  `deploy/prod-ocr list marked --limit 5000` on 2026-12-02).
- "local backup copy of the PDF" — ocr holds no local copy; both full copies
  of an upload (the original, item 3, and the request copy, item 4) are in S3.
- The answer does not say whether the extracted text and images (items 1 and
  2) are kept or removed.

No deletion behaviour is settled until the clarification is appended below.

### 2026-12-02 — owner's clarification: nothing is deleted from S3

Owner, verbatim: "I misread an earlier answer and thought there was a local
copy of the PDF in the database. If there is no local copy of the original
document in the database, then there is no issue. Do not delete anything from
S3." And: "I misread an earler answer and though the submitted image files
(PDF, PNG, etc) were stored in the database. If not, then there is no problem.
Please check and verify this."

Settled by this: **the cleanup deletes nothing from S3** — not the original
upload, not the request copy, not the extracted images. Options A and B as
written are therefore both rejected.

Verification asked for, done the same sitting by reading the schema and the
pipeline (the production database itself was not queried):

- No ocr table has a column that can hold file bytes. `rg -n -i
  'LargeBinary|BYTEA|sa\.BLOB|Binary\(' apps/ocr/src` matches one line, a
  comment in the baseline migration saying blob rows "carry `s3_key` (no
  inline `data`)". The four migrations create only string, integer, datetime
  and text columns; the two text columns are the extracted markdown
  (`ocr_results.text`) and `ocr_job_status.error_message`.
- Production is on that schema: the ocr worker logged "OCR schema verified at
  004" at its 2026-12-02 restart, and 004 is the head of the chain.
- No workflow or activity input or result model carries file bytes (`rg -n
  ': bytes\b|image_base64|raw_response_json'` over `models.py` and the
  workflow modules matches nothing), so the workflow engine's own database
  holds ids and keys, not file content.

Still open after this clarification: with S3 untouched and no file bytes in
the database, the only things left that a cleanup could delete are database
rows — the extracted text, the image index rows, the job line. The owner's
first answer says document-level metadata is kept. Whether any of these is to
be deleted, or whether the cleanup task is still wanted at all, was asked the
same sitting.

### 2026-12-03 — owner's ruling: the cleanup task is withdrawn

Owner, verbatim: "withdraw the cleanup task and fix the mark help text."

Final disposition of this question: no cleanup is built, so nothing ocr holds
for a marked document is deleted — not in S3 and not in the database. The
task file records the withdrawal and the help-text correction
(`development-plans/tasks/ocr-marked-document-cleanup.md`, Development Note of
2026-12-03).
