# Brief: which rows `ocr purge` deletes for a marked document

**Asked:** 2026-12-13
**Status:** awaiting owner ruling
**Reopens:** the question closed on 2026-12-03 in
[ocr-cleanup-deletion-scope-brief-2026-12-02.md](ocr-cleanup-deletion-scope-brief-2026-12-02.md)

## The question

You asked for a purge command with a `--dry-run` flag that deletes marked rows
from the database. Which of the rows ocr keeps for a marked document does the
purge delete?

## What the things are

For every document, ocr keeps four kinds of database row and three kinds of
stored file. The stored files are in S3, not in the database.

1. **The text row.** The markdown that OCR produced. The mark is a flag on this
   row and nowhere else.
2. **The job line.** One row per submission. It is what `ocr list` prints.
3. **The image pointer rows.** One row per picture found on a page. Each holds
   the name of a stored image file.
4. **The PDF pointer row.** One row holding the name of the stored original
   upload.
5. **The stored files.** The original upload, the extracted images, and the
   request copy (the message sent to the OCR provider, which contains the whole
   upload). No row points at the request copy today.

Two facts about how these fit together decide the options.

- The stored files have random names. The only record of which stored file
  belongs to which document is the pointer rows (items 3 and 4).
- A listing decides whether a job line is marked by looking up the text row.
  If the text row is deleted and the job line stays, the job line shows up
  again in plain `ocr list` as an ordinary succeeded document.

## What was decided before

- On 2026-09-13 you directed that the original upload be kept after OCR and
  that the database keep its S3 name "so it can be retrieved later".
- On 2026-12-02 you directed a cleanup task for marked documents. Asked what it
  should delete, you answered: "we want to keep the document level metadata
  and link to S3".
- On 2026-12-02 you clarified: "Do not delete anything from S3."
- On 2026-12-03 you withdrew the cleanup task. Nothing was built. The mark
  became a flag only.
- On 2026-12-13 you asked for a purge command with `--dry-run`.

The 2026-12-03 withdrawal is reversed by today's request. The 2026-12-02 rule
about S3 has not been reversed. Nothing recorded says what problem the purge
solves; the marked documents are already hidden from plain `ocr list`.

## What changes under each answer

**Answer 1 — delete the text row and the job line; keep the pointer rows.**
The document disappears from every ocr listing and cannot be exported. Nothing
in S3 is touched. The pointer rows stay, so the database still records which
stored files belonged to the document. No command reads those leftover rows;
they exist so a later decision can find the files.

**Answer 2 — delete all four kinds of row; touch nothing in S3.**
The database holds nothing about the document. The stored upload and images
stay in S3 under random names, and nothing records what they belonged to.
Finding them later means comparing the whole bucket against the database.

**Answer 3 — delete all four kinds of row and the stored files.**
Nothing ocr holds for the document remains. This reverses the 2026-12-02 rule
about S3 and makes the 2026-09-13 keep-the-upload rule stop at the mark.

Under every answer: the text row and the job line go together, for the
listing reason above. The purge runs only when you run the command; there is
no schedule. `--dry-run` reports, per document, what would be deleted and
deletes nothing. Submitting a purged file again runs OCR afresh, which is
already true of a marked file. The orchestrator's batch log and the thirty-day
run history are untouched.

## Recommendation

Answer 1.

- It obeys both standing rules: nothing leaves S3, and the link to S3 is kept.
- It destroys the least. The text can be regenerated from the stored upload;
  under answer 2 the upload can no longer be found, and under answer 3 it is
  gone.
- It can be widened to answer 3 later with the pointer rows as the guide.
  Answer 2 cannot: it throws away the guide and keeps the files.

Answer 2 is the one to avoid. It keeps the S3 rule in letter while making the
kept files unreachable.

If the purpose is that the bytes be gone, the right answer is 3, and it needs
you to reverse the 2026-12-02 rule in so many words.

## What each choice costs

- **1** leaves pointer rows that no command lists. A later tidy-up of those
  rows is a second decision.
- **2** costs the ability to tie any stored file back to a document.
- **3** is irreversible for the upload unless the bucket keeps old versions,
  which has not been verified.

All three need the same build: one new workflow and its activities on the ocr
worker, one CLI command, and a production deploy. None needs a schema change.

## What this ruling forecloses

Answer 1 forecloses nothing. Answer 2 forecloses a clean answer 3. Answer 3
forecloses recovering a document marked by mistake. A reason to revisit
answer 1: the leftover pointer rows or the stored files become a cost you can
measure.

## A check you can run before ruling

Run `deploy/prod-ocr list marked --limit 5000 --json | jq '.total'`. The
number is how many documents the first production purge would act on.

## Evidence

- **Production state, derived 2026-12-13** (checkout `5e4dc3c`):
  `deploy/prod-ocr list marked --limit 5000 --json` exited 0 and returned
  `total` 996, 996 distinct document ids, all with status `succeeded`, none
  with a null `source_content_id`.
- **The mark lives on the text row.** `ocr_results.marked_for_removal` in
  `apps/ocr/src/ocr/store.py`; listings read it through
  `get_marked_document_ids` and `in_mark_scope`
  (`apps/ocr/src/ocr/activities.py`).
- **Stored-file names are random.** In three sampled production rows
  `source_s3_key` equals `source_content_id`, a UUID unrelated to
  `document_id`. Image keys are built from the image id
  (`blobs.build_key(image_id)`, `store.py`).
- **Nothing deletes by mark today.** `rg -n
  'delete_ocr_results|delete_file_content|delete_ocr_images_by_document'
  apps/ocr/src` (run 2026-12-13): the first is called for chunk rows after
  reassembly, the second from the submit workflow, the third has no caller.
- **Earlier rulings** are quoted verbatim in the 2026-12-02 brief's Ruling
  section and in `development-plans/tasks/ocr-marked-document-cleanup.md`.
- **No `dev-ocr` script exists.** `fd -t f ocr deploy scripts` returns
  `deploy/prod-ocr` and `scripts/prod-ocr-find.zsh`. The command would be an
  `ocr` CLI subcommand, which `deploy/prod-ocr` passes through unchanged and
  the dev lane reaches with `ocr --env dev`.
- **Not derived.** How many image pointer rows the 996 documents have (no
  workflow reports it; the dry run would). Whether the production bucket has
  versioning enabled. Whether any export or listing path fails on a pointer
  row whose text row is gone (to be probed before answer 1 is built). The
  session transcripts were not searched for a stated purpose for the purge.

## Ruling

### 2026-12-13 — owner's ruling: answer 3, the S3 rule reversed

Owner, verbatim: "3. I am consciously reversing the ban on deleting files from
S3. When the administrator asks to delete a document, we should delete
everything associated with that document: The metadata, any stored copies of
the original image file, and anything on S3 related to the selected file."

Settled by this:

- The purge deletes all four kinds of row and every stored file ocr holds for
  a marked document: the original upload, the extracted images and the request
  copy.
- The 2026-12-02 rule "Do not delete anything from S3" is reversed for a
  purged document. It is not reversed for anything else.
- The 2026-09-13 keep-the-upload rule now ends when a marked document is
  purged.

Not asked and not settled by this ruling, recorded as the builder's default
until ruled otherwise: the orchestrator's batch log line for the job (it
belongs to forge, holds ids and a status, and no document content) and the
workflow engine's thirty-day run history are left untouched, as the brief
stated under "What changes under each answer".

The status line at the top of this file is left as written; this section is
the ruling.

### 2026-12-13 — owner's further rulings

Owner, verbatim: "Remove the chunks when you remove the document. Do not
remove rows with no document ID. We should add a "diagnose" command that
looks for issues like rows without a document ID in the database and writes
a report. I approve the log rotation at 10MB with 6 backups."

Settled by this:

- A purge of a document also deletes the image rows, source rows and job
  lines filed under that document's chunk ids, and their stored files.
- A purge never deletes a row that has no document id.
- A diagnose command is to be built; it is its own task,
  `development-plans/tasks/ocr-diagnose-command.md`.

Not settled: the rotation the worker log has is 10 MB with 5 backups
(`sax_platform.logging`, `DEFAULT_BACKUP_COUNT`). The owner's sentence says
6. Whether that approves the existing setting or directs a change to 6 was
asked the same sitting; the setting is unchanged until answered.

## Ruling on the log rotation question (2026-12-14)

Question put to the owner: the worker log rotates at 10 MB with 5 backups;
the owner's 2026-12-13 approval said 6 — keep 5, or change to 6?

Owner, verbatim: "keep 5 backups"

Effect: no code change. The setting stays at 10 MB with 5 backups
(`DEFAULT_BACKUP_COUNT` in `libs/sax-platform/src/sax_platform/logging.py`
and in `src/forge/logging_config.py`). The purge records in the worker log
therefore remain bounded by that rotation.
