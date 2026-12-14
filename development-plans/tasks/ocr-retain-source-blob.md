# OCR retains the source blob and records which document it belongs to

**Status:** IN PROGRESS
**Phase:** none — owner directive, outside the migration queue
**Repos:** forge (`apps/ocr`), plus one schema-change request to sax-datastores
**Depends on:** nothing. Touches `OcrSubmitWorkflow` and one activity input
shape, so it serializes against any other in-flight ocr workflow change; no
task in the queue currently holds that ground
**Last updated:** 2026-09-13

## Problem

The uploaded document does not survive OCR. `execute_read_and_store_file`
stores the raw bytes as an `ocr_file_content_blobs` row plus an S3 object, and
two later steps delete it: `execute_split_file_into_chunks` deletes the
original after writing per-chunk blobs, and `OcrSubmitWorkflow` deletes every
chunk blob (which for an unsplit document *is* the original) once its batch is
submitted. Nothing else keeps a copy, and no row records which document a blob
belonged to — `ocr_file_content_blobs` has `id`, `s3_key`, `mime_type`,
`file_size_bytes`, `created_at` and no document column. After a successful run
the store holds the extracted markdown and images and no trace of the PDF.

The deletion carries a false justification in the code: the submit workflow's
comment says the blob is "reaped by bucket TTL". `deploy/s3/lifecycle.json`
has no current-object expiration rule — it aborts incomplete multipart uploads
after 7 days and expires noncurrent versions after 30 — so nothing would have
reaped anything; the eager delete is the only reaper.

Owner directive, 2026-09-13: "I want the PDF copy kept after OCR. I want the
database to retain the S3 ID of the blob so it can be retrieved later."

## Background and Detailed Explanation

When a document is submitted for OCR, ocr first reads the file off disk and
puts the bytes in S3, recording a row that says where they went. That row is
called a *file content blob*: an id, the S3 key, the MIME type, the size. If
the file is a large PDF, ocr then cuts it into chunks of a few pages each and
stores every chunk as its own blob, because the OCR provider has per-request
page and size limits. Each chunk is submitted as its own batch job to Mistral,
and the results are stitched back together into one document at the end.

Until now every one of those blobs was temporary. The chunks were deleted as
soon as their batch was submitted, and the original was deleted as soon as it
had been cut up — for a document too small to need cutting, the "chunk" and
the original were the same row, so the single blob was deleted at submit. The
reasoning was that the bytes the provider needs are already in the request blob
sent to Mistral, so keeping a second copy is waste. What that reasoning misses
is that the extracted text is not the document. Anyone who later wants to check
a number against the page it came from, re-run OCR with a better model, or
answer "what did we actually receive" has to find the file again on whatever
machine it was uploaded from. That is the cost this task removes.

The fix has two halves. The first is remembering: a new `document_id` column on
`ocr_file_content_blobs` records which document an upload belongs to, written
at the moment the file is first read. Without it a retained blob would be an
anonymous object in a bucket — the S3 key alone tells no one which document it
is. The second is keeping: the split step no longer deletes the original, and
the submit workflow deletes a chunk blob only when that chunk is genuinely a
chunk and not the original itself. Chunks stay disposable; they are derived
bytes that can be recut from the original at any time.

Retrieval rides on the existing export path rather than a new command, because
Architecture Principle 8 requires application reads to go through Temporal
rather than a direct database connection from the CLI. `ocr export <document>`
already starts a workflow whose one activity reads the store and writes the
markdown and images to a directory; that activity now also looks up the
document's retained blob, writes the bytes beside the markdown as
`source.pdf` (or whatever extension the MIME type names), and reports the
content id, the S3 key, and the written path in its result. A document OCR'd
before this change has no blob row to find, so it exports exactly as it did
before with those three fields null.

Two details are worth flagging for whoever reads this later. First, the schema
change cannot be applied by forge: since the 2026-08-02 agreement with the
sax-datastores operator, no forge process runs DDL against a shared database.
The column and its index are authored as Alembic revisions, generated into a
change request, and applied by the operator, and the code that reads the column
deploys only after that apply — a worker whose chain is ahead of the database
refuses to start. Second, the index on `document_id` is deliberately its own
revision. `CREATE INDEX CONCURRENTLY` cannot run inside a transaction, so the
process requires it to be a phase containing nothing else, which in this
tooling means a revision of its own.

## Design

Decisions taken, each with its reason:

1. **`document_id` is nullable with no backfill.** Rows written before this
   change describe blobs that were already deleted, so there is nothing to
   point them at. Nullable also makes the column purely additive, which is what
   lets currently-deployed code keep running against the changed schema
   (expand/contract).
2. **Chunk blobs are written with `document_id` NULL, not with their chunk
   document id (`<doc>__chunk_N`).** Chunks are still deleted the moment their
   batch is submitted, so a link written on one would be dangling within
   seconds. The retained artifact of record is the whole uploaded file, and it
   carries the parent document id.
3. **A chunk document id falls back to its parent when looking up a source.**
   `source_lookup_ids` tries the id as given, then — if it matches
   `<parent>__chunk_<n>` — the parent. Exporting a chunk therefore writes the
   whole original file, not the chunk's own bytes, because the chunk's bytes no
   longer exist. This is the only source that survives, and the alternative
   (reporting nothing for a chunk id) hides a file that is genuinely there.
4. **Two Alembic revisions, not one.** `003` adds the column; `004` builds
   `ix_ocr_file_content_blobs_document_id` concurrently. PROCESS.md requires a
   concurrent index to be a phase containing nothing else, built
   `IF NOT EXISTS` so a non-transactional phase is resumable, and `make
   db-change` maps one revision to one phase.
5. **The index is justified, not reflexive.** `ocr_file_content_blobs` used to
   hold only transient rows; it now grows one retained row per document
   forever, and every `ocr export` reads it by equality on `document_id`.
6. **`read_and_store_file_content` takes a pydantic input model.** It took a
   bare `file_path` string and now needs the document id as well. The activity
   *name* is unchanged, so the workflow's command sequence is unchanged, but
   the argument payload shape is not: see the deploy note below.

## Scope

| File | Change |
| --- | --- |
| `apps/ocr/src/ocr/models.py` | `OcrReadStoreInput`, `SourceBlobRef`, three `source_*` fields on `OcrExportResult` |
| `apps/ocr/src/ocr/store.py` | `FileContentBlob.document_id`; `save_file_content(document_id=...)`; `get_source_blob_for_document` |
| `apps/ocr/src/ocr/activities.py` | read-and-store writes the link; split keeps the original; export writes and reports the source; `source_lookup_ids` / `find_source_blob` |
| `apps/ocr/src/ocr/workflow_submit.py` | passes `OcrReadStoreInput`; deletes a chunk blob only when it is not the original; the false TTL comment replaced with the truth |
| `apps/ocr/src/ocr/alembic/versions/003_file_content_blobs_document_id.py` | new — the column |
| `apps/ocr/src/ocr/alembic/versions/004_file_content_blobs_document_id_index.py` | new — the concurrent index |
| `datastore-changes/0002-file-content-blobs-document-id/` | generated change request (two phases, Squawk clean) |

Out of scope: ~~`ocr list` output is unchanged~~ (superseded 2026-09-13 by the
follow-up amendment below — `ocr list` now carries the source fields); no new
CLI command; no S3 lifecycle rule (retention is now deliberate, so an expiry
rule would undo it).

### Amendment, 2026-09-13 — status messages carry the blob id

Owner directive, after the above landed uncommitted: "There are several
utilities with status messages. They should include the blob ID of the pdf."
Scope added:

| File | Change |
| --- | --- |
| `apps/ocr/src/ocr/models.py` | `OcrJobEntry.source_content_id` / `.source_s3_key` |
| `apps/ocr/src/ocr/store.py` | `get_source_blobs_for_documents` (batched read); `get_source_blob_for_document` becomes that function at one id |
| `apps/ocr/src/ocr/activities.py` | `source_candidate_ids` + `resolve_source_blob` (pure); `execute_list_ocr_jobs` attaches the source fields; `find_source_blob` rebuilt on the batched read |

`ocr submit` and `ocr tracker-status` are unchanged — reasons in the
Development Notes. `ocr export` already reports the source and needs nothing.
The CLI needs no edit: `_echo` serializes the whole result model, so the two
new fields print themselves.

### Second amendment, 2026-09-13 — `ocr mark` and `ocr unmark` too

The first amendment left `ocr mark` / `ocr unmark` alone and recorded that as an
open question for the owner (Development Notes, "`ocr mark` / `ocr unmark` were
not touched"). The owner ruled the same day: every per-document status message
includes the source PDF's blob id, those two included. Scope added:

| File | Change |
| --- | --- |
| `apps/ocr/src/ocr/models.py` | `OcrMarkResult.source_content_id` / `.source_s3_key` |
| `apps/ocr/src/ocr/activities.py` | `build_mark_result` (pure); both mark activities resolve through the existing `find_source_blob` |

No schema change, no workflow change, no CLI change. `OcrMarkForRemovalWorkflow`
and `OcrClearRemovalMarkWorkflow` return the activity's result unaltered, and
`_echo` serializes the whole model, so the two new fields reach the terminal on
their own.

## Acceptance Criteria

- [x] `ocr_file_content_blobs` has a nullable `document_id` column and an index
      on it, authored as Alembic revisions `003` and `004` on the ocr chain
- [x] The activity that reads the uploaded file records the document id on the
      blob row
- [x] Splitting a large PDF no longer deletes the original blob
- [x] The submit workflow deletes a chunk blob only when it is not the original
- [x] The submit workflow's comment states the real reason a chunk is deleted
- [x] `ocr.store.get_source_blob_for_document` returns the retained blob for a
      document, or None
- [x] `ocr export` writes the retained bytes as `source<ext>` and reports
      `source_content_id` / `source_s3_key` / `source_path`; all three are null
      when no retained blob exists
- [x] Retrieval goes through the existing export workflow and activity — no
      direct database access from the CLI (Architecture Principle 8)
- [x] Tests authored from the requirements by a different model than the code's
      author, with each behavior change reverted once to confirm the test goes
      red
- [x] The change request is committed and submitted to sax-datastores, applied
      by the operator, and only then does the code deploy

Added by the 2026-09-13 amendment:

- [x] Every `ocr list` row carries `source_content_id` and `source_s3_key` from
      the retained blob linked to that row's document, with the parent fallback
      applied for a `<doc>__chunk_N` row, and both null when no blob row exists
- [x] The listing resolves its whole page with one keyed blob query, never one
      lookup per row
- [x] The parent-fallback rule exists in exactly one place
      (`source_lookup_ids`), reused by both the listing and the export path
- [x] The `ocr list` CLI JSON shows both fields, null included
- [x] `ocr submit` and `ocr tracker-status` are unchanged, each for a recorded
      reason

Added by the second 2026-09-13 amendment:

- [x] `ocr mark` and `ocr unmark` results carry `source_content_id` and
      `source_s3_key` for the document's retained blob, with the parent
      fallback applied for a `<doc>__chunk_N` id, and both null when no blob
      row exists
- [x] The lookup runs inside the activity, never in the CLI (Architecture
      Principle 8), and reuses `find_source_blob` rather than adding a second
      resolver
- [x] The source fields are reported independently of `found`: a document with
      a retained blob and no `ocr_results` row reports `found` false with both
      fields set
- [x] The `ocr mark` / `ocr unmark` CLI JSON shows both fields, null included
- [x] The change request's index justification names the batched `IN (…)` read
      the listing issues, not only the single-id equality read

## Deploy order (binding)

1. Commit the code and the change request together; the commit **is** the
   request (PROCESS.md step 4).
2. Open a sax-datastores issue titled `change: forge 0002
   file-content-blobs-document-id`, pinning the full commit SHA. The
   product token is `forge`, not `ocr`: the ocr chain lives in forge's
   database and the request generator's `ChainSpec` names the product
   accordingly (`apps/ocr/src/ocr/cli.py`), so the generated request.md
   header says `forge` and the issue title must match it.
3. Wait for the operator to apply both phases to `forge_prod`. Dev and test are
   self-service in the meantime (`ocr migrate`, `--env dev`).
4. Only then `make prod-deploy REF=<sha>`. Verify-only startup fails closed on
   the wrong order: a worker whose chain head is `004` against a database still
   at `002` refuses to start ("schema behind").
5. **Run the pre-deploy in-flight workflow check** (DEPLOYMENT.md). This
   change-set alters workflow code (`workflow_submit.py`) and one activity's
   input payload shape, and a worker restart replays every running workflow's
   history on the new code. An `OcrSubmitWorkflow` can run for up to the
   batch-wait ceiling (25h plus margin), so an in-flight document is a real
   possibility rather than a theoretical one. The activity *name* is unchanged
   and `read_and_store_file_content` runs once at the very start of the
   workflow, so an in-flight execution has already passed it and replays from
   recorded history; the hazard to check for is a submit workflow that has not
   yet reached that first activity. ocr has no committed replay histories
   (there is no `apps/ocr/tests/replay`), so nothing pins this mechanically —
   the check is the in-flight query, not a test.

## References

- Owner directive, 2026-09-13 (this task's origin)
- [PROCESS.md § Schema Changes](../PROCESS.md) — the operator-request duties
- `datastore-changes/0001-interactions-created-at-index/` — the worked example
- [Architecture Principle 8](../../CLAUDE.md) — application access through Temporal
- `deploy/s3/lifecycle.json` — the evidence that no TTL reaps these objects

## Plan

1. Schema: `003` (column) and `004` (concurrent index) on the ocr chain; mirror
   the column on `FileContentBlob`.
2. Write side: `save_file_content(document_id=...)`; the read-and-store
   activity takes `OcrReadStoreInput` and passes the document id through.
3. Stop deleting: remove the split step's delete; gate the workflow's delete on
   `chunk.content_id != split_result.original_content_id`; fix the comment.
4. Read side: `get_source_blob_for_document` in the store; `source_lookup_ids`
   and `find_source_blob` in activities; export writes `source<ext>` and
   reports the three fields.
5. Tests authored by a different model from the requirements; red-then-green
   evidence per behavior change.
6. Gates, then `make db-change CHAIN=ocr FROM=002 TO=004`, then fill the
   request's prose sections.

## Sub-tasks

- [x] Alembic `003` + `004`, `FileContentBlob.document_id`
- [x] `save_file_content(document_id=...)` and `get_source_blob_for_document`
- [x] `OcrReadStoreInput`, `SourceBlobRef`, `OcrExportResult` source fields
- [x] Read-and-store writes the link
- [x] Split keeps the original; workflow skips the original; comment corrected
- [x] Export writes and reports the source
- [x] Tests (delegated, requirements-derived) and red-then-green evidence
- [x] Gates: ocr pytest (default and `-m postgres`), ruff, mypy, lint-sql,
      lint-imports
- [x] Change request generated and prose filled
- [x] Owner: commit, submit the issue, wait for apply, deploy — done 2026-09-14: `f78a59b` committed, #28 filed and closed (applied), `7e8b143` deployed

Added by the 2026-09-13 amendment:

- [x] `OcrJobEntry` gains the two source fields
- [x] `get_source_blobs_for_documents` (batched); `get_source_blob_for_document`
      reimplemented on it so one determinism rule serves both
- [x] `source_candidate_ids` + `resolve_source_blob` (pure); `find_source_blob`
      rebuilt on them
- [x] `execute_list_ocr_jobs` attaches the fields after filter and limit
- [x] Tests (delegated, requirements-derived) and red-then-green evidence
- [x] Gates: ocr pytest, ruff check + format, ocr mypy, lint-imports

Added by the second 2026-09-13 amendment:

- [x] `OcrMarkResult` gains the two source fields
- [x] `build_mark_result` (pure) shared by both mark activities
- [x] Both mark activities resolve through `find_source_blob`
- [x] The change request's index justification amended (prose only; the
      generated `change-1.sql` / `change-2.sql` untouched)
- [x] The vestigial `FORGE_OCR_S3_PREFIX` setenv removed from the
      discriminating listing test, its docstring corrected to name the right
      fixture
- [x] Tests (delegated, requirements-derived) and red-then-green evidence
- [x] Gates: ocr pytest, ruff check + format, ocr mypy, lint-imports,
      markdownlint over the two edited markdown files

## Development Notes

**2026-09-13 — the TTL comment was false.** The submit workflow justified its
blob delete with "reaped by bucket TTL". `deploy/s3/lifecycle.json` contains
exactly two rules, `abort-incomplete-multipart` (7 days) and
`expire-noncurrent-versions` (30 days); neither expires a current object. Had
the eager delete ever been skipped on the error path, the object would have
lived forever. The comment now states what is true: chunks are deleted
deliberately because nothing else reaps them, and the original is kept
deliberately.

**2026-09-13 — prod row counts in the change request are owner-filled.** The
request's risk-note table wants the current row count and relation size of
`ocr_file_content_blobs` on `forge_prod`. This session is barred from
connecting to the production database, so those cells carry the placeholder
`OWNER TO FILL from prod before submitting`. The shape of the answer is known
even if the number is not: the table has only ever held transient rows, every
one of which was deleted on the success path, so a small count is expected and
`ALTER TABLE ... ADD COLUMN` with no default is a catalog-only change whose
cost does not depend on the count in any case.

**2026-09-13 — the `ADD COLUMN` guard is dialect-gated, and that was
forced by a gate.** Squawk's `prefer-robust-stmts` fired on the generated
phase-1 SQL (`ALTER TABLE ... ADD COLUMN` without `IF NOT EXISTS`) and
`squawk-cli` exits 1 on that warning, so `make lint-sql` — and therefore
`make gates` — was red. Under ADR-0018 a red gate is fixed at the cause,
not justified in prose, so revision 003 now passes `if_not_exists=True`.
The complication: SQLite, which the ocr test suite migrates against,
rejects `ADD COLUMN IF NOT EXISTS` outright (`sqlite3.OperationalError:
near "EXISTS": syntax error`, observed before the fix). The revision
therefore gates the keyword on `op.get_context().dialect.name ==
"postgresql"`. Offline generation runs against the postgres dialect, so
the artifact the operator applies carries the guard; the sqlite test path
does not. Both paths were applied and verified this session, and the
Postgres one on the real dev-stack server, not only in offline SQL.

**2026-09-13 — no backfill is possible, not merely skipped.** Existing rows
cannot be linked to a document after the fact: their blobs were deleted, and
nothing recorded the association at the time. The column is therefore NULL for
every pre-existing row permanently, and `get_source_blob_for_document` returning
None is a normal answer for an older document, not an error.

**2026-09-13 (amendment) — `ocr list` carries the blob id; two queries, one
rule.** The owner's follow-up directive is that status-message utilities name
the retained PDF's blob. `ocr list` is the one that did not: its rows now carry
`source_content_id` and `source_s3_key`, resolved through the same
`source_lookup_ids` fallback the export path uses, and both null where no
retained blob exists.

The query approach, and why. The listing statement is unchanged — the
`ocr_job_status` left join to `batch_jobs` — and a **second keyed query**
(`ocr_file_content_blobs.document_id IN (…)`) runs once per activity call,
after filtering and limiting, over only the ids the returned rows resolve to.
Two alternatives were rejected. A per-row lookup is N round trips for one
screen of output, and the whole point of the listing is that it is cheap. A
third LEFT JOIN in the main statement would be one fewer round trip, but it
cannot express the chunk-to-parent fallback without rewriting `<doc>__chunk_N`
inside SQL — a second home for a rule that belongs to `source_lookup_ids`
alone, written in dialect-specific string functions, with the suite on SQLite
and production on Postgres. Two queries with one rule beat one query with two.
The batching is deliberate about *when*: the candidate id set is built from the
rows that survive the status filter and the limit, so `--limit 10` queries at
most twenty ids (each row contributes itself, and a chunk row its parent),
never the whole table.

One rule, one place. `source_lookup_ids` still owns the fallback. The new pure
`resolve_source_blob(document_id, mapping)` applies it against an
already-fetched mapping, and `find_source_blob` (the export path) was rebuilt
on the same pair — one batched fetch, then the same resolver — so the single
document path and the listing path cannot drift apart. On the store side
`get_source_blobs_for_documents` now owns the newest-wins-ties-on-id selection
and `get_source_blob_for_document` is that function at one id, so the
determinism rule also exists once.

**2026-09-13 (amendment) — why `ocr submit` cannot carry a blob id.** `ocr
submit` starts `OcrSubmitWorkflow` and returns without awaiting it
(`_start_submit`: the workflow now waits on its self-polling store children, up
to the 25h batch ceiling, so the CLI cannot block on a result). It prints
`{"workflow_id": …, "status": "started"}` and exits. At that moment the file has
not been read, no bytes have been uploaded, and no content id has been minted —
`read_and_store_file_content` is the first activity the *worker* runs, after the
CLI process is gone. There is no blob id in existence to print. Printing the
document id instead would be a different change (the workflow mints it, and the
CLI does not learn it either), and the existing answer is `ocr list`, which is
exactly what now carries the blob id. Unchanged deliberately, not overlooked.

**2026-09-13 (amendment) — why `ocr tracker-status` is unchanged.** It is a
health probe for the batch tracker, not a per-document report: it prints a
heartbeat age, a liveness verdict, and a count of live jobs, and exits 0/1/2/3
on that verdict. It names no document, so there is no document whose blob id it
could name. Adding blob ids would mean turning a fixed-size probe into a
listing, which `ocr list` already is.

**2026-09-13 (amendment) — `ocr mark` / `ocr unmark` were not touched, and that
is not a ruling.** Both are per-document and both print a status message
(`OcrMarkResult`: `document_id` plus `found`), so they are arguably within
"several utilities with status messages". They were outside the scope this
session was given, and scope was respected rather than guessed at. Whether they
should also carry the blob id is an open question for the owner; nothing in the
code forecloses it — `find_source_blob(engine, document_id)` is one call inside
their activity, the same one export makes.

**Resolved the same day** by owner directive: "every per-document status message
should include the source PDF's blob id." Implemented as the second amendment
above, and by exactly the call this note predicted. The question and its answer
both stay recorded here.

**2026-09-13 (second amendment) — the blob is reported independently of
`found`.** `OcrMarkResult.found` says whether an `ocr_results` row was updated;
the source fields say what upload is retained. Those are two different tables
and two different facts, and the lookup therefore runs unconditionally rather
than only on the `found` path. The combination that looks odd — `found` false
with both source fields set — is the one that carries the most information: a
submission whose OCR has not landed yet has no `ocr_results` row but does have
a retained upload, and "no such document" and "that document exists, its PDF is
this blob, but nothing was marked" are answers a caller needs to tell apart. The
alternative (null the fields when `found` is false) would have thrown that away
to make the model look tidier.

**2026-09-13 (second amendment) — one resolver, still.** Both mark activities
call `find_source_blob(engine, document_id)`, the same entry point the export
path uses, which is itself `get_source_blobs_for_documents` plus the pure
`resolve_source_blob`. The chunk-to-parent fallback is therefore inherited, not
re-implemented: a `<doc>__chunk_N` id passed to `ocr mark` reports the parent's
upload for the same reason `ocr export` does. The only new code is
`build_mark_result`, a pure builder shared by the two activities so they cannot
report the blob differently — the mark-side counterpart of `_job_entry` on the
listing side.

**2026-09-13 (second amendment) — the change request's index justification was
too narrow, and prose was the whole fix.** The risk note justified
`ix_ocr_file_content_blobs_document_id` by the single-id equality read on every
`ocr export`. The first amendment added a batched `document_id IN (…)` read
behind `ocr list`, and this one added two more single-id reads, so the stated
justification no longer described what the index serves. The bullet now names
both shapes and bounds the batched one (at most two ids per listed row, so the
default page of 50 asks for at most 100). Only `request.md` changed: the request
is unsubmitted and uncommitted, so amending its prose is in-process rather than
a new revision, and `change-1.sql` / `change-2.sql` are byte-untouched —
regenerating them would have been wrong, since neither the schema nor the
generator's inputs moved.

**2026-09-13 (second amendment) — a vestigial line in the discriminating test,
removed.** `test_source_fields_are_not_swapped_when_key_and_id_differ` set
`FORGE_OCR_S3_PREFIX=srcpfx/` and then built `S3Blobs(ocr_s3, "srcpfx/")`. The
env var did nothing: `S3Blobs` takes its prefix as a constructor argument and
never reads that variable (the same mistake the first amendment's spec made and
its code-writer caught). The setenv and the now-unused `monkeypatch` parameter
are gone. Its docstring also conflated two fixtures — `ocr_s3` is the autouse
one that deletes the env var, `blobs` is the non-autouse one that builds the
bare `S3Blobs(bucket)` — and now names each correctly. The test's assertions and
its `s3_key != content_id` guard are unchanged.

**2026-09-13 (amendment) — the amendment adds no deploy hazard of its own.**
The binding deploy order above is unchanged: it is driven by revisions 003/004,
which this amendment does not touch (no schema change was needed — the
`document_id` column and its index already carry the listing). `OcrJobEntry`
gains two fields, both optional with `None` defaults, on an activity result
that only `OcrListJobsWorkflow` consumes — a workflow that lives for seconds,
not the 25h an `OcrSubmitWorkflow` can. A history recorded under the old shape
still deserializes under the new one, because both fields default. The
pre-deploy in-flight check is still owed for the reason step 5 already gives
(`workflow_submit.py` and the `read_and_store_file_content` payload), not for
anything added here.

**2026-09-13 (amendment) — red-then-green, and the hole the swap found.** Two
faults were injected into the shipped code and the suite run against each, then
the file restored byte-identically (md5 `88feea324903312c2e481052f43d3296`
before and after each injection; no `BREAK` marker survives).

Fault 1 — `resolve_source_blob` returns `None` unconditionally. Red, exit 1,
`10 failed, 280 passed, 3 deselected`. Red: the four listing source-field tests
(`test_job_with_retained_blob_carries_its_id_and_key`,
`test_chunk_job_carries_parent_documents_blob`,
`test_source_fields_survive_status_filter`, `test_source_fields_survive_limit`),
the three resolver tests, and the two export tests — export and listing share
the resolver, which is the point of sharing it. The null-answer tests stayed
green, correctly: `None` is what they assert.

Fault 2 — swap the two fields, writing the S3 key into `source_content_id` and
the content id into `source_s3_key`. **Green, exit 0, `290 passed`** — a real
coverage hole, found exactly as the owner's instruction intended. The cause was
the fixture, not the assertions: the autouse `ocr_s3` fixture deletes
`FORGE_OCR_S3_PREFIX` and the `blobs` fixture builds `S3Blobs(bucket)` with the
default empty prefix, so `build_key(content_id)` returns the content id
unchanged and every blob's key is byte-identical to its id. With id == key no
assertion could tell the two fields apart. Closed by one more test
(`test_source_fields_are_not_swapped_when_key_and_id_differ`) that builds
`S3Blobs(bucket, "srcpfx/")` explicitly, asserts `s3_key != content_id` as a
guard against the fixture silently degrading again, and then pins each field.
Fault 2 re-injected against it: red, exit 1, `1 failed, 290 passed`, that test
alone. Restored; the suite is `291 passed, 3 deselected`, coverage 96.91%.

The same blind spot still covers the **export** assertions
(`TestExecuteExportOcrDocument`): they were written under the same
empty-prefix fixture, so a swap of `source_content_id` / `source_s3_key` in
`execute_export_ocr_document` would also pass unnoticed. That is the base
change set's ground, not the amendment's, and it is left as found rather than
edited here.

**2026-09-13 (amendment) — separation achieved, and one discarded attempt.**
Tier: *same vendor, different model* (ADR-0025) — code written by Opus, tests
authored by Sonnet `code-writer` agents from a requirements spec, fault
injection and gates run by the code's author. Not the strongest tier: no
different-vendor candidate was exercised. The first test-authoring dispatch was
discarded before it wrote anything: it reported having read the bodies of three
functions it had been told not to read, which would have made its tests
derived from the code's shape rather than the requirements. The re-dispatch
carried every signature inline so it never needed the source, and it reported
reading none. The second dispatch also corrected an error in its own spec —
the driver's recipe said `S3Blobs` reads `FORGE_OCR_S3_PREFIX` from the
environment; it does not, the prefix is a constructor argument — which is why
the guard assertion is in that test.

**2026-09-13 (second amendment) — red-then-green, three faults.** Each fault was
injected into the shipped `apps/ocr/src/ocr/activities.py`, the ocr suite run
against it, then the file restored from a pre-injection copy and verified by
checksum (md5 `a90d839344d81b0bc14e1265b7fdcea7` before every injection and after
every restore; a scan of `apps/ocr/src/` for the `BREAK` markers finds none).
Runs are `cd apps/ocr && uv run pytest --no-cov`, exit code captured unpiped.

Fault 1 — `build_mark_result` ignores its `source` argument and sets both fields
`None`. Red, exit 1, `9 failed, 296 passed, 3 deselected`: the builder's
non-null arm and all four mark/unmark source tests in both their `mark` and
`unmark` parametrizations. The null-arm tests stayed green, correctly — `None`
is what they assert.

Fault 2 — the two fields swapped in `build_mark_result` (S3 key into
`source_content_id`, content id into `source_s3_key`). Red, exit 1, `3 failed,
302 passed, 3 deselected`: the builder's non-null arm and
`test_source_fields_not_swapped_when_key_and_id_differ` in both
parametrizations. This is the fault that passed silently on the listing path in
the first amendment before its discriminating test existed; the mark path had an
equivalent test from the start, so the hole never opened here.

Fault 3 — `find_source_blob` returns `None` unconditionally. Red, exit 1,
`10 failed, 295 passed, 3 deselected`: the eight mark/unmark tests plus the two
export source tests, which is the proof that the mark activities genuinely call
the shared resolver rather than carrying their own. The listing tests stayed
green, also correctly — `execute_list_ocr_jobs` reaches `resolve_source_blob`
directly and never through `find_source_blob`.

The CLI tests stayed green under all three faults, as they should: they patch
`_start_and_wait` and pin serialization of a result model handed to them, not
resolution. What proves the CLI notices a field is the exact-dict assertion in
each `test_success`, which went red on the model change itself and had to be
extended — as did `TestEcho::test_pydantic_result_uses_model_dump_json`, which
pins `_echo`'s whole-model serialization using `OcrMarkResult` as its stand-in.

**2026-09-13 (second amendment) — separation achieved.** Tier: *same vendor,
different model* (ADR-0025) — code by Opus, tests authored from a requirements
spec by Sonnet `code-writer` agents that were told not to read the
implementation and confirmed they did not, with every signature handed to them
inline. Fault injection and the gates were run by the code's author, which is
the weak seam in this tier and is named rather than papered over. No
different-vendor candidate was exercised. Two dispatches: the first authored the
mark/unmark tests and, correctly, declined to repair a test outside its brief
that the model change had broken (`TestEcho`), reporting it instead; a second
dispatch fixed exactly that line. The `postgres`-marked migration test was
**not** re-run for this amendment — it was green in the base change set, and
this amendment touches no schema, no migration, and no store query.

### 2026-09-14 — Change request 0002 submitted

Committed as `f78a59b` (the commit is the request) and submitted as
sax-datastores issue #28:
<https://github.com/stevegsax/sax-datastores/issues/28>. The request's
production row-count figure was left "owner to fill" and the directory
cannot be edited after commit, so the issue states the gap and the
size-independence argument instead; the operator can derive the figure at
intake. Now blocked on operator intake → review → apply; the code
(`f78a59b`, and `7e8b143` behind it) deploys only after the apply.

Operator intake on #28 (2026-09-14) asked for two things: the measured
`ocr_file_content_blobs` row count/size on `forge_prod` (operator-side —
the forge session cannot reach that database; figures to land on the
issue), and a named check for the ahead-is-allowed claim (answered on the
issue: `sax_platform.db.verify.classify` → `Ahead`, `verify_schema_version`
warns and returns; `test_db_verify.py::test_ahead_is_allowed_and_warns`
plus two classifier tests, 3 passed at `7e8b143`).

Operator measured `ocr_file_content_blobs` on `forge_prod`: 0 rows / 32 kB
(#28, 2026-09-14); tier 1 stands on measurement. The operator's
qualification — `forge_dev` holds 3,799 rows — is explained on the issue:
the dev lane has run this change's retaining code since its 09:29 UTC
restart, and 3,798 `Reading and storing file` lines / 3,802 submit runs
today account for the rows. Intake proceeding.

Applied to `forge_prod` 2026-09-14 (#28 closed; sax-datastores record
`schema-changes/forge/0002.yaml`, approved `461aa3b`, applied `6f5508d`,
pinning forge `7e8b143`). Deployed the same day: `make prod-deploy
REF=7e8b143`, 0 in-flight workflows at the pre-deploy check; ocr worker
logged `OCR schema verified at 004`, forge workers `Schema verified at 004`;
pollers `prod-<role>@7e8b143`, no `-dirty`.
