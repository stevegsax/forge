"""OCR activities — file IO, request-blob build, batch submit/poll/fetch, status, listing.

OCR owns its Mistral batches end-to-end (T4.2): it builds the /v1/ocr request,
submits the batch, polls its status, and fetches + stores the result through the
injected ``MistralOcr`` capability. It consumes the platform only for the
cross-queue ``batch_jobs`` ledger (via ``sax_platform.contracts`` + Temporal
string-name calls) and owns all image storage / markdown rewriting / status
projection.

Function Core / Imperative Shell: pure helpers (body build, markdown rewrite, page
parse, status derivation) are separated from the Temporal activities that do IO.
"""

from __future__ import annotations

import base64
import errno
import json
import logging
import mimetypes
import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, assert_never

from sax_platform.contracts.models import BatchJobStatus
from sax_platform.temporal.polling import BATCH_WAIT_CEILING
from temporalio import activity
from temporalio.exceptions import ApplicationError

from ocr.models import (
    DIAGNOSE_ROWS_PER_CHECK,
    ChunkRef,
    FileContentRef,
    OcrBatchRequestRef,
    OcrBuildRequestInput,
    OcrDiagnoseCheck,
    OcrDiagnoseCheckResult,
    OcrDiagnoseNotChecked,
    OcrDiagnoseReport,
    OcrDiagnoseRow,
    OcrDiagnoseSnapshot,
    OcrDocumentHoldings,
    OcrDuplicateCheckResult,
    OcrExportInput,
    OcrExportResult,
    OcrFetchStoreInput,
    OcrJobDerivedStatus,
    OcrJobEntry,
    OcrListJobsInput,
    OcrListJobsResult,
    OcrMarkResult,
    OcrMarkScope,
    OcrParseResult,
    OcrProcessingStatus,
    OcrPurgeCandidateRows,
    OcrPurgeCounts,
    OcrPurgeDeleteStage,
    OcrPurgeDocumentResult,
    OcrPurgeFailed,
    OcrPurgeFailureReason,
    OcrPurgePlanned,
    OcrPurgePurged,
    OcrPurgeRecord,
    OcrPurgeSharedFiles,
    OcrPurgeSkipped,
    OcrPurgeSkipReason,
    OcrReadStoreInput,
    OcrReassembleInput,
    OcrSplitInput,
    OcrStatusUpsertInput,
    OcrStoredRow,
    OcrStoreResult,
    OcrSubmitBatchInput,
    OcrTable,
    SourceBlobRef,
    SplitResult,
    TrackerHeartbeatInput,
    TrackerLiveJob,
    render_purge_delete_stage,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping

    from sax_platform.contracts.s3_blobs import S3Blobs
    from sax_platform.ocr import ExtractedImage, MistralOcr
    from sqlalchemy import Connection, Engine, RowMapping

logger = logging.getLogger(__name__)

# The stateless status tracker (T4.4) only cares about jobs that are still within
# their permitted wait window: a job older than the batch-wait ceiling (plus one
# hour of grace) is failing at its own ceiling, so the tracker neither lists it as
# live nor asks Mistral about it. Both the DB row filter and the Mistral
# ``created_after`` sweep bound derive from this single margin.
_TRACKER_MAX_AGE: timedelta = BATCH_WAIT_CEILING + timedelta(hours=1)

# OCR-processing statuses that mean a submission is still in flight (a live job).
_TRACKER_LIVE_STATUSES: tuple[OcrProcessingStatus, ...] = (
    OcrProcessingStatus.SUBMITTED,
    OcrProcessingStatus.PROCESSING,
)


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------


def detect_mime_type(file_path: str) -> str:
    """Detect MIME type from file extension."""
    mime_type, _ = mimetypes.guess_type(file_path)
    return mime_type or "application/octet-stream"


def build_ocr_batch_body(base64_data: str, mime_type: str) -> dict[str, Any]:
    """Build the request body for the /v1/ocr batch endpoint."""
    data_uri = f"data:{mime_type};base64,{base64_data}"
    doc: dict[str, Any]
    if mime_type.startswith("image/"):
        doc = {"type": "image_url", "image_url": data_uri}
    else:
        doc = {"type": "document_url", "document_url": data_uri}
    return {"document": doc, "include_image_base64": True}


MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PAGES = 30
CHUNK_SIZE_PAGES = 25


def validate_file_size(file_size_bytes: int, mime_type: str) -> None:
    """Raise ValueError if a non-PDF file exceeds the size cutoff."""
    if mime_type != "application/pdf" and file_size_bytes > MAX_FILE_SIZE_BYTES:
        msg = (
            f"Non-PDF file ({mime_type}) exceeds maximum size of "
            f"{MAX_FILE_SIZE_BYTES} bytes: {file_size_bytes} bytes"
        )
        raise ValueError(msg)


# Matches markdown image references like ![alt](img-0.jpeg) or ![alt](img-12.png)
_IMAGE_REF_PATTERN = re.compile(r"(!\[[^\]]*\])\(([^)]+)\)")


def rewrite_image_references(markdown: str, image_mapping: dict[str, str]) -> str:
    """Rewrite ``![alt](img-0.jpeg)`` references to ``ocr-image://{uuid}`` URIs."""
    if not image_mapping:
        return markdown

    def _replace(match: re.Match[str]) -> str:
        alt_bracket = match.group(1)
        image_ref = match.group(2)
        if image_ref in image_mapping:
            return f"{alt_bracket}(ocr-image://{image_mapping[image_ref]})"
        return match.group(0)

    return _IMAGE_REF_PATTERN.sub(_replace, markdown)


# Matches ocr-image:// URIs in markdown: ![alt](ocr-image://{uuid})
_OCR_IMAGE_URI_PATTERN = re.compile(r"(!\[[^\]]*\])\(ocr-image://([^)]+)\)")


def rewrite_ocr_uris_to_local(markdown: str, image_id_to_filename: dict[str, str]) -> str:
    """Rewrite ``ocr-image://{uuid}`` references to local filenames (for export)."""
    if not image_id_to_filename:
        return markdown

    def _replace(match: re.Match[str]) -> str:
        alt_bracket = match.group(1)
        image_id = match.group(2)
        if image_id in image_id_to_filename:
            return f"{alt_bracket}({image_id_to_filename[image_id]})"
        return match.group(0)

    return _OCR_IMAGE_URI_PATTERN.sub(_replace, markdown)


def _mime_to_extension(mime_type: str) -> str:
    """Convert a MIME type to a file extension (with leading dot)."""
    ext = mimetypes.guess_extension(mime_type)
    if ext in (".jpe", ".jpg"):
        return ".jpeg"
    return ext or ".bin"


_JPEG_SOI = b"\xff\xd8\xff"
_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _strip_image_prefix(data: bytes) -> bytes:
    """Strip any corrupt prefix bytes before a real image signature."""
    if data[:3] == _JPEG_SOI or data[:8] == _PNG_SIG:
        return data
    for marker in (_JPEG_SOI, _PNG_SIG):
        idx = data.find(marker)
        if idx > 0:
            return data[idx:]
    return data


def parse_ocr_pages(body_json: str, image_mapping: dict[str, str]) -> OcrParseResult:
    """Parse the OCR response body into extracted text (pure).

    The body is the provider OCR format (``pages[].markdown`` + ``usage_info``);
    image references are rewritten using *image_mapping* (original id -> stored uuid).
    """
    data = json.loads(body_json)
    pages = data.get("pages", [])
    page_texts: list[str] = []
    for page in pages:
        md = page.get("markdown", "")
        if image_mapping:
            md = rewrite_image_references(md, image_mapping)
        page_texts.append(md)

    text = "\n\n".join(page_texts)
    usage = data.get("usage_info", {})
    return OcrParseResult(
        text=text,
        model_name=data.get("model", ""),
        input_tokens=usage.get("pages_processed", 0),
        output_tokens=usage.get("doc_size_bytes", 0),
        page_count=len(pages),
        image_count=len(image_mapping),
        image_ids=list(image_mapping.values()),
    )


def compute_file_hash(file_path: str) -> str:
    """Compute SHA-256 hex digest of a file."""
    import hashlib

    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def tracker_created_after(now: datetime) -> datetime:
    """The tracker's age cutoff: the oldest job creation time still worth sweeping.

    A job created before this instant is past its permitted wait window (the
    batch-wait ceiling plus an hour of grace) and is failing at its own ceiling,
    so it is neither listed as live nor asked about on Mistral. ``now`` is injected
    so this stays pure and deterministic.
    """
    return now - _TRACKER_MAX_AGE


def _row_to_live_job(
    request_id: str, batch_id: str | None, workflow_id: str | None
) -> TrackerLiveJob | None:
    """Build a ``TrackerLiveJob`` from a joined row, or ``None`` if the ledger is missing.

    A live ``ocr_job_status`` row LEFT-joined to ``batch_jobs`` yields NULL
    ``batch_id``/``workflow_id`` when there is no ledger row (or the ledger has not
    recorded the provider batch id yet). Without both the tracker can neither ask
    Mistral about the batch nor address the waiting store child, so such a row is
    unroutable and the caller drops it. Pure: the caller does the logging.
    """
    if not batch_id or not workflow_id:
        return None
    return TrackerLiveJob(request_id=request_id, batch_id=batch_id, workflow_id=workflow_id)


# ---------------------------------------------------------------------------
# Testable functions (engine injected)
# ---------------------------------------------------------------------------


def execute_read_and_store_file(
    file_path: str,
    engine: Engine,
    blobs: S3Blobs,
    *,
    document_id: str,
) -> FileContentRef:
    """Read a file and store raw bytes (S3-backed) keyed by a new content id.

    The blob row carries *document_id*, which is what makes the original upload
    retrievable after OCR (owner directive 2026-09-13): this blob is the document's
    source of record and is never deleted by the pipeline.
    """
    from ocr.store import save_file_content

    path = Path(file_path)
    raw = path.read_bytes()
    mime_type = detect_mime_type(file_path)
    content_id = str(uuid.uuid4())
    save_file_content(
        engine,
        content_id=content_id,
        data=raw,
        mime_type=mime_type,
        file_size_bytes=len(raw),
        document_id=document_id,
        blobs=blobs,
    )
    return FileContentRef(content_id=content_id, mime_type=mime_type, file_size_bytes=len(raw))


def execute_split_file_into_chunks(
    content_id: str,
    mime_type: str,
    file_size_bytes: int,
    engine: Engine,
    blobs: S3Blobs,
) -> SplitResult:
    """Split a stored file into chunks for parallel OCR processing.

    The original blob is **kept** (owner directive 2026-09-13): it is the retained
    source of record for the document, linked to it by ``document_id``. Only the
    per-chunk blobs this writes are transient, and the submit workflow deletes each
    of those once its batch is submitted.
    """
    import fitz

    from ocr.store import get_file_content, save_file_content

    if mime_type != "application/pdf":
        validate_file_size(file_size_bytes, mime_type)
        return SplitResult(
            chunks=[
                ChunkRef(
                    content_id=content_id,
                    mime_type=mime_type,
                    file_size_bytes=file_size_bytes,
                    chunk_index=0,
                    page_start=1,
                    page_end=1,
                )
            ],
            total_pages=1,
            original_content_id=content_id,
        )

    blob = get_file_content(engine, content_id, blobs)
    if blob is None:
        msg = f"File content not found for content_id={content_id}"
        raise RuntimeError(msg)

    doc = fitz.open(stream=blob["data"], filetype="pdf")
    total_pages = len(doc)

    if total_pages <= MAX_PAGES and file_size_bytes <= MAX_FILE_SIZE_BYTES:
        doc.close()
        return SplitResult(
            chunks=[
                ChunkRef(
                    content_id=content_id,
                    mime_type=mime_type,
                    file_size_bytes=file_size_bytes,
                    chunk_index=0,
                    page_start=1,
                    page_end=total_pages,
                )
            ],
            total_pages=total_pages,
            original_content_id=content_id,
        )

    chunks: list[ChunkRef] = []
    for chunk_index, start_page in enumerate(range(0, total_pages, CHUNK_SIZE_PAGES)):
        end_page = min(start_page + CHUNK_SIZE_PAGES, total_pages)
        chunk_doc = fitz.open()
        chunk_doc.insert_pdf(doc, from_page=start_page, to_page=end_page - 1)
        chunk_bytes = chunk_doc.tobytes()
        chunk_doc.close()

        chunk_content_id = str(uuid.uuid4())
        save_file_content(
            engine,
            content_id=chunk_content_id,
            data=chunk_bytes,
            mime_type="application/pdf",
            file_size_bytes=len(chunk_bytes),
            blobs=blobs,
        )
        chunks.append(
            ChunkRef(
                content_id=chunk_content_id,
                mime_type="application/pdf",
                file_size_bytes=len(chunk_bytes),
                chunk_index=chunk_index,
                page_start=start_page + 1,
                page_end=end_page,
            )
        )

    doc.close()
    return SplitResult(chunks=chunks, total_pages=total_pages, original_content_id=content_id)


def request_copy_blob_id(request_id: str) -> str:
    """The blob id of the request copy stored for *request_id* (pure).

    No row records the request copy's key: it is rebuilt from the job line's
    request id, so the writer (:func:`execute_build_request_blob`) and the purge
    must share this one rule.
    """
    return f"ocr-request-{request_id}"


def execute_build_request_blob(
    *,
    content_id: str,
    mime_type: str,
    model_name: str,
    engine: Engine,
    blobs: S3Blobs,
) -> OcrBatchRequestRef:
    """Build the /v1/ocr batch request and stash it to S3 as an opaque blob.

    Mints the single correlation id (request_id == provider custom_id ==
    batch_jobs PK) and returns it with the blob key so the submit workflow can
    hand the platform a pointer.
    """
    from ocr.store import get_file_content

    blob = get_file_content(engine, content_id, blobs)
    if blob is None:
        msg = f"File content not found for content_id={content_id}"
        raise RuntimeError(msg)

    encoded = base64.b64encode(blob["data"]).decode("ascii")
    body = build_ocr_batch_body(encoded, blob["mime_type"] or mime_type)
    request_id = str(uuid.uuid4())
    requests = [{"custom_id": request_id, "body": body}]

    s3_key = blobs.build_key(request_copy_blob_id(request_id))
    blobs.put(s3_key, json.dumps(requests).encode("utf-8"), "application/json")

    _provider, model = model_name.split(":", 1) if ":" in model_name else ("mistral", model_name)
    return OcrBatchRequestRef(request_id=request_id, s3_key=s3_key, model=model)


def execute_store_ocr_result(
    *,
    request_id: str,
    document_id: str,
    file_path: str,
    batch_id: str,
    workflow_id: str,
    raw_response_json: str,
    extracted_images: list[ExtractedImage],
    engine: Engine,
    blobs: S3Blobs,
) -> OcrStoreResult:
    """Store the fetched batch entry's images + text + status (idempotent).

    Takes the entry's raw OCR body and its already-extracted images directly (the
    fetch happens in ``fetch_and_store_ocr_result``); the retired result-envelope
    resolve indirection is gone.
    """
    from ocr.store import ocr_image_id, save_ocr_image, save_ocr_result, upsert_ocr_job_status

    # Store images first (deterministic ids → idempotent on retry), building the
    # original-id -> stored-uuid mapping the markdown rewrite needs.
    image_mapping: dict[str, str] = {}
    for img in extracted_images:
        image_id = ocr_image_id(request_id, img.original_image_id, img.page_index)
        raw_b64 = img.image_base64
        mime_type = img.mime_type
        if raw_b64.startswith("data:"):
            header, raw_b64 = raw_b64.split(",", 1)
            mime_type = header.split(":")[1].split(";")[0]
        data = base64.b64decode(raw_b64)
        save_ocr_image(
            engine,
            image_id=image_id,
            document_id=document_id,
            page_index=img.page_index,
            original_image_id=img.original_image_id,
            data=data,
            mime_type=mime_type,
            file_size_bytes=len(data),
            top_left_x=img.top_left_x,
            top_left_y=img.top_left_y,
            bottom_right_x=img.bottom_right_x,
            bottom_right_y=img.bottom_right_y,
            blobs=blobs,
        )
        image_mapping[img.original_image_id] = image_id

    parse_result = parse_ocr_pages(raw_response_json, image_mapping)

    file_hash = None
    if file_path and Path(file_path).is_file():
        file_hash = compute_file_hash(file_path)

    save_ocr_result(
        engine,
        document_id=document_id,
        file_path=file_path,
        text=parse_result.text,
        page_count=parse_result.page_count,
        model_name=parse_result.model_name,
        input_tokens=parse_result.input_tokens,
        output_tokens=parse_result.output_tokens,
        batch_id=batch_id,
        workflow_id=workflow_id,
        file_hash=file_hash,
    )
    upsert_ocr_job_status(
        engine,
        request_id=request_id,
        document_id=document_id,
        file_path=file_path,
        status=OcrProcessingStatus.STORED,
    )
    return OcrStoreResult(
        document_id=document_id,
        text_length=len(parse_result.text),
        page_count=parse_result.page_count,
    )


def execute_reassemble_ocr_chunks(
    *,
    document_id: str,
    chunk_document_ids: list[str],
    file_path: str,
    total_pages: int,
    engine: Engine,
) -> OcrStoreResult:
    """Combine OCR results from multiple chunks into a single result."""
    from ocr.store import (
        delete_ocr_results,
        get_ocr_result,
        reassign_ocr_images_document_id,
        save_ocr_result,
    )

    texts: list[str] = []
    total_input_tokens = 0
    total_output_tokens = 0
    model_name = ""
    batch_id = ""
    for chunk_doc_id in chunk_document_ids:
        row = get_ocr_result(engine, chunk_doc_id)
        if row is None:
            msg = f"OCR result not found for chunk document_id={chunk_doc_id}"
            raise RuntimeError(msg)
        texts.append(row["text"])
        total_input_tokens += row["input_tokens"]
        total_output_tokens += row["output_tokens"]
        model_name = model_name or row["model_name"]
        batch_id = batch_id or row["batch_id"]

    combined_text = "\n\n".join(texts)
    file_hash = None
    if file_path and Path(file_path).is_file():
        file_hash = compute_file_hash(file_path)

    save_ocr_result(
        engine,
        document_id=document_id,
        file_path=file_path,
        text=combined_text,
        page_count=total_pages,
        model_name=model_name,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        batch_id=batch_id,
        workflow_id=f"reassemble-{document_id}",
        file_hash=file_hash,
    )
    reassign_ocr_images_document_id(engine, chunk_document_ids, document_id)
    delete_ocr_results(engine, chunk_document_ids)
    return OcrStoreResult(
        document_id=document_id, text_length=len(combined_text), page_count=total_pages
    )


#: A chunk document id is the parent id plus this suffix (minted in
#: ``OcrSubmitWorkflow`` as ``f"{document_id}__chunk_{index}"``).
_CHUNK_DOCUMENT_ID_RE = re.compile(r"^(?P<parent>.+)__chunk_\d+$")


def source_lookup_ids(document_id: str) -> tuple[str, ...]:
    """The document ids to try, in order, when looking for a document's source blob.

    A whole-document id is tried on its own. A chunk id (``<doc>__chunk_N``) falls
    back to its parent, because the retained source is the *whole* uploaded file
    the chunk was cut from — per-chunk blobs are deleted as soon as their batch is
    submitted, so no chunk has a source blob of its own. Exporting a chunk
    therefore writes the whole original file, which is deliberate: it is the only
    source that still exists.
    """
    match = _CHUNK_DOCUMENT_ID_RE.match(document_id)
    if match is None:
        return (document_id,)
    return (document_id, match.group("parent"))


def is_marked_for_removal(document_id: str, marked_ids: Collection[str]) -> bool:
    """Whether *document_id* counts as marked for removal, given the marked ids.

    The mark lives on ``ocr_results`` keyed by document id, and chunk results are
    deleted after reassembly, so a chunk job row (``<doc>__chunk_N``) is marked when
    its parent is: the candidates are :func:`source_lookup_ids`, the single home of
    the chunk→parent rule. An empty id is never marked.
    """
    if not document_id:
        return False
    return any(candidate in marked_ids for candidate in source_lookup_ids(document_id))


def in_mark_scope(document_id: str, marked_ids: Collection[str], scope: OcrMarkScope) -> bool:
    """Whether a listing row for *document_id* is kept under the mark *scope*.

    ``ALL`` keeps every row; ``MARKED`` keeps the rows :func:`is_marked_for_removal`
    calls marked; ``UNMARKED`` keeps the rest. *marked_ids* is not consulted for
    ``ALL``, so a caller may pass an empty collection without querying it.
    """
    match scope:
        case OcrMarkScope.ALL:
            return True
        case OcrMarkScope.MARKED:
            return is_marked_for_removal(document_id, marked_ids)
        case OcrMarkScope.UNMARKED:
            return not is_marked_for_removal(document_id, marked_ids)
        case _:
            assert_never(scope)


def source_candidate_ids(document_ids: Iterable[str]) -> tuple[str, ...]:
    """Every id worth querying for the source blobs of *document_ids*, deduplicated.

    The union of :func:`source_lookup_ids` over the inputs, in first-seen order, so
    a listing resolves its whole page with one keyed query. Empty ids are dropped:
    ``ocr_job_status.document_id`` defaults to ``""`` and no blob row is ever
    written under that id.
    """
    candidates = (
        candidate
        for document_id in document_ids
        if document_id
        for candidate in source_lookup_ids(document_id)
    )
    return tuple(dict.fromkeys(candidates))


def resolve_source_blob(
    document_id: str, blobs_by_document: Mapping[str, SourceBlobRef]
) -> SourceBlobRef | None:
    """The source blob for *document_id* within an already-fetched mapping.

    Pure: the parent-fallback rule is :func:`source_lookup_ids`' and is applied
    here against whatever rows were fetched, so the single-document path
    (:func:`find_source_blob`) and the batched listing path resolve identically.
    """
    for candidate in source_lookup_ids(document_id):
        ref = blobs_by_document.get(candidate)
        if ref is not None:
            return ref
    return None


def find_source_blob(engine: Engine, document_id: str) -> SourceBlobRef | None:
    """The source blob for one document, fetched and resolved."""
    from ocr.store import get_source_blobs_for_documents

    blobs_by_document = get_source_blobs_for_documents(engine, source_candidate_ids((document_id,)))
    return resolve_source_blob(document_id, blobs_by_document)


def build_mark_result(
    document_id: str, *, found: bool, source: SourceBlobRef | None
) -> OcrMarkResult:
    """One mark/unmark result, with the document's retained source blob attached.

    Pure, and shared by both mark activities so the two cannot report the blob
    differently. *source* is independent of *found*: the mark is an
    ``ocr_results`` update and the blob is an ``ocr_file_content_blobs`` row, so
    a document with no OCR result row can still have a retained upload and is
    reported with it.
    """
    return OcrMarkResult(
        document_id=document_id,
        found=found,
        source_content_id=source.content_id if source is not None else None,
        source_s3_key=source.s3_key if source is not None else None,
    )


# ---------------------------------------------------------------------------
# Purge of marked documents — pure core, then the shell (engine/blobs injected)
# ---------------------------------------------------------------------------


def belongs_to_document(row_document_id: str | None, document_id: str) -> bool:
    """Whether a row recorded under *row_document_id* belongs to *document_id* (pure).

    A row belongs when it is recorded under the document's own id or under one
    of its chunk ids (``<document_id>__chunk_N``) — the chunk→parent rule of
    :func:`source_lookup_ids`, applied here and nowhere else in the purge. An
    empty or NULL id belongs to no document.
    """
    if not row_document_id:
        return False
    return document_id in source_lookup_ids(row_document_id)


def document_holdings(
    document_id: str,
    candidates: OcrPurgeCandidateRows,
    request_copy_key: Callable[[str], str],
    *,
    file_path: str,
) -> OcrDocumentHoldings:
    """Everything ocr holds for *document_id*, from the store's candidate rows (pure).

    Keeps the candidate rows :func:`belongs_to_document` assigns to the document,
    and derives one request-copy key per kept job line with *request_copy_key*
    (the shell passes the blob client's key builder over
    :func:`request_copy_blob_id`).
    """
    request_ids = tuple(
        request_id
        for request_id, row_document_id in candidates.job_lines
        if belongs_to_document(row_document_id, document_id)
    )
    return OcrDocumentHoldings(
        document_id=document_id,
        file_path=file_path,
        job_request_ids=request_ids,
        image_rows=tuple(
            row
            for row in candidates.image_rows
            if belongs_to_document(row.document_id, document_id)
        ),
        source_rows=tuple(
            row
            for row in candidates.source_rows
            if belongs_to_document(row.document_id, document_id)
        ),
        request_copy_keys=tuple(request_copy_key(request_id) for request_id in request_ids),
        chunk_result_ids=tuple(
            result_id
            for result_id in candidates.result_document_ids
            if result_id != document_id and belongs_to_document(result_id, document_id)
        ),
    )


def stored_file_keys(holdings: OcrDocumentHoldings) -> tuple[str, ...]:
    """Every distinct stored-file key the document holds, sorted (pure)."""
    keys = (
        *holdings.request_copy_keys,
        *(row.s3_key for row in holdings.image_rows),
        *(row.s3_key for row in holdings.source_rows),
    )
    return tuple(sorted(set(keys)))


def purge_counts(holdings: OcrDocumentHoldings) -> OcrPurgeCounts:
    """The per-kind counts of what the document holds (pure).

    The one function both the dry run and the real purge report from, so the
    two agree on the same state by construction.
    """
    return OcrPurgeCounts(
        job_status_rows=len(holdings.job_request_ids),
        image_rows=len(holdings.image_rows),
        source_rows=len(holdings.source_rows),
        request_copy_files=len(set(holdings.request_copy_keys)),
        image_files=len({row.s3_key for row in holdings.image_rows}),
        source_files=len({row.s3_key for row in holdings.source_rows}),
        chunk_result_rows=len(holdings.chunk_result_ids),
    )


def purge_record(holdings: OcrDocumentHoldings) -> OcrPurgeRecord:
    """The worker-log record of what the document's purge deletes (pure).

    The same value for the dry run, the intent record and the completion record,
    so the three name the same files. Keys are sorted and distinct per kind.
    """
    return OcrPurgeRecord(
        document_id=holdings.document_id,
        file_path=holdings.file_path,
        counts=purge_counts(holdings),
        request_copy_keys=tuple(sorted(set(holdings.request_copy_keys))),
        image_keys=tuple(sorted({row.s3_key for row in holdings.image_rows})),
        source_keys=tuple(sorted({row.s3_key for row in holdings.source_rows})),
    )


def cause_error_code(exc: BaseException) -> str | None:
    """The provider error code or errno symbol of *exc*, or None (pure).

    An ``OSError`` with an errno gives its symbol (``ENOENT``), never the bare
    number. Otherwise a ``response`` mapping shaped like botocore's
    ``ClientError.response`` gives ``response["Error"]["Code"]`` — duck-typed, so
    this module never imports botocore and boto3 stays lazy.
    """
    if isinstance(exc, OSError) and exc.errno is not None:
        return errno.errorcode.get(exc.errno, f"errno {exc.errno}")
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error")
        if isinstance(error, dict):
            code = error.get("Code")
            if isinstance(code, str) and code:
                return code
    return None


class OcrPurgeDeleteError(Exception):
    """A real purge's deletion of one document failed; no row of it was deleted.

    Raised by :func:`execute_purge_document`, chained ``from`` the cause. The
    type selects the recovery (Temporal retries the activity; a final failure
    becomes the document's ``activity_failed`` outcome); ``stage`` says where it
    failed, and the typed fields say how far it got. The activity shell logs the
    fields at ERROR level and re-raises this exception unchanged.

    The message (``str(self)``) deliberately names no stored-file key: it crosses
    the activity boundary as the failure message and lands in the workflow's
    ``OcrPurgeFailed.error_message``, where keys must never appear. Keys are on
    the fields and in the worker log only.

    ``failed_key`` is the key whose delete raised for ``STORED_FILES`` and None
    for ``ROWS``; ``remaining_keys`` is empty for ``ROWS`` (every file was gone).
    """

    def __init__(
        self,
        *,
        stage: OcrPurgeDeleteStage,
        document_id: str,
        file_path: str,
        failed_key: str | None,
        deleted_keys: tuple[str, ...],
        remaining_keys: tuple[str, ...],
        cause_type: str,
        cause_code: str | None,
    ) -> None:
        self.stage = stage
        self.document_id = document_id
        self.file_path = file_path
        self.failed_key = failed_key
        self.deleted_keys = deleted_keys
        self.remaining_keys = remaining_keys
        self.cause_type = cause_type
        self.cause_code = cause_code
        cause = cause_type if cause_code is None else f"{cause_type} {cause_code}"
        super().__init__(
            f"{render_purge_delete_stage(stage)}: document {document_id} "
            f"(file {file_path!r}); {len(deleted_keys)} stored file(s) deleted, "
            f"{len(remaining_keys)} not attempted; cause {cause}. "
            "Retry with `ocr purge --yes`; the worker log's ocr_purge_delete_failed "
            "record names the keys."
        )


class OcrPurgeObserver(Protocol):
    """Receives a document's :class:`OcrPurgeRecord` at a fixed point of its purge.

    The seam the activity shell uses to write the worker-log record (the pure
    functions never log). ``execute_purge_document`` calls its observer after
    the holdings are assessed and before the first stored file is deleted;
    ``execute_plan_document_purge`` calls its observer once with the plan.
    """

    def __call__(self, record: OcrPurgeRecord, /) -> None: ...


def _observe_nothing(record: OcrPurgeRecord, /) -> None:
    """The default observer: ignores the record."""


class OcrPurgeSharedObserver(Protocol):
    """Receives the :class:`OcrPurgeSharedFiles` of a purge refused for a shared file.

    The route by which the shared keys reach the worker log without entering
    the outcome. Both ``execute_*`` purge functions call it once, before
    returning the ``SHARED_STORED_FILE`` failure.
    """

    def __call__(self, refusal: OcrPurgeSharedFiles, /) -> None: ...


def _ignore_shared(refusal: OcrPurgeSharedFiles, /) -> None:
    """The default shared-file observer: ignores the refusal."""


def shared_file_failure(refusal: OcrPurgeSharedFiles) -> OcrPurgeFailed:
    """The outcome of a shared-file refusal (pure): the reason, and no key."""
    return OcrPurgeFailed(
        document_id=refusal.document_id, reason=OcrPurgeFailureReason.SHARED_STORED_FILE
    )


def shared_stored_keys(
    holdings: OcrDocumentHoldings,
    naming_image_rows: Iterable[OcrStoredRow],
    naming_source_rows: Iterable[OcrStoredRow],
) -> tuple[str, ...]:
    """The document's stored-file keys that a row outside the document also names (pure).

    *naming_image_rows* / *naming_source_rows* are every row naming one of the
    document's keys; a row that is not one of the document's own rows (by
    primary key, per table) needs the file, so deleting it would break that row.
    Sorted and distinct; empty when nothing is shared.
    """
    own_images = {row.row_id for row in holdings.image_rows}
    own_sources = {row.row_id for row in holdings.source_rows}
    shared = {row.s3_key for row in naming_image_rows if row.row_id not in own_images} | {
        row.s3_key for row in naming_source_rows if row.row_id not in own_sources
    }
    return tuple(sorted(shared))


def _assess_document_for_purge(
    conn: Connection,
    blobs: S3Blobs,
    document_id: str,
    *,
    lock: bool,
) -> OcrDocumentHoldings | OcrPurgeSkipped | OcrPurgeSharedFiles:
    """Steps 1 to 3 of a document's purge, in the caller's transaction.

    1. Read (with *lock*: lock) the ``ocr_results`` row — absent or unmarked is a
       skip. 2. Collect what the document holds. 3. Refuse when any of its
       stored-file keys is also named by a row of another document. Deletes
       nothing; the real purge and the dry run both start here.
    """
    from ocr.store import read_ocr_result_mark, select_purge_candidate_rows, select_rows_naming_keys

    result_row = read_ocr_result_mark(conn, document_id, for_update=lock)
    if result_row is None:
        return OcrPurgeSkipped(document_id=document_id, reason=OcrPurgeSkipReason.NOT_FOUND)
    if not result_row.marked:
        return OcrPurgeSkipped(document_id=document_id, reason=OcrPurgeSkipReason.NOT_MARKED)

    holdings = document_holdings(
        document_id,
        select_purge_candidate_rows(conn, document_id),
        lambda request_id: blobs.build_key(request_copy_blob_id(request_id)),
        file_path=result_row.file_path,
    )
    naming_images, naming_sources = select_rows_naming_keys(conn, stored_file_keys(holdings))
    shared = shared_stored_keys(holdings, naming_images, naming_sources)
    if shared:
        return OcrPurgeSharedFiles(
            document_id=document_id, file_path=holdings.file_path, shared_keys=shared
        )
    return holdings


def execute_list_marked_documents(engine: Engine) -> list[str]:
    """The id of every document marked for removal, sorted (the purge's work list)."""
    from ocr.store import get_marked_document_ids

    return sorted(get_marked_document_ids(engine))


def execute_plan_document_purge(
    engine: Engine,
    blobs: S3Blobs,
    document_id: str,
    *,
    on_plan: OcrPurgeObserver = _observe_nothing,
    on_shared: OcrPurgeSharedObserver = _ignore_shared,
) -> OcrPurgePlanned | OcrPurgeSkipped | OcrPurgeFailed:
    """Dry run for one document: the purge's reads, no lock, no deletes.

    Returns ``planned`` with the counts a real purge of the same state would
    report as deleted, or the same skip/failure the real purge would return.
    The stored-file counts are what the database implies exists; S3 is not read.
    *on_plan* receives the :class:`OcrPurgeRecord` of a planned document (and is
    not called for a skip or failure); the keys reach it and nothing else.
    *on_shared* receives the shared keys of a document refused for a shared
    stored file, which is returned as a keyless ``failed`` outcome.
    """
    with engine.connect() as conn:
        assessed = _assess_document_for_purge(conn, blobs, document_id, lock=False)
        conn.rollback()
    match assessed:
        case OcrPurgeSkipped():
            return assessed
        case OcrPurgeSharedFiles():
            on_shared(assessed)
            return shared_file_failure(assessed)
        case OcrDocumentHoldings():
            on_plan(purge_record(assessed))
            return OcrPurgePlanned(
                document_id=document_id,
                file_path=assessed.file_path,
                counts=purge_counts(assessed),
            )
        case _ as unreachable:
            assert_never(unreachable)


def execute_purge_document(
    engine: Engine,
    blobs: S3Blobs,
    document_id: str,
    *,
    on_intent: OcrPurgeObserver = _observe_nothing,
    on_shared: OcrPurgeSharedObserver = _ignore_shared,
) -> OcrPurgePurged | OcrPurgeSkipped | OcrPurgeFailed:
    """Purge one marked document: its stored files, then its rows, under one row lock.

    In one transaction: lock the document's ``ocr_results`` row and check the
    mark; collect its holdings; refuse a shared stored file; delete every stored
    file; delete the image rows, source rows, job lines and leftover chunk
    ``ocr_results`` rows, then the document's own ``ocr_results`` row; commit.
    A stored-file delete that raises becomes an :class:`OcrPurgeDeleteError`
    (stage ``STORED_FILES``) that propagates out
    of the transaction, which rolls back having deleted no row — the document
    stays marked and still names every file, and the next purge finishes it
    (deleting an already-absent S3 object succeeds). A failure of the row
    deletes or the commit after every file is gone becomes an
    :class:`OcrPurgeDeleteError` at stage ``ROWS``; it too rolls back. Either
    exception is left to
    Temporal's retry policy; the workflow turns a final failure into this
    document's ``failed`` outcome.

    *on_intent* receives the document's :class:`OcrPurgeRecord` after the
    holdings are assessed and before the first stored file is deleted — the
    shell writes it to the worker log as the record that survives a crash
    between the deletes and the commit. It is not called for a skip or a
    failure. If *on_intent* raises, nothing is deleted. The return value is
    committed when this function returns, so a caller that logs completion
    after the return logs after the commit. *on_shared* is as in
    :func:`execute_plan_document_purge`.
    """
    from ocr.store import delete_purged_document_rows

    # Set once every stored file is gone: from then on, a failure of the row
    # deletes or of the commit is the ROWS stage. None means no file was touched.
    files_gone: tuple[str, ...] | None = None
    holdings: OcrDocumentHoldings | None = None
    try:
        with engine.begin() as conn:
            assessed = _assess_document_for_purge(conn, blobs, document_id, lock=True)
            match assessed:
                case OcrPurgeSkipped():
                    return assessed
                case OcrPurgeSharedFiles():
                    on_shared(assessed)
                    return shared_file_failure(assessed)
                case OcrDocumentHoldings():
                    holdings = assessed
                case _ as unreachable:
                    assert_never(unreachable)
            on_intent(purge_record(holdings))
            files_gone = _delete_stored_files(blobs, holdings)
            delete_purged_document_rows(
                conn,
                document_id=document_id,
                image_ids=tuple(row.row_id for row in holdings.image_rows),
                source_ids=tuple(row.row_id for row in holdings.source_rows),
                request_ids=holdings.job_request_ids,
                chunk_result_ids=holdings.chunk_result_ids,
            )
        # Leaving the block committed the transaction.
    except OcrPurgeDeleteError:
        raise
    except Exception as exc:
        if files_gone is None or holdings is None:
            raise
        raise OcrPurgeDeleteError(
            stage=OcrPurgeDeleteStage.ROWS,
            document_id=document_id,
            file_path=holdings.file_path,
            failed_key=None,
            deleted_keys=files_gone,
            remaining_keys=(),
            cause_type=type(exc).__name__,
            cause_code=cause_error_code(exc),
        ) from exc
    return OcrPurgePurged(
        document_id=document_id,
        file_path=holdings.file_path,
        counts=purge_counts(holdings),
    )


def _delete_stored_files(blobs: S3Blobs, holdings: OcrDocumentHoldings) -> tuple[str, ...]:
    """Delete every stored file of *holdings*, in key order; return the keys deleted.

    The first delete that raises becomes an :class:`OcrPurgeDeleteError` at the
    ``STORED_FILES`` stage, chained from the cause, naming the failing key, the
    keys deleted before it and the keys not attempted.
    """
    keys = stored_file_keys(holdings)
    for index, key in enumerate(keys):
        try:
            blobs.delete(key)
        except Exception as exc:
            raise OcrPurgeDeleteError(
                stage=OcrPurgeDeleteStage.STORED_FILES,
                document_id=holdings.document_id,
                file_path=holdings.file_path,
                failed_key=key,
                deleted_keys=keys[:index],
                remaining_keys=keys[index + 1 :],
                cause_type=type(exc).__name__,
                cause_code=cause_error_code(exc),
            ) from exc
    return keys


# ---------------------------------------------------------------------------
# Diagnose — pure classification over a snapshot (``ocr diagnose``)
# ---------------------------------------------------------------------------


def _has_text_row(document_id: str, result_ids: Collection[str]) -> bool:
    """Whether *document_id* — itself, or for a chunk id its parent — has a text row.

    The chunk→parent rule is :func:`source_lookup_ids`'s, as everywhere else.
    """
    return any(candidate in result_ids for candidate in source_lookup_ids(document_id))


def _owning_document(document_id: str | None) -> str | None:
    """The document a row belongs to after the chunk rule, or None for no id.

    A chunk id resolves to its parent (the last of :func:`source_lookup_ids`),
    so two rows of one document under different chunk ids share an owner.
    """
    if not document_id:
        return None
    return source_lookup_ids(document_id)[-1]


def _stored_finding(table: OcrTable, row: OcrStoredRow) -> OcrDiagnoseRow:
    return OcrDiagnoseRow(
        table=table, row_id=row.row_id, document_id=row.document_id, s3_key=row.s3_key
    )


def _shared_key_findings(
    image_rows: Iterable[OcrStoredRow], source_rows: Iterable[OcrStoredRow]
) -> tuple[OcrDiagnoseRow, ...]:
    """Every row naming a key that is check 6's finding (pure).

    A key is a finding when the rows naming it belong to more than one document
    (after the chunk rule), or to a document and to no document. Two rows of
    the same document, or two rows of no document, are not a finding by this
    check (the latter is check 1/2's).
    """
    named: list[tuple[OcrTable, OcrStoredRow]] = [
        *((OcrTable.OCR_IMAGES, row) for row in image_rows),
        *((OcrTable.OCR_FILE_CONTENT_BLOBS, row) for row in source_rows),
    ]
    owners_by_key: dict[str, set[str | None]] = {}
    for _table, row in named:
        owners_by_key.setdefault(row.s3_key, set()).add(_owning_document(row.document_id))
    shared = {
        key
        for key, owners in owners_by_key.items()
        if len(owners - {None}) > 1 or (None in owners and len(owners) > 1)
    }
    return tuple(_stored_finding(table, row) for table, row in named if row.s3_key in shared)


def diagnose_findings(
    snapshot: OcrDiagnoseSnapshot,
) -> dict[OcrDiagnoseCheck, tuple[OcrDiagnoseRow, ...]]:
    """Every finding row per check, unsorted and uncapped (pure)."""
    result_ids = frozenset(snapshot.result_document_ids)
    stored = [
        *((OcrTable.OCR_IMAGES, row) for row in snapshot.image_rows),
        *((OcrTable.OCR_FILE_CONTENT_BLOBS, row) for row in snapshot.source_rows),
    ]
    return {
        OcrDiagnoseCheck.SOURCE_ROW_WITHOUT_DOCUMENT: tuple(
            _stored_finding(OcrTable.OCR_FILE_CONTENT_BLOBS, row)
            for row in snapshot.source_rows
            if not row.document_id
        ),
        OcrDiagnoseCheck.IMAGE_ROW_WITHOUT_DOCUMENT: tuple(
            _stored_finding(OcrTable.OCR_IMAGES, row)
            for row in snapshot.image_rows
            if not row.document_id
        ),
        OcrDiagnoseCheck.STORED_ROW_WITHOUT_TEXT: tuple(
            _stored_finding(table, row)
            for table, row in stored
            if row.document_id and not _has_text_row(row.document_id, result_ids)
        ),
        OcrDiagnoseCheck.SUCCEEDED_JOB_WITHOUT_TEXT: tuple(
            OcrDiagnoseRow(
                table=OcrTable.OCR_JOB_STATUS,
                row_id=line.request_id,
                document_id=line.document_id,
                s3_key=None,
            )
            for line in snapshot.job_lines
            if line.status == OcrProcessingStatus.STORED
            and not (line.document_id and _has_text_row(line.document_id, result_ids))
        ),
        OcrDiagnoseCheck.CHUNK_TEXT_WITH_PARENT: tuple(
            OcrDiagnoseRow(
                table=OcrTable.OCR_RESULTS, row_id=result_id, document_id=result_id, s3_key=None
            )
            for result_id in snapshot.result_document_ids
            if len(lookup := source_lookup_ids(result_id)) > 1 and lookup[-1] in result_ids
        ),
        OcrDiagnoseCheck.SHARED_STORED_FILE_KEY: _shared_key_findings(
            snapshot.image_rows, snapshot.source_rows
        ),
    }


def build_diagnose_report(
    snapshot: OcrDiagnoseSnapshot, *, now: datetime, rows_per_check: int
) -> OcrDiagnoseReport:
    """The diagnose report (pure): every check in enum order, true totals, the
    first *rows_per_check* rows of each ordered by table then primary key, the
    snapshot time *now* (passed in), and what was not checked."""
    findings = diagnose_findings(snapshot)
    checks = []
    for check in OcrDiagnoseCheck:
        rows = sorted(findings[check], key=lambda row: (row.table.value, row.row_id))
        checks.append(
            OcrDiagnoseCheckResult(check=check, total=len(rows), rows=rows[:rows_per_check])
        )
    return OcrDiagnoseReport(
        taken_at=now,
        rows_per_check=rows_per_check,
        checks=checks,
        not_checked=list(OcrDiagnoseNotChecked),
    )


def execute_diagnose(engine: Engine, *, now: datetime) -> OcrDiagnoseReport:
    """Read the snapshot (one read-only transaction) and classify it. No blob call."""
    from ocr.store import read_diagnose_snapshot

    return build_diagnose_report(
        read_diagnose_snapshot(engine), now=now, rows_per_check=DIAGNOSE_ROWS_PER_CHECK
    )


def _get_export_dir(document_id: str, output_dir: str) -> Path:
    import os

    if output_dir:
        return Path(output_dir)
    xdg = os.environ.get("XDG_DATA_HOME", "")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / "ocr" / "export" / document_id


def execute_export_ocr_document(
    *,
    document_id: str,
    output_dir: str,
    engine: Engine,
    blobs: S3Blobs,
) -> OcrExportResult:
    """Export OCR text + images to the filesystem.

    When the document's original upload is still retained (every document OCR'd
    since the 2026-09-13 retention change), its bytes are written alongside the
    markdown as ``source<ext>`` and reported in the result. A document with no
    retained blob exports exactly as before, with the three ``source_*`` fields
    ``None``.
    """
    from ocr.store import get_ocr_image, get_ocr_images, get_ocr_result

    ocr_row = get_ocr_result(engine, document_id)
    if ocr_row is None:
        return OcrExportResult(
            document_id=document_id,
            export_dir="",
            markdown_path="",
            image_count=0,
            status="not_found",
        )

    text: str = ocr_row["text"]
    image_rows = get_ocr_images(engine, document_id)
    export_path = _get_export_dir(document_id, output_dir)
    export_path.mkdir(parents=True, exist_ok=True)

    id_to_filename: dict[str, str] = {}
    for img_meta in image_rows:
        image_id: str = img_meta["id"]
        filename = f"{image_id}{_mime_to_extension(img_meta['mime_type'])}"
        id_to_filename[image_id] = filename
        img_full = get_ocr_image(engine, image_id, blobs)
        if img_full is not None:
            (export_path / filename).write_bytes(_strip_image_prefix(img_full["data"]))

    exported_text = rewrite_ocr_uris_to_local(text, id_to_filename)
    original_stem = Path(ocr_row["file_path"]).stem if ocr_row.get("file_path") else document_id
    md_path = export_path / f"{original_stem}.md"
    md_path.write_text(exported_text, encoding="utf-8")

    source_ref = find_source_blob(engine, document_id)
    source_path: Path | None = None
    if source_ref is not None:
        source_path = export_path / f"source{_mime_to_extension(source_ref.mime_type)}"
        source_path.write_bytes(blobs.get(source_ref.s3_key))

    return OcrExportResult(
        document_id=document_id,
        export_dir=str(export_path),
        markdown_path=str(md_path),
        image_count=len(image_rows),
        source_content_id=source_ref.content_id if source_ref is not None else None,
        source_s3_key=source_ref.s3_key if source_ref is not None else None,
        source_path=str(source_path) if source_path is not None else None,
    )


def execute_check_ocr_duplicate(file_path: str, engine: Engine) -> OcrDuplicateCheckResult:
    """Check whether a file has already been successfully OCR'd (by content hash)."""
    from ocr.store import find_ocr_result_by_hash

    file_hash = compute_file_hash(file_path)
    row = find_ocr_result_by_hash(engine, file_hash)
    if row is not None:
        return OcrDuplicateCheckResult(is_duplicate=True, existing_document_id=row["document_id"])
    return OcrDuplicateCheckResult(is_duplicate=False)


def _job_entry(
    row: RowMapping,
    status: OcrJobDerivedStatus,
    blobs_by_document: Mapping[str, SourceBlobRef],
) -> OcrJobEntry:
    """One listing row, with its retained source blob attached when there is one."""
    source = resolve_source_blob(row["document_id"], blobs_by_document)
    return OcrJobEntry(
        request_id=row["request_id"],
        file_path=row["file_path"],
        document_id=row["document_id"],
        status=status,
        created_at=row["created_at"].isoformat() if row["created_at"] else "",
        source_content_id=source.content_id if source is not None else None,
        source_s3_key=source.s3_key if source is not None else None,
    )


def execute_list_ocr_jobs(
    engine: Engine,
    *,
    limit: int = 50,
    status_filter: str = "",
    mark_scope: OcrMarkScope = OcrMarkScope.UNMARKED,
) -> OcrListJobsResult:
    """List OCR submissions: OCR's own status table joined to the platform batch_jobs.

    ``ocr_job_status`` (OCR single-writer) is the source of truth for the user-facing
    status; the platform ``batch_jobs`` read model is LEFT-joined on ``request_id``
    for the provider-batch detail. No ``forge`` import — only the contracts read model.

    ``status_filter``, when non-empty, is validated against ``OcrJobDerivedStatus``
    (:func:`_validate_status_filter`; raises ``ValueError`` naming the legal values
    on an unknown filter) and applied to each row's *derived* display status — the
    same value ``ocr list`` prints and the same path ``_derive_display_status`` uses
    for the unfiltered listing — never as a SQL predicate on the raw
    ``ocr_job_status.status`` column: that column speaks ``OcrProcessingStatus``
    (submitted/processing/stored/failed), a different vocabulary, so a raw-column
    predicate for "succeeded"/"errored"/"unknown" would silently match zero rows.
    Filtering therefore happens in Python, after every row's status has been
    derived; ``limit`` is applied last, to the *filtered* results, so
    ``--limit 10 --status errored`` returns up to 10 errored rows rather than
    filtering an arbitrary 10 unfiltered ones.

    ``mark_scope`` selects rows by removal mark (:func:`in_mark_scope`; a chunk row
    counts as marked when its parent is, per :func:`is_marked_for_removal`): the
    default ``UNMARKED`` leaves marked rows out, ``MARKED`` keeps only them, and
    ``ALL`` applies no mark filter. The mark lives on ``ocr_results``, so every
    scope but ``ALL`` — including the default path — costs one extra query
    (:func:`~ocr.store.get_marked_document_ids`); ``ALL`` skips it. The scope
    composes with ``status_filter`` (both apply, status first), and ``limit`` is
    still applied last, to the rows both filters kept.

    Each returned row also carries the retained original upload's
    ``source_content_id`` / ``source_s3_key`` (owner directive 2026-09-13), or
    ``None`` for a document with no retained blob. Those come from a second
    keyed query — ``document_id IN (…)`` over the ids the *listed* rows resolve
    to (:func:`source_candidate_ids`), issued once after filtering and limiting,
    never once per row. A LEFT JOIN in the statement above would have been one
    fewer round trip but cannot express the chunk→parent fallback without
    rewriting ``<doc>__chunk_N`` in SQL — a second place for a rule that belongs
    to :func:`source_lookup_ids` alone, in dialect-specific string functions
    (the suite runs on SQLite, production on Postgres). Two queries with one rule
    beat one query with two.
    """
    import sqlalchemy as sa
    from sax_platform.contracts.batch_jobs import batch_jobs as bj

    from ocr.store import (
        OcrJobStatus,
        get_marked_document_ids,
        get_source_blobs_for_documents,
    )

    derived_filter = _validate_status_filter(status_filter)

    js = OcrJobStatus.__table__
    stmt = (
        sa.select(
            js.c.request_id,
            js.c.document_id,
            js.c.file_path,
            js.c.status.label("ocr_status"),
            js.c.created_at,
            bj.c.status.label("provider_status"),
        )
        .select_from(js.outerjoin(bj, bj.c.id == js.c.request_id))
        .order_by(js.c.created_at.desc())
    )

    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()

    listed = [
        (row, _derive_display_status(row["ocr_status"], row["provider_status"])) for row in rows
    ]
    if derived_filter is not None:
        listed = [pair for pair in listed if pair[1] == derived_filter]
    marked_ids = frozenset() if mark_scope is OcrMarkScope.ALL else get_marked_document_ids(engine)
    listed = [
        pair for pair in listed if in_mark_scope(pair[0]["document_id"], marked_ids, mark_scope)
    ]
    listed = listed[:limit]

    blobs_by_document = get_source_blobs_for_documents(
        engine, source_candidate_ids(row["document_id"] for row, _ in listed)
    )
    jobs = [_job_entry(row, status, blobs_by_document) for row, status in listed]
    return OcrListJobsResult(jobs=jobs, total=len(jobs))


def execute_list_live_ocr_jobs(engine: Engine, *, min_created_at: datetime) -> list[TrackerLiveJob]:
    """Return the in-flight OCR submissions the tracker should sweep (T4.4).

    Selects ``ocr_job_status`` rows whose status is still live
    (submitted/processing) and whose ``created_at`` is at or after
    *min_created_at* (rows older than the wait ceiling are excluded — they fail at
    their own ceiling), LEFT-joined to the read-only platform ``batch_jobs`` mirror
    on ``batch_jobs.id == request_id`` for the provider ``batch_id`` and
    ``workflow_id``. A live row with no ledger row (or a NULL ``batch_id``/
    ``workflow_id``) is unroutable — logged as a warning and skipped — so every
    returned job carries a non-empty batch id and workflow id.
    """
    import sqlalchemy as sa
    from sax_platform.contracts.batch_jobs import batch_jobs as bj

    from ocr.store import OcrJobStatus

    js = OcrJobStatus.__table__
    live_values = [status.value for status in _TRACKER_LIVE_STATUSES]
    stmt = (
        sa.select(
            js.c.request_id,
            bj.c.batch_id,
            bj.c.workflow_id,
        )
        .select_from(js.outerjoin(bj, bj.c.id == js.c.request_id))
        .where(js.c.status.in_(live_values))
        .where(js.c.created_at >= min_created_at)
        .order_by(js.c.created_at)
    )

    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()

    jobs: list[TrackerLiveJob] = []
    for row in rows:
        job = _row_to_live_job(row["request_id"], row["batch_id"], row["workflow_id"])
        if job is None:
            logger.warning(
                "Live OCR job %s has no routable batch_jobs ledger row "
                "(missing batch_id/workflow_id); skipping tracker sweep",
                row["request_id"],
            )
            continue
        jobs.append(job)
    return jobs


def _coerce_ocr_status(raw: str) -> OcrProcessingStatus | None:
    """Parse a stored OCR status string, tolerating unknown legacy values (``None``)."""
    try:
        return OcrProcessingStatus(raw)
    except ValueError:
        return None


def _coerce_provider_status(raw: str | None) -> BatchJobStatus | None:
    """Parse a joined provider status, tolerating absent/unknown values (``None``)."""
    if raw is None:
        return None
    try:
        return BatchJobStatus(raw)
    except ValueError:
        return None


_LEGAL_STATUS_FILTERS = frozenset(status.value for status in OcrJobDerivedStatus)


def _validate_status_filter(status_filter: str) -> OcrJobDerivedStatus | None:
    """Validate a raw ``--status`` filter against the derived-status vocabulary (pure).

    Empty string means "no filter" (``None``). Any non-empty value must name one
    of ``OcrJobDerivedStatus``'s members — ``processing``, ``succeeded``,
    ``errored``, or ``unknown`` (the derived enum's own catch-all state is a legal
    filter target: rows the read side couldn't classify are still listable). An
    unrecognized value raises ``ValueError`` naming the legal set, at the
    CLI/activity boundary this function is called from — never silently matching
    zero rows the way filtering the raw ``OcrProcessingStatus`` column did.
    """
    if not status_filter:
        return None
    try:
        return OcrJobDerivedStatus(status_filter)
    except ValueError as exc:
        legal = ", ".join(sorted(_LEGAL_STATUS_FILTERS))
        msg = f"Unknown --status filter {status_filter!r}; must be one of: {legal}"
        raise ValueError(msg) from exc


def _derive_display_status(ocr_status: str, provider_status: str | None) -> OcrJobDerivedStatus:
    """Coerce the raw joined status strings, then derive the display status (pure).

    The read side is tolerant by design: an unrecognized stored OCR status
    (a legacy row) maps straight to ``UNKNOWN`` without entering ``_derive_status``,
    and an unknown provider string is treated as "no provider info" (``None``).
    """
    ocr = _coerce_ocr_status(ocr_status)
    if ocr is None:
        return OcrJobDerivedStatus.UNKNOWN
    return _derive_status(ocr, _coerce_provider_status(provider_status))


def _derive_status(
    ocr_status: OcrProcessingStatus, provider_status: BatchJobStatus | None
) -> OcrJobDerivedStatus:
    """Map the (OCR processing, provider batch) status pair to a display status (pure).

    ``ocr_job_status`` (OCR single-writer) is authoritative for terminal OCR
    outcomes; the platform ``batch_jobs`` provider status only refines the still
    in-flight case. Derivation table (``None`` provider = no ledger row /
    pre-submit failure)::

        OCR \\ provider   None  submitted  processing  ended  failed  expired  missing
        stored            succ  succ       succ        succ   succ    succ     succ
        failed            err   err        err         err    err     err      err
        submitted         proc  proc       proc        proc   err     err      err
        processing        proc  proc       proc        proc   err     err      err

    ``stored``/``failed`` are OCR-terminal and ignore the provider column. While
    OCR is still ``submitted``/``processing`` a provider-terminal failure
    (``failed``/``expired``/``missing``) surfaces as ``errored`` before the OCR
    writer catches up; every other provider state — including ``ended`` (fetch +
    store imminent) and ``None`` — reads as ``processing``.
    """
    match ocr_status:
        case OcrProcessingStatus.STORED:
            return OcrJobDerivedStatus.SUCCEEDED
        case OcrProcessingStatus.FAILED:
            return OcrJobDerivedStatus.ERRORED
        case OcrProcessingStatus.SUBMITTED | OcrProcessingStatus.PROCESSING:
            match provider_status:
                case BatchJobStatus.FAILED | BatchJobStatus.EXPIRED | BatchJobStatus.MISSING:
                    return OcrJobDerivedStatus.ERRORED
                case (
                    BatchJobStatus.SUBMITTED
                    | BatchJobStatus.PROCESSING
                    | BatchJobStatus.ENDED
                    | None
                ):
                    return OcrJobDerivedStatus.PROCESSING
                case _ as unreachable:
                    assert_never(unreachable)
        case _ as unreachable:
            assert_never(unreachable)


# ---------------------------------------------------------------------------
# Imperative shell — the purge's worker-log records (owner directive 2026-12-13)
# ---------------------------------------------------------------------------

#: Event names of the purge's worker-log records. Stable: tests and log readers
#: key on them.
PURGE_EVENT_PLANNED = "ocr_purge_planned"
PURGE_EVENT_INTENT = "ocr_purge_intent"
PURGE_EVENT_COMPLETED = "ocr_purge_completed"
PURGE_EVENT_SKIPPED = "ocr_purge_skipped"
PURGE_EVENT_FAILED = "ocr_purge_failed"


def _log_purge_event(event: str, fields: Mapping[str, object]) -> None:
    """Write one purge record to the worker log, readable and machine-readable.

    The ocr file handler's format (``sax_platform.logging.LOG_FORMAT``) prints
    only the message, never ``extra`` attributes, so the message itself carries
    every field: ``<event> <JSON object>`` with sorted keys (JSON also escapes
    any control character a file path might hold, so one record stays one
    line). The same fields ride as ``extra`` — ``purge_event`` (the event name)
    and ``purge_fields`` (the mapping) — for in-process readers.
    """
    logger.info(
        "%s %s",
        event,
        json.dumps(fields, sort_keys=True),
        extra={"purge_event": event, "purge_fields": dict(fields)},
    )


PURGE_EVENT_DELETE_FAILED = "ocr_purge_delete_failed"


def _log_purge_delete_error(err: OcrPurgeDeleteError) -> None:
    """Write one ERROR record for a failed deletion attempt, then return.

    Same shape as the other purge records — ``<event> <JSON>`` in the message,
    ``purge_event`` / ``purge_fields`` as ``extra`` — so the fields reach the
    written log line. ``failed_key`` appears for the ``stored_files`` stage only;
    ``error_code`` only when the cause carried a provider code or errno.
    """
    fields: dict[str, object] = {
        "document_id": err.document_id,
        "file_path": err.file_path,
        "stage": err.stage.value,
        "deleted_keys": list(err.deleted_keys),
        "remaining_keys": list(err.remaining_keys),
        "error_type": err.cause_type,
    }
    if err.failed_key is not None:
        fields["failed_key"] = err.failed_key
    if err.cause_code is not None:
        fields["error_code"] = err.cause_code
    logger.error(
        "%s %s",
        PURGE_EVENT_DELETE_FAILED,
        json.dumps(fields, sort_keys=True),
        extra={"purge_event": PURGE_EVENT_DELETE_FAILED, "purge_fields": fields},
    )


def _log_shared_refusal(refusal: OcrPurgeSharedFiles, *, dry_run: bool) -> None:
    """Write the ``ocr_purge_failed`` record of a shared-file refusal, with its keys."""
    _log_purge_event(
        PURGE_EVENT_FAILED,
        {
            "dry_run": dry_run,
            "document_id": refusal.document_id,
            "file_path": refusal.file_path,
            "reason": OcrPurgeFailureReason.SHARED_STORED_FILE.value,
            "shared_keys": list(refusal.shared_keys),
        },
    )


def _purge_record_fields(record: OcrPurgeRecord, *, dry_run: bool) -> dict[str, object]:
    return {
        "dry_run": dry_run,
        "document_id": record.document_id,
        "file_path": record.file_path,
        "counts": record.counts.model_dump(),
        "request_copy_keys": list(record.request_copy_keys),
        "image_keys": list(record.image_keys),
        "source_keys": list(record.source_keys),
    }


def _log_purge_outcome(
    outcome: OcrPurgePlanned | OcrPurgePurged | OcrPurgeSkipped | OcrPurgeFailed,
    *,
    dry_run: bool,
) -> None:
    """Log a skipped outcome. Planned/purged are logged with their
    :class:`OcrPurgeRecord`, and a shared-file failure with its
    :class:`OcrPurgeSharedFiles`, by the caller's observers instead."""
    match outcome:
        case OcrPurgePlanned() | OcrPurgePurged() | OcrPurgeFailed():
            return
        case OcrPurgeSkipped(document_id=document_id, reason=skip_reason):
            _log_purge_event(
                PURGE_EVENT_SKIPPED,
                {"dry_run": dry_run, "document_id": document_id, "reason": skip_reason.value},
            )
        case _ as unreachable:
            assert_never(unreachable)


# ---------------------------------------------------------------------------
# Imperative shell — class-based Temporal activities (T3.6 composition root)
# ---------------------------------------------------------------------------


class OcrStoreActivities:
    """Dependency-carrying OCR activities: store engine + blob client + Mistral OCR.

    Temporal's sanctioned dependency injection (T3.6): the process-wide store
    engine, :class:`S3Blobs`, and :class:`~sax_platform.ocr.MistralOcr` capability
    are built once at worker startup and injected here. OCR requires all three —
    the worker fails fast at startup on an unset S3 bucket or a missing
    ``MISTRAL_API_KEY`` (T4.2 makes OCR poll its own Mistral batches) rather than
    deferring the error to the first activity that needs them.

    Each method is a bare ``@activity.defn`` so its *registered* name equals the
    method ``__name__`` — the exact names the OCR workflows invoke by string.
    Bound methods preserve ``__name__``, so converting the former module-level
    activity functions into methods is invisible to the workflows and to the
    by-name activity mocks in the workflow tests.

    **Sync by default, async only where something is genuinely awaited.**
    Seventeen of these twenty are plain ``def`` and therefore run on the
    worker's activity thread pool (``sax_platform.temporal.worker``), not on
    its event loop. That is not a style choice: their bodies are blocking I/O —
    a file read, a boto3 put, a query on a sync SQLAlchemy engine — and an
    ``async def`` activity runs that on the loop thread that must also answer
    every workflow task inside Temporal's 10-second workflow-task timeout. On
    2026-09-14 a few thousand submissions off a Box cloud mount (~1.3 s for a
    first read) held that thread nearly continuously and accepted workflow-task
    throughput went to zero. A plain ``def`` body releases the GIL while it
    blocks, so the loop stays free.

    The three exceptions — ``submit_ocr_batch``, ``fetch_and_store_ocr_result``
    and ``sweep_mistral_batches`` — await
    :class:`~sax_platform.ocr.MistralOcr`, which is built on the Mistral SDK's
    async client. A plain ``def`` activity has no running loop, so it cannot
    await; these stay ``async def``. Two of them still run blocking work on the
    loop either side of that await (an S3 ``get`` before, the DB + S3 store
    after) — known residue, recorded as a follow-up in
    ``development-plans/tasks/ocr-activities-off-event-loop.md``.

    When adding an activity here: make it plain ``def`` unless it truly awaits,
    and a plain ``def`` body must never touch asyncio primitives.
    """

    def __init__(self, engine: Engine, blobs: S3Blobs, mistral: MistralOcr) -> None:
        self._engine = engine
        self._blobs = blobs
        self._mistral = mistral

    @activity.defn
    def read_and_store_file_content(self, input: OcrReadStoreInput) -> FileContentRef:
        """Activity: read a file and store its bytes (S3-backed), linked to its document."""
        logger.info(
            "Reading and storing file: %s (document_id=%s)", input.file_path, input.document_id
        )
        return execute_read_and_store_file(
            input.file_path,
            self._engine,
            self._blobs,
            document_id=input.document_id,
        )

    @activity.defn
    def split_file_into_chunks(self, input: OcrSplitInput) -> SplitResult:
        """Activity: split a stored file into OCR chunks."""
        return execute_split_file_into_chunks(
            content_id=input.content_id,
            mime_type=input.mime_type,
            file_size_bytes=input.file_size_bytes,
            engine=self._engine,
            blobs=self._blobs,
        )

    @activity.defn
    def build_ocr_request_blob(self, input: OcrBuildRequestInput) -> OcrBatchRequestRef:
        """Activity: build the /v1/ocr request and stash it to S3; mint request_id."""
        return execute_build_request_blob(
            content_id=input.content_id,
            mime_type=input.mime_type,
            model_name=input.model_name,
            engine=self._engine,
            blobs=self._blobs,
        )

    @activity.defn
    def delete_file_content_blob(self, content_id: str) -> None:
        """Activity: delete a stored file-content blob (DB row + S3 object)."""
        from ocr.store import delete_file_content

        delete_file_content(self._engine, content_id, self._blobs)

    @activity.defn
    async def submit_ocr_batch(self, input: OcrSubmitBatchInput) -> str:
        """Activity: fetch the request blob and submit the Mistral /v1/ocr batch.

        Reads the pre-built request list from ocr's own S3 by ``s3_key`` and calls
        ``MistralOcr.submit_batch`` → the provider batch id. Writes nothing (the
        workflow records the batch_jobs ledger row separately — the
        double-submit-safety invariant: a provider submit and a DB write never
        share one re-runnable activity).
        """
        raw = self._blobs.get(input.s3_key)
        requests = json.loads(raw.decode("utf-8"))
        return await self._mistral.submit_batch(requests, input.model, endpoint="/v1/ocr")

    @activity.defn
    async def fetch_and_store_ocr_result(self, input: OcrFetchStoreInput) -> OcrStoreResult:
        """Activity: download the finished batch, select this request, store it.

        Fetches all result entries, selects the one whose ``custom_id`` matches
        ``request_id`` (absent or failed → a non-retryable ``ApplicationError``),
        then stores text + images + status. Result bytes never return to the
        workflow — only the small :class:`OcrStoreResult` summary does.
        """
        entries = await self._mistral.fetch_batch_results(input.batch_id)
        entry = next((e for e in entries if e.custom_id == input.request_id), None)
        if entry is None:
            msg = f"No OCR result entry for request {input.request_id} in batch {input.batch_id}"
            raise ApplicationError(msg, non_retryable=True)
        if not entry.succeeded or entry.raw_response_json is None:
            detail = entry.error or "no response body"
            msg = f"OCR batch entry failed for request {input.request_id}: {detail}"
            raise ApplicationError(msg, non_retryable=True)
        logger.info("Storing OCR result: document_id=%s", input.document_id)
        return execute_store_ocr_result(
            request_id=input.request_id,
            document_id=input.document_id,
            file_path=input.file_path,
            batch_id=input.batch_id,
            workflow_id=input.workflow_id,
            raw_response_json=entry.raw_response_json,
            extracted_images=entry.extracted_images,
            engine=self._engine,
            blobs=self._blobs,
        )

    @activity.defn
    def upsert_ocr_status(self, input: OcrStatusUpsertInput) -> None:
        """Activity: upsert the OCR processing-status row (single-writer)."""
        from ocr.store import upsert_ocr_job_status

        upsert_ocr_job_status(
            self._engine,
            request_id=input.request_id,
            document_id=input.document_id,
            file_path=input.file_path,
            status=input.status,
            error_message=input.error_message,
        )

    @activity.defn
    def reassemble_ocr_chunks(self, input: OcrReassembleInput) -> OcrStoreResult:
        """Activity: combine OCR results from multiple chunks into one."""
        return execute_reassemble_ocr_chunks(
            document_id=input.document_id,
            chunk_document_ids=input.chunk_document_ids,
            file_path=input.file_path,
            total_pages=input.total_pages,
            engine=self._engine,
        )

    @activity.defn
    def export_ocr_document(self, input: OcrExportInput) -> OcrExportResult:
        """Activity: export OCR text and images to the filesystem."""
        return execute_export_ocr_document(
            document_id=input.document_id,
            output_dir=input.output_dir,
            engine=self._engine,
            blobs=self._blobs,
        )

    @activity.defn
    def check_ocr_duplicate(self, file_path: str) -> OcrDuplicateCheckResult:
        """Activity: check if a file has already been successfully OCR'd."""
        return execute_check_ocr_duplicate(file_path, self._engine)

    @activity.defn
    def mark_ocr_for_removal(self, document_id: str) -> OcrMarkResult:
        """Activity: set marked_for_removal=True on an OCR document.

        Also reports the document's retained source blob (owner directive
        2026-09-13). The lookup happens here, not in the CLI, because
        application reads go through Temporal (Architecture Principle 8).
        """
        from ocr.store import mark_ocr_for_removal as _mark

        found = _mark(self._engine, document_id)
        return build_mark_result(
            document_id, found=found, source=find_source_blob(self._engine, document_id)
        )

    @activity.defn
    def clear_ocr_removal_mark(self, document_id: str) -> OcrMarkResult:
        """Activity: set marked_for_removal=False on an OCR document.

        Reports the retained source blob on the same terms as
        ``mark_ocr_for_removal``.
        """
        from ocr.store import clear_ocr_removal_mark as _clear

        found = _clear(self._engine, document_id)
        return build_mark_result(
            document_id, found=found, source=find_source_blob(self._engine, document_id)
        )

    @activity.defn
    def list_ocr_jobs(self, input: OcrListJobsInput) -> OcrListJobsResult:
        """Activity: list OCR submissions (status join)."""
        return execute_list_ocr_jobs(
            self._engine,
            limit=input.limit,
            status_filter=input.status_filter,
            mark_scope=input.mark_scope,
        )

    @activity.defn
    def list_live_ocr_jobs(self) -> list[TrackerLiveJob]:
        """Activity: list the in-flight OCR submissions the tracker should sweep.

        Computes the age cutoff from the current time (the batch-wait ceiling plus
        an hour of grace) and returns the routable live jobs — those with a
        provider ``batch_id`` and a ``workflow_id`` recorded in the ``batch_jobs``
        ledger.
        """
        min_created_at = tracker_created_after(datetime.now(UTC))
        return execute_list_live_ocr_jobs(self._engine, min_created_at=min_created_at)

    @activity.defn
    async def sweep_mistral_batches(self) -> dict[str, str]:
        """Activity: one stateless sweep of Mistral's batch-list endpoint (no download).

        Asks Mistral for the normalized status of every batch created after the
        tracker's age cutoff and returns a ``{batch_id: status_value}`` map. The
        platform method already filters by ``created_after`` and downloads no
        result content, so this activity neither filters nor fetches.
        """
        created_after = tracker_created_after(datetime.now(UTC))
        statuses = await self._mistral.list_batch_statuses(created_after=created_after)
        return {batch_id: status.value for batch_id, status in statuses.items()}

    @activity.defn
    def list_marked_ocr_documents(self) -> list[str]:
        """Activity: the sorted ids of every document marked for removal (purge work list)."""
        return execute_list_marked_documents(self._engine)

    @activity.defn
    def plan_ocr_document_purge(self, document_id: str) -> OcrPurgeDocumentResult:
        """Activity: dry-run one document's purge — the same reads, nothing deleted.

        Logs one ``ocr_purge_planned`` record (document id, file path, counts,
        every stored-file key) for a planned document, or one skipped/failed
        record. The keys go to the log only, never into the result.
        """

        def log_plan(record: OcrPurgeRecord, /) -> None:
            _log_purge_event(PURGE_EVENT_PLANNED, _purge_record_fields(record, dry_run=True))

        def log_shared(refusal: OcrPurgeSharedFiles, /) -> None:
            _log_shared_refusal(refusal, dry_run=True)

        outcome = execute_plan_document_purge(
            self._engine, self._blobs, document_id, on_plan=log_plan, on_shared=log_shared
        )
        _log_purge_outcome(outcome, dry_run=True)
        return OcrPurgeDocumentResult(outcome=outcome)

    @activity.defn
    def purge_ocr_document(self, document_id: str) -> OcrPurgeDocumentResult:
        """Activity: purge one marked document — stored files first, rows after, one lock.

        Irreversible. A raised error (S3 or database) leaves every row of the
        document in place and is retried by the workflow's retry policy.

        The durable record of what was destroyed: an ``ocr_purge_intent`` record
        (document id, file path, counts, every stored-file key) before the first
        stored file is deleted, and an ``ocr_purge_completed`` record with the
        same fields after the rows commit. A delete that raises leaves the
        intent record and no completion record. A skip or shared-file failure
        logs one ``ocr_purge_skipped`` / ``ocr_purge_failed`` record instead.
        """
        intents: list[OcrPurgeRecord] = []

        def log_shared(refusal: OcrPurgeSharedFiles, /) -> None:
            _log_shared_refusal(refusal, dry_run=False)

        def log_intent(record: OcrPurgeRecord, /) -> None:
            _log_purge_event(PURGE_EVENT_INTENT, _purge_record_fields(record, dry_run=False))
            intents.append(record)

        try:
            outcome = execute_purge_document(
                self._engine,
                self._blobs,
                document_id,
                on_intent=log_intent,
                on_shared=log_shared,
            )
        except OcrPurgeDeleteError as err:
            _log_purge_delete_error(err)
            raise
        # execute_purge_document has returned, so its transaction has committed.
        if isinstance(outcome, OcrPurgePurged):
            for record in intents:
                _log_purge_event(PURGE_EVENT_COMPLETED, _purge_record_fields(record, dry_run=False))
        _log_purge_outcome(outcome, dry_run=False)
        return OcrPurgeDocumentResult(outcome=outcome)

    @activity.defn
    def diagnose_ocr_store(self) -> OcrDiagnoseReport:
        """Activity: the read-only diagnose report over the four ocr tables.

        One read transaction; no row is written and the blob client is not
        called. The snapshot time is taken here (the core takes it as a value).
        """
        report = execute_diagnose(self._engine, now=datetime.now(UTC))
        logger.info(
            "ocr diagnose: %s",
            ", ".join(f"{result.check.value}={result.total}" for result in report.checks),
        )
        return report

    @activity.defn
    def record_tracker_heartbeat(self, input: TrackerHeartbeatInput) -> None:
        """Activity: upsert the singleton tracker-heartbeat row (increments cycles_total)."""
        from ocr.store import record_tracker_heartbeat as _record

        _record(
            self._engine,
            now=datetime.now(UTC),
            live_jobs=input.live_jobs,
            hints_sent=input.hints_sent,
        )
