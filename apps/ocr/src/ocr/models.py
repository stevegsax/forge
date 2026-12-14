"""Data models for OCR workflows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import (
    datetime,  # noqa: TC003 -- pydantic resolves OcrDiagnoseReport.taken_at at runtime
)
from enum import StrEnum
from typing import Annotated, Final, Literal, assert_never

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class OcrProcessingStatus(StrEnum):
    """Coarse processing lifecycle owned by OCR (single-writer: the OCR workflow).

    Written to the ``ocr_job_status`` projection and validated at the store
    boundary (``upsert_ocr_job_status``), exactly as ``BatchJobStatus`` is in the
    platform contracts. Distinct from the platform's provider-batch
    ``BatchJobStatus`` — the two are joined on ``request_id`` for the user-facing
    status view (see ``_derive_status``).
    """

    SUBMITTED = "submitted"
    """The batch has been submitted to the provider; the store child is polling."""

    PROCESSING = "processing"
    """Reserved in-flight state (no writer today; kept so the derivation table and
    any future intermediate writer stay covered)."""

    STORED = "stored"
    """Terminal success: the fetched result's text + images have been stored."""

    FAILED = "failed"
    """Terminal failure: submit error, a provider-terminal batch, a give-up at the
    ceiling, or a fetch/store error."""


class OcrJobDerivedStatus(StrEnum):
    """Aggregated OCR job status as shown by ``ocr list``.

    A display-level label derived from a submission's ``OcrProcessingStatus``
    (authoritative) and the joined provider ``BatchJobStatus``. See
    ``_derive_status`` for the full derivation table.
    """

    PROCESSING = "processing"
    """OCR is still submitted/processing and the provider batch has not failed."""

    SUCCEEDED = "succeeded"
    """OCR reached the terminal STORED state."""

    ERRORED = "errored"
    """OCR reached FAILED, or the provider batch is FAILED / EXPIRED / MISSING."""

    UNKNOWN = "unknown"
    """The stored OCR status is an unrecognized (legacy) value."""


class OcrMarkScope(StrEnum):
    """Which rows ``ocr list`` keeps by removal mark.

    A row counts as marked when its document — or, for a chunk row, its parent
    document — is marked for removal (see ``ocr.activities.in_mark_scope``).
    """

    UNMARKED = "unmarked"
    """Leave out marked rows (the plain ``ocr list`` default)."""

    MARKED = "marked"
    """Keep only marked rows (``ocr list marked``)."""

    ALL = "all"
    """Apply no mark filter (``ocr list all``)."""


class OcrSubmitInput(BaseModel):
    """Input to the OcrSubmitWorkflow."""

    file_path: str

    @field_validator("file_path")
    @classmethod
    def file_path_must_be_nonempty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            msg = "file_path must be a non-empty string"
            raise ValueError(msg)
        return v

    model_name: str = "mistral:mistral-ocr-latest"
    max_tokens: int = 16384
    document_id: str = Field(default="", description="Auto-generated if empty.")
    skip_duplicate_detection: bool = Field(
        default=False,
        description="Skip duplicate detection and re-submit even if already OCR'd.",
    )


class OcrBatchRef(BaseModel):
    """Lightweight reference to a submitted batch (batch_id + correlation id)."""

    batch_id: str
    request_id: str


class OcrBatchRequestRef(BaseModel):
    """Reference to a pre-built /v1/ocr request blob stashed in S3.

    ``request_id`` is the single correlation id (== provider custom_id ==
    platform ``batch_jobs`` PK), minted once when the blob is built. The submit
    workflow hands ``s3_key`` + ``model`` to ocr's own ``submit_ocr_batch``
    activity (via ``OcrSubmitBatchInput``).
    """

    request_id: str
    s3_key: str
    model: str


class OcrSubmitResult(BaseModel):
    """Result from OcrSubmitWorkflow — returned once every chunk has stored.

    The workflow submits each chunk's batch, then awaits its parent-awaited
    OcrStoreWorkflow children (each polls its own Mistral batch and stores the
    result). It returns after all children complete (and, for a split document,
    after inline reassembly). ``batch_refs`` records the submitted batches.
    """

    document_id: str
    batch_refs: list[OcrBatchRef] = Field(default_factory=list)
    chunk_count: int = 0
    skipped: bool = False
    skip_reason: str = ""


class OcrStoreInput(BaseModel):
    """Input to the OcrStoreWorkflow.

    Carries the real provider ``batch_id`` (the child polls it directly); the
    signal-era ``gather_workflow_id``/empty-``batch_id`` fields are gone.
    """

    batch_id: str
    request_id: str
    document_id: str
    file_path: str  # original source file (metadata)


class OcrStatusHint(BaseModel):
    """A status hint broadcast to an ``OcrStoreWorkflow`` via the ``ocr_status_hint``
    signal (T4.4).

    Carries only a normalized batch state — never a result payload (the sanctioned
    hint pattern: hints advance the store child's state machine; the child still
    fetches its own result keyed by ``batch_id``/``request_id``). ``batch_id``
    addresses the intended recipient; a hint whose ``batch_id`` does not match the
    child's is ignored. ``state`` is the normalized vocabulary
    (``pending``/``in_progress``/``ended``/``failed``/``canceled``/``expired``);
    an out-of-vocabulary value is rejected by the receiver's transition function.
    """

    model_config = ConfigDict(frozen=True)

    batch_id: str
    state: str


class TrackerLiveJob(BaseModel):
    """A live OCR submission the stateless tracker (T4.4) should sweep for.

    A value object joining OCR's own ``ocr_job_status`` (the live row) to the
    read-only platform ``batch_jobs`` ledger: ``batch_id`` is the provider batch
    the tracker asks Mistral about; ``workflow_id`` addresses the waiting store
    child a status hint is broadcast to. Both come from the ledger row — a live
    OCR row without one is skipped upstream, so this value never carries an empty
    ``batch_id``/``workflow_id``.
    """

    model_config = ConfigDict(frozen=True)

    request_id: str
    batch_id: str
    workflow_id: str


class TrackerHeartbeatInput(BaseModel):
    """Input to the ``record_tracker_heartbeat`` activity (T4.4).

    Records one tracker cycle's observed counts: ``live_jobs`` seen this sweep and
    ``hints_sent`` broadcast. The activity stamps ``last_run_at`` and increments a
    running ``cycles_total`` itself — those are not part of the input.
    """

    live_jobs: int
    hints_sent: int


class OcrSubmitBatchInput(BaseModel):
    """Input to the ``submit_ocr_batch`` activity.

    ``s3_key`` locates the pre-built /v1/ocr request blob in ocr's own S3;
    ``model`` is the provider model id (no provider prefix).
    """

    s3_key: str
    model: str


class OcrFetchStoreInput(BaseModel):
    """Input to the ``fetch_and_store_ocr_result`` activity.

    The activity downloads the finished batch, selects this request's entry by
    ``request_id``, and stores text + images under ``document_id``. Result bytes
    never transit workflow history — only the small summary returns.
    """

    batch_id: str
    request_id: str
    document_id: str
    file_path: str
    workflow_id: str


class OcrReadStoreInput(BaseModel):
    """Input to the ``read_and_store_file_content`` activity.

    ``document_id`` is the document the uploaded bytes belong to — minted by the
    submit workflow before this activity runs — and is recorded on the blob row so
    the original upload stays retrievable after OCR (owner directive 2026-09-13).
    It is the *parent* document id: for a split document the per-chunk ids
    (``<doc>__chunk_N``) never reach this activity, which sees only the whole
    uploaded file.
    """

    file_path: str
    document_id: str


class OcrSplitInput(BaseModel):
    """Input to the ``split_file_into_chunks`` activity."""

    content_id: str
    mime_type: str
    file_size_bytes: int


class OcrBuildRequestInput(BaseModel):
    """Input to the ``build_ocr_request_blob`` activity.

    ``model_name`` is the full ``provider:model`` id; the activity strips the
    prefix when recording the request blob's provider model.
    """

    content_id: str
    mime_type: str
    model_name: str


class OcrStatusUpsertInput(BaseModel):
    """Input to the ``upsert_ocr_status`` activity (single-writer status projection).

    ``status`` is a validated ``OcrProcessingStatus`` — every write site passes an
    enum member, so an out-of-vocabulary status can never reach the activity.
    """

    request_id: str
    document_id: str
    file_path: str = ""
    status: OcrProcessingStatus
    error_message: str | None = None


class OcrStoreResult(BaseModel):
    """Result from the OcrStoreWorkflow."""

    document_id: str
    text_length: int
    page_count: int = 0
    stored: bool = True
    skipped: bool = False
    skip_reason: str = ""


class FileContentResult(BaseModel):
    """Base64-encoded file content used for LLM batch submission."""

    base64_data: str
    mime_type: str
    file_size_bytes: int


class FileContentRef(BaseModel):
    """Lightweight reference to file content stored in the database."""

    content_id: str
    mime_type: str
    file_size_bytes: int


class SourceBlobRef(BaseModel):
    """The retained original upload for a document: its blob row, without the bytes.

    Returned by ``ocr.store.get_source_blob_for_document`` — the read side of the
    document → source-blob link written at upload. Carries ``s3_key`` (which
    ``FileContentRef`` does not) because the retrieval path needs to fetch the
    object and the export result reports where it lives.
    """

    model_config = ConfigDict(frozen=True)

    content_id: str
    s3_key: str
    mime_type: str
    file_size_bytes: int


class OcrParseResult(BaseModel):
    """Result from parse_ocr_result activity."""

    text: str
    model_name: str
    input_tokens: int
    output_tokens: int
    page_count: int = 0
    image_count: int = 0
    image_ids: list[str] = Field(default_factory=list)


class ChunkRef(BaseModel):
    """Reference to a single chunk of a split document."""

    content_id: str  # FK to file_content_blobs
    mime_type: str
    file_size_bytes: int
    chunk_index: int  # 0-based sequence number
    page_start: int  # 1-based first page in this chunk
    page_end: int  # 1-based last page in this chunk


class SplitResult(BaseModel):
    """Result from split_file_into_chunks activity."""

    chunks: list[ChunkRef]
    total_pages: int
    original_content_id: str


class OcrReassembleInput(BaseModel):
    """Input to the reassemble_ocr_chunks activity."""

    document_id: str
    chunk_document_ids: list[str]  # ordered
    file_path: str
    total_pages: int


class OcrExportInput(BaseModel):
    """Input to the OcrExportWorkflow."""

    document_id: str
    output_dir: str = Field(
        default="",
        description=(
            "Override export directory. Defaults to $XDG_DATA_HOME/ocr/export/<document_id>."
        ),
    )


class OcrExportResult(BaseModel):
    """Result from the OcrExportWorkflow.

    The three ``source_*`` fields describe the retained original upload: they are
    all set when a source blob row exists for the document, and all ``None`` when
    none does (a document OCR'd before the retention change, whose blob was
    deleted at submit, has no row to find).
    """

    document_id: str
    export_dir: str
    markdown_path: str
    image_count: int
    status: str = "exported"
    source_content_id: str | None = None
    source_s3_key: str | None = None
    source_path: str | None = None


class OcrMarkInput(BaseModel):
    """Input to mark/clear removal workflows. One document per invocation."""

    document_id: str


class OcrDuplicateCheckResult(BaseModel):
    """Result from check_ocr_duplicate activity."""

    is_duplicate: bool
    existing_document_id: str = ""


class OcrMarkResult(BaseModel):
    """Result from mark/clear removal workflows.

    The two ``source_*`` fields name the retained original upload for the
    document (owner directive 2026-09-13: every per-document status message says
    which blob the PDF is). They are both set when a source blob row exists and
    both ``None`` when none does — a document OCR'd before the retention change
    has no row to find. For a chunk id (``<doc>__chunk_N``) they describe the
    *parent* document's upload, which is the only source that still exists.

    They describe the blob, not the mark: ``found`` reports whether an
    ``ocr_results`` row was updated, while the blob lives in
    ``ocr_file_content_blobs``. A document whose OCR result row is absent — a
    submission still in flight, or a typo'd id that happens to match an upload —
    is reported with ``found`` false and its source fields set, and that
    combination is deliberate rather than an inconsistency to normalize away.
    """

    document_id: str
    found: bool
    source_content_id: str | None = None
    source_s3_key: str | None = None


class OcrJobEntry(BaseModel):
    """A single OCR job submission as seen by the user.

    ``status`` is the derived display label (``OcrJobDerivedStatus``), serialized
    as its string value for JSON compatibility.

    The two ``source_*`` fields name the retained original upload for the row's
    document (owner directive 2026-09-13: a status line should say which blob the
    PDF is). They are both set when a source blob row exists and both ``None``
    when none does — a document OCR'd before the retention change has no row to
    find. For a chunk row (``<doc>__chunk_N``) they describe the *parent*
    document's upload, which is the only source that still exists.

    ``request_id`` is required: every listed row is an ``ocr_job_status`` row,
    whose primary key it is, so an entry without one is unrepresentable.
    """

    request_id: str
    file_path: str
    document_id: str = ""
    status: OcrJobDerivedStatus = OcrJobDerivedStatus.UNKNOWN
    chunk_count: int = 1
    created_at: str = ""
    source_content_id: str | None = None
    source_s3_key: str | None = None


class OcrListJobsInput(BaseModel):
    """Input to the OcrListJobsWorkflow."""

    limit: int = Field(default=50, description="Maximum number of jobs to return.")
    status_filter: str = Field(
        default="",
        description=(
            "Filter by derived aggregate status (processing, succeeded, errored, unknown)."
        ),
    )
    mark_scope: OcrMarkScope = Field(
        default=OcrMarkScope.UNMARKED,
        description=(
            "Which rows to keep by removal mark: unmarked (the default) leaves out "
            "rows whose document (or, for a chunk, its parent document) is marked "
            "for removal; marked keeps only those rows; all applies no mark filter. "
            "Composes with status_filter; limit applies last."
        ),
    )


class OcrListJobsResult(BaseModel):
    """Result from the OcrListJobsWorkflow."""

    jobs: list[OcrJobEntry] = Field(default_factory=list)
    total: int = 0


# (OcrSyncInput removed — synchronous OCR path deleted in the OCR-out cut.)


# ---------------------------------------------------------------------------
# Purge of marked documents (``ocr purge``; owner ruling 2026-12-13)
# ---------------------------------------------------------------------------


class OcrPurgeSkipReason(StrEnum):
    """Why a document that was due for purge was left untouched. Closed set."""

    NOT_FOUND = "not_found"
    """The document's ``ocr_results`` row no longer exists when its turn came."""

    NOT_MARKED = "not_marked"
    """The document's ``ocr_results`` row exists but is no longer marked (an
    ``ocr unmark`` landed between the listing and the document's turn)."""


class OcrPurgeFailureReason(StrEnum):
    """Why a document's purge failed. Closed set; a failed document keeps every row."""

    SHARED_STORED_FILE = "shared_stored_file"
    """A stored file the document holds is also named by a row that does not
    belong to it; deleting the file would break that row, so nothing was deleted."""

    ACTIVITY_FAILED = "activity_failed"
    """The purge (or plan) activity raised on every attempt — e.g. an S3 or
    database error. Stored files are deleted before any row, so the document's
    rows are all still in place and it is still marked; a later purge retries it."""


class OcrPurgeDeleteStage(StrEnum):
    """Where a real purge's deletion of one document failed. Closed set."""

    STORED_FILES = "stored_files"
    """A stored-file delete raised: some files may be gone, no row was deleted."""

    ROWS = "rows"
    """Every stored file was deleted, then the row deletes or the commit failed:
    the transaction rolled back, so no row was deleted."""


def render_purge_delete_stage(stage: OcrPurgeDeleteStage) -> str:
    """The one prose rendering of an :class:`OcrPurgeDeleteStage`."""
    match stage:
        case OcrPurgeDeleteStage.STORED_FILES:
            return (
                "a stored-file delete failed; no row was deleted and the document is still marked"
            )
        case OcrPurgeDeleteStage.ROWS:
            return (
                "every stored file was deleted but the row deletes or the commit failed; "
                "no row was deleted and the document is still marked"
            )
        case _ as unreachable:
            assert_never(unreachable)


def render_purge_skip_reason(reason: OcrPurgeSkipReason) -> str:
    """The one prose rendering of an :class:`OcrPurgeSkipReason`."""
    match reason:
        case OcrPurgeSkipReason.NOT_FOUND:
            return "no OCR result row for this document (nothing to purge)"
        case OcrPurgeSkipReason.NOT_MARKED:
            return "no longer marked for removal (unmarked before its turn); kept"
        case _ as unreachable:
            assert_never(unreachable)


def render_purge_failure_reason(reason: OcrPurgeFailureReason) -> str:
    """The one prose rendering of an :class:`OcrPurgeFailureReason`."""
    match reason:
        case OcrPurgeFailureReason.SHARED_STORED_FILE:
            return (
                "a stored file is also named by another document's row; nothing deleted "
                "(the shared keys are in the worker log's ocr_purge_failed record)"
            )
        case OcrPurgeFailureReason.ACTIVITY_FAILED:
            return "the purge activity failed on every attempt; the document is still marked"
        case _ as unreachable:
            assert_never(unreachable)


class OcrPurgeCounts(BaseModel):
    """What one document holds, by kind — what a purge deletes, or a dry run would.

    Row counts are rows in each table; file counts are distinct stored-file
    keys. The document's own ``ocr_results`` row (always exactly one) is implied
    by the outcome and not counted; ``chunk_result_rows`` counts the leftover
    ``ocr_results`` rows under its chunk ids (``<id>__chunk_N``) — rows that
    survive only when reassembly stopped short of deleting them. A chunk row
    carries no mark of its own; it goes because its parent is marked. A dry
    run's stored-file counts are the files
    the database implies exist, not files confirmed present in S3.
    """

    model_config = ConfigDict(frozen=True)

    job_status_rows: int
    image_rows: int
    source_rows: int
    request_copy_files: int
    image_files: int
    source_files: int
    chunk_result_rows: int


class OcrPurgePlanned(BaseModel):
    """Dry run: the document is marked and would be purged with these counts.

    ``file_path`` is the document's ``ocr_results.file_path`` (the uploaded file
    it was OCR'd from). Stored-file keys are deliberately absent: they go to the
    worker log only (see :class:`OcrPurgeRecord`).
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["planned"] = "planned"
    document_id: str
    file_path: str
    counts: OcrPurgeCounts


class OcrPurgePurged(BaseModel):
    """The document's stored files and rows were deleted; *counts* is what went.

    ``file_path`` as on :class:`OcrPurgePlanned`; no stored-file key rides here.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["purged"] = "purged"
    document_id: str
    file_path: str
    counts: OcrPurgeCounts


class OcrPurgeSkipped(BaseModel):
    """The document was due but left untouched, for *reason*."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["skipped"] = "skipped"
    document_id: str
    reason: OcrPurgeSkipReason


class OcrPurgeFailed(BaseModel):
    """The document's purge failed, for *reason*; none of its rows were deleted.

    The context fields belong to ``ACTIVITY_FAILED`` only, and the validator
    holds them to it: ``error_type`` is non-empty exactly when the reason is
    ``ACTIVITY_FAILED`` (``error_message`` rides with it and may be empty). A
    ``SHARED_STORED_FILE`` failure carries no context field: no stored-file key
    ever appears in an outcome (AC17) — the shared keys go to the worker log's
    ``ocr_purge_failed`` record by way of :class:`OcrPurgeSharedFiles`.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["failed"] = "failed"
    document_id: str
    reason: OcrPurgeFailureReason
    error_type: str = ""
    error_message: str = ""

    @model_validator(mode="after")
    def _context_matches_reason(self) -> OcrPurgeFailed:
        match self.reason:
            case OcrPurgeFailureReason.SHARED_STORED_FILE:
                valid = not self.error_type and not self.error_message
            case OcrPurgeFailureReason.ACTIVITY_FAILED:
                valid = bool(self.error_type)
            case _ as unreachable:
                assert_never(unreachable)
        if not valid:
            msg = f"OcrPurgeFailed context fields do not match reason {self.reason.value!r}"
            raise ValueError(msg)
        return self


#: One document's purge outcome: a closed tagged union on ``kind``.
OcrPurgeOutcome = Annotated[
    OcrPurgePlanned | OcrPurgePurged | OcrPurgeSkipped | OcrPurgeFailed,
    Field(discriminator="kind"),
]


class OcrPurgeInput(BaseModel):
    """Input to the OcrPurgeMarkedWorkflow."""

    dry_run: bool = Field(
        default=False,
        description="Report what would be deleted, from the same reads, and delete nothing.",
    )


class OcrPurgeDocumentResult(BaseModel):
    """Result of the per-document purge and plan activities: one outcome.

    A wrapper so the activity's return type is a plain model the workflow can
    name as ``result_type``; the outcome inside is the tagged union.
    """

    outcome: OcrPurgeOutcome


class OcrPurgeResult(BaseModel):
    """Result from the OcrPurgeMarkedWorkflow: the full account, one outcome per
    document that was marked when the listing ran, in listing order.

    Totals are not stored; a reader derives them from ``outcomes``.
    """

    dry_run: bool
    outcomes: list[OcrPurgeOutcome] = Field(default_factory=list)


@dataclass(frozen=True, slots=True, kw_only=True)
class OcrResultMarkRow:
    """The two ``ocr_results`` columns the purge reads under its row lock."""

    marked: bool
    file_path: str


@dataclass(frozen=True, slots=True, kw_only=True)
class OcrPurgeRecord:
    """What one document's purge deletes (or a dry run would): the log record's values.

    Built by the pure core and handed to the activity shell, which writes it to
    the worker log — the durable record of what was destroyed (owner directive
    2026-12-13). It never crosses into an activity result or the workflow: the
    stored-file keys are logged only. Keys are sorted and distinct per kind.
    """

    document_id: str
    file_path: str
    counts: OcrPurgeCounts
    request_copy_keys: tuple[str, ...]
    image_keys: tuple[str, ...]
    source_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class OcrPurgeSharedFiles:
    """A purge refused because a stored file is shared: the worker log's values.

    Produced by the purge core and handed to the activity shell through the
    ``on_shared`` observer, never through an outcome: the outcome is a bare
    ``OcrPurgeFailed(reason=SHARED_STORED_FILE)`` and these keys are logged only
    (AC17). ``shared_keys`` is sorted, distinct and non-empty.
    """

    document_id: str
    file_path: str
    shared_keys: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class OcrStoredRow:
    """One row that names a stored file: its id, the document it belongs to, its key."""

    row_id: str
    document_id: str | None
    s3_key: str


@dataclass(frozen=True, slots=True, kw_only=True)
class OcrPurgeCandidateRows:
    """Rows that *may* belong to a document, as the store finds them by id prefix.

    The store selects rows whose ``document_id`` is the document's id or starts
    with ``<id>__chunk_``; the activity core keeps only those the chunk rule
    (``ocr.activities.belongs_to_document``) assigns to the document.
    ``job_lines`` are ``(request_id, document_id)`` pairs;
    ``result_document_ids`` are the ``ocr_results`` ids found the same way
    (the document's own id included when present).
    """

    job_lines: tuple[tuple[str, str], ...]
    result_document_ids: tuple[str, ...]
    image_rows: tuple[OcrStoredRow, ...]
    source_rows: tuple[OcrStoredRow, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class OcrDocumentHoldings:
    """Everything ocr holds for one document: rows by id, and every stored-file key.

    ``request_copy_keys`` are derived from the job lines' request ids — no row
    names them. ``chunk_result_ids`` are the leftover ``ocr_results`` rows under
    the document's chunk ids; the document's own row is never among them.
    """

    document_id: str
    file_path: str
    job_request_ids: tuple[str, ...]
    image_rows: tuple[OcrStoredRow, ...]
    source_rows: tuple[OcrStoredRow, ...]
    request_copy_keys: tuple[str, ...]
    chunk_result_ids: tuple[str, ...]


# ---------------------------------------------------------------------------
# Diagnose: rows that do not belong to a findable document (``ocr diagnose``)
# ---------------------------------------------------------------------------

#: The most rows a diagnose report lists per check; the true total is always
#: reported. Keeps the report far below Temporal's 2 MB result limit.
DIAGNOSE_ROWS_PER_CHECK: Final = 100


class OcrTable(StrEnum):
    """The ocr tables a diagnose row comes from; values are the table names."""

    OCR_RESULTS = "ocr_results"
    OCR_JOB_STATUS = "ocr_job_status"
    OCR_IMAGES = "ocr_images"
    OCR_FILE_CONTENT_BLOBS = "ocr_file_content_blobs"


class OcrDiagnoseCheck(StrEnum):
    """The diagnose checks, in report order. Closed set."""

    SOURCE_ROW_WITHOUT_DOCUMENT = "source_row_without_document"
    """1. An ``ocr_file_content_blobs`` row with no document id (NULL or empty)."""

    IMAGE_ROW_WITHOUT_DOCUMENT = "image_row_without_document"
    """2. An ``ocr_images`` row with an empty document id."""

    STORED_ROW_WITHOUT_TEXT = "stored_row_without_text"
    """3. An image or source row with a document id whose document — after the
    chunk rule — has no ``ocr_results`` row."""

    SUCCEEDED_JOB_WITHOUT_TEXT = "succeeded_job_without_text"
    """4. A succeeded job line (``ocr_job_status.status`` = ``stored``) whose
    document — after the chunk rule — has no ``ocr_results`` row."""

    CHUNK_TEXT_WITH_PARENT = "chunk_text_with_parent"
    """5. A chunk ``ocr_results`` row (``<id>__chunk_N``) whose parent row exists."""

    SHARED_STORED_FILE_KEY = "shared_stored_file_key"
    """6. A stored-file key named by rows of more than one document, or by a row
    with a document id and a row without one."""


def render_diagnose_check(check: OcrDiagnoseCheck) -> str:
    """The one prose rendering of an :class:`OcrDiagnoseCheck`."""
    match check:
        case OcrDiagnoseCheck.SOURCE_ROW_WITHOUT_DOCUMENT:
            return "source rows (ocr_file_content_blobs) with no document id"
        case OcrDiagnoseCheck.IMAGE_ROW_WITHOUT_DOCUMENT:
            return "image rows (ocr_images) with an empty document id"
        case OcrDiagnoseCheck.STORED_ROW_WITHOUT_TEXT:
            return "image or source rows whose document has no text row"
        case OcrDiagnoseCheck.SUCCEEDED_JOB_WITHOUT_TEXT:
            return "succeeded job lines whose document has no text row"
        case OcrDiagnoseCheck.CHUNK_TEXT_WITH_PARENT:
            return "chunk text rows left beside their parent's text row"
        case OcrDiagnoseCheck.SHARED_STORED_FILE_KEY:
            return (
                "rows naming a stored file that another document's row, or a row "
                "with no document id, also names"
            )
        case _ as unreachable:
            assert_never(unreachable)


class OcrDiagnoseNotChecked(StrEnum):
    """What a diagnose report cannot see, stated in every report. Closed set."""

    UNNAMED_STORED_FILES = "unnamed_stored_files"
    """Stored files no row names (e.g. a request copy whose job line was never
    written); finding them needs a bucket listing the blob client lacks."""

    MISSING_STORED_FILES = "missing_stored_files"
    """Rows whose stored file is missing from S3; the command never reads S3."""


def render_diagnose_not_checked(item: OcrDiagnoseNotChecked) -> str:
    """The one prose rendering of an :class:`OcrDiagnoseNotChecked`."""
    match item:
        case OcrDiagnoseNotChecked.UNNAMED_STORED_FILES:
            return "stored files that no row names (needs a bucket listing)"
        case OcrDiagnoseNotChecked.MISSING_STORED_FILES:
            return "rows whose stored file is missing from S3 (S3 is not read)"
        case _ as unreachable:
            assert_never(unreachable)


class OcrDiagnoseRow(BaseModel):
    """One finding row, its identifiers as stored (a NULL or empty document id kept).

    ``s3_key`` is None for a table without one (``ocr_results``,
    ``ocr_job_status``).
    """

    model_config = ConfigDict(frozen=True)

    table: OcrTable
    row_id: str
    document_id: str | None
    s3_key: str | None


class OcrDiagnoseCheckResult(BaseModel):
    """One check's findings: the true total, and the first rows up to the cap,
    ordered by table then primary key."""

    model_config = ConfigDict(frozen=True)

    check: OcrDiagnoseCheck
    total: int
    rows: list[OcrDiagnoseRow] = Field(default_factory=list)


class OcrDiagnoseInput(BaseModel):
    """Input to the OcrDiagnoseWorkflow (no options today)."""


class OcrDiagnoseReport(BaseModel):
    """Result from the OcrDiagnoseWorkflow: every check, in enum order.

    ``taken_at`` is when the snapshot was read (a finding is confirmed by
    running the command again: an in-flight job can look like a leftover).
    ``rows_per_check`` is the cap the rows were cut to. Per-check totals are
    measured facts; a grand total is derived by the reader, never stored.
    """

    taken_at: datetime
    rows_per_check: int
    checks: list[OcrDiagnoseCheckResult]
    not_checked: list[OcrDiagnoseNotChecked]


@dataclass(frozen=True, slots=True, kw_only=True)
class OcrJobLineRow:
    """One ``ocr_job_status`` row as the diagnose reads it."""

    request_id: str
    document_id: str
    status: str


@dataclass(frozen=True, slots=True, kw_only=True)
class OcrDiagnoseSnapshot:
    """The rows the diagnose classifies, read in one transaction by the store."""

    result_document_ids: tuple[str, ...]
    job_lines: tuple[OcrJobLineRow, ...]
    image_rows: tuple[OcrStoredRow, ...]
    source_rows: tuple[OcrStoredRow, ...]
