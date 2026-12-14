"""``ocr purge`` — the durable worker-log record and the file path in outcomes.

Source of truth: ``development-plans/tasks/ocr-purge-marked-documents.md``,
Design bullet "Durable record in the worker log" and AC16 / AC17. Expected
values come from that file, never from the implementation.

The activity shell (``OcrStoreActivities.purge_ocr_document`` /
``plan_ocr_document_purge``) is called as a plain bound method with a real
migrated store engine and the recording blob fake from ``test_purge``. A
handler of this module's own, attached to the ``ocr.activities`` logger for the
duration of one test, appends each purge record to the same ordered journal
that receives every stored-file delete and every row-writing statement — so
"the intent record is written before the first stored file is deleted" is an
assertion on one sequence. The logger's propagation is switched off for the
test, so nothing here depends on handlers other tests leave on parent loggers.

Assertions are on the records' typed attributes and on the JSON parsed out of
the formatted message (what reaches the log file) — never on wording.
"""

from __future__ import annotations

import errno
import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
import sqlalchemy as sa
from botocore.exceptions import ClientError
from sax_platform.logging import LOG_DATEFMT, LOG_FORMAT
from sax_platform.testing import FakeMistralOcr
from test_purge import (
    BlobDelete,
    BlobDeleteError,
    Journal,
    RecordingBlobs,
    RowWrite,
    Seeded,
    _insert_image_row,
    _insert_source_row,
    all_rows,
    marks,
    seed_document,
)

from ocr.activities import (
    PURGE_EVENT_COMPLETED,
    PURGE_EVENT_DELETE_FAILED,
    PURGE_EVENT_FAILED,
    PURGE_EVENT_INTENT,
    PURGE_EVENT_PLANNED,
    PURGE_EVENT_SKIPPED,
    OcrPurgeDeleteError,
    OcrStoreActivities,
    execute_plan_document_purge,
    execute_purge_document,
)
from ocr.models import (
    OcrPurgeDeleteStage,
    OcrPurgeDocumentResult,
    OcrPurgeFailed,
    OcrPurgeFailureReason,
    OcrPurgePlanned,
    OcrPurgePurged,
    OcrPurgeRecord,
    OcrPurgeSkipped,
    OcrPurgeSkipReason,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from sqlalchemy import Engine

_LOGGER_NAME = "ocr.activities"
_ALL_PURGE_EVENTS = frozenset(
    {
        PURGE_EVENT_PLANNED,
        PURGE_EVENT_INTENT,
        PURGE_EVENT_COMPLETED,
        PURGE_EVENT_SKIPPED,
        PURGE_EVENT_FAILED,
    }
)


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class LogEmit:
    """One purge record as the ``ocr.activities`` logger emitted it.

    Any other record at ERROR level or above is journalled too, under the event
    name :data:`UNSTRUCTURED`, so "no ERROR record" means none of any shape.

    ``rows_at_emit`` is every row a *separate* connection could see at that
    moment — the committed state of the store when the record was written.
    """

    event: str
    fields: dict[str, object]
    message: str
    level: int
    rows_at_emit: frozenset[tuple[str, str]]


class _JournalHandler(logging.Handler):
    """Append every purge record to the shared journal, in emission order."""

    def __init__(self, journal: Journal, engine: Engine) -> None:
        super().__init__(level=logging.NOTSET)
        self._journal = journal
        self._engine = engine

    def emit(self, record: logging.LogRecord) -> None:
        event = getattr(record, "purge_event", None)
        if event is None and record.levelno < logging.ERROR:
            return
        self._journal.events.append(  # type: ignore[arg-type]
            LogEmit(
                event=event if event is not None else UNSTRUCTURED,
                fields=dict(getattr(record, "purge_fields", {})),
                message=record.getMessage(),
                level=record.levelno,
                rows_at_emit=all_rows(self._engine),
            )
        )


#: Event name given to an ERROR-level record that is not a purge record at all.
UNSTRUCTURED = "<unstructured>"


def emits(journal: Journal) -> list[LogEmit]:
    return [event for event in journal.events if isinstance(event, LogEmit)]


def parse_line(message: str) -> tuple[str, dict[str, object]]:
    """Split a written record into its event name and the JSON object after it."""
    event, _, payload = message.partition(" ")
    parsed = json.loads(payload)
    assert isinstance(parsed, dict)
    return event, parsed


@pytest.fixture
def journal() -> Journal:
    return Journal()


@pytest.fixture
def fake_blobs(journal: Journal) -> RecordingBlobs:
    return RecordingBlobs(journal)


@pytest.fixture
def activities(store_engine: Engine, fake_blobs: RecordingBlobs) -> OcrStoreActivities:
    """The real activity shell over the test engine and the recording blob fake."""
    return OcrStoreActivities(store_engine, fake_blobs, FakeMistralOcr())  # type: ignore[arg-type]


@pytest.fixture
def purge_log(journal: Journal, store_engine: Engine) -> Iterator[logging.Logger]:
    """Journal every purge record the ``ocr.activities`` logger emits at INFO or above.

    The logger's level is INFO, as the worker's is, so a record emitted below
    INFO is not captured. Propagation is off while the fixture is live.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    handler = _JournalHandler(journal, store_engine)
    saved_level, saved_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        yield logger
    finally:
        logger.removeHandler(handler)
        logger.setLevel(saved_level)
        logger.propagate = saved_propagate


@contextmanager
def worker_format_log_file(log_file: Path) -> Iterator[None]:
    """Write the ``ocr.activities`` logger to *log_file* in the worker's format.

    A real ``logging.FileHandler`` with ``sax_platform.logging.LOG_FORMAT``,
    attached for the block and removed afterwards.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))
    saved_level, saved_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(saved_level)
        logger.propagate = saved_propagate


def call_that_must_fail(call: Callable[[], object]) -> None:
    """Run a purge whose stored-file delete is rigged to raise.

    Either the injected error escapes (possibly wrapped) or a ``failed``
    outcome comes back; anything else is a defect.
    """
    try:
        result = call()
    except Exception as exc:  # the wrapper type, if any, is the code's choice
        chain: list[BaseException] = []
        link: BaseException | None = exc
        while link is not None and link not in chain:
            chain.append(link)
            link = link.__cause__ or link.__context__
        assert any(isinstance(item, BlobDeleteError) for item in chain), chain
        return
    outcome = result.outcome if isinstance(result, OcrPurgeDocumentResult) else result
    assert isinstance(outcome, OcrPurgeFailed), outcome


def full_document(engine: Engine, blobs: RecordingBlobs, document_id: str, **kw: object) -> Seeded:
    """A marked document with all three kinds of stored file, several of each."""
    return seed_document(
        engine,
        blobs,
        document_id,
        marked=True,
        chunk_jobs=2,
        images=3,
        sources=2,
        chunk_results=1,
        **kw,  # type: ignore[arg-type]
    )


def assert_names_everything(fields: dict[str, object], doc: Seeded, *, dry_run: bool) -> None:
    """The record carries the id, the file path, the counts by kind and every key."""
    assert fields["document_id"] == doc.document_id
    assert fields["file_path"] == doc.file_path
    assert fields["counts"] == doc.counts
    assert fields["dry_run"] is dry_run
    assert sorted(fields["request_copy_keys"]) == sorted(doc.request_copy_keys)  # type: ignore[call-overload]
    assert sorted(fields["image_keys"]) == sorted(doc.image_keys)  # type: ignore[call-overload]
    assert sorted(fields["source_keys"]) == sorted(doc.source_keys)  # type: ignore[call-overload]


def logged_keys(fields: dict[str, object]) -> list[str]:
    return [
        *fields["request_copy_keys"],  # type: ignore[misc]
        *fields["image_keys"],  # type: ignore[misc]
        *fields["source_keys"],  # type: ignore[misc]
    ]


# ---------------------------------------------------------------------------
# AC16 — the intent and completion records of a real purge
# ---------------------------------------------------------------------------


class TestIntentAndCompletion:
    def test_real_purge_writes_one_intent_then_one_completion(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
    ) -> None:
        """AC16: purging a marked document writes exactly one intent record and
        then one completion record; each carries the document id, the file
        path from its ``ocr_results`` row, the counts by kind, and every
        stored-file key the purge deletes — all of them and none extra."""
        doc = full_document(store_engine, fake_blobs, "doc-1")
        seed_document(store_engine, fake_blobs, "doc-2", marked=False, images=2, sources=1)

        result = activities.purge_ocr_document("doc-1")

        assert isinstance(result.outcome, OcrPurgePurged)
        records = emits(journal)
        assert [r.event for r in records] == [PURGE_EVENT_INTENT, PURGE_EVENT_COMPLETED]
        asked_to_delete = journal.blob_deletes
        assert set(asked_to_delete) == doc.keys
        for record in records:
            assert record.level >= logging.INFO
            assert_names_everything(record.fields, doc, dry_run=False)
            assert record.fields["counts"] == result.outcome.counts.model_dump()
            keys = logged_keys(record.fields)
            assert len(keys) == len(set(keys))
            assert set(keys) == set(asked_to_delete)

    def test_intent_precedes_the_first_delete_and_completion_follows_the_commit(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
    ) -> None:
        """AC16 ordering: the intent record is written before any stored file
        is deleted (and so before any row write), with every row of the
        document still in place; the completion record is written after the
        last row write, when a separate connection can no longer see any row
        of the document — that is, after the rows commit."""
        doc = full_document(store_engine, fake_blobs, "doc-1")

        with journal.watch(store_engine, document_id="doc-1"):
            activities.purge_ocr_document("doc-1")

        kinds = [type(event) for event in journal.events]
        events = [e.event if isinstance(e, LogEmit) else None for e in journal.events]
        intent_at = events.index(PURGE_EVENT_INTENT)
        completed_at = events.index(PURGE_EVENT_COMPLETED)
        first_delete = kinds.index(BlobDelete)
        last_row_write = max(i for i, kind in enumerate(kinds) if kind is RowWrite)
        assert intent_at < first_delete, journal.events
        assert intent_at < kinds.index(RowWrite)
        assert completed_at > last_row_write, journal.events
        assert completed_at > max(i for i, kind in enumerate(kinds) if kind is BlobDelete)
        intent, completed = emits(journal)
        assert doc.rows <= intent.rows_at_emit
        assert not (doc.rows & completed.rows_at_emit)

    @pytest.mark.parametrize("position", ["first", "last"])
    def test_raising_delete_leaves_the_intent_and_no_completion_then_rerun_completes(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
        position: str,
    ) -> None:
        """AC16: when a stored-file delete raises, the intent record has
        already been written and no completion record is. The re-run then
        writes an intent record and a completion record, both still naming the
        file path and every key."""
        doc = full_document(store_engine, fake_blobs, "doc-1")
        fake_blobs.fail_on = {sorted(doc.keys)[0 if position == "first" else -1]}

        call_that_must_fail(lambda: activities.purge_ocr_document("doc-1"))

        first_run = emits(journal)
        assert [r.event for r in first_run if r.event == PURGE_EVENT_INTENT] == [PURGE_EVENT_INTENT]
        assert PURGE_EVENT_COMPLETED not in [r.event for r in first_run]
        assert first_run[0].event == PURGE_EVENT_INTENT
        assert_names_everything(first_run[0].fields, doc, dry_run=False)
        assert set(logged_keys(first_run[0].fields)) == doc.keys
        assert marks(store_engine)["doc-1"] is True

        journal.events.clear()
        fake_blobs.fail_on = set()
        result = activities.purge_ocr_document("doc-1")

        assert isinstance(result.outcome, OcrPurgePurged)
        rerun = emits(journal)
        assert [r.event for r in rerun] == [PURGE_EVENT_INTENT, PURGE_EVENT_COMPLETED]
        for record in rerun:
            assert record.fields["document_id"] == "doc-1"
            assert record.fields["file_path"] == doc.file_path
            assert set(logged_keys(record.fields)) == doc.keys
            assert set(logged_keys(record.fields)) == set(journal.blob_deletes)

    def test_two_documents_each_get_their_own_pair_of_records(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
    ) -> None:
        """AC16: the record is per document — each purged document has its own
        intent and completion, naming its own file path and only its own keys."""
        docs = [
            full_document(store_engine, fake_blobs, "doc-1"),
            seed_document(store_engine, fake_blobs, "doc-2", marked=True, images=1, sources=1),
        ]

        for doc in docs:
            activities.purge_ocr_document(doc.document_id)

        records = emits(journal)
        assert [(r.event, r.fields["document_id"]) for r in records] == [
            (PURGE_EVENT_INTENT, "doc-1"),
            (PURGE_EVENT_COMPLETED, "doc-1"),
            (PURGE_EVENT_INTENT, "doc-2"),
            (PURGE_EVENT_COMPLETED, "doc-2"),
        ]
        for record in records:
            doc = docs[0] if record.fields["document_id"] == "doc-1" else docs[1]
            assert_names_everything(record.fields, doc, dry_run=False)


# ---------------------------------------------------------------------------
# AC16 — the dry run's one record
# ---------------------------------------------------------------------------


class TestDryRunRecord:
    def test_dry_run_writes_one_planned_record_and_predicts_the_real_purge(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
    ) -> None:
        """AC16: a dry run writes exactly one record with the same fields and
        deletes nothing — no stored-file delete is requested and no row-writing
        statement runs. Its counts and keys are what the real purge of the same
        state then logs."""
        doc = full_document(store_engine, fake_blobs, "doc-1")
        rows_before = all_rows(store_engine)
        objects_before = dict(fake_blobs.objects)

        with journal.watch(store_engine):
            planned_result = activities.plan_ocr_document_purge("doc-1")

        assert isinstance(planned_result.outcome, OcrPurgePlanned)
        assert [type(e) for e in journal.events] == [LogEmit]
        (planned,) = emits(journal)
        assert planned.event == PURGE_EVENT_PLANNED
        assert planned.level >= logging.INFO
        assert_names_everything(planned.fields, doc, dry_run=True)
        assert planned.fields["counts"] == planned_result.outcome.counts.model_dump()
        assert all_rows(store_engine) == rows_before
        assert fake_blobs.objects == objects_before

        journal.events.clear()
        activities.purge_ocr_document("doc-1")

        intent, completed = emits(journal)
        for record in (intent, completed):
            assert record.fields["counts"] == planned.fields["counts"]
            assert record.fields["file_path"] == planned.fields["file_path"]
            assert sorted(logged_keys(record.fields)) == sorted(logged_keys(planned.fields))
        assert set(logged_keys(planned.fields)) == set(journal.blob_deletes)


# ---------------------------------------------------------------------------
# AC16 — skipped and refused documents
# ---------------------------------------------------------------------------


def _activity(activities: OcrStoreActivities, mode: str) -> Callable[[str], OcrPurgeDocumentResult]:
    return (
        activities.plan_ocr_document_purge if mode == "dry-run" else activities.purge_ocr_document
    )


class TestSkippedAndFailedRecords:
    @pytest.mark.parametrize("mode", ["purge", "dry-run"])
    @pytest.mark.parametrize(
        ("document_id", "reason"),
        [("doc-unmarked", OcrPurgeSkipReason.NOT_MARKED), ("ghost", OcrPurgeSkipReason.NOT_FOUND)],
    )
    def test_skipped_document_writes_one_skipped_record_and_no_intent(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
        mode: str,
        document_id: str,
        reason: OcrPurgeSkipReason,
    ) -> None:
        """AC16 (as amended): a skipped document — not marked, or not found —
        writes one skipped record carrying the reason enum's value, and no
        intent, completion or planned record."""
        seed_document(store_engine, fake_blobs, "doc-unmarked", marked=False, images=1, sources=1)

        result = _activity(activities, mode)(document_id)

        assert isinstance(result.outcome, OcrPurgeSkipped)
        assert result.outcome.reason is reason
        (record,) = emits(journal)
        assert record.event == PURGE_EVENT_SKIPPED
        assert record.fields["document_id"] == document_id
        assert record.fields["reason"] == reason.value
        assert record.fields["dry_run"] is (mode == "dry-run")
        assert journal.blob_deletes == []

    @pytest.mark.parametrize("mode", ["purge", "dry-run"])
    @pytest.mark.parametrize("shared_kind", ["image", "source", "request_copy"])
    @pytest.mark.parametrize("other_row", ["image", "source"])
    def test_shared_file_failure_writes_one_failed_record_with_the_shared_keys(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
        mode: str,
        shared_kind: str,
        other_row: str,
    ) -> None:
        """AC8 + AC16/AC17 (as resolved 2026-12-13): a document refused for a
        shared stored file — whichever kind of its files is shared, whichever
        table of the other document names it, real purge or dry run — writes
        one failed record carrying the reason and exactly the shared key, and
        no intent record (nothing is about to go). Which keys were shared is
        in this log record only; the outcome carries the reason and no key."""
        doc = seed_document(
            store_engine, fake_blobs, "doc-1", marked=True, chunk_jobs=1, images=2, sources=1
        )
        seed_document(store_engine, fake_blobs, "doc-2", marked=False, images=1, sources=1)
        shared_key = {
            "image": doc.image_keys[0],
            "source": doc.source_keys[0],
            "request_copy": doc.request_copy_keys[0],
        }[shared_kind]
        insert = _insert_image_row if other_row == "image" else _insert_source_row
        insert(store_engine, row_id="intruder", document_id="doc-2", key=shared_key)

        result = _activity(activities, mode)("doc-1")

        assert isinstance(result.outcome, OcrPurgeFailed)
        assert result.outcome.reason is OcrPurgeFailureReason.SHARED_STORED_FILE
        (record,) = emits(journal)
        assert record.event == PURGE_EVENT_FAILED
        assert record.fields["document_id"] == "doc-1"
        assert record.fields["reason"] == OcrPurgeFailureReason.SHARED_STORED_FILE.value
        assert record.fields["shared_keys"] == [shared_key]
        assert record.fields["dry_run"] is (mode == "dry-run")
        _event, written = parse_line(record.message)
        assert written["shared_keys"] == [shared_key]
        assert journal.blob_deletes == []


# ---------------------------------------------------------------------------
# AC16 — what reaches the log file
# ---------------------------------------------------------------------------

#: Control and line-breaking characters a file path could hold, by code point
#: (built with ``chr`` so this source file carries none of them).
_AWKWARD = {
    "LF": chr(0x0A),
    "CRLF": chr(0x0D) + chr(0x0A),
    "TAB": chr(0x09),
    "ESC": chr(0x1B),
    "DEL": chr(0x7F),
    "NEL": chr(0x85),
    "LINE-SEPARATOR": chr(0x2028),
}


class TestWrittenLine:
    def test_the_formatted_message_is_the_event_name_then_every_field_as_json(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
    ) -> None:
        """AC16: the fields are in the written line, not only on the record
        object. Each record's formatted message is its event name followed by
        one JSON object holding the file path, every count and every key."""
        doc = full_document(store_engine, fake_blobs, "doc-1")

        activities.plan_ocr_document_purge("doc-1")
        activities.purge_ocr_document("doc-1")

        records = emits(journal)
        assert [r.event for r in records] == [
            PURGE_EVENT_PLANNED,
            PURGE_EVENT_INTENT,
            PURGE_EVENT_COMPLETED,
        ]
        for record in records:
            event, written = parse_line(record.message)
            assert event == record.event
            assert_names_everything(written, doc, dry_run=record.event == PURGE_EVENT_PLANNED)
            assert set(logged_keys(written)) == doc.keys

    def test_a_log_file_written_in_the_workers_format_holds_the_whole_record(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        activities: OcrStoreActivities,
        tmp_path: Path,
    ) -> None:
        """AC16: what a file handler using the worker's log format
        (``sax_platform.logging.LOG_FORMAT``) writes for a purge is one line
        per record, and the intent line read back from the file names the file
        path, every count and every stored-file key."""
        doc = full_document(store_engine, fake_blobs, "doc-1")
        log_file = tmp_path / "ocr.log"
        with worker_format_log_file(log_file):
            activities.purge_ocr_document("doc-1")

        lines = log_file.read_text(encoding="utf-8").splitlines()
        intent_lines = [line for line in lines if f" {PURGE_EVENT_INTENT} " in line]
        completed_lines = [line for line in lines if f" {PURGE_EVENT_COMPLETED} " in line]
        assert len(intent_lines) == 1
        assert len(completed_lines) == 1
        assert lines.index(intent_lines[0]) < lines.index(completed_lines[0])
        for line, event in (
            (intent_lines[0], PURGE_EVENT_INTENT),
            (completed_lines[0], PURGE_EVENT_COMPLETED),
        ):
            assert _LOGGER_NAME in line
            written = json.loads(line.split(f" {event} ", 1)[1])
            assert_names_everything(written, doc, dry_run=False)
            assert set(logged_keys(written)) == doc.keys

    @pytest.mark.parametrize("name", sorted(_AWKWARD))
    def test_a_file_path_with_a_control_character_still_yields_one_line(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
        name: str,
    ) -> None:
        """AC16: a file path containing a newline or another control character
        does not break the record across lines — each written record is one
        line and has no raw control character — and the path read back out of
        the line is the path that was in the row."""
        awkward_path = f"/in/odd{_AWKWARD[name]}name.pdf"
        full_document(store_engine, fake_blobs, "doc-1", file_path=awkward_path)

        activities.plan_ocr_document_purge("doc-1")
        result = activities.purge_ocr_document("doc-1")

        assert isinstance(result.outcome, OcrPurgePurged)
        assert result.outcome.file_path == awkward_path
        records = emits(journal)
        assert len(records) == 3
        for record in records:
            assert record.message.splitlines() == [record.message]
            assert not any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in record.message)
            _event, written = parse_line(record.message)
            assert written["file_path"] == awkward_path


# ---------------------------------------------------------------------------
# Design: the pure core returns the values; only the activity shell logs
# ---------------------------------------------------------------------------


class TestCoreObserver:
    def test_core_hands_the_record_to_its_observer_before_the_first_delete(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, journal: Journal
    ) -> None:
        """Design "the pure core returns the values": the purge core hands one
        ``OcrPurgeRecord`` — id, file path, counts, keys by kind — to its
        observer, once, before any stored file is deleted."""
        doc = full_document(store_engine, fake_blobs, "doc-1")
        seen: list[tuple[OcrPurgeRecord, int]] = []

        outcome = execute_purge_document(
            store_engine,
            fake_blobs,
            "doc-1",
            on_intent=lambda record: seen.append((record, len(journal.blob_deletes))),
        )

        assert isinstance(outcome, OcrPurgePurged)
        ((record, deletes_so_far),) = seen
        assert isinstance(record, OcrPurgeRecord)
        assert deletes_so_far == 0
        assert record.document_id == "doc-1"
        assert record.file_path == doc.file_path
        assert record.counts == outcome.counts
        assert record.counts.model_dump() == doc.counts
        assert set(record.request_copy_keys) == set(doc.request_copy_keys)
        assert set(record.image_keys) == set(doc.image_keys)
        assert set(record.source_keys) == set(doc.source_keys)

    def test_plan_core_hands_the_record_to_its_observer_and_deletes_nothing(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, journal: Journal
    ) -> None:
        """Design: the dry-run core hands the same record to its observer,
        once, and deletes nothing."""
        doc = full_document(store_engine, fake_blobs, "doc-1")
        seen: list[OcrPurgeRecord] = []

        outcome = execute_plan_document_purge(
            store_engine, fake_blobs, "doc-1", on_plan=seen.append
        )

        assert isinstance(outcome, OcrPurgePlanned)
        (record,) = seen
        assert record.file_path == doc.file_path
        assert record.counts.model_dump() == doc.counts
        assert {*record.request_copy_keys, *record.image_keys, *record.source_keys} == doc.keys
        assert journal.blob_deletes == []

    @pytest.mark.parametrize("skip", ["unmarked", "ghost"])
    def test_observer_is_not_called_for_a_document_that_is_not_purged(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, skip: str
    ) -> None:
        """Design: the intent names "everything about to go" — for a skipped
        document nothing is about to go, so the observers are not called."""
        seed_document(store_engine, fake_blobs, "unmarked", marked=False, images=1)
        seen: list[OcrPurgeRecord] = []

        execute_purge_document(store_engine, fake_blobs, skip, on_intent=seen.append)
        execute_plan_document_purge(store_engine, fake_blobs, skip, on_plan=seen.append)

        assert seen == []

    def test_the_core_itself_writes_no_purge_record(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        purge_log: logging.Logger,
    ) -> None:
        """Design "only the activity shell logs (ADR-0016)": calling the cores
        directly, with no observer, emits no purge record."""
        full_document(store_engine, fake_blobs, "doc-1")

        execute_plan_document_purge(store_engine, fake_blobs, "doc-1")
        execute_purge_document(store_engine, fake_blobs, "doc-1")

        assert emits(journal) == []
        assert journal.blob_deletes != []


# ---------------------------------------------------------------------------
# AC17 — the file path rides in the outcome; the stored-file keys never do
# ---------------------------------------------------------------------------


class TestOutcomeCarriesFilePathNotKeys:
    def test_planned_and_purged_outcomes_carry_the_rows_file_path(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, activities: OcrStoreActivities
    ) -> None:
        """AC17: the planned and purged outcomes carry the document's file
        path — the one in its ``ocr_results`` row — from the core and from the
        activity alike."""
        full_document(store_engine, fake_blobs, "doc-1", file_path="/scans/2026/ledger page.pdf")
        full_document(store_engine, fake_blobs, "doc-2", file_path="/scans/2026/other.pdf")

        planned = execute_plan_document_purge(store_engine, fake_blobs, "doc-1")
        planned_by_activity = activities.plan_ocr_document_purge("doc-2").outcome
        purged = execute_purge_document(store_engine, fake_blobs, "doc-1")
        purged_by_activity = activities.purge_ocr_document("doc-2").outcome

        assert isinstance(planned, OcrPurgePlanned)
        assert isinstance(purged, OcrPurgePurged)
        assert isinstance(planned_by_activity, OcrPurgePlanned)
        assert isinstance(purged_by_activity, OcrPurgePurged)
        assert planned.file_path == purged.file_path == "/scans/2026/ledger page.pdf"
        assert (
            planned_by_activity.file_path == purged_by_activity.file_path == "/scans/2026/other.pdf"
        )

    def test_no_stored_file_key_in_a_planned_or_purged_activity_result(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, activities: OcrStoreActivities
    ) -> None:
        """AC17: no stored-file key appears in any outcome. Serialized, neither
        the plan activity's result nor the purge activity's result contains
        any of the document's keys."""
        doc = full_document(store_engine, fake_blobs, "doc-1")

        planned = activities.plan_ocr_document_purge("doc-1")
        purged = activities.purge_ocr_document("doc-1")

        assert isinstance(planned.outcome, OcrPurgePlanned)
        assert isinstance(purged.outcome, OcrPurgePurged)
        for result in (planned, purged):
            serialized = result.model_dump_json()
            assert doc.file_path in serialized
            assert [key for key in doc.keys if key in serialized] == []

    def test_no_stored_file_key_in_a_skipped_activity_result(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, activities: OcrStoreActivities
    ) -> None:
        """AC17: a skipped document's result names no stored-file key either."""
        doc = seed_document(
            store_engine, fake_blobs, "doc-1", marked=False, chunk_jobs=1, images=2, sources=1
        )

        for result in (
            activities.plan_ocr_document_purge("doc-1"),
            activities.purge_ocr_document("doc-1"),
        ):
            assert isinstance(result.outcome, OcrPurgeSkipped)
            assert [key for key in doc.keys if key in result.model_dump_json()] == []

    @pytest.mark.parametrize("mode", ["purge", "dry-run"])
    def test_no_stored_file_key_in_a_shared_file_failure_result(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        activities: OcrStoreActivities,
        mode: str,
    ) -> None:
        """AC17, read literally: "No stored-file key appears in *any* outcome
        or in the workflow result." A shared-file failure is an outcome, and
        the shared key is a stored-file key, so its serialized result must not
        contain it (the worker log's failed record carries it instead).

        Resolved by the planning session 2026-12-13 (task file, latest
        Development Note): AC17 stands without exception; the shared keys are
        in the ``ocr_purge_failed`` log record only.
        """
        doc = seed_document(store_engine, fake_blobs, "doc-1", marked=True, images=2, sources=1)
        seed_document(store_engine, fake_blobs, "doc-2", marked=False)
        _insert_image_row(
            store_engine, row_id="img-intruder", document_id="doc-2", key=doc.image_keys[0]
        )

        result = _activity(activities, mode)("doc-1")

        assert isinstance(result.outcome, OcrPurgeFailed)
        assert result.outcome.reason is OcrPurgeFailureReason.SHARED_STORED_FILE
        assert [key for key in doc.keys if key in result.model_dump_json()] == []


# ---------------------------------------------------------------------------
# AC18 — an ERROR record when a deletion fails
# ---------------------------------------------------------------------------


def _client_error(key: str) -> Exception:
    return ClientError({"Error": {"Code": "AccessDenied", "Message": key}}, "DeleteObject")


def _os_error(key: str) -> Exception:
    return FileNotFoundError(errno.ENOENT, "no such file", key)


#: Injected causes: the exception built per key, and the provider error code or
#: errno symbol the record must carry for it (None when the cause has neither).
_CAUSES: dict[str, tuple[Callable[[str], Exception], str | None]] = {
    "plain": (BlobDeleteError, None),
    "provider-code": (_client_error, "AccessDenied"),
    "errno": (_os_error, "ENOENT"),
}


def cause_chain(exc: BaseException) -> list[BaseException]:
    """*exc* and everything reachable through ``__cause__``."""
    chain: list[BaseException] = []
    link: BaseException | None = exc
    while link is not None and link not in chain:
        chain.append(link)
        link = link.__cause__
    return chain


def error_records(journal: Journal) -> list[LogEmit]:
    return [record for record in emits(journal) if record.level >= logging.ERROR]


class RowWriteError(RuntimeError):
    """The injected database failure."""


@contextmanager
def failing_row_stage(engine: Engine, mechanism: str) -> Iterator[None]:
    """Make the purge's row stage fail at the engine seam, by public event hooks.

    ``first-delete`` raises as the first ``DELETE`` statement is about to run;
    ``text-row-delete`` as the ``DELETE`` on ``ocr_results`` is (the other
    tables' deletes having run); ``commit`` as the transaction commits.
    """

    def before_execute(
        _conn: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        words = statement.split()
        if not words or words[0].upper() != "DELETE":
            return
        if mechanism == "first-delete" or (
            mechanism == "text-row-delete" and "ocr_results" in statement
        ):
            raise RowWriteError(mechanism)

    def on_commit(_conn: object) -> None:
        if mechanism == "commit":
            raise RowWriteError(mechanism)

    sa.event.listen(engine, "before_cursor_execute", before_execute)
    sa.event.listen(engine, "commit", on_commit)
    try:
        yield
    finally:
        sa.event.remove(engine, "before_cursor_execute", before_execute)
        sa.event.remove(engine, "commit", on_commit)


class TestStoredFileDeleteError:
    @pytest.mark.parametrize("cause", sorted(_CAUSES))
    @pytest.mark.parametrize("position", ["first", "middle", "last"])
    def test_one_error_record_names_the_failing_key_and_how_far_the_attempt_got(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
        position: str,
        cause: str,
    ) -> None:
        """AC18: when a stored-file delete raises — on the first, a middle or
        the last delete of the attempt — exactly one ERROR-level record is
        written, carrying the document id, the row's file path, the failing
        key, exactly the keys already deleted, exactly the keys not attempted,
        and the cause's exception type (plus the provider's error code or the
        errno symbol when the cause has one). Deleted, failing and
        not-attempted keys partition the intent record's key set."""
        doc = full_document(store_engine, fake_blobs, "doc-1")
        make_error, expected_code = _CAUSES[cause]
        total = len(doc.keys)
        fake_blobs.fail_on_call = {"first": 0, "middle": total // 2, "last": total - 1}[position]
        fake_blobs.make_error = make_error

        with pytest.raises(OcrPurgeDeleteError) as raised:
            activities.purge_ocr_document("doc-1")

        requested = journal.blob_deletes
        failing_key = requested[-1]
        accepted = requested[:-1]
        (error,) = error_records(journal)
        assert error.event == PURGE_EVENT_DELETE_FAILED
        assert error.level == logging.ERROR
        assert error.fields["document_id"] == "doc-1"
        assert error.fields["file_path"] == doc.file_path
        assert error.fields["stage"] == OcrPurgeDeleteStage.STORED_FILES.value
        assert error.fields["failed_key"] == failing_key
        assert sorted(error.fields["deleted_keys"]) == sorted(accepted)  # type: ignore[call-overload]
        assert set(error.fields["remaining_keys"]) == doc.keys - set(requested)  # type: ignore[call-overload]
        assert error.fields["error_type"] == type(make_error(failing_key)).__name__
        # The code is the provider's code or the errno *symbol* (never the bare
        # number); a cause with neither yields no ``error_code`` key at all.
        _event, written = parse_line(error.message)
        if expected_code is None:
            assert "error_code" not in error.fields
            assert "error_code" not in written
        else:
            assert error.fields["error_code"] == expected_code
            assert written["error_code"] == expected_code
        assert written == error.fields
        # deleted + failing + not attempted == the intent record's keys, no overlap.
        intent = next(r for r in emits(journal) if r.event == PURGE_EVENT_INTENT)
        parts = [
            *error.fields["deleted_keys"],  # type: ignore[misc]
            error.fields["failed_key"],
            *error.fields["remaining_keys"],  # type: ignore[misc]
        ]
        assert len(parts) == len(set(parts))
        assert set(parts) == set(logged_keys(intent.fields)) == doc.keys
        assert len(accepted) == fake_blobs.fail_on_call
        # The typed exception carries the same facts.
        assert raised.value.stage is OcrPurgeDeleteStage.STORED_FILES
        assert raised.value.failed_key == failing_key

    @pytest.mark.parametrize("position", ["first", "middle", "last"])
    def test_the_error_still_propagates_and_nothing_of_the_document_is_lost(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
        position: str,
    ) -> None:
        """AC18: the error still propagates out of the activity — the injected
        error is reachable through the raised exception's cause chain — no row
        is deleted, and the document stays marked. The intent record was
        written before the ERROR record and no completion record follows. The
        raised exception's own text names no stored-file key (AC17: it becomes
        the failed outcome's message)."""
        doc = full_document(store_engine, fake_blobs, "doc-1")
        total = len(doc.keys)
        fake_blobs.fail_on_call = {"first": 0, "middle": total // 2, "last": total - 1}[position]
        rows_before = all_rows(store_engine)

        with journal.watch(store_engine), pytest.raises(OcrPurgeDeleteError) as raised:
            activities.purge_ocr_document("doc-1")

        injected = [link for link in cause_chain(raised.value) if isinstance(link, BlobDeleteError)]
        assert len(injected) == 1
        assert raised.value.__cause__ is injected[0]
        assert journal.row_writes == []
        assert all_rows(store_engine) == rows_before
        assert marks(store_engine)["doc-1"] is True
        assert [r.event for r in emits(journal)] == [PURGE_EVENT_INTENT, PURGE_EVENT_DELETE_FAILED]
        assert [key for key in doc.keys if key in str(raised.value)] == []

    def test_each_failing_attempt_writes_one_error_record_and_a_success_writes_none(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
    ) -> None:
        """AC18: "exactly one … for that attempt" — two failing attempts write
        two ERROR records, and the attempt that then succeeds writes none."""
        doc = full_document(store_engine, fake_blobs, "doc-1")
        fake_blobs.fail_on = {sorted(doc.keys)[2]}

        for _attempt in range(2):
            with pytest.raises(OcrPurgeDeleteError):
                activities.purge_ocr_document("doc-1")

        assert [r.event for r in error_records(journal)] == [PURGE_EVENT_DELETE_FAILED] * 2

        journal.events.clear()
        fake_blobs.fail_on = set()
        result = activities.purge_ocr_document("doc-1")

        assert isinstance(result.outcome, OcrPurgePurged)
        assert error_records(journal) == []
        assert [r.event for r in emits(journal)] == [PURGE_EVENT_INTENT, PURGE_EVENT_COMPLETED]


class TestRowStageError:
    @pytest.mark.parametrize("mechanism", ["first-delete", "text-row-delete", "commit"])
    def test_row_failure_after_the_files_are_gone_writes_one_error_record(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
        mechanism: str,
    ) -> None:
        """AC18: when the row deletes (or the commit) fail after the stored
        files are gone, one ERROR-level record says every stored file was
        deleted and no row was: it identifies the row stage, lists every key
        as deleted and none as not attempted. No row is gone, the document
        stays marked, the error propagates with the injected cause, and a
        re-run completes the document."""
        doc = full_document(store_engine, fake_blobs, "doc-1")
        rows_before = all_rows(store_engine)

        with (
            failing_row_stage(store_engine, mechanism),
            pytest.raises(OcrPurgeDeleteError) as raised,
        ):
            activities.purge_ocr_document("doc-1")

        assert any(isinstance(link, RowWriteError) for link in cause_chain(raised.value))
        assert raised.value.stage is OcrPurgeDeleteStage.ROWS
        (error,) = error_records(journal)
        assert error.event == PURGE_EVENT_DELETE_FAILED
        assert error.level == logging.ERROR
        assert error.fields["document_id"] == "doc-1"
        assert error.fields["file_path"] == doc.file_path
        assert error.fields["stage"] == OcrPurgeDeleteStage.ROWS.value
        assert set(error.fields["deleted_keys"]) == doc.keys  # type: ignore[call-overload]
        assert error.fields["remaining_keys"] == []
        assert error.fields.get("failed_key") is None
        assert error.fields["error_type"] == RowWriteError.__name__
        assert set(journal.blob_deletes) == doc.keys
        assert all_rows(store_engine) == rows_before
        assert marks(store_engine)["doc-1"] is True
        events = [r.event for r in emits(journal)]
        assert events == [PURGE_EVENT_INTENT, PURGE_EVENT_DELETE_FAILED]

        journal.events.clear()
        result = activities.purge_ocr_document("doc-1")

        assert isinstance(result.outcome, OcrPurgePurged)
        assert error_records(journal) == []
        assert not (doc.rows & all_rows(store_engine))


class TestNoErrorRecordWithoutAFailure:
    def test_purge_dry_run_skip_and_refusal_write_no_error_record(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: logging.Logger,
    ) -> None:
        """AC18: a purge with no failure writes no ERROR record — and neither
        does a dry run, a skipped document (not marked, not found) or a
        shared-file refusal, none of which is a failed deletion."""
        full_document(store_engine, fake_blobs, "doc-ok")
        seed_document(store_engine, fake_blobs, "doc-unmarked", marked=False, images=1)
        shared = seed_document(store_engine, fake_blobs, "doc-shared", marked=True, images=1)
        _insert_image_row(
            store_engine,
            row_id="img-intruder",
            document_id="doc-unmarked",
            key=shared.image_keys[0],
        )

        kinds = []
        for document_id in ("doc-ok", "doc-unmarked", "ghost", "doc-shared"):
            kinds.append(type(activities.plan_ocr_document_purge(document_id).outcome))
        for document_id in ("doc-ok", "doc-unmarked", "ghost", "doc-shared"):
            kinds.append(type(activities.purge_ocr_document(document_id).outcome))

        assert kinds == [
            OcrPurgePlanned,
            OcrPurgeSkipped,
            OcrPurgeSkipped,
            OcrPurgeFailed,
            OcrPurgePurged,
            OcrPurgeSkipped,
            OcrPurgeSkipped,
            OcrPurgeFailed,
        ]
        assert emits(journal) != []
        assert error_records(journal) == []
        assert PURGE_EVENT_DELETE_FAILED not in [r.event for r in emits(journal)]


class TestErrorWrittenLine:
    def test_the_error_line_in_a_worker_format_log_file_holds_the_whole_record(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        tmp_path: Path,
    ) -> None:
        """AC18: the ERROR record reaches the log file as one line at ERROR
        level — the event name, then a JSON object with the document id, the
        file path, the failing key, the deleted and not-attempted keys and the
        cause's type and code."""
        doc = full_document(store_engine, fake_blobs, "doc-1")
        fake_blobs.fail_on_call = 3
        fake_blobs.make_error = _client_error
        log_file = tmp_path / "ocr.log"

        with worker_format_log_file(log_file), pytest.raises(OcrPurgeDeleteError):
            activities.purge_ocr_document("doc-1")

        lines = log_file.read_text(encoding="utf-8").splitlines()
        error_lines = [line for line in lines if f" {PURGE_EVENT_DELETE_FAILED} " in line]
        assert len(error_lines) == 1
        assert [line for line in lines if " ERROR " in line] == error_lines
        assert [line for line in lines if f" {PURGE_EVENT_COMPLETED} " in line] == []
        intent_lines = [line for line in lines if f" {PURGE_EVENT_INTENT} " in line]
        assert len(intent_lines) == 1
        assert lines.index(intent_lines[0]) < lines.index(error_lines[0])
        prefix, payload = error_lines[0].split(f" {PURGE_EVENT_DELETE_FAILED} ", 1)
        assert "ERROR" in prefix.split()
        written = json.loads(payload)
        requested = journal.blob_deletes
        assert written["document_id"] == "doc-1"
        assert written["file_path"] == doc.file_path
        assert written["stage"] == OcrPurgeDeleteStage.STORED_FILES.value
        assert written["failed_key"] == requested[-1]
        assert sorted(written["deleted_keys"]) == sorted(requested[:-1])
        assert set(written["remaining_keys"]) == doc.keys - set(requested)
        assert written["error_type"] == "ClientError"
        assert written["error_code"] == "AccessDenied"
