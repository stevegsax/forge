"""``ocr purge`` — the two owner rulings of 2026-12-13.

Source of truth: the Development Note "Owner rulings on the two open
questions" in ``development-plans/tasks/ocr-purge-marked-documents.md``:

1. **Chunks go with the document.** Image rows, source rows and job lines
   filed under a chunk id of the marked document (``D__chunk_N``) are purged
   with it, and so are their stored files.
2. **A row with no document id is never removed.** And, by the planning
   session's reading: a stored-file key of the marked document that a
   no-document-id row also names counts as shared, so the document is refused
   and nothing is deleted.

Same seam and instruments as ``test_purge.py`` / ``test_purge_record.py``: the
real activity methods over a migrated store engine and the recording blob
fake, one journal for stored-file deletes, row writes and log records.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from test_purge import (
    Journal,
    RecordingBlobs,
    Seeded,
    _insert_image_row,
    _insert_source_row,
    all_rows,
    marks,
    seed_document,
)
from test_purge_record import LogEmit, _JournalHandler, emits, logged_keys, parse_line

from ocr.activities import (
    PURGE_EVENT_COMPLETED,
    PURGE_EVENT_FAILED,
    PURGE_EVENT_INTENT,
    PURGE_EVENT_PLANNED,
    OcrStoreActivities,
)
from ocr.models import (
    OcrPurgeFailed,
    OcrPurgeFailureReason,
    OcrPurgePlanned,
    OcrPurgePurged,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from sqlalchemy import Engine

    from ocr.models import OcrPurgeDocumentResult


@pytest.fixture
def journal() -> Journal:
    return Journal()


@pytest.fixture
def fake_blobs(journal: Journal) -> RecordingBlobs:
    return RecordingBlobs(journal)


@pytest.fixture
def activities(store_engine: Engine, fake_blobs: RecordingBlobs) -> OcrStoreActivities:
    from sax_platform.testing import FakeMistralOcr

    return OcrStoreActivities(store_engine, fake_blobs, FakeMistralOcr())  # type: ignore[arg-type]


@pytest.fixture
def purge_log(journal: Journal, store_engine: Engine) -> Iterator[None]:
    """Journal every purge record ``ocr.activities`` emits (propagation off)."""
    import logging

    logger = logging.getLogger("ocr.activities")
    handler = _JournalHandler(journal, store_engine)
    saved_level, saved_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(saved_level)
        logger.propagate = saved_propagate


def _activity(activities: OcrStoreActivities, mode: str) -> Callable[[str], OcrPurgeDocumentResult]:
    return (
        activities.plan_ocr_document_purge if mode == "dry-run" else activities.purge_ocr_document
    )


@pytest.fixture
def held(store_engine: Engine, fake_blobs: RecordingBlobs) -> Callable[..., str]:
    """Insert one image or source row naming a stored file, and store the file.

    Returns the key. ``document_id`` may be a chunk id, empty, or None (source
    rows only — the image table's column is not nullable).
    """

    def _held(table: str, row_id: str, document_id: str | None, key: str | None = None) -> str:
        key = f"{table}/{row_id}" if key is None else key
        insert = _insert_image_row if table == "images" else _insert_source_row
        insert(store_engine, row_id=row_id, document_id=document_id, key=key)  # type: ignore[arg-type]
        fake_blobs.put(key, b"x", "application/octet-stream")
        return key

    return _held


def _with_chunk_rows(
    engine: Engine,
    blobs: RecordingBlobs,
    held: Callable[..., str],
    document_id: str,
    *,
    marked: bool,
) -> tuple[Seeded, set[str], set[tuple[str, str]]]:
    """A document whose two chunks each have a job line, an image row and a source row.

    Returns the base seeding, the chunk rows' stored-file keys (images and
    sources; the chunk job lines' request copies are in the base seeding), and
    the chunk image/source rows.
    """
    base = seed_document(
        engine, blobs, document_id, marked=marked, chunk_jobs=2, images=1, sources=1
    )
    chunk_keys: set[str] = set()
    chunk_rows: set[tuple[str, str]] = set()
    for n in (0, 1):
        chunk_id = f"{document_id}__chunk_{n}"
        chunk_keys.add(held("images", f"cimg-{document_id}-{n}", chunk_id))
        chunk_keys.add(held("sources", f"csrc-{document_id}-{n}", chunk_id))
        chunk_rows.add(("ocr_images", f"cimg-{document_id}-{n}"))
        chunk_rows.add(("ocr_file_content_blobs", f"csrc-{document_id}-{n}"))
    return base, chunk_keys, chunk_rows


#: What the ruling says a document seeded by ``_with_chunk_rows`` holds: its own
#: job line, image row and source row, plus one of each per chunk (two chunks).
_COUNTS_WITH_CHUNKS = {
    "job_status_rows": 3,
    "image_rows": 3,
    "source_rows": 3,
    "request_copy_files": 3,
    "image_files": 3,
    "source_files": 3,
    "chunk_result_rows": 0,
}


# ---------------------------------------------------------------------------
# Ruling 1 — chunks go with the document
# ---------------------------------------------------------------------------


class TestChunksGoWithTheDocument:
    def test_rows_and_stored_files_under_chunk_ids_are_purged_with_the_document(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: None,
        held: Callable[..., str],
    ) -> None:
        """Ruling 1: a purge of marked D deletes the image rows, source rows
        and job lines filed under ``D__chunk_0`` and ``D__chunk_1``, and their
        stored files — the images' and sources' keys and each chunk job line's
        request copy. The counts include them, the dry run predicts the same
        counts, and the intent record lists their keys."""
        base, chunk_keys, chunk_rows = _with_chunk_rows(
            store_engine, fake_blobs, held, "D", marked=True
        )
        every_key = base.keys | chunk_keys
        assert len(every_key) == 9
        assert {"ocr-request-req-D-c0", "ocr-request-req-D-c1"} <= every_key

        planned = activities.plan_ocr_document_purge("D")

        assert isinstance(planned.outcome, OcrPurgePlanned)
        assert planned.outcome.counts.model_dump() == _COUNTS_WITH_CHUNKS
        assert journal.blob_deletes == []
        assert all_rows(store_engine) == base.rows | chunk_rows

        purged = activities.purge_ocr_document("D")

        assert isinstance(purged.outcome, OcrPurgePurged)
        assert purged.outcome.counts.model_dump() == _COUNTS_WITH_CHUNKS
        assert purged.outcome.counts == planned.outcome.counts
        assert all_rows(store_engine) == frozenset()
        assert fake_blobs.objects == {}
        assert set(journal.blob_deletes) == every_key
        records = {record.event: record for record in emits(journal)}
        assert set(records) == {PURGE_EVENT_PLANNED, PURGE_EVENT_INTENT, PURGE_EVENT_COMPLETED}
        for record in records.values():
            assert set(logged_keys(record.fields)) == every_key
            assert record.fields["counts"] == _COUNTS_WITH_CHUNKS
            _event, written = parse_line(record.message)
            assert set(logged_keys(written)) == every_key

    def test_near_miss_neighbours_of_the_chunk_ids_keep_everything(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        held: Callable[..., str],
    ) -> None:
        """Ruling 1's edge: only D's own chunk ids go. Rows filed under
        ``D__chunk_1x`` (not a chunk id), and under ``Dx__chunk_0`` /
        ``Dx__chunk_1`` belonging to the unmarked document ``Dx``, keep every
        row and every stored file, and are not counted."""
        base, chunk_keys, _chunk_rows = _with_chunk_rows(
            store_engine, fake_blobs, held, "D", marked=True
        )
        other, other_chunk_keys, other_chunk_rows = _with_chunk_rows(
            store_engine, fake_blobs, held, "Dx", marked=False
        )
        almost = seed_document(
            store_engine, fake_blobs, "D__chunk_1x", marked=False, images=1, sources=1
        )
        kept_rows = other.rows | other_chunk_rows | almost.rows
        kept_keys = other.keys | other_chunk_keys | almost.keys

        result = activities.purge_ocr_document("D")

        assert isinstance(result.outcome, OcrPurgePurged)
        assert result.outcome.counts.model_dump() == _COUNTS_WITH_CHUNKS
        assert all_rows(store_engine) == kept_rows
        assert set(fake_blobs.objects) == kept_keys
        assert set(journal.blob_deletes) == base.keys | chunk_keys
        assert marks(store_engine) == {"Dx": False, "D__chunk_1x": False}

    def test_chunk_rows_of_an_unmarked_document_are_untouched_by_anothers_purge(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        held: Callable[..., str],
    ) -> None:
        """Ruling 1 with AC3: chunk-filed rows belong to their own document —
        purging marked ``E`` leaves the chunk-filed rows and files of unmarked
        ``D`` alone."""
        d_base, d_chunk_keys, d_chunk_rows = _with_chunk_rows(
            store_engine, fake_blobs, held, "D", marked=False
        )
        e_base = seed_document(store_engine, fake_blobs, "E", marked=True, images=1, sources=1)

        activities.purge_ocr_document("E")

        assert all_rows(store_engine) == d_base.rows | d_chunk_rows
        assert set(fake_blobs.objects) == d_base.keys | d_chunk_keys
        assert set(journal.blob_deletes) == e_base.keys


# ---------------------------------------------------------------------------
# Ruling 2 — a row with no document id is never removed
# ---------------------------------------------------------------------------


class TestRowsWithNoDocumentId:
    @pytest.mark.parametrize("mode", ["purge", "dry-run"])
    def test_no_document_id_rows_are_untouched_and_not_counted(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        held: Callable[..., str],
        mode: str,
    ) -> None:
        """Ruling 2(a): source rows with a NULL ``document_id`` and image rows
        with an empty one, beside a marked document, are untouched by its
        purge — the rows stay, their stored files stay and are never requested
        for deletion — and they are not counted among its holdings."""
        doc = seed_document(
            store_engine, fake_blobs, "D", marked=True, chunk_jobs=1, images=2, sources=1
        )
        orphan_keys = {
            held("sources", "src-null-1", None),
            held("sources", "src-null-2", None),
            held("sources", "src-empty", ""),
            held("images", "img-empty-1", ""),
            held("images", "img-empty-2", ""),
        }
        orphan_rows = all_rows(store_engine) - doc.rows
        assert len(orphan_rows) == 5

        result = _activity(activities, mode)("D")

        assert result.outcome.kind == ("planned" if mode == "dry-run" else "purged")
        assert result.outcome.counts.model_dump() == doc.counts  # type: ignore[union-attr]
        assert orphan_rows <= all_rows(store_engine)
        assert orphan_keys <= set(fake_blobs.objects)
        assert not (orphan_keys & set(journal.blob_deletes))
        if mode == "purge":
            assert all_rows(store_engine) == orphan_rows
            assert set(fake_blobs.objects) == orphan_keys
            assert set(journal.blob_deletes) == doc.keys

    @pytest.mark.parametrize("mode", ["purge", "dry-run"])
    @pytest.mark.parametrize(
        ("table", "no_id"),
        [("sources", None), ("sources", ""), ("images", "")],
        ids=["source-null", "source-empty", "image-empty"],
    )
    @pytest.mark.parametrize("shared_kind", ["image", "source", "request_copy"])
    def test_key_also_named_by_a_no_document_id_row_refuses_the_document(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        activities: OcrStoreActivities,
        purge_log: None,
        held: Callable[..., str],
        mode: str,
        table: str,
        no_id: str | None,
        shared_kind: str,
    ) -> None:
        """Ruling 2(b) (planning-session reading): a stored-file key of marked
        D that a no-document-id row also names counts as shared. D is refused
        with the shared-stored-file reason, nothing of D is deleted, the no-id
        row and the file are untouched, and the ``ocr_purge_failed`` record
        carries the key."""
        doc = seed_document(
            store_engine, fake_blobs, "D", marked=True, chunk_jobs=1, images=2, sources=1
        )
        shared_key = {
            "image": doc.image_keys[0],
            "source": doc.source_keys[0],
            "request_copy": doc.request_copy_keys[0],
        }[shared_kind]
        held(table, "no-id-row", no_id, shared_key)
        rows_before = all_rows(store_engine)
        objects_before = dict(fake_blobs.objects)

        with journal.watch(store_engine):
            result = _activity(activities, mode)("D")

        assert isinstance(result.outcome, OcrPurgeFailed)
        assert result.outcome.reason is OcrPurgeFailureReason.SHARED_STORED_FILE
        assert journal.blob_deletes == []
        assert journal.row_writes == []
        assert all_rows(store_engine) == rows_before
        assert fake_blobs.objects == objects_before
        assert marks(store_engine)["D"] is True
        records = [e for e in journal.events if isinstance(e, LogEmit)]
        assert [r.event for r in records] == [PURGE_EVENT_FAILED]
        assert records[0].fields["shared_keys"] == [shared_key]
        assert records[0].fields["document_id"] == "D"
        assert shared_key not in result.model_dump_json()
