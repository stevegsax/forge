"""``ocr purge`` at the store/activity seam — authored from the acceptance criteria.

Source of truth: ``development-plans/tasks/ocr-purge-marked-documents.md``
(AC1-AC10) plus the two binding amendments (leftover chunk text rows are purged
and counted as ``chunk_result_rows``; the document's own text row still goes
last). Expected values come from that file, never from the implementation.

Every test drives the injected seam — ``execute_list_marked_documents``,
``execute_plan_document_purge``, ``execute_purge_document`` — with a real
migrated store engine and :class:`RecordingBlobs`, an in-memory stand-in for
the blob client. One :class:`Journal` receives, in the order they happen, every
stored-file delete the blob client is asked for and every row-writing SQL
statement the engine is asked to run; the ordering clauses of AC4 are asserted
on that single sequence.

The ``postgres``-marked test at the bottom is the lock half of AC6: the row
lock is a no-op on SQLite, so it runs on the shared ``forge_test`` database.
"""

from __future__ import annotations

import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest
import sqlalchemy as sa
from sax_platform.testing import (
    FORGE_TEST_DB_URL_ENV,
    FORGE_TRUST_TEST_DB_URL,
    reset_public_schema,
    resolve_test_database_url,
)

from ocr.activities import (
    execute_list_marked_documents,
    execute_plan_document_purge,
    execute_purge_document,
)
from ocr.models import (
    OcrPurgeFailed,
    OcrPurgeFailureReason,
    OcrPurgePlanned,
    OcrPurgePurged,
    OcrPurgeSkipped,
    OcrPurgeSkipReason,
)
from ocr.store import (
    Base,
    FileContentBlob,
    OcrImage,
    OcrJobStatus,
    OcrResult,
    clear_ocr_removal_mark,
    run_migrations,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from sqlalchemy import Connection, Engine

_RESULTS = Base.metadata.tables[OcrResult.__tablename__]
_JOBS = Base.metadata.tables[OcrJobStatus.__tablename__]
_IMAGES = Base.metadata.tables[OcrImage.__tablename__]
_SOURCES = Base.metadata.tables[FileContentBlob.__tablename__]

#: Each table ocr keeps per document, with the column that identifies a row.
_ROW_KEYS: tuple[tuple[sa.Table, str], ...] = (
    (_RESULTS, "document_id"),
    (_JOBS, "request_id"),
    (_IMAGES, "id"),
    (_SOURCES, "id"),
)

_ROW_WRITE = re.compile(
    r"\s*(DELETE|UPDATE|INSERT)\b(?:\s+(?:FROM|INTO))?\s+\"?(\w+)", re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Test doubles and observation
# ---------------------------------------------------------------------------


class BlobDeleteError(RuntimeError):
    """The injected stored-file delete failure."""


@dataclass(frozen=True, slots=True, kw_only=True)
class BlobDelete:
    """The blob client was asked to delete *key*."""

    key: str


@dataclass(frozen=True, slots=True, kw_only=True)
class RowWrite:
    """The engine was asked to run a row-writing statement on *table*.

    ``own_row_present`` is whether the watched document's ``ocr_results`` row
    was still visible on the same connection just before the statement ran
    (None when no document is being watched).
    """

    verb: str
    table: str
    own_row_present: bool | None


@dataclass(slots=True)
class Journal:
    """One ordered record of stored-file deletes and row-writing statements."""

    events: list[BlobDelete | RowWrite] = field(default_factory=list)

    @property
    def blob_deletes(self) -> list[str]:
        return [e.key for e in self.events if isinstance(e, BlobDelete)]

    @property
    def row_writes(self) -> list[RowWrite]:
        return [e for e in self.events if isinstance(e, RowWrite)]

    @contextmanager
    def watch(self, engine: Engine, *, document_id: str | None = None) -> Iterator[None]:
        """Record every row-writing statement *engine* runs while the block is open."""

        def before(
            conn: Connection,
            _cursor: object,
            statement: str,
            _parameters: object,
            _context: object,
            _executemany: bool,
        ) -> None:
            matched = _ROW_WRITE.match(statement)
            if matched is None:
                return
            present: bool | None = None
            if document_id is not None:
                count = conn.execute(
                    sa.select(sa.func.count())
                    .select_from(_RESULTS)
                    .where(_RESULTS.c.document_id == document_id)
                ).scalar_one()
                present = count > 0
            self.events.append(
                RowWrite(
                    verb=matched.group(1).upper(),
                    table=matched.group(2).lower(),
                    own_row_present=present,
                )
            )

        sa.event.listen(engine, "before_cursor_execute", before)
        try:
            yield
        finally:
            sa.event.remove(engine, "before_cursor_execute", before)


class RecordingBlobs:
    """In-memory stand-in for ``S3Blobs``: holds objects, journals every delete.

    ``delete`` of a key that is not held succeeds, as S3's does. A key in
    ``fail_on`` raises :class:`BlobDeleteError` and stays held. ``gate`` — when
    set — makes ``delete`` announce itself on ``entered`` and then block until
    the gate opens (the Postgres lock test holds a purge open with it).

    ``fail_on_call`` — when set — makes the Nth delete request (counted from 0)
    raise, whatever its key. ``make_error`` builds the exception raised for a
    failing key (:class:`BlobDeleteError` unless replaced).
    """

    def __init__(self, journal: Journal, *, gate: threading.Event | None = None) -> None:
        self.journal = journal
        self.objects: dict[str, bytes] = {}
        self.fail_on: set[str] = set()
        self.fail_on_call: int | None = None
        self.make_error: Callable[[str], Exception] = BlobDeleteError
        self.delete_calls = 0
        self.gate = gate
        self.entered = threading.Event()

    def build_key(self, blob_id: str) -> str:
        return blob_id

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self.objects[key] = data

    def get(self, key: str) -> bytes:
        return self.objects[key]

    def delete(self, key: str) -> None:
        self.journal.events.append(BlobDelete(key=key))
        if self.gate is not None:
            self.entered.set()
            if not self.gate.wait(timeout=60):
                raise BlobDeleteError(f"gate never opened for {key}")
        call_index = self.delete_calls
        self.delete_calls += 1
        if key in self.fail_on or call_index == self.fail_on_call:
            raise self.make_error(key)
        self.objects.pop(key, None)


@pytest.fixture
def journal() -> Journal:
    return Journal()


@pytest.fixture
def fake_blobs(journal: Journal) -> RecordingBlobs:
    return RecordingBlobs(journal)


# ---------------------------------------------------------------------------
# Seeding and state reads
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class Seeded:
    """What was put in place for one document, and what the spec says it holds."""

    document_id: str
    file_path: str
    rows: frozenset[tuple[str, str]]
    request_copy_keys: tuple[str, ...]
    image_keys: tuple[str, ...]
    source_keys: tuple[str, ...]
    counts: dict[str, int]

    @property
    def keys(self) -> frozenset[str]:
        return frozenset((*self.request_copy_keys, *self.image_keys, *self.source_keys))


def _result_row(
    document_id: str, *, marked: bool, file_path: str | None = None
) -> dict[str, object]:
    return {
        "document_id": document_id,
        "file_path": f"/in/{document_id}.pdf" if file_path is None else file_path,
        "text": f"text of {document_id}",
        "page_count": 1,
        "model_name": "test-model",
        "input_tokens": 1,
        "output_tokens": 1,
        "batch_id": f"batch-{document_id}",
        "workflow_id": f"wf-{document_id}",
        "marked_for_removal": marked,
    }


def seed_document(
    engine: Engine,
    blobs: RecordingBlobs,
    document_id: str,
    *,
    marked: bool,
    own_job: bool = True,
    chunk_jobs: int = 0,
    images: int = 0,
    sources: int = 1,
    chunk_results: int = 0,
    file_path: str | None = None,
) -> Seeded:
    """Create one document as the task file's Background describes it.

    Its text row; one job line for the document itself and one per chunk id
    (``<id>__chunk_N``); a request copy stored as ``ocr-request-<request_id>``
    for every job line; image rows and source rows each naming one stored
    file; and, optionally, leftover chunk text rows (``<id>__chunk_N``).
    """
    result_rows = [_result_row(document_id, marked=marked, file_path=file_path)]
    result_rows += [
        _result_row(f"{document_id}__chunk_{n}", marked=False) for n in range(chunk_results)
    ]
    job_lines = [(f"req-{document_id}", document_id)] if own_job else []
    job_lines += [
        (f"req-{document_id}-c{n}", f"{document_id}__chunk_{n}") for n in range(chunk_jobs)
    ]
    image_rows = [
        (f"img-{document_id}-{i}", f"images/{document_id}/{i}.png") for i in range(images)
    ]
    source_rows = [(f"src-{document_id}-{i}", f"uploads/{document_id}/{i}") for i in range(sources)]
    request_copy_keys = tuple(blobs.build_key(f"ocr-request-{rid}") for rid, _ in job_lines)

    with engine.begin() as conn:
        conn.execute(sa.insert(_RESULTS), result_rows)
        if job_lines:
            conn.execute(
                sa.insert(_JOBS),
                [
                    {"request_id": rid, "document_id": doc, "file_path": "", "status": "succeeded"}
                    for rid, doc in job_lines
                ],
            )
        if image_rows:
            conn.execute(
                sa.insert(_IMAGES),
                [
                    {
                        "id": row_id,
                        "document_id": document_id,
                        "page_index": index,
                        "original_image_id": f"orig-{index}",
                        "s3_key": key,
                        "mime_type": "image/png",
                        "file_size_bytes": 3,
                    }
                    for index, (row_id, key) in enumerate(image_rows)
                ],
            )
        if source_rows:
            conn.execute(
                sa.insert(_SOURCES),
                [
                    {
                        "id": row_id,
                        "document_id": document_id,
                        "s3_key": key,
                        "mime_type": "application/pdf",
                        "file_size_bytes": 3,
                    }
                    for row_id, key in source_rows
                ],
            )

    for key in request_copy_keys:
        blobs.put(key, b"req", "application/json")
    for _row_id, key in image_rows:
        blobs.put(key, b"img", "image/png")
    for _row_id, key in source_rows:
        blobs.put(key, b"src", "application/pdf")

    rows = frozenset(
        [(_RESULTS.name, str(row["document_id"])) for row in result_rows]
        + [(_JOBS.name, rid) for rid, _ in job_lines]
        + [(_IMAGES.name, row_id) for row_id, _ in image_rows]
        + [(_SOURCES.name, row_id) for row_id, _ in source_rows]
    )
    return Seeded(
        document_id=document_id,
        file_path=str(result_rows[0]["file_path"]),
        rows=rows,
        request_copy_keys=request_copy_keys,
        image_keys=tuple(key for _, key in image_rows),
        source_keys=tuple(key for _, key in source_rows),
        counts={
            "job_status_rows": len(job_lines),
            "image_rows": len(image_rows),
            "source_rows": len(source_rows),
            "request_copy_files": len(request_copy_keys),
            "image_files": len(image_rows),
            "source_files": len(source_rows),
            "chunk_result_rows": chunk_results,
        },
    )


def all_rows(engine: Engine) -> frozenset[tuple[str, str]]:
    """Every row in the four per-document tables, as ``(table, row key)``."""
    found: set[tuple[str, str]] = set()
    with engine.connect() as conn:
        for table, key_column in _ROW_KEYS:
            for value in conn.execute(sa.select(table.c[key_column])).scalars():
                found.add((table.name, value))
    return frozenset(found)


def marks(engine: Engine) -> dict[str, bool]:
    """``document_id`` to its mark, for every text row."""
    with engine.connect() as conn:
        return {
            document_id: bool(marked)
            for document_id, marked in conn.execute(
                sa.select(_RESULTS.c.document_id, _RESULTS.c.marked_for_removal)
            )
        }


def purge_that_must_fail(engine: Engine, blobs: RecordingBlobs, document_id: str) -> None:
    """Run one purge whose stored-file delete is rigged to raise.

    The spec lets the activity raise (the workflow turns a final failure into
    the ``failed`` outcome) — so either the injected error escapes, possibly
    wrapped, or a ``failed`` outcome comes back. Anything else is a defect.
    """
    try:
        outcome = execute_purge_document(engine, blobs, document_id)
    except Exception as exc:  # the wrapper type, if any, is the code's choice
        chain: list[BaseException] = []
        link: BaseException | None = exc
        while link is not None and link not in chain:
            chain.append(link)
            link = link.__cause__ or link.__context__
        assert any(isinstance(item, BlobDeleteError) for item in chain), chain
        return
    assert isinstance(outcome, OcrPurgeFailed), outcome
    assert outcome.document_id == document_id


def rich(engine: Engine, blobs: RecordingBlobs, document_id: str, *, marked: bool) -> Seeded:
    """A document holding at least two of every kind of thing ocr keeps."""
    return seed_document(
        engine, blobs, document_id, marked=marked, chunk_jobs=2, images=3, sources=1
    )


# ---------------------------------------------------------------------------
# AC1 / AC10 — the listing
# ---------------------------------------------------------------------------


class TestListing:
    def test_empty_store_lists_nothing(self, store_engine: Engine) -> None:
        """AC1: with no documents at all there is nothing due."""
        assert execute_list_marked_documents(store_engine) == []

    def test_unmarked_documents_are_not_listed(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, journal: Journal
    ) -> None:
        """AC1: with no *marked* document the work list is empty, so a purge
        over it deletes nothing."""
        rich(store_engine, fake_blobs, "doc-a", marked=False)
        rich(store_engine, fake_blobs, "doc-b", marked=False)
        before_rows = all_rows(store_engine)
        before_objects = dict(fake_blobs.objects)

        with journal.watch(store_engine):
            listed = execute_list_marked_documents(store_engine)
            outcomes = [execute_purge_document(store_engine, fake_blobs, d) for d in listed]

        assert listed == []
        assert outcomes == []
        assert journal.events == []
        assert all_rows(store_engine) == before_rows
        assert fake_blobs.objects == before_objects

    def test_each_marked_document_is_listed_once_in_order(
        self, store_engine: Engine, fake_blobs: RecordingBlobs
    ) -> None:
        """AC10 (and Design: the listing is ordered): every marked document
        appears exactly once, however many job lines, chunk job lines, images
        or leftover chunk text rows it has; unmarked documents do not appear."""
        seed_document(store_engine, fake_blobs, "doc-c", marked=True, chunk_jobs=3, images=2)
        seed_document(store_engine, fake_blobs, "doc-a", marked=True, chunk_results=2)
        seed_document(store_engine, fake_blobs, "doc-b", marked=True, own_job=False, sources=0)
        seed_document(store_engine, fake_blobs, "doc-d", marked=False, chunk_jobs=1, images=1)

        assert execute_list_marked_documents(store_engine) == ["doc-a", "doc-b", "doc-c"]


# ---------------------------------------------------------------------------
# AC2 — a purge deletes everything the marked document holds
# ---------------------------------------------------------------------------


class TestPurgeDeletesEverything:
    def test_rows_and_stored_files_of_a_marked_document_are_all_deleted(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, journal: Journal
    ) -> None:
        """AC2: the text row, every job line (chunk ids included), every image
        row, every linked source row, and the stored upload, every stored image
        and every request copy are gone; the outcome is ``purged`` with the
        counts by kind."""
        doc = rich(store_engine, fake_blobs, "doc-1", marked=True)

        outcome = execute_purge_document(store_engine, fake_blobs, "doc-1")

        assert isinstance(outcome, OcrPurgePurged)
        assert outcome.document_id == "doc-1"
        assert outcome.counts.model_dump() == doc.counts
        assert all_rows(store_engine) == frozenset()
        assert fake_blobs.objects == {}
        assert set(journal.blob_deletes) == doc.keys

    def test_each_kind_of_stored_file_is_deleted(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, journal: Journal
    ) -> None:
        """AC2: named by kind — the stored upload, every stored image, and one
        request copy per job line (the document's own and each chunk's)."""
        doc = seed_document(
            store_engine, fake_blobs, "doc-1", marked=True, chunk_jobs=2, images=2, sources=1
        )

        execute_purge_document(store_engine, fake_blobs, "doc-1")

        deleted = set(journal.blob_deletes)
        assert set(doc.source_keys) <= deleted
        assert set(doc.image_keys) <= deleted
        assert set(doc.request_copy_keys) <= deleted
        assert set(doc.request_copy_keys) == {
            "ocr-request-req-doc-1",
            "ocr-request-req-doc-1-c0",
            "ocr-request-req-doc-1-c1",
        }

    def test_document_with_only_a_text_row_is_purged(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, journal: Journal
    ) -> None:
        """AC2 at its floor: a marked document holding nothing but its text row
        is purged, with every count zero and no stored-file delete."""
        doc = seed_document(
            store_engine, fake_blobs, "doc-1", marked=True, own_job=False, sources=0
        )

        outcome = execute_purge_document(store_engine, fake_blobs, "doc-1")

        assert isinstance(outcome, OcrPurgePurged)
        assert outcome.counts.model_dump() == doc.counts
        assert all_rows(store_engine) == frozenset()
        assert journal.blob_deletes == []

    def test_leftover_chunk_text_rows_are_deleted_and_counted(
        self, store_engine: Engine, fake_blobs: RecordingBlobs
    ) -> None:
        """Amendment (chunk text rows): ``ocr_results`` rows ``D__chunk_N`` are
        deleted with D and counted in ``chunk_result_rows``."""
        doc = seed_document(
            store_engine, fake_blobs, "doc-1", marked=True, chunk_jobs=2, images=1, chunk_results=2
        )
        assert (_RESULTS.name, "doc-1__chunk_0") in doc.rows
        assert (_RESULTS.name, "doc-1__chunk_1") in doc.rows

        outcome = execute_purge_document(store_engine, fake_blobs, "doc-1")

        assert isinstance(outcome, OcrPurgePurged)
        assert outcome.counts.chunk_result_rows == 2
        assert outcome.counts.model_dump() == doc.counts
        assert all_rows(store_engine) == frozenset()

    def test_no_leftover_chunk_text_rows_counts_zero(
        self, store_engine: Engine, fake_blobs: RecordingBlobs
    ) -> None:
        """Amendment (chunk text rows): the count is of leftover chunk text
        rows only — chunk *job lines* do not raise it."""
        seed_document(store_engine, fake_blobs, "doc-1", marked=True, chunk_jobs=3)

        outcome = execute_purge_document(store_engine, fake_blobs, "doc-1")

        assert isinstance(outcome, OcrPurgePurged)
        assert outcome.counts.chunk_result_rows == 0
        assert outcome.counts.job_status_rows == 4


# ---------------------------------------------------------------------------
# AC3 — nothing of an unmarked document is touched
# ---------------------------------------------------------------------------


def _near_misses(marked_id: str) -> list[str]:
    """Document ids that are not *marked_id* and not a chunk of it, but look close.

    Suffix and prefix neighbours, almost-chunk ids (``__chunk_`` followed by
    something that is not a number), a case variant, and ids that match only if
    ``_`` or ``%`` in the marked id were read as a SQL ``LIKE`` wildcard.
    """
    candidates = [
        f"{marked_id}_x",
        f"{marked_id}x",
        f"x{marked_id}",
        f"{marked_id}__chunk_1x",
        f"{marked_id}__chunk_x",
        f"{marked_id}__chunk_",
        f"{marked_id}__chunk",
        f"{marked_id}_chunk_1",
        marked_id.swapcase(),
        marked_id.replace("_", "x"),
        marked_id.replace("%", "zz"),
    ]
    return sorted({c for c in candidates if c != marked_id})


class TestUnmarkedDocumentsAreUntouched:
    @pytest.mark.parametrize("marked_id", ["A", "A_b", "A%b", "doc-1"])
    def test_near_miss_neighbours_keep_every_row_and_stored_file(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        marked_id: str,
    ) -> None:
        """AC3: a full purge run deletes no row and no stored file of any
        unmarked document, including ones whose id is a near miss of the marked
        id (``A_x`` beside ``A``, ``A__chunk_1x``) and ones that have chunk job
        lines of their own."""
        target = seed_document(
            store_engine,
            fake_blobs,
            marked_id,
            marked=True,
            chunk_jobs=2,
            images=2,
            sources=1,
            chunk_results=1,
        )
        neighbours = [
            seed_document(
                store_engine, fake_blobs, other, marked=False, chunk_jobs=2, images=2, sources=1
            )
            for other in _near_misses(marked_id)
        ]
        neighbour_rows = frozenset().union(*(n.rows for n in neighbours))
        neighbour_keys = frozenset().union(*(n.keys for n in neighbours))
        assert not (neighbour_rows & target.rows)
        assert not (neighbour_keys & target.keys)
        marks_before = marks(store_engine)

        listed = execute_list_marked_documents(store_engine)
        outcomes = [execute_purge_document(store_engine, fake_blobs, d) for d in listed]

        assert listed == [marked_id]
        assert [type(o) for o in outcomes] == [OcrPurgePurged]
        # No neighbour row gone, and the target's own rows all gone.
        assert all_rows(store_engine) == neighbour_rows
        # No neighbour stored file was even asked for, and all are still held.
        assert set(journal.blob_deletes) == target.keys
        assert set(fake_blobs.objects) == neighbour_keys
        # No neighbour's mark changed.
        assert marks(store_engine) == {
            doc: mark
            for doc, mark in marks_before.items()
            if (_RESULTS.name, doc) in neighbour_rows
        }
        # The neighbours were not counted as the target's holdings either.
        assert outcomes[0].counts.model_dump() == target.counts

    def test_dry_run_does_not_count_near_miss_neighbours(
        self, store_engine: Engine, fake_blobs: RecordingBlobs
    ) -> None:
        """AC3 / AC9: the planned counts are the marked document's own
        holdings, not those of near-miss neighbours."""
        target = seed_document(
            store_engine, fake_blobs, "A", marked=True, chunk_jobs=1, images=1, chunk_results=1
        )
        for other in _near_misses("A"):
            seed_document(store_engine, fake_blobs, other, marked=False, chunk_jobs=2, images=2)

        outcome = execute_plan_document_purge(store_engine, fake_blobs, "A")

        assert isinstance(outcome, OcrPurgePlanned)
        assert outcome.counts.model_dump() == target.counts

    def test_purging_an_unmarked_document_directly_deletes_nothing(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, journal: Journal
    ) -> None:
        """AC3: even asked for by id, an unmarked document loses nothing."""
        rich(store_engine, fake_blobs, "doc-1", marked=False)
        rows_before = all_rows(store_engine)
        objects_before = dict(fake_blobs.objects)

        with journal.watch(store_engine):
            outcome = execute_purge_document(store_engine, fake_blobs, "doc-1")

        assert isinstance(outcome, OcrPurgeSkipped)
        assert outcome.reason is OcrPurgeSkipReason.NOT_MARKED
        assert journal.events == []
        assert all_rows(store_engine) == rows_before
        assert fake_blobs.objects == objects_before


# ---------------------------------------------------------------------------
# AC4 — stored files first, rows after, the text row last
# ---------------------------------------------------------------------------


class TestOrder:
    def test_every_stored_file_delete_precedes_every_row_write(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, journal: Journal
    ) -> None:
        """AC4: stored files are deleted before any row. On the one ordered
        journal, the last stored-file delete comes before the first
        row-writing statement."""
        doc = seed_document(
            store_engine,
            fake_blobs,
            "doc-1",
            marked=True,
            chunk_jobs=2,
            images=2,
            sources=1,
            chunk_results=1,
        )

        with journal.watch(store_engine, document_id="doc-1"):
            outcome = execute_purge_document(store_engine, fake_blobs, "doc-1")

        assert isinstance(outcome, OcrPurgePurged)
        kinds = [type(event) for event in journal.events]
        assert set(journal.blob_deletes) == doc.keys
        assert RowWrite in kinds
        last_blob_delete = max(i for i, kind in enumerate(kinds) if kind is BlobDelete)
        first_row_write = kinds.index(RowWrite)
        assert last_blob_delete < first_row_write, journal.events

    def test_the_text_row_is_deleted_last(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, journal: Journal
    ) -> None:
        """AC4 + amendment: the document's own ``ocr_results`` row is deleted
        last. Its row is still present when every delete statement starts, the
        final row write is a delete on ``ocr_results``, and each of the other
        three tables was deleted from before it."""
        seed_document(
            store_engine,
            fake_blobs,
            "doc-1",
            marked=True,
            chunk_jobs=2,
            images=2,
            sources=1,
            chunk_results=2,
        )

        with journal.watch(store_engine, document_id="doc-1"):
            execute_purge_document(store_engine, fake_blobs, "doc-1")

        writes = journal.row_writes
        assert writes, "the purge ran no row-writing statement"
        assert all(write.verb == "DELETE" for write in writes), writes
        assert all(write.own_row_present for write in writes), writes
        assert writes[-1].table == _RESULTS.name
        assert {write.table for write in writes} == {
            _RESULTS.name,
            _JOBS.name,
            _IMAGES.name,
            _SOURCES.name,
        }
        assert (_RESULTS.name, "doc-1") not in all_rows(store_engine)

    @pytest.mark.parametrize("failing_kind", ["request_copy", "image", "source"])
    @pytest.mark.parametrize("position", ["first", "last"])
    def test_a_raising_stored_file_delete_keeps_every_row_and_the_mark(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        failing_kind: str,
        position: str,
    ) -> None:
        """AC4: if a stored-file delete raises, no row of that document is
        deleted and the document is still marked — whichever kind of stored
        file it was. No row-writing statement is even attempted."""
        doc = seed_document(
            store_engine,
            fake_blobs,
            "doc-1",
            marked=True,
            chunk_jobs=2,
            images=3,
            sources=2,
            chunk_results=1,
        )
        keys = {
            "request_copy": doc.request_copy_keys,
            "image": doc.image_keys,
            "source": doc.source_keys,
        }[failing_kind]
        failing_key = sorted(keys)[0 if position == "first" else -1]
        fake_blobs.fail_on = {failing_key}
        rows_before = all_rows(store_engine)

        with journal.watch(store_engine, document_id="doc-1"):
            purge_that_must_fail(store_engine, fake_blobs, "doc-1")

        assert failing_key in journal.blob_deletes
        assert journal.row_writes == []
        assert all_rows(store_engine) == rows_before
        assert rows_before >= doc.rows
        assert marks(store_engine)["doc-1"] is True
        assert execute_list_marked_documents(store_engine) == ["doc-1"]


# ---------------------------------------------------------------------------
# AC5 — an interrupted purge is finished by the next run
# ---------------------------------------------------------------------------


class TestRerunAfterInterruption:
    def test_rerun_completes_a_document_whose_purge_was_interrupted(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, journal: Journal
    ) -> None:
        """AC5: a purge interrupted part-way through its stored files leaves
        the document marked; the next run lists it again and completes it,
        deleting the already-absent stored files without error."""
        doc = seed_document(
            store_engine, fake_blobs, "doc-1", marked=True, chunk_jobs=2, images=3, sources=1
        )
        # Fail every key but one, so whichever order the purge uses, at least
        # one stored file is really gone before the interruption... or none is:
        # both leave the document due, which is what the rerun needs.
        fake_blobs.fail_on = set(sorted(doc.keys)[1:])
        purge_that_must_fail(store_engine, fake_blobs, "doc-1")
        fake_blobs.fail_on = set()

        listed = execute_list_marked_documents(store_engine)
        outcome = execute_purge_document(store_engine, fake_blobs, "doc-1")

        assert listed == ["doc-1"]
        assert isinstance(outcome, OcrPurgePurged)
        assert outcome.document_id == "doc-1"
        assert all_rows(store_engine) == frozenset()
        assert fake_blobs.objects == {}
        # Row counts are facts about the rows the rerun deleted. (Whether the
        # stored-file counts include files a previous run already removed is
        # not stated by the spec, so they are not pinned here.)
        assert outcome.counts.job_status_rows == doc.counts["job_status_rows"]
        assert outcome.counts.image_rows == doc.counts["image_rows"]
        assert outcome.counts.source_rows == doc.counts["source_rows"]

    def test_stored_files_already_absent_are_not_an_error(
        self, store_engine: Engine, fake_blobs: RecordingBlobs
    ) -> None:
        """AC5: deleting an already-absent stored file is not an error — the
        state a crash between the stored-file deletes and the row deletes
        leaves (every file gone, every row present)."""
        rich(store_engine, fake_blobs, "doc-1", marked=True)
        fake_blobs.objects.clear()

        outcome = execute_purge_document(store_engine, fake_blobs, "doc-1")

        assert isinstance(outcome, OcrPurgePurged)
        assert all_rows(store_engine) == frozenset()

    def test_purging_a_document_twice_skips_the_second_time(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, journal: Journal
    ) -> None:
        """AC5 / Design step 1: once purged, a document has no text row, so a
        second purge of the same id is skipped as not found and deletes
        nothing."""
        rich(store_engine, fake_blobs, "doc-1", marked=True)
        execute_purge_document(store_engine, fake_blobs, "doc-1")
        journal.events.clear()

        with journal.watch(store_engine):
            outcome = execute_purge_document(store_engine, fake_blobs, "doc-1")

        assert isinstance(outcome, OcrPurgeSkipped)
        assert outcome.reason is OcrPurgeSkipReason.NOT_FOUND
        assert journal.events == []


# ---------------------------------------------------------------------------
# AC6 — unmarked before its turn (the lock half is the postgres test below)
# ---------------------------------------------------------------------------


class TestSkips:
    @pytest.mark.parametrize(
        "execute", [execute_purge_document, execute_plan_document_purge], ids=["purge", "dry-run"]
    )
    def test_document_unmarked_before_its_turn_is_skipped_and_keeps_everything(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        execute: object,
    ) -> None:
        """AC6: a document that was marked when the listing ran and unmarked
        before its turn is skipped with the not-marked reason and keeps every
        row and every stored file."""
        doc = seed_document(
            store_engine,
            fake_blobs,
            "doc-1",
            marked=True,
            chunk_jobs=2,
            images=2,
            sources=1,
            chunk_results=1,
        )
        listed = execute_list_marked_documents(store_engine)
        assert clear_ocr_removal_mark(store_engine, "doc-1") is True
        objects_before = dict(fake_blobs.objects)

        with journal.watch(store_engine):
            outcome = execute(store_engine, fake_blobs, listed[0])  # type: ignore[operator]

        assert listed == ["doc-1"]
        assert isinstance(outcome, OcrPurgeSkipped)
        assert outcome.document_id == "doc-1"
        assert outcome.reason is OcrPurgeSkipReason.NOT_MARKED
        assert journal.events == []
        assert all_rows(store_engine) == doc.rows
        assert fake_blobs.objects == objects_before
        assert marks(store_engine)["doc-1"] is False

    @pytest.mark.parametrize(
        "execute", [execute_purge_document, execute_plan_document_purge], ids=["purge", "dry-run"]
    )
    def test_document_with_no_text_row_is_skipped_as_not_found(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        execute: object,
    ) -> None:
        """Design step 1: no ``ocr_results`` row — skipped, not found. Rows
        that merely carry the id (a job line, an image, a source row) are not
        deleted on the strength of an id with no marked text row."""
        with store_engine.begin() as conn:
            conn.execute(
                sa.insert(_JOBS),
                [{"request_id": "req-ghost", "document_id": "ghost", "status": "succeeded"}],
            )
            conn.execute(
                sa.insert(_SOURCES),
                [
                    {
                        "id": "src-ghost",
                        "document_id": "ghost",
                        "s3_key": "uploads/ghost",
                        "mime_type": "application/pdf",
                        "file_size_bytes": 3,
                    }
                ],
            )
        fake_blobs.put("uploads/ghost", b"src", "application/pdf")
        fake_blobs.put("ocr-request-req-ghost", b"req", "application/json")
        rows_before = all_rows(store_engine)
        objects_before = dict(fake_blobs.objects)

        with journal.watch(store_engine):
            outcome = execute(store_engine, fake_blobs, "ghost")  # type: ignore[operator]

        assert isinstance(outcome, OcrPurgeSkipped)
        assert outcome.document_id == "ghost"
        assert outcome.reason is OcrPurgeSkipReason.NOT_FOUND
        assert journal.events == []
        assert all_rows(store_engine) == rows_before
        assert fake_blobs.objects == objects_before


# ---------------------------------------------------------------------------
# AC7 — one document's failure leaves the others whole
# ---------------------------------------------------------------------------


class TestFailureIsolation:
    @pytest.mark.parametrize("failing_id", ["doc-1", "doc-2", "doc-3"])
    def test_one_failing_document_does_not_corrupt_the_others(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        failing_id: str,
    ) -> None:
        """AC7 (store level): with one document's stored-file delete raising,
        every other marked document is still purged completely, and the failed
        document keeps every row, every remaining stored file's row, and its
        mark — wherever in the run it falls."""
        docs = {
            doc_id: seed_document(
                store_engine, fake_blobs, doc_id, marked=True, chunk_jobs=1, images=2, sources=1
            )
            for doc_id in ("doc-1", "doc-2", "doc-3")
        }
        failing = docs[failing_id]
        fake_blobs.fail_on = {sorted(failing.keys)[0]}

        outcomes: dict[str, object] = {}
        for doc_id in execute_list_marked_documents(store_engine):
            if doc_id == failing_id:
                purge_that_must_fail(store_engine, fake_blobs, doc_id)
            else:
                outcomes[doc_id] = execute_purge_document(store_engine, fake_blobs, doc_id)

        others = [doc for doc_id, doc in docs.items() if doc_id != failing_id]
        assert set(outcomes) == {doc.document_id for doc in others}
        for doc in others:
            outcome = outcomes[doc.document_id]
            assert isinstance(outcome, OcrPurgePurged)
            assert outcome.counts.model_dump() == doc.counts
            assert not (doc.keys & set(fake_blobs.objects))
        assert all_rows(store_engine) == failing.rows
        assert marks(store_engine) == {failing_id: True}
        assert set(journal.blob_deletes) <= frozenset().union(*(d.keys for d in docs.values()))


# ---------------------------------------------------------------------------
# AC8 — a stored file shared with another document's row
# ---------------------------------------------------------------------------


def _insert_image_row(engine: Engine, *, row_id: str, document_id: str, key: str) -> None:
    with engine.begin() as conn:
        conn.execute(
            sa.insert(_IMAGES),
            [
                {
                    "id": row_id,
                    "document_id": document_id,
                    "page_index": 0,
                    "original_image_id": "orig",
                    "s3_key": key,
                    "mime_type": "image/png",
                    "file_size_bytes": 3,
                }
            ],
        )


def _insert_source_row(engine: Engine, *, row_id: str, document_id: str, key: str) -> None:
    with engine.begin() as conn:
        conn.execute(
            sa.insert(_SOURCES),
            [
                {
                    "id": row_id,
                    "document_id": document_id,
                    "s3_key": key,
                    "mime_type": "application/pdf",
                    "file_size_bytes": 3,
                }
            ],
        )


class TestSharedStoredFile:
    @pytest.mark.parametrize("shared_kind", ["image", "source", "request_copy"])
    @pytest.mark.parametrize("other_row", ["image", "source"])
    @pytest.mark.parametrize(
        "execute", [execute_purge_document, execute_plan_document_purge], ids=["purge", "dry-run"]
    )
    def test_key_named_by_another_documents_row_fails_and_deletes_nothing(
        self,
        store_engine: Engine,
        fake_blobs: RecordingBlobs,
        journal: Journal,
        shared_kind: str,
        other_row: str,
        execute: object,
    ) -> None:
        """AC8: a stored-file key the marked document holds that is also named
        by a row of a different document fails the document with the
        shared-stored-file reason, and nothing of it is deleted. The dry run
        reports the same failure (Design: it performs steps 1 to 3)."""
        doc = seed_document(
            store_engine, fake_blobs, "doc-1", marked=True, chunk_jobs=1, images=2, sources=1
        )
        seed_document(store_engine, fake_blobs, "doc-2", marked=False, images=1, sources=1)
        shared_key = {
            "image": doc.image_keys[0],
            "source": doc.source_keys[0],
            "request_copy": doc.request_copy_keys[0],
        }[shared_kind]
        if other_row == "image":
            _insert_image_row(
                store_engine, row_id="img-intruder", document_id="doc-2", key=shared_key
            )
        else:
            _insert_source_row(
                store_engine, row_id="src-intruder", document_id="doc-2", key=shared_key
            )
        rows_before = all_rows(store_engine)
        objects_before = dict(fake_blobs.objects)

        with journal.watch(store_engine):
            outcome = execute(store_engine, fake_blobs, "doc-1")  # type: ignore[operator]

        assert isinstance(outcome, OcrPurgeFailed)
        assert outcome.document_id == "doc-1"
        assert outcome.reason is OcrPurgeFailureReason.SHARED_STORED_FILE
        # Which keys were shared is in the worker log only (AC17); pinned in
        # test_purge_record.py. The outcome itself names no stored-file key.
        assert [key for key in doc.keys if key in outcome.model_dump_json()] == []
        assert journal.events == []
        assert all_rows(store_engine) == rows_before
        assert fake_blobs.objects == objects_before
        assert marks(store_engine)["doc-1"] is True

    def test_two_rows_of_the_same_document_naming_one_key_is_not_a_refusal(
        self, store_engine: Engine, fake_blobs: RecordingBlobs
    ) -> None:
        """AC8's boundary: the refusal is for a row of a *different* document.
        Two image rows of the marked document naming one stored file are both
        its own, so the document is purged."""
        doc = seed_document(store_engine, fake_blobs, "doc-1", marked=True, images=1, sources=1)
        _insert_image_row(
            store_engine, row_id="img-doc-1-twin", document_id="doc-1", key=doc.image_keys[0]
        )

        outcome = execute_purge_document(store_engine, fake_blobs, "doc-1")

        assert isinstance(outcome, OcrPurgePurged)
        assert outcome.counts.image_rows == 2
        assert all_rows(store_engine) == frozenset()
        assert fake_blobs.objects == {}


# ---------------------------------------------------------------------------
# AC9 — the dry run deletes nothing and predicts the real purge
# ---------------------------------------------------------------------------


class TestDryRun:
    def test_dry_run_deletes_nothing_then_real_purge_reports_the_same_counts(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, journal: Journal
    ) -> None:
        """AC9: the dry run deletes no row and no stored file — not one
        stored-file delete is requested and not one row-writing statement is
        run — and reports per document the counts a real purge of the same
        state then reports as deleted."""
        docs = [
            seed_document(
                store_engine,
                fake_blobs,
                "doc-1",
                marked=True,
                chunk_jobs=3,
                images=4,
                sources=1,
                chunk_results=2,
            ),
            seed_document(store_engine, fake_blobs, "doc-2", marked=True, own_job=False, sources=0),
            seed_document(store_engine, fake_blobs, "doc-3", marked=True, images=1, sources=2),
        ]
        bystander = rich(store_engine, fake_blobs, "doc-4", marked=False)
        rows_before = all_rows(store_engine)
        marks_before = marks(store_engine)
        objects_before = dict(fake_blobs.objects)

        with journal.watch(store_engine):
            listed = execute_list_marked_documents(store_engine)
            planned = [execute_plan_document_purge(store_engine, fake_blobs, d) for d in listed]

        assert listed == ["doc-1", "doc-2", "doc-3"]
        assert journal.events == []
        assert all_rows(store_engine) == rows_before
        assert marks(store_engine) == marks_before
        assert fake_blobs.objects == objects_before
        assert [type(p) for p in planned] == [OcrPurgePlanned] * 3
        assert [p.document_id for p in planned] == listed
        assert [p.counts.model_dump() for p in planned] == [d.counts for d in docs]

        purged = [
            execute_purge_document(store_engine, fake_blobs, d)
            for d in execute_list_marked_documents(store_engine)
        ]

        assert [type(p) for p in purged] == [OcrPurgePurged] * 3
        assert [p.document_id for p in purged] == [p.document_id for p in planned]
        assert [p.counts for p in purged] == [p.counts for p in planned]
        # ... and those counts are what really went.
        assert all_rows(store_engine) == bystander.rows
        assert set(fake_blobs.objects) == bystander.keys
        assert set(journal.blob_deletes) == frozenset().union(*(d.keys for d in docs))

    def test_dry_run_counts_stored_files_the_database_implies(
        self, store_engine: Engine, fake_blobs: RecordingBlobs, journal: Journal
    ) -> None:
        """AC9 / Background: a dry run's stored-file counts are the files the
        database implies exist, not files confirmed present — it does not read
        the blob store at all."""
        doc = rich(store_engine, fake_blobs, "doc-1", marked=True)
        fake_blobs.objects.clear()

        outcome = execute_plan_document_purge(store_engine, fake_blobs, "doc-1")

        assert isinstance(outcome, OcrPurgePlanned)
        assert outcome.counts.model_dump() == doc.counts
        assert journal.events == []


# ---------------------------------------------------------------------------
# AC6, lock half — Postgres only (the row lock is a no-op on SQLite)
# ---------------------------------------------------------------------------

#: How long the unmark is given to (wrongly) finish while the purge is open.
_HELD_SECONDS = 2.0
_GENEROUS_SECONDS = 30.0


@pytest.fixture
def postgres_engine() -> Iterator[Engine]:
    """The shared ``forge_test`` database, emptied and migrated for this test.

    Same route as ``test_migrations.py``: the credential-free trust role on the
    sax-datastores dev stack, or ``FORGE_TEST_DATABASE_URL`` in CI. Unreachable
    is the named ``UnreachableTestDatabaseError``, never a skip.
    """
    url = resolve_test_database_url(
        os.environ,
        env_var=FORGE_TEST_DB_URL_ENV,
        default=FORGE_TRUST_TEST_DB_URL,
    )
    reset_public_schema(url, env_var=FORGE_TEST_DB_URL_ENV)
    run_migrations(url)
    engine = sa.create_engine(url)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.mark.postgres
def test_unmark_waits_for_an_open_purge_and_then_finds_no_row(postgres_engine: Engine) -> None:
    """AC6 (lock half): the mark check and the deletes of one document run
    under one row lock. While a purge of D is held open inside its stored-file
    deletes, an unmark of D does not complete; once the purge finishes, the
    unmark completes and finds no row.

    A control unmark of a *different* marked document completes while the purge
    is open, so the wait is D's row lock and not a stalled database or pool.
    """
    engine = postgres_engine
    assert engine.dialect.name == "postgresql"
    gate = threading.Event()
    blobs = RecordingBlobs(Journal(), gate=gate)
    seed_document(engine, blobs, "doc-locked", marked=True, images=1, sources=1)
    seed_document(engine, blobs, "doc-free", marked=True, images=1, sources=1)

    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            purge = pool.submit(execute_purge_document, engine, blobs, "doc-locked")
            assert blobs.entered.wait(timeout=_GENEROUS_SECONDS), "the purge never reached S3"
            # The purge is now inside a stored-file delete: mark checked, no row gone.
            assert (_RESULTS.name, "doc-locked") in all_rows(engine)

            control = pool.submit(clear_ocr_removal_mark, engine, "doc-free")
            assert control.result(timeout=_GENEROUS_SECONDS) is True

            unmark = pool.submit(clear_ocr_removal_mark, engine, "doc-locked")
            with pytest.raises(FutureTimeoutError):
                unmark.result(timeout=_HELD_SECONDS)
            assert not purge.done()
        finally:
            gate.set()

        outcome = purge.result(timeout=_GENEROUS_SECONDS)
        found = unmark.result(timeout=_GENEROUS_SECONDS)

    assert isinstance(outcome, OcrPurgePurged)
    assert found is False, "the unmark found a row: it was honoured after the files were deleted"
    remaining = all_rows(engine)
    assert not any(row_key.startswith(("doc-locked", "req-doc-locked")) for _, row_key in remaining)
    assert (_RESULTS.name, "doc-free") in remaining
    assert marks(engine) == {"doc-free": False}
