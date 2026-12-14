"""``ocr diagnose`` — store, activity, workflow and worker registration.

Source of truth: ``development-plans/tasks/ocr-diagnose-command.md`` —
Background, Design, D1-D4 and D6, and the readings in the Development Note
"Code writer's hand-back" that the planning session accepted: "succeeded" is
the stored status ``stored``; check 6 assigns each row to its document after
the chunk rule; one row may appear under two checks; NULL and empty both mean
"no document id" and such rows are left out of check 3; rows are ordered by
table name, then primary key. Expected values come from that file.

The store is the suite's real migrated SQLite engine, seeded row by row. The
report is read through ``execute_diagnose`` (engine and ``now`` injected), the
activity method, and the workflow on a worker built from ``ocr.worker``'s own
registration. The ``postgres``-marked test at the bottom runs the activity on
the shared ``forge_test`` database.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest
import sqlalchemy as sa
from sax_platform.testing import (
    FORGE_TEST_DB_URL_ENV,
    FORGE_TRUST_TEST_DB_URL,
    FakeMistralOcr,
    reset_public_schema,
    resolve_test_database_url,
)
from temporalio import activity
from temporalio.worker import Worker
from test_purge import (
    _JOBS,
    _RESULTS,
    Journal,
    _insert_image_row,
    _insert_source_row,
    _result_row,
    all_rows,
)

from ocr.activities import (
    OcrStoreActivities,
    build_diagnose_report,
    execute_diagnose,
)
from ocr.models import (
    DIAGNOSE_ROWS_PER_CHECK,
    OcrDiagnoseCheck,
    OcrDiagnoseCheckResult,
    OcrDiagnoseInput,
    OcrDiagnoseNotChecked,
    OcrDiagnoseReport,
    OcrDiagnoseRow,
    OcrTable,
)
from ocr.store import read_diagnose_snapshot, run_migrations
from ocr.worker import activity_methods, workflows
from ocr.workflow_diagnose import OcrDiagnoseWorkflow

if TYPE_CHECKING:
    from collections.abc import Iterator

    from sqlalchemy import Engine
    from temporalio.testing import WorkflowEnvironment

NOW = datetime(2026, 12, 13, 10, 20, 30, tzinfo=UTC)

C = OcrDiagnoseCheck
T = OcrTable


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


def text(engine: Engine, document_id: str, *, marked: bool = False) -> None:
    """A text row (``ocr_results``) — a document, or a leftover chunk text row."""
    with engine.begin() as conn:
        conn.execute(sa.insert(_RESULTS), [_result_row(document_id, marked=marked)])


def job(engine: Engine, request_id: str, document_id: str, status: str = "stored") -> None:
    """A job line. ``stored`` is the status the task file calls "succeeded"."""
    with engine.begin() as conn:
        conn.execute(
            sa.insert(_JOBS),
            [{"request_id": request_id, "document_id": document_id, "status": status}],
        )


def image(engine: Engine, row_id: str, document_id: str, key: str | None = None) -> None:
    _insert_image_row(engine, row_id=row_id, document_id=document_id, key=key or f"images/{row_id}")


def source(engine: Engine, row_id: str, document_id: str | None, key: str | None = None) -> None:
    _insert_source_row(
        engine,
        row_id=row_id,
        document_id=document_id,  # type: ignore[arg-type]
        key=key or f"uploads/{row_id}",
    )


def seed_healthy(engine: Engine) -> None:
    """A store with none of the six conditions — and every healthy neighbour.

    - ``A``: a plain document with a succeeded job line, two images, a source.
    - ``B``: a chunked document — chunk job lines, and image and source rows
      filed under its chunk ids (a chunk row of an existing document).
    - ``M``: a marked document (marking is not a finding).
    - Job lines for documents with no text row whose status is ``failed``,
      ``submitted`` or ``processing`` (not succeeded, so not a finding).
    - Two rows of one document sharing a stored-file key, and a document's own
      row sharing a key with its own chunk's row (one document, not two).
    """
    text(engine, "A")
    job(engine, "req-A", "A")
    image(engine, "img-A-0", "A")
    image(engine, "img-A-1", "A")
    source(engine, "src-A", "A")

    text(engine, "B")
    job(engine, "req-B", "B")
    job(engine, "req-B-c0", "B__chunk_0")
    job(engine, "req-B-c1", "B__chunk_1")
    image(engine, "img-B-c0", "B__chunk_0")
    image(engine, "img-B-c1", "B__chunk_1")
    source(engine, "src-B", "B")
    source(engine, "src-B-c0", "B__chunk_0")

    text(engine, "M", marked=True)
    job(engine, "req-M", "M")
    image(engine, "img-M", "M")
    source(engine, "src-M", "M")

    job(engine, "req-failed", "never-finished-1", "failed")
    job(engine, "req-submitted", "never-finished-2", "submitted")
    job(engine, "req-processing", "never-finished-3", "processing")
    job(engine, "req-failed-chunk", "never-finished-4__chunk_0", "failed")

    image(engine, "img-A-twin-1", "A", "images/A-twin")
    image(engine, "img-A-twin-2", "A", "images/A-twin")
    source(engine, "src-A-twin", "A", "images/A-twin")
    image(engine, "img-B-own", "B", "images/B-own-and-chunk")
    image(engine, "img-B-chunk", "B__chunk_1", "images/B-own-and-chunk")


def by_check(report: OcrDiagnoseReport) -> dict[OcrDiagnoseCheck, OcrDiagnoseCheckResult]:
    found = {result.check: result for result in report.checks}
    assert len(found) == len(report.checks), "a check appears twice in the report"
    return found


def row(
    table: OcrTable, row_id: str, document_id: str | None, s3_key: str | None
) -> OcrDiagnoseRow:
    return OcrDiagnoseRow(table=table, row_id=row_id, document_id=document_id, s3_key=s3_key)


def assert_only(
    report: OcrDiagnoseReport, expected: dict[OcrDiagnoseCheck, list[OcrDiagnoseRow]]
) -> None:
    """Exactly *expected* is reported: those rows under those checks, and every
    other check reports nothing."""
    found = by_check(report)
    for check in OcrDiagnoseCheck:
        want = expected.get(check, [])
        assert found[check].rows == want, check
        assert found[check].total == len(want), check


# ---------------------------------------------------------------------------
# D1 — a healthy store
# ---------------------------------------------------------------------------


class TestHealthyStore:
    def test_healthy_store_reports_zero_findings_under_all_six_checks(
        self, store_engine: Engine
    ) -> None:
        """D1: on a store with none of the six conditions the report has zero
        findings. All six checks are present (once each, in the enum's order)
        with total 0 and no rows; both things not checked are listed; and the
        snapshot time is the ``now`` passed in."""
        seed_healthy(store_engine)

        report = execute_diagnose(store_engine, now=NOW)

        assert [result.check for result in report.checks] == list(OcrDiagnoseCheck)
        assert len(list(OcrDiagnoseCheck)) == 6
        assert all(result.total == 0 and result.rows == [] for result in report.checks)
        assert set(report.not_checked) == {
            OcrDiagnoseNotChecked.UNNAMED_STORED_FILES,
            OcrDiagnoseNotChecked.MISSING_STORED_FILES,
        }
        assert len(report.not_checked) == 2
        assert report.taken_at == NOW
        assert report.rows_per_check == DIAGNOSE_ROWS_PER_CHECK

    def test_empty_store_reports_zero_findings(self, store_engine: Engine) -> None:
        """D1 at its floor: an empty store has no finding and still names all
        six checks."""
        report = execute_diagnose(store_engine, now=NOW)

        assert_only(report, {})
        assert len(report.checks) == 6


# ---------------------------------------------------------------------------
# D2 — each check reports its offending row and not its healthy neighbours
# ---------------------------------------------------------------------------


class TestSourceRowWithoutDocument:
    def test_source_rows_with_no_document_id_are_reported_as_stored(
        self, store_engine: Engine
    ) -> None:
        """D2, check 1: a source row with no document id is reported — NULL
        and empty alike, each with its document id exactly as stored — and
        under no other check (such rows are left out of check 3). Source rows
        that carry a document id are not reported."""
        seed_healthy(store_engine)
        source(store_engine, "src-null", None)
        source(store_engine, "src-empty", "")

        report = execute_diagnose(store_engine, now=NOW)

        assert_only(
            report,
            {
                C.SOURCE_ROW_WITHOUT_DOCUMENT: [
                    row(T.OCR_FILE_CONTENT_BLOBS, "src-empty", "", "uploads/src-empty"),
                    row(T.OCR_FILE_CONTENT_BLOBS, "src-null", None, "uploads/src-null"),
                ]
            },
        )
        null_row = by_check(report)[C.SOURCE_ROW_WITHOUT_DOCUMENT].rows[1]
        assert null_row.document_id is None


class TestImageRowWithoutDocument:
    def test_image_row_with_an_empty_document_id_is_reported(self, store_engine: Engine) -> None:
        """D2, check 2: an image row with an empty document id is reported,
        its document id kept as the empty string, and under no other check."""
        seed_healthy(store_engine)
        image(store_engine, "img-empty", "")

        report = execute_diagnose(store_engine, now=NOW)

        assert_only(
            report,
            {
                C.IMAGE_ROW_WITHOUT_DOCUMENT: [
                    row(T.OCR_IMAGES, "img-empty", "", "images/img-empty")
                ]
            },
        )
        assert by_check(report)[C.IMAGE_ROW_WITHOUT_DOCUMENT].rows[0].document_id == ""


class TestStoredRowWithoutText:
    def test_image_and_source_rows_of_a_document_with_no_text_row_are_reported(
        self, store_engine: Engine
    ) -> None:
        """D2, check 3: an image row and a source row whose document has no
        text row are reported, each with its table, row id, document id and
        key. The healthy store's chunk rows of an existing document are not."""
        seed_healthy(store_engine)
        image(store_engine, "img-gone", "gone")
        source(store_engine, "src-gone", "gone-too")

        report = execute_diagnose(store_engine, now=NOW)

        assert_only(
            report,
            {
                C.STORED_ROW_WITHOUT_TEXT: [
                    row(T.OCR_FILE_CONTENT_BLOBS, "src-gone", "gone-too", "uploads/src-gone"),
                    row(T.OCR_IMAGES, "img-gone", "gone", "images/img-gone"),
                ]
            },
        )

    def test_the_chunk_rule_decides_which_document_a_row_belongs_to(
        self, store_engine: Engine
    ) -> None:
        """D2, check 3, "after the chunk rule": a row filed under a chunk id is
        its parent's — reported when the parent has no text row, not reported
        when it has one. Ids that only look like A's (``A_x``, ``A__chunk_1x``,
        ``Ax``) are documents of their own with no text row, so their rows are
        reported even though ``A`` exists — a prefix or LIKE-wildcard match
        would hide them."""
        seed_healthy(store_engine)
        image(store_engine, "img-1", "gone__chunk_0")
        source(store_engine, "src-1", "gone__chunk_3")
        image(store_engine, "img-2", "A_x")
        image(store_engine, "img-3", "A__chunk_1x")
        source(store_engine, "src-2", "Ax")
        image(store_engine, "img-4", "A__chunk_7")  # A exists: healthy

        report = execute_diagnose(store_engine, now=NOW)

        assert_only(
            report,
            {
                C.STORED_ROW_WITHOUT_TEXT: [
                    row(T.OCR_FILE_CONTENT_BLOBS, "src-1", "gone__chunk_3", "uploads/src-1"),
                    row(T.OCR_FILE_CONTENT_BLOBS, "src-2", "Ax", "uploads/src-2"),
                    row(T.OCR_IMAGES, "img-1", "gone__chunk_0", "images/img-1"),
                    row(T.OCR_IMAGES, "img-2", "A_x", "images/img-2"),
                    row(T.OCR_IMAGES, "img-3", "A__chunk_1x", "images/img-3"),
                ]
            },
        )

    @pytest.mark.parametrize("wildcard_id", ["A_b", "A%b"])
    def test_a_document_id_with_a_wildcard_character_matches_only_itself(
        self, store_engine: Engine, wildcard_id: str
    ) -> None:
        """D2, check 3: a text row whose id contains ``_`` or ``%`` vouches
        only for that id — a row under ``Axb`` or ``Azzb`` still has no text
        row and is reported."""
        text(store_engine, wildcard_id)
        image(store_engine, "img-own", wildcard_id)
        image(store_engine, "img-x", "Axb")
        image(store_engine, "img-zz", "Azzb")

        report = execute_diagnose(store_engine, now=NOW)

        assert_only(
            report,
            {
                C.STORED_ROW_WITHOUT_TEXT: [
                    row(T.OCR_IMAGES, "img-x", "Axb", "images/img-x"),
                    row(T.OCR_IMAGES, "img-zz", "Azzb", "images/img-zz"),
                ]
            },
        )


class TestSucceededJobWithoutText:
    def test_succeeded_job_line_of_a_document_with_no_text_row_is_reported(
        self, store_engine: Engine
    ) -> None:
        """D2, check 4: a job line with status ``stored`` ("succeeded") whose
        document has no text row is reported — its table, its request id as
        the row id, its document id, and no key (a job line names none). The
        healthy store's ``failed``, ``submitted`` and ``processing`` job lines
        with no text row, and its succeeded chunk job lines of an existing
        document, are not."""
        seed_healthy(store_engine)
        job(store_engine, "req-gone", "gone")

        report = execute_diagnose(store_engine, now=NOW)

        assert_only(
            report,
            {C.SUCCEEDED_JOB_WITHOUT_TEXT: [row(T.OCR_JOB_STATUS, "req-gone", "gone", None)]},
        )

    def test_the_chunk_rule_and_near_miss_ids_for_job_lines(self, store_engine: Engine) -> None:
        """D2, check 4, "after the chunk rule": a succeeded chunk job line is
        its parent's — reported when the parent has no text row. Succeeded job
        lines under ids that only look like A's are reported even though ``A``
        exists; one under a real chunk id of ``A`` is not."""
        seed_healthy(store_engine)
        job(store_engine, "req-1", "gone__chunk_2")
        job(store_engine, "req-2", "A_x")
        job(store_engine, "req-3", "A__chunk_1x")
        job(store_engine, "req-4", "A__chunk_9")  # A exists: healthy
        job(store_engine, "req-5", "gone__chunk_2", "failed")  # not succeeded

        report = execute_diagnose(store_engine, now=NOW)

        assert_only(
            report,
            {
                C.SUCCEEDED_JOB_WITHOUT_TEXT: [
                    row(T.OCR_JOB_STATUS, "req-1", "gone__chunk_2", None),
                    row(T.OCR_JOB_STATUS, "req-2", "A_x", None),
                    row(T.OCR_JOB_STATUS, "req-3", "A__chunk_1x", None),
                ]
            },
        )


class TestChunkTextWithParent:
    def test_chunk_text_row_beside_its_parents_text_row_is_reported(
        self, store_engine: Engine
    ) -> None:
        """D2, check 5: a chunk text row (``A__chunk_0`` in ``ocr_results``)
        whose parent text row exists is reported, from the text table, with
        its document id and no key. (The spec does not say what a text row's
        "row id" is, so it is not pinned here.) No other check reports it."""
        seed_healthy(store_engine)
        text(store_engine, "A__chunk_0")
        text(store_engine, "A__chunk_12")

        report = execute_diagnose(store_engine, now=NOW)

        found = by_check(report)
        result = found[C.CHUNK_TEXT_WITH_PARENT]
        assert result.total == 2
        assert sorted(r.document_id for r in result.rows) == ["A__chunk_0", "A__chunk_12"]  # type: ignore[type-var]
        assert all(r.table is T.OCR_RESULTS and r.s3_key is None for r in result.rows)
        for check in OcrDiagnoseCheck:
            if check is not C.CHUNK_TEXT_WITH_PARENT:
                assert found[check].total == 0, check

    def test_chunk_text_row_whose_parent_is_absent_is_not_reported_by_check_5(
        self, store_engine: Engine
    ) -> None:
        """D2, check 5's healthy neighbours: the check is for a chunk text row
        whose parent *exists*. A chunk text row with no parent, a text row
        whose id only looks like a chunk id (``A__chunk_1x``), and a chunk of a
        near-miss id (``A_x__chunk_0`` beside ``A``, with no ``A_x``) are not
        reported by it. (Whether any *other* check should report a parentless
        chunk text row is not stated by the spec and is not pinned.)"""
        seed_healthy(store_engine)
        text(store_engine, "Z__chunk_0")
        text(store_engine, "A__chunk_1x")
        text(store_engine, "A_x__chunk_0")

        report = execute_diagnose(store_engine, now=NOW)

        result = by_check(report)[C.CHUNK_TEXT_WITH_PARENT]
        assert result.total == 0
        assert result.rows == []


class TestSharedStoredFileKey:
    def test_key_named_by_rows_of_two_documents_lists_every_row_naming_it(
        self, store_engine: Engine
    ) -> None:
        """D2, check 6, first form: a stored-file key named by rows of more
        than one document. Every row naming the key is listed — both of ``A``'s
        rows and ``B``'s, across the image and source tables — and nothing is
        reported for the healthy store's keys shared within one document
        (two rows of ``A``; ``B``'s own row and its chunk's row)."""
        seed_healthy(store_engine)
        image(store_engine, "img-A-s", "A", "shared/k1")
        source(store_engine, "src-A-s", "A", "shared/k1")
        image(store_engine, "img-B-s", "B", "shared/k1")

        report = execute_diagnose(store_engine, now=NOW)

        assert_only(
            report,
            {
                C.SHARED_STORED_FILE_KEY: [
                    row(T.OCR_FILE_CONTENT_BLOBS, "src-A-s", "A", "shared/k1"),
                    row(T.OCR_IMAGES, "img-A-s", "A", "shared/k1"),
                    row(T.OCR_IMAGES, "img-B-s", "B", "shared/k1"),
                ]
            },
        )

    def test_documents_are_told_apart_after_the_chunk_rule(self, store_engine: Engine) -> None:
        """D2, check 6 (accepted reading): each row is assigned to its document
        after the chunk rule. A key named by a chunk row of ``A`` and a chunk
        row of ``B`` is shared between two documents; a key named by two
        different chunks of ``A`` is not."""
        seed_healthy(store_engine)
        image(store_engine, "img-1", "A__chunk_0", "shared/two-docs")
        image(store_engine, "img-2", "B__chunk_0", "shared/two-docs")
        image(store_engine, "img-3", "A__chunk_0", "shared/one-doc")
        image(store_engine, "img-4", "A__chunk_1", "shared/one-doc")

        report = execute_diagnose(store_engine, now=NOW)

        assert_only(
            report,
            {
                C.SHARED_STORED_FILE_KEY: [
                    row(T.OCR_IMAGES, "img-1", "A__chunk_0", "shared/two-docs"),
                    row(T.OCR_IMAGES, "img-2", "B__chunk_0", "shared/two-docs"),
                ]
            },
        )

    @pytest.mark.parametrize(
        ("no_id_table", "no_id"),
        [("source", None), ("source", ""), ("image", "")],
        ids=["source-null", "source-empty", "image-empty"],
    )
    def test_key_named_by_a_documents_row_and_a_no_document_id_row(
        self, store_engine: Engine, no_id_table: str, no_id: str | None
    ) -> None:
        """D2, check 6, second form: a key named by a row with a document id
        and a row without one. Both rows are listed under check 6, and the
        no-document-id row also appears under its own check (1 or 2) — one row
        may appear under two checks. It is not reported by check 3."""
        seed_healthy(store_engine)
        image(store_engine, "img-A-s", "A", "shared/k2")
        if no_id_table == "source":
            source(store_engine, "zz-no-id", no_id, "shared/k2")
            no_id_row = row(T.OCR_FILE_CONTENT_BLOBS, "zz-no-id", no_id, "shared/k2")
            own_check = C.SOURCE_ROW_WITHOUT_DOCUMENT
        else:
            image(store_engine, "zz-no-id", "", "shared/k2")
            no_id_row = row(T.OCR_IMAGES, "zz-no-id", "", "shared/k2")
            own_check = C.IMAGE_ROW_WITHOUT_DOCUMENT
        with_id_row = row(T.OCR_IMAGES, "img-A-s", "A", "shared/k2")
        shared = sorted([with_id_row, no_id_row], key=lambda r: (r.table.value, r.row_id))

        report = execute_diagnose(store_engine, now=NOW)

        assert_only(report, {C.SHARED_STORED_FILE_KEY: shared, own_check: [no_id_row]})

    def test_two_no_document_id_rows_sharing_a_key_are_not_a_check_6_finding(
        self, store_engine: Engine
    ) -> None:
        """D2, check 6 (accepted reading): two no-document-id rows sharing a
        key are reported by checks 1 or 2, not by check 6."""
        seed_healthy(store_engine)
        source(store_engine, "src-n1", None, "shared/orphans")
        source(store_engine, "src-n2", None, "shared/orphans")
        image(store_engine, "img-n3", "", "shared/orphans")

        report = execute_diagnose(store_engine, now=NOW)

        assert_only(
            report,
            {
                C.SOURCE_ROW_WITHOUT_DOCUMENT: [
                    row(T.OCR_FILE_CONTENT_BLOBS, "src-n1", None, "shared/orphans"),
                    row(T.OCR_FILE_CONTENT_BLOBS, "src-n2", None, "shared/orphans"),
                ],
                C.IMAGE_ROW_WITHOUT_DOCUMENT: [row(T.OCR_IMAGES, "img-n3", "", "shared/orphans")],
            },
        )

    def test_a_shared_key_between_documents_with_no_text_row_appears_under_both_checks(
        self, store_engine: Engine
    ) -> None:
        """D2 (accepted reading: one row can appear under two checks; totals
        are per check): rows of two documents that have no text row and share
        a key are reported by check 3 and by check 6."""
        seed_healthy(store_engine)
        image(store_engine, "img-g1", "gone-1", "shared/gone")
        image(store_engine, "img-g2", "gone-2", "shared/gone")
        both = [
            row(T.OCR_IMAGES, "img-g1", "gone-1", "shared/gone"),
            row(T.OCR_IMAGES, "img-g2", "gone-2", "shared/gone"),
        ]

        report = execute_diagnose(store_engine, now=NOW)

        assert_only(report, {C.STORED_ROW_WITHOUT_TEXT: both, C.SHARED_STORED_FILE_KEY: both})


class TestEveryCheckAtOnce:
    def test_one_offending_row_per_check_is_reported_under_exactly_its_check(
        self, store_engine: Engine
    ) -> None:
        """D2: with one condition of each kind seeded beside the healthy
        store, each of the six checks reports its own row and only it."""
        seed_healthy(store_engine)
        seed_one_finding_per_check(store_engine)

        report = execute_diagnose(store_engine, now=NOW)

        found = by_check(report)
        assert (
            found[C.SOURCE_ROW_WITHOUT_DOCUMENT].rows
            == EXPECTED_ONE_PER_CHECK[C.SOURCE_ROW_WITHOUT_DOCUMENT]
        )
        for check, rows in EXPECTED_ONE_PER_CHECK.items():
            assert found[check].rows == rows, check
            assert found[check].total == len(rows), check
        chunk_text = found[C.CHUNK_TEXT_WITH_PARENT]
        assert chunk_text.total == 1
        assert chunk_text.rows[0].table is T.OCR_RESULTS
        assert chunk_text.rows[0].document_id == "A__chunk_0"
        assert chunk_text.rows[0].s3_key is None


def seed_one_finding_per_check(engine: Engine) -> None:
    source(engine, "f1-src", None)
    image(engine, "f2-img", "")
    image(engine, "f3-img", "gone")
    job(engine, "f4-req", "gone-job")
    text(engine, "A__chunk_0")
    image(engine, "f6-img-A", "A", "shared/f6")
    image(engine, "f6-img-B", "B", "shared/f6")


#: What ``seed_one_finding_per_check`` must produce, for the five checks whose
#: rows are fully specified (check 5's row id is not; see its own test).
EXPECTED_ONE_PER_CHECK: dict[OcrDiagnoseCheck, list[OcrDiagnoseRow]] = {
    C.SOURCE_ROW_WITHOUT_DOCUMENT: [
        row(T.OCR_FILE_CONTENT_BLOBS, "f1-src", None, "uploads/f1-src")
    ],
    C.IMAGE_ROW_WITHOUT_DOCUMENT: [row(T.OCR_IMAGES, "f2-img", "", "images/f2-img")],
    C.STORED_ROW_WITHOUT_TEXT: [row(T.OCR_IMAGES, "f3-img", "gone", "images/f3-img")],
    C.SUCCEEDED_JOB_WITHOUT_TEXT: [row(T.OCR_JOB_STATUS, "f4-req", "gone-job", None)],
    C.SHARED_STORED_FILE_KEY: [
        row(T.OCR_IMAGES, "f6-img-A", "A", "shared/f6"),
        row(T.OCR_IMAGES, "f6-img-B", "B", "shared/f6"),
    ],
}


# ---------------------------------------------------------------------------
# D3 — read-only
# ---------------------------------------------------------------------------


class ExplodingBlobs:
    """A blob client that must never be used: any attribute access is recorded
    and raises."""

    def __init__(self) -> None:
        object.__setattr__(self, "touched", [])

    def __getattr__(self, name: str) -> object:
        self.touched.append(name)
        raise AssertionError(f"the diagnose touched the blob client: {name}")


class TestReadOnly:
    @pytest.mark.parametrize("seed_findings", [False, True], ids=["healthy", "with-findings"])
    def test_the_diagnose_writes_no_row_and_never_calls_the_blob_client(
        self, store_engine: Engine, seed_findings: bool
    ) -> None:
        """D3: the command changes nothing. Through the activity method, with
        every statement the engine runs journalled: none is an INSERT, UPDATE
        or DELETE; every table's rows are the same afterwards; and a blob
        client that raises on any use is never touched."""
        seed_healthy(store_engine)
        if seed_findings:
            seed_one_finding_per_check(store_engine)
        rows_before = all_rows(store_engine)
        blobs = ExplodingBlobs()
        activities = OcrStoreActivities(store_engine, blobs, FakeMistralOcr())  # type: ignore[arg-type]
        journal = Journal()
        statements: list[str] = []

        def record(_c: object, _cur: object, statement: str, *_rest: object) -> None:
            statements.append(statement)

        sa.event.listen(store_engine, "before_cursor_execute", record)
        try:
            with journal.watch(store_engine):
                report = activities.diagnose_ocr_store()
        finally:
            sa.event.remove(store_engine, "before_cursor_execute", record)

        assert isinstance(report, OcrDiagnoseReport)
        assert any(result.total for result in report.checks) is seed_findings
        assert statements, "the diagnose ran no statement at all"
        assert journal.row_writes == []
        assert all(s.lstrip().upper().startswith("SELECT") for s in statements), statements
        assert all_rows(store_engine) == rows_before
        assert blobs.touched == []

    def test_the_activity_takes_the_snapshot_time_itself(self, store_engine: Engine) -> None:
        """Design "Report": the report says when the snapshot was taken — the
        activity stamps a timezone-aware time between its start and its end."""
        activities = OcrStoreActivities(store_engine, ExplodingBlobs(), FakeMistralOcr())  # type: ignore[arg-type]
        before = datetime.now(UTC)

        report = activities.diagnose_ocr_store()

        assert report.taken_at.tzinfo is not None
        assert before <= report.taken_at <= datetime.now(UTC)


# ---------------------------------------------------------------------------
# D4 — the cap
# ---------------------------------------------------------------------------


class TestCap:
    def test_a_check_over_the_cap_reports_the_true_total_and_the_first_rows(
        self, store_engine: Engine
    ) -> None:
        """D4: a check with more rows than the cap reports the true total and
        exactly the cap's worth of rows — the first by table name, then
        primary key — while a check under the cap lists all of its rows."""
        seed_healthy(store_engine)
        for row_id in ("s-07", "s-02", "s-05", "s-01", "s-06", "s-03", "s-04"):
            source(store_engine, row_id, None)
        image(store_engine, "img-empty", "")
        snapshot = read_diagnose_snapshot(store_engine)

        report = build_diagnose_report(snapshot, now=NOW, rows_per_check=3)

        found = by_check(report)
        capped = found[C.SOURCE_ROW_WITHOUT_DOCUMENT]
        assert capped.total == 7
        assert [r.row_id for r in capped.rows] == ["s-01", "s-02", "s-03"]
        assert found[C.IMAGE_ROW_WITHOUT_DOCUMENT].total == 1
        assert len(found[C.IMAGE_ROW_WITHOUT_DOCUMENT].rows) == 1
        assert report.rows_per_check == 3
        assert report.taken_at == NOW

    def test_the_first_rows_are_ordered_by_table_name_then_primary_key(
        self, store_engine: Engine
    ) -> None:
        """D4 (accepted reading: rows are ordered by table name, then primary
        key): a check that draws from two tables lists the source table's rows
        (``ocr_file_content_blobs``) before the image table's (``ocr_images``),
        each by primary key, and the cap cuts that order."""
        for row_id in ("b-img", "a-img", "c-img"):
            image(store_engine, row_id, "gone")
        for row_id in ("z-src", "y-src", "x-src"):
            source(store_engine, row_id, "gone")
        snapshot = read_diagnose_snapshot(store_engine)

        full = build_diagnose_report(snapshot, now=NOW, rows_per_check=10)
        cut = build_diagnose_report(snapshot, now=NOW, rows_per_check=4)

        order = [
            (T.OCR_FILE_CONTENT_BLOBS, "x-src"),
            (T.OCR_FILE_CONTENT_BLOBS, "y-src"),
            (T.OCR_FILE_CONTENT_BLOBS, "z-src"),
            (T.OCR_IMAGES, "a-img"),
            (T.OCR_IMAGES, "b-img"),
            (T.OCR_IMAGES, "c-img"),
        ]
        full_rows = by_check(full)[C.STORED_ROW_WITHOUT_TEXT]
        cut_rows = by_check(cut)[C.STORED_ROW_WITHOUT_TEXT]
        assert [(r.table, r.row_id) for r in full_rows.rows] == order
        assert full_rows.total == 6
        assert [(r.table, r.row_id) for r in cut_rows.rows] == order[:4]
        assert cut_rows.total == 6

    @pytest.mark.parametrize("extra", [-1, 0, 1, 5])
    def test_the_real_cap_through_the_activity(self, store_engine: Engine, extra: int) -> None:
        """D4 at the real constant, through the activity: with one fewer than
        the cap, exactly the cap, one more and five more offending rows, the
        total is the true count and the rows listed are the first
        ``min(count, cap)`` by primary key."""
        count = DIAGNOSE_ROWS_PER_CHECK + extra
        ids = [f"s-{n:04d}" for n in range(count)]
        with store_engine.begin() as conn:
            conn.execute(
                sa.insert(
                    sa.table("ocr_file_content_blobs", *(sa.column(c) for c in _SOURCE_COLS))
                ),
                [
                    {
                        "id": row_id,
                        "document_id": None,
                        "s3_key": f"uploads/{row_id}",
                        "mime_type": "application/pdf",
                        "file_size_bytes": 1,
                    }
                    for row_id in reversed(ids)
                ],
            )
        activities = OcrStoreActivities(store_engine, ExplodingBlobs(), FakeMistralOcr())  # type: ignore[arg-type]

        report = activities.diagnose_ocr_store()

        result = by_check(report)[C.SOURCE_ROW_WITHOUT_DOCUMENT]
        assert DIAGNOSE_ROWS_PER_CHECK == 100
        assert report.rows_per_check == DIAGNOSE_ROWS_PER_CHECK
        assert result.total == count
        assert [r.row_id for r in result.rows] == ids[:DIAGNOSE_ROWS_PER_CHECK]


_SOURCE_COLS = ("id", "document_id", "s3_key", "mime_type", "file_size_bytes")


# ---------------------------------------------------------------------------
# D6 — worker registration, and the workflow end to end
# ---------------------------------------------------------------------------


class TestWorkerRegistration:
    def test_worker_registers_the_diagnose_workflow(self) -> None:
        """D6: the worker's workflow list includes the diagnose workflow."""
        assert OcrDiagnoseWorkflow in workflows()

    def test_worker_registers_the_diagnose_activity(self) -> None:
        """D6: the worker's activity list registers the diagnose activity."""
        store = OcrStoreActivities.__new__(OcrStoreActivities)
        registered = {
            definition.name
            for definition in (
                activity._Definition.from_callable(method) for method in activity_methods(store)
            )
            if definition is not None
        }

        assert "diagnose_ocr_store" in registered

    @pytest.mark.parametrize("seed_findings", [False, True], ids=["healthy", "with-findings"])
    async def test_workflow_on_the_workers_real_registration_returns_the_report(
        self, env: WorkflowEnvironment, store_engine: Engine, seed_findings: bool
    ) -> None:
        """D6 with D1-D3, end to end: on a worker built from the real
        registration functions, with the real activity on a seeded store and a
        blob client that raises on any use, the workflow returns the expected
        report — zero findings for the healthy store, the six seeded findings
        otherwise."""
        seed_healthy(store_engine)
        if seed_findings:
            seed_one_finding_per_check(store_engine)
        blobs = ExplodingBlobs()
        activities = OcrStoreActivities(store_engine, blobs, FakeMistralOcr())  # type: ignore[arg-type]
        task_queue = f"diagnose-test-{uuid.uuid4().hex}"
        before = datetime.now(UTC)

        with ThreadPoolExecutor(max_workers=4) as executor:
            async with Worker(
                env.client,
                task_queue=task_queue,
                workflows=workflows(),
                activities=activity_methods(activities),
                activity_executor=executor,
            ):
                async with asyncio.timeout(120):
                    report = await env.client.execute_workflow(
                        OcrDiagnoseWorkflow.run,
                        OcrDiagnoseInput(),
                        id=f"diagnose-test-{uuid.uuid4().hex}",
                        task_queue=task_queue,
                    )

        assert isinstance(report, OcrDiagnoseReport)
        found = by_check(report)
        assert list(found) == list(OcrDiagnoseCheck)
        expected = EXPECTED_ONE_PER_CHECK if seed_findings else {}
        for check in OcrDiagnoseCheck:
            if check is C.CHUNK_TEXT_WITH_PARENT:
                assert found[check].total == (1 if seed_findings else 0)
                continue
            assert found[check].rows == expected.get(check, []), check
            assert found[check].total == len(expected.get(check, [])), check
        assert set(report.not_checked) == set(OcrDiagnoseNotChecked)
        assert before <= report.taken_at <= datetime.now(UTC)
        assert blobs.touched == []


# ---------------------------------------------------------------------------
# Postgres — the activity on the shared forge_test database
# ---------------------------------------------------------------------------


@pytest.fixture
def postgres_engine() -> Iterator[Engine]:
    """The shared ``forge_test`` database, emptied and migrated for this test
    (the route ``test_migrations.py`` uses; unreachable is a named error)."""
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
def test_diagnose_on_postgres_reports_the_findings_in_one_read_only_transaction(
    postgres_engine: Engine,
) -> None:
    """D2 and D3 on Postgres: the activity returns the expected findings for a
    seeded store, and its reads run in one transaction that Postgres itself
    reports as read-only.

    Each time the activity is about to read an ocr table, the same connection
    is asked for ``transaction_read_only`` and for ``now()`` (which Postgres
    fixes at transaction start): every read must see ``on`` and the same start
    time. Rows are also compared before and after.
    """
    engine = postgres_engine
    assert engine.dialect.name == "postgresql"
    seed_healthy(engine)
    seed_one_finding_per_check(engine)
    rows_before = all_rows(engine)
    blobs = ExplodingBlobs()
    activities = OcrStoreActivities(engine, blobs, FakeMistralOcr())  # type: ignore[arg-type]
    probes: list[tuple[str, object, str]] = []
    statements: list[str] = []
    probing = False

    def probe(conn: sa.Connection, _cur: object, statement: str, *_rest: object) -> None:
        nonlocal probing
        if probing:
            return
        statements.append(statement)
        if "ocr_" not in statement:
            return
        probing = True
        try:
            read_only = conn.execute(sa.text("SHOW transaction_read_only")).scalar_one()
            started = conn.execute(sa.text("SELECT now()")).scalar_one()
        finally:
            probing = False
        probes.append((read_only, started, statement))

    sa.event.listen(engine, "before_cursor_execute", probe)
    try:
        report = activities.diagnose_ocr_store()
    finally:
        sa.event.remove(engine, "before_cursor_execute", probe)

    found = by_check(report)
    for check, rows in EXPECTED_ONE_PER_CHECK.items():
        assert found[check].rows == rows, check
        assert found[check].total == len(rows), check
    assert found[C.CHUNK_TEXT_WITH_PARENT].total == 1
    assert found[C.CHUNK_TEXT_WITH_PARENT].rows[0].document_id == "A__chunk_0"
    # Four tables are read, each inside the same read-only transaction.
    tables_read = {
        name
        for _ro, _started, statement in probes
        for name in ("ocr_results", "ocr_job_status", "ocr_images", "ocr_file_content_blobs")
        if name in statement
    }
    assert tables_read == {"ocr_results", "ocr_job_status", "ocr_images", "ocr_file_content_blobs"}
    assert {read_only for read_only, _started, _statement in probes} == {"on"}
    assert len({started for _ro, started, _statement in probes}) == 1
    assert not any(
        s.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE")) for s in statements
    )
    assert all_rows(engine) == rows_before
    assert blobs.touched == []
