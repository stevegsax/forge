"""``OcrPurgeMarkedWorkflow`` — authored from the acceptance criteria.

Source of truth: ``development-plans/tasks/ocr-purge-marked-documents.md``
(Design "Workflow" and "One purge at a time"; AC1, AC7, AC10, AC12). The
workflow runs on the time-skipping ``env`` against three by-name mock
activities — the listing, the dry-run plan, and the real purge — each
recording what it was asked for. Both per-document mocks are always
registered, so a call to the wrong one is recorded and asserted on, never an
"activity not registered" hang.
"""

from __future__ import annotations

import asyncio
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest
import sqlalchemy as sa
from sax_platform.contracts.constants import OCR_TASK_QUEUE
from sax_platform.testing import FakeMistralOcr
from temporalio import activity
from temporalio.exceptions import ApplicationError, WorkflowAlreadyStartedError
from temporalio.worker import Worker

from ocr.activities import OcrStoreActivities
from ocr.cli import _start_and_wait
from ocr.models import (
    OcrPurgeCounts,
    OcrPurgeDocumentResult,
    OcrPurgeFailed,
    OcrPurgeFailureReason,
    OcrPurgeInput,
    OcrPurgePlanned,
    OcrPurgePurged,
    OcrPurgeResult,
    OcrPurgeSkipped,
    OcrPurgeSkipReason,
)
from ocr.store import Base
from ocr.worker import activity_methods, workflows
from ocr.workflow_purge import PURGE_WORKFLOW_ID, OcrPurgeMarkedWorkflow

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sax_platform.contracts.s3_blobs import S3Blobs
    from sqlalchemy import Engine
    from temporalio.testing import WorkflowEnvironment


def _counts(n: int) -> OcrPurgeCounts:
    return OcrPurgeCounts(
        job_status_rows=n,
        image_rows=n,
        source_rows=n,
        request_copy_files=n,
        image_files=n,
        source_files=n,
        chunk_result_rows=n,
    )


@dataclass(slots=True)
class Calls:
    """What the mock activities were asked for."""

    listings: int = 0
    planned: list[str] = field(default_factory=list)
    purged: list[str] = field(default_factory=list)
    in_flight: int = 0
    peak_in_flight: int = 0


def _mock_activities(
    calls: Calls,
    *,
    marked: Sequence[str],
    fail: Callable[[str], BaseException | None] = lambda _document_id: None,
    skip: frozenset[str] = frozenset(),
    hold_seconds: float = 0.0,
) -> list[Callable[..., object]]:
    """The three purge activities, mocked by registered name.

    ``fail(document_id)`` returns the exception that document's activity
    raises on every attempt (or None). Ids in ``skip`` come back skipped,
    not-marked. ``hold_seconds`` keeps each per-document call open so
    overlapping calls can be counted.
    """

    async def one(document_id: str, seen: list[str], *, dry_run: bool) -> OcrPurgeDocumentResult:
        seen.append(document_id)
        calls.in_flight += 1
        calls.peak_in_flight = max(calls.peak_in_flight, calls.in_flight)
        try:
            if hold_seconds:
                await asyncio.sleep(hold_seconds)
            error = fail(document_id)
            if error is not None:
                raise error
            if document_id in skip:
                return OcrPurgeDocumentResult(
                    outcome=OcrPurgeSkipped(
                        document_id=document_id, reason=OcrPurgeSkipReason.NOT_MARKED
                    )
                )
            counts = _counts(len(document_id))
            if dry_run:
                return OcrPurgeDocumentResult(
                    outcome=OcrPurgePlanned(
                        document_id=document_id, file_path=f"/in/{document_id}.pdf", counts=counts
                    )
                )
            return OcrPurgeDocumentResult(
                outcome=OcrPurgePurged(
                    document_id=document_id, file_path=f"/in/{document_id}.pdf", counts=counts
                )
            )
        finally:
            calls.in_flight -= 1

    @activity.defn(name="list_marked_ocr_documents")
    async def list_marked_ocr_documents() -> list[str]:
        calls.listings += 1
        return list(marked)

    @activity.defn(name="plan_ocr_document_purge")
    async def plan_ocr_document_purge(document_id: str) -> OcrPurgeDocumentResult:
        return await one(document_id, calls.planned, dry_run=True)

    @activity.defn(name="purge_ocr_document")
    async def purge_ocr_document(document_id: str) -> OcrPurgeDocumentResult:
        return await one(document_id, calls.purged, dry_run=False)

    return [list_marked_ocr_documents, plan_ocr_document_purge, purge_ocr_document]


async def _run(
    env: WorkflowEnvironment,
    activities: list[Callable[..., object]],
    *,
    dry_run: bool,
) -> OcrPurgeResult:
    """Run the workflow to completion on its own task queue and workflow id."""
    task_queue = f"purge-test-{uuid.uuid4().hex}"
    async with Worker(
        env.client,
        task_queue=task_queue,
        workflows=[OcrPurgeMarkedWorkflow],
        activities=activities,
    ):
        async with asyncio.timeout(120):
            return await env.client.execute_workflow(
                OcrPurgeMarkedWorkflow.run,
                OcrPurgeInput(dry_run=dry_run),
                id=f"purge-test-{uuid.uuid4().hex}",
                task_queue=task_queue,
            )


def _ids(count: int) -> list[str]:
    return [f"doc-{n:03d}" for n in range(count)]


class TestEmptyListing:
    @pytest.mark.parametrize("dry_run", [False, True], ids=["purge", "dry-run"])
    async def test_no_marked_documents_gives_an_empty_account(
        self, env: WorkflowEnvironment, dry_run: bool
    ) -> None:
        """AC1: with no marked documents the account is empty and no
        per-document activity runs."""
        calls = Calls()

        result = await _run(env, _mock_activities(calls, marked=[]), dry_run=dry_run)

        assert result.outcomes == []
        assert result.dry_run is dry_run
        assert calls.listings == 1
        assert calls.planned == []
        assert calls.purged == []


class TestAccount:
    @pytest.mark.parametrize("count", [1, 2, 9, 30])
    async def test_every_listed_document_appears_exactly_once(
        self, env: WorkflowEnvironment, count: int
    ) -> None:
        """AC10: every document marked when the listing ran appears in the
        account exactly once, and its activity ran exactly once — for one
        document and for more than fit in flight at once."""
        calls = Calls()
        marked = _ids(count)

        result = await _run(env, _mock_activities(calls, marked=marked), dry_run=False)

        assert sorted(o.document_id for o in result.outcomes) == marked
        assert sorted(calls.purged) == marked
        assert all(isinstance(o, OcrPurgePurged) for o in result.outcomes)
        assert calls.listings == 1

    async def test_each_outcome_is_the_one_its_document_returned(
        self, env: WorkflowEnvironment
    ) -> None:
        """AC10 / Design "typed outcomes": the account carries each document's
        own outcome unchanged — purged with its counts, or skipped with its
        reason — under that document's id."""
        calls = Calls()
        marked = ["a", "bb", "ccc", "dddd"]

        result = await _run(
            env,
            _mock_activities(calls, marked=marked, skip=frozenset({"bb"})),
            dry_run=False,
        )

        by_id = {o.document_id: o for o in result.outcomes}
        assert len(result.outcomes) == len(marked)
        assert by_id == {
            "a": OcrPurgePurged(document_id="a", file_path="/in/a.pdf", counts=_counts(1)),
            "bb": OcrPurgeSkipped(document_id="bb", reason=OcrPurgeSkipReason.NOT_MARKED),
            "ccc": OcrPurgePurged(document_id="ccc", file_path="/in/ccc.pdf", counts=_counts(3)),
            "dddd": OcrPurgePurged(document_id="dddd", file_path="/in/dddd.pdf", counts=_counts(4)),
        }

    async def test_documents_run_with_bounded_concurrency(self, env: WorkflowEnvironment) -> None:
        """Design "Workflow": one activity call per document *with bounded
        concurrency*. With 30 documents each held open, more than one is in
        flight at a time and never all 30. (The bound's value is not in the
        spec, so it is not pinned.)"""
        calls = Calls()
        marked = _ids(30)

        result = await _run(
            env, _mock_activities(calls, marked=marked, hold_seconds=0.05), dry_run=False
        )

        assert len(result.outcomes) == 30
        assert 1 < calls.peak_in_flight < 30


class TestDryRunRouting:
    async def test_dry_run_calls_only_the_plan_activity(self, env: WorkflowEnvironment) -> None:
        """AC9 (workflow half): a dry run calls the read-only plan activity for
        every document and never the purge activity."""
        calls = Calls()
        marked = _ids(11)

        result = await _run(env, _mock_activities(calls, marked=marked), dry_run=True)

        assert calls.purged == []
        assert sorted(calls.planned) == marked
        assert result.dry_run is True
        assert sorted(o.document_id for o in result.outcomes) == marked
        assert all(isinstance(o, OcrPurgePlanned) for o in result.outcomes)

    async def test_real_purge_calls_only_the_purge_activity(self, env: WorkflowEnvironment) -> None:
        """AC2 (workflow half): a real purge calls the purge activity for every
        document and never the plan activity."""
        calls = Calls()
        marked = _ids(11)

        result = await _run(env, _mock_activities(calls, marked=marked), dry_run=False)

        assert calls.planned == []
        assert sorted(calls.purged) == marked
        assert result.dry_run is False
        assert all(isinstance(o, OcrPurgePurged) for o in result.outcomes)


def _non_retryable(document_id: str) -> BaseException:
    return ApplicationError(f"boom {document_id}", type="BlobStoreDown", non_retryable=True)


def _retryable(document_id: str) -> BaseException:
    return RuntimeError(f"boom {document_id}")


class TestFailureIsolation:
    @pytest.mark.parametrize("make_error", [_non_retryable, _retryable], ids=["final", "retried"])
    @pytest.mark.parametrize("dry_run", [False, True], ids=["purge", "dry-run"])
    @pytest.mark.parametrize("failing", ["doc-000", "doc-004", "doc-010"])
    async def test_one_documents_activity_failure_becomes_its_failed_outcome(
        self,
        env: WorkflowEnvironment,
        make_error: Callable[[str], BaseException],
        dry_run: bool,
        failing: str,
    ) -> None:
        """AC7: an activity that raises for one document — outright, or on
        every retry — yields that document's ``failed`` outcome with the
        activity-failed reason from the closed enum, while every other document
        completes. The workflow itself does not fail."""
        calls = Calls()
        marked = _ids(11)

        result = await _run(
            env,
            _mock_activities(
                calls,
                marked=marked,
                fail=lambda document_id: (
                    make_error(document_id) if document_id == failing else None
                ),
            ),
            dry_run=dry_run,
        )

        by_id = {o.document_id: o for o in result.outcomes}
        assert sorted(o.document_id for o in result.outcomes) == marked
        failed = by_id[failing]
        assert isinstance(failed, OcrPurgeFailed)
        assert failed.reason is OcrPurgeFailureReason.ACTIVITY_FAILED
        assert failed.error_type
        done_type = OcrPurgePlanned if dry_run else OcrPurgePurged
        assert all(isinstance(o, done_type) for doc, o in by_id.items() if doc != failing)
        attempted = calls.planned if dry_run else calls.purged
        assert set(attempted) == set(marked)

    async def test_every_document_failing_still_returns_the_full_account(
        self, env: WorkflowEnvironment
    ) -> None:
        """AC7 / AC10: even when every document fails, the workflow returns an
        account naming each one once."""
        calls = Calls()
        marked = _ids(10)

        result = await _run(
            env, _mock_activities(calls, marked=marked, fail=_non_retryable), dry_run=False
        )

        assert sorted(o.document_id for o in result.outcomes) == marked
        assert all(
            isinstance(o, OcrPurgeFailed) and o.reason is OcrPurgeFailureReason.ACTIVITY_FAILED
            for o in result.outcomes
        )


class TestOnePurgeAtATime:
    async def test_second_real_purge_is_refused_while_one_is_running(
        self, env: WorkflowEnvironment
    ) -> None:
        """Design "One purge at a time": a real purge runs under the fixed
        workflow id, so starting a second while the first is running is refused
        by the workflow engine. Driven through the CLI's own start helper."""
        listing_started = asyncio.Event()
        release = asyncio.Event()

        @activity.defn(name="list_marked_ocr_documents")
        async def list_marked_ocr_documents() -> list[str]:
            listing_started.set()
            await release.wait()
            return []

        async def start() -> object:
            return await _start_and_wait(
                "OcrPurgeMarkedWorkflow",
                OcrPurgeInput(dry_run=False),
                workflow_id=PURGE_WORKFLOW_ID,
                address=None,
                timeout_hours=1.0,
            )

        assert PURGE_WORKFLOW_ID == "ocr-purge"
        with patch("ocr.cli._connect_checked", new=AsyncMock(return_value=env.client)):
            async with Worker(
                env.client,
                task_queue=OCR_TASK_QUEUE,
                workflows=[OcrPurgeMarkedWorkflow],
                activities=[list_marked_ocr_documents],
            ):
                first = asyncio.create_task(start())
                try:
                    async with asyncio.timeout(60):
                        await listing_started.wait()
                    with pytest.raises(WorkflowAlreadyStartedError):
                        await start()
                finally:
                    release.set()
                async with asyncio.timeout(60):
                    raw = await first

        assert OcrPurgeResult.model_validate(raw).outcomes == []


class TestWorkerRegistration:
    def test_worker_registers_the_purge_workflow(self) -> None:
        """AC12: the worker's workflow list includes the purge workflow."""
        assert OcrPurgeMarkedWorkflow in workflows()

    def test_worker_registers_the_three_purge_activities(self) -> None:
        """AC12: the worker's activity list registers the listing, plan and
        purge activities under the names the workflow calls."""
        store = OcrStoreActivities.__new__(OcrStoreActivities)
        registered = {
            definition.name
            for definition in (
                activity._Definition.from_callable(method) for method in activity_methods(store)
            )
            if definition is not None
        }

        assert {
            "list_marked_ocr_documents",
            "plan_ocr_document_purge",
            "purge_ocr_document",
        } <= registered

    async def test_workflow_runs_against_the_workers_real_registration(
        self, env: WorkflowEnvironment, store_activities: OcrStoreActivities
    ) -> None:
        """AC12 / AC1, end to end: a worker built from the real registration
        functions (real activities on a migrated, empty store) serves the
        workflow — the names the workflow calls are the names registered — and
        an empty store gives an empty account."""
        result = await _run_registered(env, store_activities, dry_run=False)

        assert result == OcrPurgeResult(dry_run=False, outcomes=[])

    async def test_registered_worker_plans_then_purges_a_marked_document(
        self,
        env: WorkflowEnvironment,
        store_activities: OcrStoreActivities,
        store_engine: Engine,
        blobs: S3Blobs,
        ocr_s3: str,
    ) -> None:
        """AC12 with AC2, AC3 and AC9, end to end through the real worker
        registration, the real activities and the real blob client (on the
        suite's in-memory S3): the dry run reports the marked document's
        counts and deletes nothing; the real purge then reports the same
        counts, and the marked document's rows and stored files are gone while
        the unmarked document keeps all of its own."""
        tag = uuid.uuid4().hex
        doomed = _seed(store_engine, blobs, f"doomed-{tag}", marked=True)
        kept = _seed(store_engine, blobs, f"kept-{tag}", marked=False)
        expected = OcrPurgeCounts(
            job_status_rows=1,
            image_rows=1,
            source_rows=1,
            request_copy_files=1,
            image_files=1,
            source_files=1,
            chunk_result_rows=0,
        )

        dry = await _run_registered(env, store_activities, dry_run=True)

        assert dry == OcrPurgeResult(
            dry_run=True,
            outcomes=[
                OcrPurgePlanned(
                    document_id=f"doomed-{tag}", file_path=f"/in/doomed-{tag}.pdf", counts=expected
                )
            ],
        )
        assert _stored_keys(ocr_s3, tag) == doomed | kept
        assert _document_ids(store_engine) == {f"doomed-{tag}", f"kept-{tag}"}

        real = await _run_registered(env, store_activities, dry_run=False)

        assert real == OcrPurgeResult(
            dry_run=False,
            outcomes=[
                OcrPurgePurged(
                    document_id=f"doomed-{tag}", file_path=f"/in/doomed-{tag}.pdf", counts=expected
                )
            ],
        )
        assert _stored_keys(ocr_s3, tag) == kept
        assert _document_ids(store_engine) == {f"kept-{tag}"}
        # AC17: the file path rides in the workflow result (pinned by the two
        # equalities above); no stored-file key of either document does.
        for result in (dry, real):
            serialized = result.model_dump_json()
            assert f"/in/doomed-{tag}.pdf" in serialized
            assert [key for key in doomed | kept if key in serialized] == []


class _BlobsFailingFor:
    """The real blob client, except that every delete of a key carrying
    *marker* raises — one document's stored files can never be deleted."""

    def __init__(self, inner: S3Blobs, marker: str) -> None:
        self._inner = inner
        self._marker = marker

    def build_key(self, blob_id: str) -> str:
        return self._inner.build_key(blob_id)

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self._inner.put(key, data, content_type)

    def get(self, key: str) -> bytes:
        return self._inner.get(key)

    def delete(self, key: str) -> None:
        if self._marker in key:
            raise ConnectionError(f"cannot delete {key}")
        self._inner.delete(key)


class TestRegisteredWorkerWithAFailingBlobStore:
    async def test_document_whose_deletes_always_raise_fails_and_the_others_are_purged(
        self,
        env: WorkflowEnvironment,
        store_engine: Engine,
        blobs: S3Blobs,
        ocr_s3: str,
    ) -> None:
        """AC18 with AC7 and AC17, through the worker's real registration: a
        document whose stored-file deletes raise on every attempt ends as a
        ``failed`` outcome with the activity-failed reason and a non-empty
        error type, the other marked documents are purged, the failed document
        keeps its rows and its stored files, and no stored-file key reaches
        the workflow result (not even through the failure's message)."""
        tag = uuid.uuid4().hex
        stuck = _seed(store_engine, blobs, f"b-stuck-{tag}", marked=True)
        first = _seed(store_engine, blobs, f"a-fine-{tag}", marked=True)
        last = _seed(store_engine, blobs, f"c-fine-{tag}", marked=True)
        activities = OcrStoreActivities(
            store_engine,
            _BlobsFailingFor(blobs, f"b-stuck-{tag}"),  # type: ignore[arg-type]
            FakeMistralOcr(),
        )

        result = await _run_registered(env, activities, dry_run=False)

        by_id = {o.document_id: o for o in result.outcomes}
        assert sorted(by_id) == [f"a-fine-{tag}", f"b-stuck-{tag}", f"c-fine-{tag}"]
        assert len(result.outcomes) == 3
        failed = by_id[f"b-stuck-{tag}"]
        assert isinstance(failed, OcrPurgeFailed)
        assert failed.reason is OcrPurgeFailureReason.ACTIVITY_FAILED
        assert failed.error_type
        assert isinstance(by_id[f"a-fine-{tag}"], OcrPurgePurged)
        assert isinstance(by_id[f"c-fine-{tag}"], OcrPurgePurged)
        assert _stored_keys(ocr_s3, tag) == stuck
        assert _document_ids(store_engine) == {f"b-stuck-{tag}"}
        serialized = result.model_dump_json()
        assert [key for key in stuck | first | last if key in serialized] == []


async def _run_registered(
    env: WorkflowEnvironment, store_activities: OcrStoreActivities, *, dry_run: bool
) -> OcrPurgeResult:
    """Run the workflow on a worker built from ``ocr.worker``'s own registration."""
    task_queue = f"purge-test-{uuid.uuid4().hex}"
    with ThreadPoolExecutor(max_workers=4) as executor:
        async with Worker(
            env.client,
            task_queue=task_queue,
            workflows=workflows(),
            activities=activity_methods(store_activities),
            activity_executor=executor,
        ):
            async with asyncio.timeout(120):
                return await env.client.execute_workflow(
                    OcrPurgeMarkedWorkflow.run,
                    OcrPurgeInput(dry_run=dry_run),
                    id=f"purge-test-{uuid.uuid4().hex}",
                    task_queue=task_queue,
                )


_TABLES = Base.metadata.tables


def _seed(engine: Engine, blobs: S3Blobs, document_id: str, *, marked: bool) -> set[str]:
    """One document with one of everything; returns its stored-file keys.

    A text row, one job line with its request copy (``ocr-request-<request
    id>``), one image row and one source row, each naming a stored file.
    """
    request_copy = blobs.build_key(f"ocr-request-req-{document_id}")
    image_key = f"images/{document_id}.png"
    source_key = f"uploads/{document_id}.pdf"
    with engine.begin() as conn:
        conn.execute(
            sa.insert(_TABLES["ocr_results"]),
            [
                {
                    "document_id": document_id,
                    "file_path": f"/in/{document_id}.pdf",
                    "text": "text",
                    "page_count": 1,
                    "model_name": "test-model",
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "batch_id": "batch",
                    "workflow_id": "wf",
                    "marked_for_removal": marked,
                }
            ],
        )
        conn.execute(
            sa.insert(_TABLES["ocr_job_status"]),
            [
                {
                    "request_id": f"req-{document_id}",
                    "document_id": document_id,
                    "file_path": "",
                    "status": "succeeded",
                }
            ],
        )
        conn.execute(
            sa.insert(_TABLES["ocr_images"]),
            [
                {
                    "id": f"img-{document_id}",
                    "document_id": document_id,
                    "page_index": 0,
                    "original_image_id": "orig",
                    "s3_key": image_key,
                    "mime_type": "image/png",
                    "file_size_bytes": 3,
                }
            ],
        )
        conn.execute(
            sa.insert(_TABLES["ocr_file_content_blobs"]),
            [
                {
                    "id": f"src-{document_id}",
                    "document_id": document_id,
                    "s3_key": source_key,
                    "mime_type": "application/pdf",
                    "file_size_bytes": 3,
                }
            ],
        )
    blobs.put(request_copy, b"req", "application/json")
    blobs.put(image_key, b"img", "image/png")
    blobs.put(source_key, b"src", "application/pdf")
    return {request_copy, image_key, source_key}


def _stored_keys(bucket: str, tag: str) -> set[str]:
    """Every key in the test bucket that belongs to this test (carries *tag*)."""
    import boto3

    pages = boto3.client("s3").get_paginator("list_objects_v2").paginate(Bucket=bucket)
    return {
        item["Key"] for page in pages for item in page.get("Contents", []) if tag in item["Key"]
    }


def _document_ids(engine: Engine) -> set[str]:
    """Every document id any of the four per-document tables still carries."""
    found: set[str] = set()
    with engine.connect() as conn:
        for name in ("ocr_results", "ocr_job_status", "ocr_images", "ocr_file_content_blobs"):
            found.update(conn.execute(sa.select(_TABLES[name].c.document_id)).scalars())
    return found
