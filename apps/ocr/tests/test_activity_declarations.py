"""How each OCR activity is *declared* — ``async def`` or plain ``def``.

The Python SDK runs an ``async def`` activity on the worker's own event loop —
the same thread that answers every workflow task inside the 10-second
workflow-task timeout. An activity that blocks there (a file read off a cloud
mount, a boto3 put, a sync SQLAlchemy query) freezes workflow scheduling for
its whole duration. A plain ``def`` activity runs on the Worker's
``activity_executor`` thread pool instead, so the loop thread stays free.

So the declaration keyword is a contract, not a style choice, and it is pinned
here by name. The three activities that must stay ``async def`` are exactly
those that await ``sax_platform.ocr.MistralOcr`` (built on the Mistral SDK's
async client, so they cannot be plain ``def``). Every other activity must be a
plain ``def``.

Discovery reads the class, never a hand-maintained list, so an activity added
later fails :meth:`TestActivityClassification.test_every_declared_activity_is_classified`
until it is classified here deliberately.
"""

from __future__ import annotations

import inspect

import pytest
from temporalio import activity

from ocr.activities import OcrStoreActivities
from ocr.worker import activity_methods

# Awaits MistralOcr (async Mistral SDK client) — must stay ``async def``.
ASYNC_ACTIVITIES = frozenset(
    {
        "submit_ocr_batch",
        "fetch_and_store_ocr_result",
        "sweep_mistral_batches",
    }
)

# Blocking I/O (files, S3, sync SQLAlchemy) — must stay plain ``def`` so it
# runs on the worker's activity thread pool and not on the event loop.
SYNC_ACTIVITIES = frozenset(
    {
        "read_and_store_file_content",
        "split_file_into_chunks",
        "build_ocr_request_blob",
        "delete_file_content_blob",
        "upsert_ocr_status",
        "reassemble_ocr_chunks",
        "export_ocr_document",
        "check_ocr_duplicate",
        "mark_ocr_for_removal",
        "clear_ocr_removal_mark",
        "list_ocr_jobs",
        "list_live_ocr_jobs",
        "record_tracker_heartbeat",
        "list_marked_ocr_documents",
        "plan_ocr_document_purge",
        "purge_ocr_document",
        "diagnose_ocr_store",
    }
)

EXPECTED_ACTIVITY_COUNT = 20


def declared_activities() -> dict[str, activity._Definition]:
    """Every ``@activity.defn`` method on ``OcrStoreActivities``, by registered name.

    Reads the class rather than the worker's registration list: a new activity
    shows up here the moment it is decorated.
    """
    found: dict[str, activity._Definition] = {}
    for _attr, member in inspect.getmembers(OcrStoreActivities, callable):
        definition = activity._Definition.from_callable(member)
        if definition is not None:
            found[definition.name] = definition
    return found


class TestActivityClassification:
    def test_classification_table_is_a_partition(self) -> None:
        """Guards the table itself: a typo that duplicates a name would
        otherwise silently shrink the set being asserted."""
        assert not (ASYNC_ACTIVITIES & SYNC_ACTIVITIES)
        assert len(ASYNC_ACTIVITIES) + len(SYNC_ACTIVITIES) == EXPECTED_ACTIVITY_COUNT

    def test_every_declared_activity_is_classified(self) -> None:
        assert set(declared_activities()) == ASYNC_ACTIVITIES | SYNC_ACTIVITIES

    def test_declared_activity_count(self) -> None:
        assert len(declared_activities()) == EXPECTED_ACTIVITY_COUNT

    @pytest.mark.parametrize("name", sorted(ASYNC_ACTIVITIES))
    def test_mistral_activities_are_async(self, name: str) -> None:
        """These await the async Mistral client; converting one to plain ``def``
        would submit a coroutine object to the thread pool and never await it."""
        definition = declared_activities()[name]
        assert definition.is_async is True
        assert inspect.iscoroutinefunction(definition.fn)

    @pytest.mark.parametrize("name", sorted(SYNC_ACTIVITIES))
    def test_blocking_activities_are_sync(self, name: str) -> None:
        """These do blocking I/O; as ``async def`` they run on the worker's event
        loop and stall every workflow task into its 10-second timeout."""
        definition = declared_activities()[name]
        assert definition.is_async is False
        assert not inspect.iscoroutinefunction(definition.fn)


class TestWorkerRegistration:
    def test_worker_registers_every_declared_activity(self) -> None:
        """The declaration split is only load-bearing for activities the worker
        actually serves: registration and declaration must cover the same set."""
        store = OcrStoreActivities.__new__(OcrStoreActivities)
        registered = {
            definition.name
            for definition in (
                activity._Definition.from_callable(method) for method in activity_methods(store)
            )
            if definition is not None
        }
        assert registered == set(declared_activities())
