"""OcrPurgeMarkedWorkflow — delete everything ocr holds for every marked document.

Owner ruling 2026-12-13 (docs/reviews/ocr-purge-marked-scope-brief-2026-12-13.md):
a purge deletes, for each document marked for removal, its ``ocr_results`` row
and any leftover chunk ``ocr_results`` rows, its job lines (chunk ids
included), its image and source rows, and every stored
file — the original upload, the extracted images and the request copies. It is
run on demand (``ocr purge --yes``); there is no schedule. Irreversible.

The workflow lists the marked document ids once (sorted, so the run is
deterministic), then runs one activity per document, a bounded number at a
time. Each activity purges one document under a lock on its ``ocr_results``
row, stored files first and rows after (see
``ocr.activities.execute_purge_document``). An activity that still fails after
its retries becomes that document's ``failed`` outcome; it never fails the
workflow or stops the other documents. The result is the full account: one
outcome per listed document, in listing order.

With ``dry_run`` the per-document activity is the read-only plan, which
reports the counts a real purge of the same state would delete and deletes
nothing.

A real purge is started under a fixed workflow id by the CLI, so a second
concurrent purge is refused by the workflow engine; a dry run takes an
auto-generated id.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Final

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError

with workflow.unsafe.imports_passed_through():
    from ocr.models import (
        OcrPurgeDocumentResult,
        OcrPurgeFailed,
        OcrPurgeFailureReason,
        OcrPurgeInput,
        OcrPurgeOutcome,
        OcrPurgeResult,
    )

#: The workflow id every real purge runs under (one purge at a time).
PURGE_WORKFLOW_ID: Final = "ocr-purge"

_LIST_TIMEOUT = timedelta(seconds=30)
# One document: a handful of queries plus one S3 delete per stored file. A
# document with hundreds of extracted images needs hundreds of deletes.
_DOCUMENT_TIMEOUT = timedelta(seconds=300)
_RETRY = RetryPolicy(maximum_attempts=2)
# Documents in flight at once; below the ocr worker's 20 concurrent activities
# so a purge never takes every slot from submissions running alongside it.
_CONCURRENCY: Final = 8


def _failed_outcome(document_id: str, err: ActivityError) -> OcrPurgeFailed:
    """The ``failed`` outcome for a document whose activity failed after its retries."""
    cause = err.cause
    if isinstance(cause, ApplicationError):
        error_type = cause.type or type(cause).__name__
        error_message = cause.message
    elif cause is not None:
        error_type = type(cause).__name__
        error_message = str(cause)
    else:
        error_type = type(err).__name__
        error_message = str(err)
    return OcrPurgeFailed(
        document_id=document_id,
        reason=OcrPurgeFailureReason.ACTIVITY_FAILED,
        error_type=error_type,
        error_message=error_message,
    )


@workflow.defn
class OcrPurgeMarkedWorkflow:
    """Purge (or, with ``dry_run``, plan the purge of) every marked document."""

    @workflow.run
    async def run(self, input: OcrPurgeInput) -> OcrPurgeResult:
        document_ids: list[str] = await workflow.execute_activity(
            "list_marked_ocr_documents",
            start_to_close_timeout=_LIST_TIMEOUT,
            retry_policy=_RETRY,
            result_type=list[str],
        )
        workflow.logger.info(
            "OcrPurgeMarked started: dry_run=%s documents=%d", input.dry_run, len(document_ids)
        )

        activity_name = "plan_ocr_document_purge" if input.dry_run else "purge_ocr_document"
        outcomes: list[OcrPurgeOutcome] = []
        for start in range(0, len(document_ids), _CONCURRENCY):
            batch = document_ids[start : start + _CONCURRENCY]
            outcomes.extend(
                await asyncio.gather(
                    *(self._one_document(activity_name, document_id) for document_id in batch)
                )
            )

        workflow.logger.info(
            "OcrPurgeMarked done: dry_run=%s outcomes=%d", input.dry_run, len(outcomes)
        )
        return OcrPurgeResult(dry_run=input.dry_run, outcomes=outcomes)

    async def _one_document(self, activity_name: str, document_id: str) -> OcrPurgeOutcome:
        """One document's outcome; a final activity failure becomes its ``failed`` outcome."""
        try:
            result: OcrPurgeDocumentResult = await workflow.execute_activity(
                activity_name,
                document_id,
                start_to_close_timeout=_DOCUMENT_TIMEOUT,
                retry_policy=_RETRY,
                result_type=OcrPurgeDocumentResult,
            )
        except ActivityError as err:
            workflow.logger.warning(
                "OcrPurgeMarked: document_id=%s activity failed after retries", document_id
            )
            return _failed_outcome(document_id, err)
        return result.outcome
