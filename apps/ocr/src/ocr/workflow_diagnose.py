"""OcrDiagnoseWorkflow — report ocr rows that do not belong to a findable document.

Read-only (owner directive 2026-12-13; development-plans/tasks/ocr-diagnose-command.md).
One activity reads the four ocr tables in one read transaction and returns the
report: per check, the true total and the first rows up to a cap. Nothing is
written and no stored file is touched. Concurrent runs are harmless, so the
CLI starts each under an auto-generated id.
"""

from __future__ import annotations

from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from ocr.models import OcrDiagnoseInput, OcrDiagnoseReport

# As the purge's listing activity: a handful of whole-table reads.
_DIAGNOSE_TIMEOUT = timedelta(seconds=30)
_RETRY = RetryPolicy(maximum_attempts=2)


@workflow.defn
class OcrDiagnoseWorkflow:
    """Run the read-only diagnose and return its report."""

    @workflow.run
    async def run(self, input: OcrDiagnoseInput) -> OcrDiagnoseReport:
        report: OcrDiagnoseReport = await workflow.execute_activity(
            "diagnose_ocr_store",
            start_to_close_timeout=_DIAGNOSE_TIMEOUT,
            retry_policy=_RETRY,
            result_type=OcrDiagnoseReport,
        )
        workflow.logger.info(
            "OcrDiagnose done: %d check(s) with findings",
            sum(1 for result in report.checks if result.total),
        )
        return report
