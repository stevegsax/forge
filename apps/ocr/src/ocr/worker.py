"""Temporal worker entry point for the OCR app — the composition root (T3.6).

Runs on ``ocr-task-queue`` (same namespace + database as the platform). Builds
the per-process settings, store engine, blob client, and Mistral OCR capability
ONCE at startup, injects all three into ``OcrStoreActivities``, and registers its
bound methods. Each OcrStoreWorkflow polls its own Mistral batch on a timer
(T4.2) and records the terminal outcome on the platform ``batch_jobs`` ledger
cross-queue — no signals.

This module is where OCR first gained logging: nothing configured a handler
before T3.6, so worker output went nowhere. ``setup_logging("ocr", console=True)``
attaches a rotating file handler (under ``$XDG_STATE_HOME/ocr`` or
``FORGE_LOG_DIR``) plus a stderr console handler, and ``silence_noisy_loggers``
quiets the Mistral SDK's OTel JSON-parse warnings.
"""

from __future__ import annotations

import logging
import os
from datetime import timedelta
from typing import TYPE_CHECKING, Final

from sax_platform.config import resolve_forge_env, resolve_temporal_target
from sax_platform.contracts.constants import OCR_TASK_QUEUE
from sax_platform.contracts.s3_blobs import S3Blobs
from sax_platform.db import get_store_engine
from sax_platform.logging import setup_logging, silence_noisy_loggers
from sax_platform.temporal.client import connect_temporal
from sax_platform.temporal.identity import require_clean_prod_code, stamped_worker_identity
from sax_platform.temporal.worker import run_worker as _run_worker
from temporalio.client import (
    Schedule,
    ScheduleActionStartWorkflow,
    ScheduleAlreadyRunningError,
    ScheduleIntervalSpec,
    ScheduleOverlapPolicy,
    SchedulePolicy,
    ScheduleSpec,
    ScheduleState,
    ScheduleUpdate,
    ScheduleUpdateInput,
)

from ocr.activities import OcrStoreActivities
from ocr.settings import OcrSettings
from ocr.workflow_diagnose import OcrDiagnoseWorkflow
from ocr.workflow_export import OcrExportWorkflow
from ocr.workflow_list_jobs import OcrListJobsWorkflow
from ocr.workflow_mark_removal import (
    OcrClearRemovalMarkWorkflow,
    OcrMarkForRemovalWorkflow,
)
from ocr.workflow_purge import OcrPurgeMarkedWorkflow
from ocr.workflow_store import OcrStoreWorkflow
from ocr.workflow_submit import OcrSubmitWorkflow
from ocr.workflow_tracker import OcrBatchTrackerWorkflow

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from sax_platform.ocr import MistralOcr
    from temporalio.client import Client

logger = logging.getLogger(__name__)

# The stateless status tracker (T4.4) is driven by a Temporal Schedule, not an
# in-workflow timer: one short ``OcrBatchTrackerWorkflow`` run every five minutes
# (300s; re-tuned from 120s on 2026-08-04 to halve the provider list-endpoint
# traffic — completion latency, not throughput, is what the cadence costs).
# overlap=SKIP plus the execution-timeout backstop guard against a wedged run
# starving later cycles: the timeout now *equals* the interval, so a hung run
# occupies its own slot and blanks at most the one fire due as its 5-minute
# ceiling expires — bounded skipping, and the store children wait against the 25h
# batch ceiling, which absorbs a lost cycle with room to spare. The 5-minute
# timeout stays a backstop rather than a live constraint: a healthy run is one
# Mistral list call (120s activity timeout) plus a single-row heartbeat upsert.
_TRACKER_SCHEDULE_ID: Final = "ocr-batch-tracker"
_TRACKER_INTERVAL: Final = timedelta(seconds=300)
_TRACKER_EXECUTION_TIMEOUT: Final = timedelta(minutes=5)

# How many activities this worker accepts from Temporal at once — and, because
# the scaffold sizes the activity thread pool from it, how many can execute at
# once. Above the shared default of 8 (owner figure, 2026-09-14) because OCR's
# activities are I/O-bound and spawn no subprocesses: twenty threads parked on
# a cloud-mount read or an S3 round trip cost memory, not CPU, and each one
# waiting is a workflow-task slot not lost. Raising this raises the pool with
# it; the two cannot drift apart.
_MAX_CONCURRENT_ACTIVITIES: Final = 20


def _verify_store_schema(url: str) -> None:
    """Verify the OCR chain against this code's head, or refuse to start.

    Startup applies no DDL (the 2026-08-02 schema-change agreement with the
    sax-datastores operator): the application credential cannot, and a migration
    running as a side effect of a process start crash-loops the fleet when it
    fails. A database behind this code's head raises
    :class:`~sax_platform.db.SchemaVersionError` — its message names the chain,
    both revisions, the masked database, and the fix (``ocr migrate`` on dev,
    the change-request process on prod) — and the worker exits. A database
    *ahead* of this code is allowed and logs a warning: under expand/contract
    the schema change lands before the code that uses it.
    """
    from sqlalchemy.engine import make_url

    from ocr.store import verify_schema

    revision = verify_schema(url)
    logger.info(
        "OCR schema verified at %s: %s",
        revision,
        make_url(url).render_as_string(hide_password=True),
    )


def _build_mistral_ocr(api_key: str | None) -> MistralOcr | None:
    """Construct the Mistral OCR capability, or ``None`` when no key is set.

    OCR now polls its own Mistral batches (T4.2, D88): ``OcrStoreActivities``
    submits, polls status, and fetches results through this capability, so the
    worker requires it and injects it (``run_worker`` fails fast on a missing
    key). This builder stays total — it returns ``None`` for an empty key and the
    composition root turns that into the startup error.

    Local import: ``sax_platform.ocr``'s runtime touch points pull in ``mistralai``
    lazily, but the client construction here does, so it is kept out of worker.py's
    top-level import graph (mirroring ``_verify_store_schema``'s local import).
    """
    if not api_key:
        return None
    from sax_platform.ocr import MistralOcr, make_mistral_client

    return MistralOcr(make_mistral_client(api_key))


async def _ensure_schedule(
    client: Client,
    schedule_id: str,
    workflow_name: str,
    interval: timedelta,
    execution_timeout: timedelta = _TRACKER_EXECUTION_TIMEOUT,
) -> None:
    """Create the tracker Schedule, or reconcile an existing one to match (idempotent).

    Ported from the T1.3 forge signal-poller wiring (deleted in T4.1) and adapted:
    the tracker workflow takes NO argument, runs on ``ocr-task-queue``, fires every
    ``interval`` with overlap=SKIP, and is bounded by ``execution_timeout``. On a
    fresh worker the Schedule is created; on restart ``create_schedule`` raises
    ``ScheduleAlreadyRunningError`` and we update the live Schedule's spec/action/
    policy in place so config drift can never accumulate.
    """
    schedule = Schedule(
        action=ScheduleActionStartWorkflow(
            workflow_name,
            id=f"{schedule_id}-run",
            task_queue=OCR_TASK_QUEUE,
            execution_timeout=execution_timeout,
        ),
        spec=ScheduleSpec(intervals=[ScheduleIntervalSpec(every=interval)]),
        policy=SchedulePolicy(overlap=ScheduleOverlapPolicy.SKIP),
        state=ScheduleState(note=f"OCR schedule: {schedule_id}"),
    )
    try:
        await client.create_schedule(schedule_id, schedule)
        logger.info("Created schedule %s (every %s)", schedule_id, interval)
    except ScheduleAlreadyRunningError:
        handle = client.get_schedule_handle(schedule_id)

        async def _updater(input: ScheduleUpdateInput) -> ScheduleUpdate:
            input.description.schedule.spec = schedule.spec
            input.description.schedule.action = schedule.action
            input.description.schedule.policy = schedule.policy
            return ScheduleUpdate(schedule=input.description.schedule)

        await handle.update(_updater)
        logger.info("Reconciled existing schedule %s", schedule_id)


def workflows() -> list[type]:
    """The OCR workflow classes registered on the worker."""
    return [
        OcrSubmitWorkflow,
        OcrStoreWorkflow,
        OcrBatchTrackerWorkflow,
        OcrExportWorkflow,
        OcrListJobsWorkflow,
        OcrMarkForRemovalWorkflow,
        OcrClearRemovalMarkWorkflow,
        OcrPurgeMarkedWorkflow,
        OcrDiagnoseWorkflow,
    ]


def activity_methods(store: OcrStoreActivities) -> list[Callable[..., Any]]:
    """The OCR activities registered on the worker: ``store``'s bound methods.

    One list, shared by the worker and the consumer-side e2e test, so the
    registered set stays defined in exactly one place.
    """
    return [
        store.read_and_store_file_content,
        store.split_file_into_chunks,
        store.build_ocr_request_blob,
        store.submit_ocr_batch,
        store.fetch_and_store_ocr_result,
        store.delete_file_content_blob,
        store.upsert_ocr_status,
        store.reassemble_ocr_chunks,
        store.export_ocr_document,
        store.check_ocr_duplicate,
        store.mark_ocr_for_removal,
        store.clear_ocr_removal_mark,
        store.list_ocr_jobs,
        store.list_live_ocr_jobs,
        store.sweep_mistral_batches,
        store.record_tracker_heartbeat,
        store.list_marked_ocr_documents,
        store.plan_ocr_document_purge,
        store.purge_ocr_document,
        store.diagnose_ocr_store,
    ]


async def run_worker(address: str | None = None, *, identity: str | None = None) -> None:
    """Connect to Temporal and run the OCR worker until interrupted.

    The composition root: reads settings once (fail-fast on a missing
    ``FORGE_DB_URL`` or ``MISTRAL_API_KEY``), runs migrations, configures logging,
    builds the store engine + blob client + Mistral capability ONCE, injects all
    three into ``OcrStoreActivities``, installs the status-tracker Schedule
    (``_ensure_schedule``, before serving work), then hands the bound methods and
    workflows to the shared ``sax_platform.temporal.worker.run_worker`` (Worker
    construction + graceful SIGINT/SIGTERM drain). ``address`` overrides the
    settings-resolved Temporal address (used by the CLI's ``--temporal-address``
    option); ``graceful_shutdown_timeout`` is 5 minutes to match the shared default.

    The environment guard runs FIRST, before settings/store/logging: an unset or
    invalid ``FORGE_ENV`` raises :class:`ForgeEnvError` (its message is complete
    and actionable) so the worker can never reach a database without an
    explicitly declared environment.
    """
    env = resolve_forge_env(os.environ)
    # Prod may only run a commit (D103): the worker execs `uv run` out of its
    # checkout, so a dirty or unverifiable tree would deploy code no commit
    # describes. Exits 78 before migrations/logging/Mistral setup; dev and test
    # are unaffected.
    require_clean_prod_code(env)

    from datetime import timedelta

    settings = OcrSettings()

    # Derive the Temporal target BEFORE store/Mistral setup: a dev/test ocr worker
    # (and the ocr-batch-tracker Schedule it installs) lands in its environment's
    # own namespace by construction, never production's. A bad address override
    # raises ForgeEnvError here so the worker fails fast, before it touches a DB.
    target = resolve_temporal_target(env, address_override=address or settings.temporal.address)

    _verify_store_schema(settings.db.url)

    setup_logging("ocr", console=True)
    silence_noisy_loggers()
    logger.info("ocr worker starting: env=%s", env)

    engine = get_store_engine(settings.db.url)
    # OCR requires S3: build the client unconditionally so an unset bucket fails
    # fast here (S3Blobs raises on an empty bucket) rather than at first use.
    blobs = S3Blobs(settings.blob.bucket or "", settings.blob.prefix)
    # OCR now polls its own Mistral batches (T4.2): the capability is required.
    # Fail fast at startup on a missing key rather than at the first submit/poll.
    mistral = _build_mistral_ocr(settings.llm.mistral_api_key)
    if mistral is None:
        msg = "OCR worker requires MISTRAL_API_KEY (it submits and polls its own Mistral batches)."
        raise ValueError(msg)
    logger.info("OCR worker: store engine + blobs + Mistral OCR ready")

    store = OcrStoreActivities(engine, blobs, mistral)

    # Stamp the launch-time git version onto the identity (see
    # sax_platform.temporal.identity): the worker binds its code at import while the
    # tree it was exec'd from moves on, so `temporal task-queue describe
    # --task-queue ocr-task-queue` is where "which code is this worker running?"
    # gets answered. An undiscoverable version leaves the identity unchanged.
    identity = stamped_worker_identity(identity)

    client = await connect_temporal(
        target.address,
        identity=identity,
        namespace=target.namespace,
        settings=settings.temporal,
    )

    # Install the status-tracker Schedule before serving work: without it the store
    # children never receive their status hints, so the worker would be useless.
    # A failure here should abort startup rather than run a worker that can't finish
    # a batch.
    await _ensure_schedule(
        client,
        _TRACKER_SCHEDULE_ID,
        "OcrBatchTrackerWorkflow",
        _TRACKER_INTERVAL,
    )

    await _run_worker(
        client,
        task_queue=OCR_TASK_QUEUE,
        workflows=workflows(),
        activities=activity_methods(store),
        max_concurrent_activities=_MAX_CONCURRENT_ACTIVITIES,
        graceful_shutdown_timeout=timedelta(minutes=5),
    )
