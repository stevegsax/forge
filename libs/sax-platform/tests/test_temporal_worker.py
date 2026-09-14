"""Tests for the pure Worker-construction helpers in ``sax_platform.temporal.worker``.

Only ``build_sandbox_runner``, ``build_activity_executor``, and
``worker_kwargs`` are exercised — all three require no live client, event loop,
or Temporal connection.
``run_worker`` is exercised only for the one thing it owns outright — the
activity thread pool's lifecycle — against a stand-in ``Worker`` whose
``run()`` returns at once. The drain loop's signal handling is not exercised
here; see the module docstring in ``worker.py`` for the ported design.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner

from sax_platform.temporal.worker import (
    DEFAULT_GRACEFUL_SHUTDOWN,
    DEFAULT_MAX_CONCURRENT_ACTIVITIES,
    build_activity_executor,
    build_sandbox_runner,
    run_worker,
    worker_kwargs,
)


class TestDefaults:
    def test_graceful_shutdown_default_is_five_minutes(self) -> None:
        """AC fix: forge's prior hardcoded 30s canceled in-flight LLM calls
        (up to 5-minute start_to_close) on every deploy."""
        assert timedelta(minutes=5) == DEFAULT_GRACEFUL_SHUTDOWN
        assert DEFAULT_GRACEFUL_SHUTDOWN.total_seconds() == 300

    def test_max_concurrent_activities_default_is_bounded(self) -> None:
        # Explicit, modest, not unbounded (activities spawn subprocesses).
        assert isinstance(DEFAULT_MAX_CONCURRENT_ACTIVITIES, int)
        assert 0 < DEFAULT_MAX_CONCURRENT_ACTIVITIES <= 32
        assert DEFAULT_MAX_CONCURRENT_ACTIVITIES == 8


class TestBuildSandboxRunner:
    def test_returns_sandboxed_workflow_runner(self) -> None:
        runner = build_sandbox_runner()
        assert isinstance(runner, SandboxedWorkflowRunner)

    def test_default_passthrough_modules_are_pydantic_and_pydantic_core(self) -> None:
        runner = build_sandbox_runner()
        passthrough = runner.restrictions.passthrough_modules
        assert "pydantic" in passthrough
        assert "pydantic_core" in passthrough

    def test_custom_passthrough_modules_are_honored(self) -> None:
        runner = build_sandbox_runner(passthrough_modules=("pydantic", "pydantic_core", "numpy"))
        assert "numpy" in runner.restrictions.passthrough_modules


class TestBuildActivityExecutor:
    """The pool that runs plain-``def`` activities off the worker's event loop.

    Sizing is the contract: a pool smaller than ``max_concurrent_activities``
    leaves accepted activities queued inside the process while their
    ``start_to_close`` timers already run — a timeout with no work done.
    """

    @pytest.mark.parametrize("size", [1, 4, 8, 20])
    def test_pool_size_equals_the_activity_accept_limit(self, size: int) -> None:
        with build_activity_executor(size) as pool:
            assert isinstance(pool, ThreadPoolExecutor)
            # The configured width is only readable as this private attribute;
            # the task's acceptance criterion names it explicitly.
            assert pool._max_workers == size

    def test_default_accept_limit_is_fully_serviced(self) -> None:
        with build_activity_executor(DEFAULT_MAX_CONCURRENT_ACTIVITIES) as pool:
            assert pool._max_workers == DEFAULT_MAX_CONCURRENT_ACTIVITIES

    def test_pool_actually_runs_the_accept_limit_concurrently(self) -> None:
        """Behavioral proof of the sizing rule, independent of ``_max_workers``.

        ``Barrier.wait`` only returns once all ``size`` parties have arrived, so
        every task must be executing at the same time. A narrower pool never
        assembles the parties and the barrier breaks on its timeout.
        """
        size = 4
        barrier = threading.Barrier(size, timeout=10)

        with build_activity_executor(size) as pool:
            futures = [pool.submit(barrier.wait) for _ in range(size)]
            arrival_indexes = sorted(future.result(timeout=15) for future in futures)

        assert arrival_indexes == list(range(size))


class TestWorkerKwargs:
    def test_assembles_expected_keys_and_values(self) -> None:
        runner = build_sandbox_runner()
        executor = build_activity_executor(4)

        class _Workflow:
            pass

        async def _activity() -> None:
            pass

        with executor:
            kwargs = worker_kwargs(
                task_queue="my-task-queue",
                workflows=[_Workflow],
                activities=[_activity],
                workflow_runner=runner,
                max_concurrent_activities=4,
                graceful_shutdown_timeout=timedelta(minutes=2),
                activity_executor=executor,
            )

        assert kwargs["task_queue"] == "my-task-queue"
        assert kwargs["workflows"] == [_Workflow]
        assert kwargs["activities"] == [_activity]
        assert kwargs["workflow_runner"] is runner
        assert kwargs["max_concurrent_activities"] == 4
        assert kwargs["graceful_shutdown_timeout"] == timedelta(minutes=2)
        # Identity, not equality: the Worker must receive the very pool the
        # caller built and later shuts down, not a substitute.
        assert kwargs["activity_executor"] is executor
        assert set(kwargs) == {
            "task_queue",
            "workflows",
            "activities",
            "workflow_runner",
            "max_concurrent_activities",
            "graceful_shutdown_timeout",
            "activity_executor",
        }


def _worker_recorder() -> tuple[type, list[dict[str, object]]]:
    """A stand-in for ``temporalio.worker.Worker`` plus the list it records into.

    ``run()`` returns at once so the drain loop completes. The capture list is
    per-call (no shared class state), so tests stay independent under xdist.
    """
    captured: list[dict[str, object]] = []

    class _FakeWorker:
        def __init__(self, client: object, **kwargs: object) -> None:
            captured.append(kwargs)

        async def run(self) -> None:
            return None

        async def shutdown(self) -> None:
            return None

    return _FakeWorker, captured


class TestRunWorkerActivityExecutor:
    """``run_worker`` owns the pool's whole lifecycle: it builds one sized from
    the accept limit, hands it to the ``Worker``, and shuts it down after the drain.

    Registering a plain-``def`` activity with no executor is a ``ValueError`` at
    ``Worker`` construction, so this wiring — not just the helpers above — is
    what makes a sync activity runnable at all.
    """

    async def _run(
        self, monkeypatch: pytest.MonkeyPatch, *, accept_limit: int
    ) -> dict[str, object]:
        fake_worker_cls, captured = _worker_recorder()
        monkeypatch.setattr("sax_platform.temporal.worker.Worker", fake_worker_cls)
        await run_worker(
            object(),  # the fake Worker never uses the client
            task_queue="q",
            workflows=[],
            activities=[],
            max_concurrent_activities=accept_limit,
        )
        assert len(captured) == 1
        return captured[0]

    async def test_worker_gets_a_pool_sized_from_the_accept_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        kwargs = await self._run(monkeypatch, accept_limit=6)

        pool = kwargs["activity_executor"]
        assert isinstance(pool, ThreadPoolExecutor)
        assert pool._max_workers == 6
        assert kwargs["max_concurrent_activities"] == 6

    async def test_pool_is_shut_down_after_the_drain(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Observable as a refused submit — a leaked pool keeps its threads
        alive after the worker exits."""
        kwargs = await self._run(monkeypatch, accept_limit=2)

        pool = kwargs["activity_executor"]
        assert isinstance(pool, ThreadPoolExecutor)
        with pytest.raises(RuntimeError):
            pool.submit(int)
