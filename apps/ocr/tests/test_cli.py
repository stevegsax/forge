"""Tests for the OCR CLI (``ocr worker``, ``submit``, ``list``, ``export``, ``mark``,
``unmark``).

Every command funnels through the single ``_start_and_wait`` shell helper, so most
command tests mock that one seam and assert on the workflow name, input payload,
workflow-id prefix, and address/timeout wiring passed to it. ``_start_and_wait``
itself is exercised directly (mocking ``connect_temporal``) so its Temporal-calling
body is covered too, not just the pass-through from each command.
"""

from __future__ import annotations

import json
import logging
import os
import unicodedata
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Final
from unittest.mock import AsyncMock, patch

import pytest
import sqlalchemy as sa
from click.testing import CliRunner
from sax_platform.contracts.constants import OCR_TASK_QUEUE

from ocr.cli import (
    EXIT_CONFIG_ERROR,
    EXIT_INFRASTRUCTURE_ERROR,
    EXIT_PROBE_ERROR,
    TrackerStatusReport,
    _auto_id,
    _echo,
    _start_and_wait,
    _start_submit,
    derive_tracker_status,
    format_migration_target,
    main,
    render_job_table,
    tracker_status_lines,
)
from ocr.models import (
    OcrExportResult,
    OcrJobDerivedStatus,
    OcrJobEntry,
    OcrListJobsResult,
    OcrMarkResult,
    OcrMarkScope,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _async_result(value: object = None):
    """Return an async function that returns *value*.

    Use as ``mock.side_effect = _async_result(TaskResult(...))`` on a plain
    MagicMock to make ``asyncio.run(mock(...))`` return *value*.

    Unlike ``AsyncMock``, this avoids orphaned internal coroutines that trigger
    'coroutine was never awaited' warnings when the mock is called via
    ``asyncio.run()`` rather than ``await``.
    """

    async def _fn(*_args: object, **_kwargs: object) -> object:
        return value

    return _fn


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cli_runner() -> CliRunner:
    """Click CLI test runner."""
    return CliRunner()


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestAutoId:
    def test_prefix_and_length(self) -> None:
        result = _auto_id("ocr-submit")
        assert result.startswith("ocr-submit-")
        assert len(result) == len("ocr-submit-") + 8

    def test_unique_across_calls(self) -> None:
        assert _auto_id("ocr-submit") != _auto_id("ocr-submit")


class TestEcho:
    def test_pydantic_result_uses_model_dump_json(self, capsys: pytest.CaptureFixture) -> None:
        result = OcrMarkResult(document_id="doc-1", found=True)
        _echo(result)
        printed = capsys.readouterr().out
        parsed = json.loads(printed)
        assert parsed == {
            "document_id": "doc-1",
            "found": True,
            "source_content_id": None,
            "source_s3_key": None,
        }

    def test_non_pydantic_result_falls_back_to_json_dumps(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        _echo({"status": "done", "pages": 5})
        printed = capsys.readouterr().out
        assert json.loads(printed) == {"status": "done", "pages": 5}

    def test_non_serializable_value_uses_default_str(self, capsys: pytest.CaptureFixture) -> None:
        # No model_dump_json, and not directly JSON-serializable -> exercises the
        # json.dumps(..., default=str) fallback branch.
        _echo({"created_at": timedelta(hours=1)})
        printed = capsys.readouterr().out
        assert json.loads(printed) == {"created_at": "1:00:00"}


# ---------------------------------------------------------------------------
# _start_and_wait (the async shell helper every command funnels through)
# ---------------------------------------------------------------------------


class TestStartAndWait:
    @pytest.mark.asyncio
    async def test_connects_starts_and_awaits_result(self) -> None:
        mock_handle = AsyncMock()
        mock_handle.result.return_value = {"ok": True}
        mock_client = AsyncMock()
        mock_client.start_workflow.return_value = mock_handle

        with patch(
            "ocr.cli.connect_temporal", new=AsyncMock(return_value=mock_client)
        ) as mock_connect:
            result = await _start_and_wait(
                "OcrSubmitWorkflow",
                {"file_path": "/tmp/x.pdf"},
                workflow_id="wf-1",
                address="localhost:7233",
                timeout_hours=2.0,
            )

        assert result == {"ok": True}
        # _connect_checked threads the resolved namespace (forge-test in the suite,
        # from the autouse forge_env fixture) into the shared connect chokepoint.
        mock_connect.assert_awaited_once()
        assert mock_connect.await_args.args == ("localhost:7233",)
        assert mock_connect.await_args.kwargs["namespace"] == "forge-test"
        mock_client.start_workflow.assert_awaited_once_with(
            "OcrSubmitWorkflow",
            {"file_path": "/tmp/x.pdf"},
            id="wf-1",
            task_queue=OCR_TASK_QUEUE,
        )
        mock_handle.result.assert_awaited_once_with(rpc_timeout=timedelta(hours=2.0))


class TestStartSubmit:
    @pytest.mark.asyncio
    async def test_starts_without_waiting_with_derived_timeout(self) -> None:
        """Submit starts the workflow (with a ~26h execution timeout) and returns
        its id — it never awaits ``handle.result``."""
        from sax_platform.temporal.polling import BATCH_WAIT_CEILING

        mock_handle = AsyncMock()
        mock_handle.id = "ocr-submit-abc"
        mock_client = AsyncMock()
        mock_client.start_workflow.return_value = mock_handle

        with patch(
            "ocr.cli.connect_temporal", new=AsyncMock(return_value=mock_client)
        ) as mock_connect:
            started_id = await _start_submit(
                {"file_path": "/tmp/x.pdf"}, workflow_id="ocr-submit-abc", address="localhost:7233"
            )

        assert started_id == "ocr-submit-abc"
        mock_connect.assert_awaited_once()
        assert mock_connect.await_args.args == ("localhost:7233",)
        assert mock_connect.await_args.kwargs["namespace"] == "forge-test"
        mock_client.start_workflow.assert_awaited_once_with(
            "OcrSubmitWorkflow",
            {"file_path": "/tmp/x.pdf"},
            id="ocr-submit-abc",
            task_queue=OCR_TASK_QUEUE,
            execution_timeout=BATCH_WAIT_CEILING + timedelta(hours=1),
        )
        # It must NOT block on the workflow result (the run can take up to 25h).
        mock_handle.result.assert_not_awaited()


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------


class TestWorkerCommand:
    def test_runs_worker_with_default_address(
        self, cli_runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("FORGE_WORKER_IDENTITY", raising=False)
        with patch("ocr.worker.run_worker") as mock_run:
            mock_run.side_effect = _async_result(None)
            result = cli_runner.invoke(main, ["worker"])
            assert result.exit_code == 0
            # No address default: the conftest's FORGE_TEMPORAL_ADDRESS reaches
            # the option through its envvar.
            mock_run.assert_called_once_with("127.0.0.1:7233", identity=None)

    def test_runs_worker_with_custom_address(
        self, cli_runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("FORGE_WORKER_IDENTITY", raising=False)
        with patch("ocr.worker.run_worker") as mock_run:
            mock_run.side_effect = _async_result(None)
            result = cli_runner.invoke(
                main, ["worker", "--temporal-address", "temporal.internal:7233"]
            )
            assert result.exit_code == 0
            mock_run.assert_called_once_with("temporal.internal:7233", identity=None)

    def test_worker_identity_option_reaches_run_worker(self, cli_runner: CliRunner) -> None:
        with patch("ocr.worker.run_worker") as mock_run:
            mock_run.side_effect = _async_result(None)
            result = cli_runner.invoke(main, ["worker", "--worker-identity", "prod-ocr-worker"])
            assert result.exit_code == 0
            mock_run.assert_called_once_with("127.0.0.1:7233", identity="prod-ocr-worker")

    def test_worker_identity_env_var_reaches_run_worker(
        self, cli_runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The launchd/tmux lanes set the base this way (FORGE_WORKER_IDENTITY),
        # never on the command line.
        monkeypatch.setenv("FORGE_WORKER_IDENTITY", "dev-ocr-worker")
        with patch("ocr.worker.run_worker") as mock_run:
            mock_run.side_effect = _async_result(None)
            result = cli_runner.invoke(main, ["worker"])
            assert result.exit_code == 0
            mock_run.assert_called_once_with("127.0.0.1:7233", identity="dev-ocr-worker")


# ---------------------------------------------------------------------------
# submit
# ---------------------------------------------------------------------------


class TestSubmitCommand:
    def test_success_uses_defaults(self, cli_runner: CliRunner) -> None:
        with patch("ocr.cli._start_submit") as mock_start:
            mock_start.side_effect = _async_result("ocr-submit-xyz")
            result = cli_runner.invoke(main, ["submit", "/tmp/doc.pdf"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert parsed == {"workflow_id": "ocr-submit-xyz", "status": "started"}

        call_args, call_kwargs = mock_start.call_args
        wf_input = call_args[0]
        assert wf_input.file_path == str(Path("/tmp/doc.pdf").resolve())
        assert wf_input.model_name == "mistral:mistral-ocr-latest"
        assert wf_input.skip_duplicate_detection is False
        assert call_kwargs["workflow_id"].startswith("ocr-submit-")
        # No address default: the value is the conftest's FORGE_TEMPORAL_ADDRESS.
        assert call_kwargs["address"] == "127.0.0.1:7233"

    def test_custom_model_and_skip_duplicate_flag(self, cli_runner: CliRunner) -> None:
        with patch("ocr.cli._start_submit") as mock_start:
            mock_start.side_effect = _async_result("ocr-submit-2")
            result = cli_runner.invoke(
                main,
                [
                    "submit",
                    "/tmp/doc.pdf",
                    "--model",
                    "mistral:custom",
                    "--skip-duplicate-detection",
                ],
            )

        assert result.exit_code == 0
        wf_input = mock_start.call_args[0][0]
        assert wf_input.model_name == "mistral:custom"
        assert wf_input.skip_duplicate_detection is True

    def test_error_exits_with_infrastructure_code(self, cli_runner: CliRunner) -> None:
        with patch("ocr.cli._start_submit") as mock_start:
            mock_start.side_effect = RuntimeError("Connection refused")
            result = cli_runner.invoke(main, ["submit", "/tmp/doc.pdf"])

        assert result.exit_code == EXIT_INFRASTRUCTURE_ERROR
        assert "Error: Connection refused" in result.output

    @pytest.mark.parametrize("relative_arg", ["doc.pdf", "./sub/doc.pdf", "sub/doc.pdf"])
    def test_relative_file_path_is_made_absolute(
        self,
        cli_runner: CliRunner,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        relative_arg: str,
    ) -> None:
        # The worker resolves the path in its own working directory, not the
        # operator's, so the CLI must resolve it before it ever reaches the
        # workflow input.
        monkeypatch.chdir(tmp_path)
        with patch("ocr.cli._start_submit") as mock_start:
            mock_start.side_effect = _async_result("ocr-submit-rel")
            result = cli_runner.invoke(main, ["submit", relative_arg])

        assert result.exit_code == 0
        wf_input = mock_start.call_args[0][0]
        # tmp_path itself may traverse a symlink on macOS (/tmp -> /private/tmp),
        # so resolve the expectation the same way rather than string-concatenating.
        assert wf_input.file_path == str((tmp_path / relative_arg).resolve())

    def test_tilde_prefixed_file_path_is_expanded_and_resolved(
        self,
        cli_runner: CliRunner,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Point HOME at a temp dir so '~' expansion never touches the real
        # invoking user's home directory.
        monkeypatch.setenv("HOME", str(tmp_path))
        with patch("ocr.cli._start_submit") as mock_start:
            mock_start.side_effect = _async_result("ocr-submit-tilde")
            result = cli_runner.invoke(main, ["submit", "~/doc.pdf"])

        assert result.exit_code == 0
        wf_input = mock_start.call_args[0][0]
        assert wf_input.file_path == str(Path("~/doc.pdf").expanduser().resolve())


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------


class TestListCommand:
    def test_success_uses_defaults(self, cli_runner: CliRunner) -> None:
        list_result = OcrListJobsResult(jobs=[], total=0)
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(list_result)
            result = cli_runner.invoke(main, ["list", "--json"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert parsed == {"jobs": [], "total": 0}

        call_args, call_kwargs = mock_start.call_args
        assert call_args[0] == "OcrListJobsWorkflow"
        wf_input = call_args[1]
        assert wf_input.limit == 50
        assert wf_input.status_filter == ""
        assert call_kwargs["workflow_id"].startswith("ocr-list-")

    def test_custom_limit_and_status_filter(self, cli_runner: CliRunner) -> None:
        list_result = OcrListJobsResult(jobs=[], total=0)
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(list_result)
            result = cli_runner.invoke(main, ["list", "--limit", "10", "--status", "errored"])

        assert result.exit_code == 0
        wf_input = mock_start.call_args[0][1]
        assert wf_input.limit == 10
        assert wf_input.status_filter == "errored"

    def test_error_exits_with_infrastructure_code(self, cli_runner: CliRunner) -> None:
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = RuntimeError("boom")
            result = cli_runner.invoke(main, ["list"])

        assert result.exit_code == EXIT_INFRASTRUCTURE_ERROR
        assert "Error: boom" in result.output


class TestListMarkScopeCommand:
    """``ocr list [marked|all]``: the optional positional keyword selects the
    mark scope; with no keyword the listing leaves marked rows out (R5)."""

    def test_plain_list_sends_unmarked_scope(self, cli_runner: CliRunner) -> None:
        list_result = OcrListJobsResult(jobs=[], total=0)
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(list_result)
            result = cli_runner.invoke(main, ["list"])

        assert result.exit_code == 0
        call_args, call_kwargs = mock_start.call_args
        assert call_args[0] == "OcrListJobsWorkflow"
        wf_input = call_args[1]
        assert wf_input.mark_scope is OcrMarkScope.UNMARKED
        assert wf_input.limit == 50
        assert wf_input.status_filter == ""
        assert call_kwargs["workflow_id"].startswith("ocr-list-")

    @pytest.mark.parametrize(
        ("keyword", "scope"),
        [("marked", OcrMarkScope.MARKED), ("all", OcrMarkScope.ALL)],
    )
    def test_keyword_sends_its_scope(
        self, cli_runner: CliRunner, keyword: str, scope: OcrMarkScope
    ) -> None:
        list_result = OcrListJobsResult(jobs=[], total=0)
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(list_result)
            result = cli_runner.invoke(main, ["list", keyword])

        assert result.exit_code == 0
        call_args, call_kwargs = mock_start.call_args
        assert call_args[0] == "OcrListJobsWorkflow"
        wf_input = call_args[1]
        assert wf_input.mark_scope is scope
        # The keyword alone leaves the other two inputs at their defaults.
        assert wf_input.limit == 50
        assert wf_input.status_filter == ""
        assert call_kwargs["workflow_id"].startswith("ocr-list-")

    def test_options_without_keyword_send_unmarked_scope(self, cli_runner: CliRunner) -> None:
        list_result = OcrListJobsResult(jobs=[], total=0)
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(list_result)
            result = cli_runner.invoke(main, ["list", "--limit", "5", "--status", "succeeded"])

        assert result.exit_code == 0
        wf_input = mock_start.call_args[0][1]
        assert wf_input.mark_scope is OcrMarkScope.UNMARKED
        assert wf_input.limit == 5
        assert wf_input.status_filter == "succeeded"

    @pytest.mark.parametrize(
        ("keyword", "scope"),
        [("marked", OcrMarkScope.MARKED), ("all", OcrMarkScope.ALL)],
    )
    def test_keyword_composes_with_limit_and_status(
        self, cli_runner: CliRunner, keyword: str, scope: OcrMarkScope
    ) -> None:
        list_result = OcrListJobsResult(jobs=[], total=0)
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(list_result)
            result = cli_runner.invoke(
                main, ["list", keyword, "--limit", "5", "--status", "succeeded"]
            )

        assert result.exit_code == 0
        wf_input = mock_start.call_args[0][1]
        assert wf_input.mark_scope is scope
        assert wf_input.limit == 5
        assert wf_input.status_filter == "succeeded"

    def test_unknown_keyword_is_a_usage_error_and_starts_no_workflow(
        self, cli_runner: CliRunner
    ) -> None:
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(OcrListJobsResult(jobs=[], total=0))
            result = cli_runner.invoke(main, ["list", "bogus"])

        assert result.exit_code == 2
        mock_start.assert_not_called()


class TestListCommandSourceFields:
    """The ``--json`` output carries each job's source fields (R4; owner directive
    2026-09-13) — present with their values, or explicit JSON ``null`` when the
    document has no retained source blob."""

    def test_entry_with_source_fields_prints_their_values(self, cli_runner: CliRunner) -> None:
        list_result = OcrListJobsResult(
            jobs=[
                OcrJobEntry(
                    file_path="/a.pdf",
                    document_id="doc-1",
                    request_id="req-1",
                    status=OcrJobDerivedStatus.SUCCEEDED,
                    source_content_id="src-1",
                    source_s3_key="ocr/src-1",
                )
            ],
            total=1,
        )
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(list_result)
            result = cli_runner.invoke(main, ["list", "--json"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert parsed["jobs"][0]["source_content_id"] == "src-1"
        assert parsed["jobs"][0]["source_s3_key"] == "ocr/src-1"

    def test_entry_without_source_blob_prints_null_not_omitted(self, cli_runner: CliRunner) -> None:
        list_result = OcrListJobsResult(
            jobs=[
                OcrJobEntry(
                    file_path="/b.pdf",
                    document_id="doc-2",
                    request_id="req-2",
                    status=OcrJobDerivedStatus.PROCESSING,
                )
            ],
            total=1,
        )
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(list_result)
            result = cli_runner.invoke(main, ["list", "--json"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        entry = parsed["jobs"][0]
        assert "source_content_id" in entry
        assert entry["source_content_id"] is None
        assert "source_s3_key" in entry
        assert entry["source_s3_key"] is None


# ---------------------------------------------------------------------------
# list: the text table (default) and --json
# ---------------------------------------------------------------------------

# The table's columns, in order. ``chunk_count`` and ``source_s3_key`` are
# deliberately absent: they appear only under ``--json``.
_TABLE_COLUMNS: Final = (
    "status",
    "created_at",
    "document_id",
    "request_id",
    "source_content_id",
    "file_path",
)

# The text-valued columns a caller can put arbitrary characters into (``status``
# is a closed enum).
_TEXT_COLUMNS: Final = _TABLE_COLUMNS[1:]

# C0 controls (tab, LF and CR among them), DEL, and C1 controls -- named by code
# point so that no raw control byte ever sits in this file.
_NON_PRINTING_CODE_POINTS: Final = (*range(0x00, 0x20), 0x7F, *range(0x80, 0xA0))
_NON_PRINTING: Final = frozenset(chr(cp) for cp in _NON_PRINTING_CODE_POINTS)

_LF: Final = chr(10)
_TAB: Final = chr(9)

# R7's own definition of what a table cell loses: every "Other" general
# category, the line and paragraph separators, and the three no-break spaces.
# Every character below is built from its code point -- none is typed literally.
_STRIPPED_CATEGORIES: Final = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})
_NO_BREAK_SPACE_CODE_POINTS: Final = (0x00A0, 0x202F, 0x2007)
_NBSP: Final = chr(0x00A0)
_IDEOGRAPHIC_SPACE: Final = chr(0x3000)
_ZWSP: Final = chr(0x200B)
_LINE_SEPARATOR: Final = chr(0x2028)


def _is_stripped(char: str) -> bool:
    return (
        unicodedata.category(char) in _STRIPPED_CATEGORIES
        or ord(char) in _NO_BREAK_SPACE_CODE_POINTS
    )


_BMP_STRIPPED_CODE_POINTS: Final = tuple(cp for cp in range(0x10000) if _is_stripped(chr(cp)))
_BMP_KEPT_CODE_POINTS: Final = tuple(cp for cp in range(0x10000) if not _is_stripped(chr(cp)))
# The space separators R7 keeps in a cell's interior: Zs minus the no-break three.
_BMP_KEPT_SPACE_CODE_POINTS: Final = tuple(
    cp for cp in _BMP_KEPT_CODE_POINTS if unicodedata.category(chr(cp)) == "Zs"
)

# One representative (or more) per stripped class, with the category the
# requirement files it under; the test re-checks each against ``unicodedata``.
_STRIPPED_REPRESENTATIVES: Final = (
    (0x001B, "Cc"),
    (0x0085, "Cc"),
    (0x00AD, "Cf"),
    (0x200B, "Cf"),
    (0x200D, "Cf"),
    (0x200E, "Cf"),
    (0x202E, "Cf"),
    (0x2066, "Cf"),
    (0xFEFF, "Cf"),
    (0x2028, "Zl"),
    (0x2029, "Zp"),
    (0xE000, "Co"),
    (0x0378, "Cn"),
    (0xD800, "Cs"),
    (0x00A0, "Zs"),
    (0x202F, "Zs"),
    (0x2007, "Zs"),
)

# The table for one ``_job()`` whose file_path is supplied by the test: the
# header, and the row up to (and including) the separator before file_path.
_BASE_HEADER: Final = (
    "status     created_at                 document_id  request_id  source_content_id  file_path"
)
_BASE_ROW_PREFIX: Final = (
    "succeeded  2026-09-13T10:00:00+00:00  doc-base     req-base    src-base           "
)

# A fixed three-job listing and the exact table it must render to. Between them
# the rows exercise: a cell wider than its header (``status``, ``created_at``,
# ``document_id``, ``source_content_id``), a header wider than every cell
# (``request_id`` ties at ten), a missing ``created_at`` (empty string), a
# missing ``source_content_id`` (``None``), and file paths of three lengths.
_EXAMPLE_TABLE: Final = (
    "status      created_at            document_id    request_id  source_content_id    file_path",
    "succeeded   2026-09-13T10:00:00Z  doc-1          req-aaaa-1  src-1                /d/a.pdf",
    "processing  -                     doc-22-longer  r2          -                    /b.pdf",
    "errored     2026-09-14T08:30:00Z  d3             req-3       src-content-id-long  /c",
)

_EMPTY_TABLE_HEADER: Final = (
    "status  created_at  document_id  request_id  source_content_id  file_path"
)


def _example_result() -> OcrListJobsResult:
    return OcrListJobsResult(
        jobs=[
            OcrJobEntry(
                file_path="/d/a.pdf",
                document_id="doc-1",
                request_id="req-aaaa-1",
                status=OcrJobDerivedStatus.SUCCEEDED,
                chunk_count=3,
                created_at="2026-09-13T10:00:00Z",
                source_content_id="src-1",
                source_s3_key="ocr/src-1",
            ),
            OcrJobEntry(
                file_path="/b.pdf",
                document_id="doc-22-longer",
                request_id="r2",
                status=OcrJobDerivedStatus.PROCESSING,
                created_at="",
                source_content_id=None,
                source_s3_key=None,
            ),
            OcrJobEntry(
                file_path="/c",
                document_id="d3",
                request_id="req-3",
                status=OcrJobDerivedStatus.ERRORED,
                created_at="2026-09-14T08:30:00Z",
                source_content_id="src-content-id-long",
                source_s3_key="ocr/src-3",
            ),
        ],
        total=3,
    )


def _job(**overrides: object) -> OcrJobEntry:
    """A fully-populated job whose cells contain no spaces, so ``line.split()``
    recovers a row's cells; *overrides* replace individual fields."""
    fields: dict[str, object] = {
        "file_path": "/docs/report.pdf",
        "document_id": "doc-base",
        "request_id": "req-base",
        "status": OcrJobDerivedStatus.SUCCEEDED,
        "chunk_count": 1,
        "created_at": "2026-09-13T10:00:00+00:00",
        "source_content_id": "src-base",
        "source_s3_key": "ocr/src-base",
    }
    return OcrJobEntry.model_validate({**fields, **overrides})


def _result(*jobs: OcrJobEntry) -> OcrListJobsResult:
    return OcrListJobsResult(jobs=list(jobs), total=len(jobs))


class TestRenderJobTable:
    """``render_job_table``: the pure renderer behind the default ``ocr list``
    output -- header line first, then one line per job (R3-R8)."""

    def test_fixed_example_renders_exact_lines(self) -> None:
        # R3 (header + one line per job, result order), R4 (columns and their
        # order), R5 (padding, two-space separator, unpadded last column), R6
        # (both missing spellings render as "-").
        assert tuple(render_job_table(_example_result())) == _EXAMPLE_TABLE

    def test_header_cells_are_the_column_names_in_order(self) -> None:
        # R4: the header is exactly the six lowercase names, in this order.
        header = render_job_table(_result(_job()))[0]

        assert tuple(header.split()) == _TABLE_COLUMNS

    def test_row_cells_follow_the_header_order(self) -> None:
        # R4: each value sits under its own header, and the two JSON-only
        # fields (chunk_count, source_s3_key) contribute no cell.
        job = OcrJobEntry(
            file_path="FILE",
            document_id="DOC",
            request_id="REQ",
            status=OcrJobDerivedStatus.ERRORED,
            chunk_count=7777,
            created_at="CREATED",
            source_content_id="SRC",
            source_s3_key="S3KEY",
        )

        lines = render_job_table(_result(job))

        assert lines[1].split() == ["errored", "CREATED", "DOC", "REQ", "SRC", "FILE"]
        assert "S3KEY" not in "".join(lines)
        assert "7777" not in "".join(lines)

    @pytest.mark.parametrize("status", list(OcrJobDerivedStatus))
    def test_status_cell_is_the_enum_value(self, status: OcrJobDerivedStatus) -> None:
        lines = render_job_table(_result(_job(status=status)))

        assert lines[1].split()[0] == status.value

    @pytest.mark.parametrize("job_count", [0, 1, 2, 7])
    def test_one_line_per_job_plus_the_header(self, job_count: int) -> None:
        # R3: exactly 1 + N lines, none blank, none carrying its own newline.
        jobs = [_job(document_id=f"doc-{i}", request_id=f"req-{i}") for i in range(job_count)]

        lines = render_job_table(_result(*jobs))

        assert len(lines) == 1 + job_count
        assert all(line.strip() for line in lines)
        assert not any(_LF in line for line in lines)

    def test_total_does_not_add_a_line(self) -> None:
        # R3: no total line -- a total far from len(jobs) changes nothing.
        job = _job()
        honest = OcrListJobsResult(jobs=[job], total=1)
        inflated = OcrListJobsResult(jobs=[job], total=987654)

        assert render_job_table(inflated) == render_job_table(honest)
        assert "987654" not in "".join(render_job_table(inflated))

    def test_rows_keep_result_order(self) -> None:
        # R3: result order, not sorted by any column -- these ids are in an
        # order no ascending or descending sort of any column reproduces.
        order = ["doc-m", "doc-z", "doc-a", "doc-q"]
        jobs = [
            _job(document_id=doc_id, request_id=f"req-{i}", file_path=f"/{doc_id}.pdf")
            for i, doc_id in enumerate(order)
        ]

        lines = render_job_table(_result(*jobs))

        assert [line.split()[2] for line in lines[1:]] == order

    def test_every_column_starts_at_one_offset_across_rows(self) -> None:
        # R5: left-aligned, padded to the widest cell (header included), two
        # spaces between columns. The expected offsets are derived here from
        # the cell texts alone; rows deliberately differ in width per column.
        rows = [
            list(_TABLE_COLUMNS),
            ["succeeded", "2026-09-13T10:00:00+00:00", "d", "request-id-wider", "s", "/a.pdf"],
            ["unknown", "t", "document-id-wider", "r", "source-content-id-wider", "/bb.pdf"],
        ]
        jobs = [
            OcrJobEntry(
                status=OcrJobDerivedStatus(row[0]),
                created_at=row[1],
                document_id=row[2],
                request_id=row[3],
                source_content_id=row[4],
                file_path=row[5],
            )
            for row in rows[1:]
        ]
        widths = [max(len(row[col]) for row in rows) for col in range(len(_TABLE_COLUMNS))]
        offsets = [sum(widths[:col]) + 2 * col for col in range(len(_TABLE_COLUMNS))]

        lines = render_job_table(_result(*jobs))

        assert len(lines) == len(rows)
        for line, row in zip(lines, rows, strict=True):
            for col, cell in enumerate(row):
                start = offsets[col]
                assert line[start : start + len(cell)] == cell, (line, col)
                if col > 0:
                    # Exactly the padding plus the two-space separator precede it.
                    previous_end = offsets[col - 1] + len(row[col - 1])
                    assert line[previous_end:start] == " " * (start - previous_end), (line, col)
            # The last column ends the line: no padding after it.
            assert len(line) == offsets[-1] + len(row[-1]), line

    def test_last_column_is_not_padded_and_no_line_has_trailing_whitespace(self) -> None:
        # R5: file_path cells of very different lengths, one shorter than the
        # "file_path" header itself; every other cell identical across rows.
        long_path = "/a/much/longer/path/to/the/document.pdf"
        lines = render_job_table(_result(_job(file_path=long_path), _job(file_path="/s")))

        assert lines[1].endswith(long_path)
        assert lines[2].endswith("  /s")
        assert lines[0].endswith("  file_path")
        assert len(lines[2]) < len(lines[0]) < len(lines[1])
        for line in lines:
            assert line == line.rstrip(), repr(line)

    def test_example_table_has_no_trailing_whitespace(self) -> None:
        # R5, on rows whose trailing cells are short and whose missing cells
        # sit mid-row.
        for line in render_job_table(_example_result()):
            assert line == line.rstrip(), repr(line)

    @pytest.mark.parametrize(
        ("field", "missing"),
        [
            ("created_at", ""),
            ("document_id", ""),
            ("request_id", ""),
            ("source_content_id", None),
            ("source_content_id", ""),
            ("file_path", ""),
        ],
    )
    def test_missing_value_renders_as_a_single_dash(self, field: str, missing: str | None) -> None:
        # R6: None and the empty string both render as "-", in any column;
        # the other cells of the row are untouched.
        expected = ["succeeded", "CREATED", "DOC", "REQ", "SRC", "FILE"]
        expected[_TABLE_COLUMNS.index(field)] = "-"
        job = _job(
            **{
                "created_at": "CREATED",
                "document_id": "DOC",
                "request_id": "REQ",
                "source_content_id": "SRC",
                "file_path": "FILE",
                field: missing,
            }
        )

        lines = render_job_table(_result(job))

        assert lines[1].split() == expected

    def test_all_missing_row_renders_exact_lines(self) -> None:
        # R6 + R5 together: every optional cell missing, last cell included.
        job = OcrJobEntry(
            file_path="",
            document_id="",
            request_id="",
            status=OcrJobDerivedStatus.UNKNOWN,
            created_at="",
            source_content_id=None,
        )

        assert render_job_table(_result(job)) == [
            "status   created_at  document_id  request_id  source_content_id  file_path",
            "unknown  -           -            -           -                  -",
        ]

    def test_newline_and_tab_in_file_path_keep_one_line_per_job(self) -> None:
        # R7: the stripped characters are removed, not replaced.
        dirty = _job(file_path="/dir" + _LF + "na" + _TAB + "me.pdf")
        clean = _job(document_id="doc-2", request_id="req-2", file_path="/other.pdf")

        lines = render_job_table(_result(dirty, clean))

        assert len(lines) == 3
        assert len(_LF.join(lines).splitlines()) == 3
        assert lines[1].split()[-1] == "/dirname.pdf"
        assert lines[2].split()[-1] == "/other.pdf"

    @pytest.mark.parametrize("field", _TEXT_COLUMNS)
    def test_every_non_printing_character_is_stripped_from_every_text_column(
        self, field: str
    ) -> None:
        # R7 for each C0 / DEL / C1 code point, in each text column. The dirty
        # cell is the widest in its column, so a renderer that measured width
        # before stripping would misalign and fail the equality with the clean
        # rendering (whose exact form test_fixed_example pins).
        narrow = _job(**{field: "ab"})
        wide = _job(**{field: "abcdefghijklmnopqrstuvwxyz"})
        clean_lines = render_job_table(_result(wide, narrow))
        assert len(clean_lines) == 3

        for code_point in _NON_PRINTING_CODE_POINTS:
            dirty_value = (
                chr(code_point)
                + "abcdefghijklm"
                + chr(code_point) * 2
                + "nopqrstuvwxyz"
                + chr(code_point)
            )
            lines = render_job_table(_result(_job(**{field: dirty_value}), narrow))

            label = f"U+{code_point:04X} in {field}"
            assert lines == clean_lines, label
            assert not _NON_PRINTING.intersection("".join(lines)), label

    def test_mixed_non_printing_run_is_stripped(self) -> None:
        # R7: CR, LF, tab, ESC, DEL, NEL (U+0085) and U+009F together.
        noise = "".join(chr(cp) for cp in (13, 10, 9, 0x1B, 0x7F, 0x85, 0x9F))
        job = _job(
            document_id="doc" + noise + "-1",
            request_id=noise + "req-1",
            source_content_id="src-1" + noise,
            file_path="/a" + noise + ".pdf",
        )

        lines = render_job_table(_result(job))

        assert len(lines) == 2
        assert lines[1].split() == [
            "succeeded",
            "2026-09-13T10:00:00+00:00",
            "doc-1",
            "req-1",
            "src-1",
            "/a.pdf",
        ]
        assert not _NON_PRINTING.intersection("".join(lines))

    def test_printable_non_ascii_text_is_kept(self) -> None:
        # R7 strips non-printing characters only: a printable letter above the
        # C1 block (here U+00E9) survives.
        path = "/caf" + chr(0xE9) + ".pdf"

        lines = render_job_table(_result(_job(file_path=path)))

        assert lines[1].split()[-1] == path

    def test_requirement_sets_are_what_the_tests_assume(self) -> None:
        # Guards on the test's own derivation: were these to drift (a Unicode
        # data change, an edit to the tables above), the sweeps below would
        # silently cover less than they claim.
        for code_point, category in _STRIPPED_REPRESENTATIVES:
            assert unicodedata.category(chr(code_point)) == category, f"U+{code_point:04X}"
            assert code_point in _BMP_STRIPPED_CODE_POINTS, f"U+{code_point:04X}"
        assert {unicodedata.category(chr(cp)) for cp in _BMP_STRIPPED_CODE_POINTS} == {
            *_STRIPPED_CATEGORIES,
            "Zs",
        }
        assert [
            cp for cp in _BMP_STRIPPED_CODE_POINTS if unicodedata.category(chr(cp)) == "Zs"
        ] == sorted(_NO_BREAK_SPACE_CODE_POINTS)
        assert set(_BMP_KEPT_SPACE_CODE_POINTS) == {
            0x0020,
            0x1680,
            *range(0x2000, 0x2007),
            *range(0x2008, 0x200B),
            0x205F,
            0x3000,
        }

    @pytest.mark.parametrize("field", _TEXT_COLUMNS)
    @pytest.mark.parametrize(
        "code_point", [code_point for code_point, _category in _STRIPPED_REPRESENTATIVES]
    )
    def test_stripped_class_representative_is_removed_from_every_text_column(
        self, field: str, code_point: int
    ) -> None:
        # R7: one representative per class -- Cc, Cf (zero-width, bidi, soft
        # hyphen, BOM), Zl, Zp, Co, Cn, a lone surrogate (Cs), and each of the
        # three no-break spaces -- leading, interior and trailing, in each text
        # column. Deleted, not replaced: the row equals the clean row.
        char = chr(code_point)
        dirty = _job(**{field: char + "abc" + char * 2 + "def" + char})
        clean = _job(**{field: "abcdef"})

        lines = render_job_table(_result(dirty))

        assert lines == render_job_table(_result(clean))
        assert lines[1].split()[_TABLE_COLUMNS.index(field)] == "abcdef"
        assert not any(_is_stripped(ch) for ch in "".join(lines))

    def test_every_stripped_bmp_code_point_is_removed_from_file_path(self) -> None:
        # R7 sweep: the stripped set is derived above from ``unicodedata`` and
        # the three named no-break spaces -- the requirement's own definition.
        clean_lines = render_job_table(_result(_job(file_path="/dir/name.pdf")))
        assert clean_lines == [_BASE_HEADER, _BASE_ROW_PREFIX + "/dir/name.pdf"]
        assert len(_BMP_STRIPPED_CODE_POINTS) > 9000

        survivors = []
        for code_point in _BMP_STRIPPED_CODE_POINTS:
            char = chr(code_point)
            job = _job(file_path="/dir/" + char + "na" + char + "me.pdf")
            if render_job_table(_result(job)) != clean_lines:
                survivors.append(f"U+{code_point:04X}")

        assert survivors == []

    def test_every_other_bmp_code_point_is_kept_in_a_cell_interior(self) -> None:
        # R7's converse: nothing outside the stripped set is removed from
        # between two letters -- every kept space separator included.
        lost = []
        for code_point in _BMP_KEPT_CODE_POINTS:
            path = "/a" + chr(code_point) + "b.pdf"
            lines = render_job_table(_result(_job(file_path=path)))
            if lines != [_BASE_HEADER, _BASE_ROW_PREFIX + path]:
                lost.append(f"U+{code_point:04X}")

        assert lost == []

    @pytest.mark.parametrize("code_point", _BMP_KEPT_SPACE_CODE_POINTS)
    def test_kept_space_separator_survives_between_letters(self, code_point: int) -> None:
        # R7: U+0020, U+3000 and the other kept Zs code points stay in a cell's
        # interior -- in the last column and in a padded middle column alike.
        space = chr(code_point)
        path = "/my" + space + "docs/a" + space + "b.pdf"
        document_id = "d" + space + "x" + space + "y"

        lines = render_job_table(_result(_job(file_path=path, document_id=document_id)))

        assert lines == [
            _BASE_HEADER,
            "succeeded  2026-09-13T10:00:00+00:00  "
            + document_id
            + "        req-base    src-base           "
            + path,
        ]

    @pytest.mark.parametrize("field", _TEXT_COLUMNS)
    @pytest.mark.parametrize("code_point", _NO_BREAK_SPACE_CODE_POINTS)
    def test_no_break_space_is_removed_from_a_cell_interior(
        self, field: str, code_point: int
    ) -> None:
        # R7 (amended): "a" + U+00A0 + "b" renders "ab" -- likewise U+202F and
        # U+2007 -- in every text column.
        job = _job(**{field: "a" + chr(code_point) + "b"})

        lines = render_job_table(_result(job))

        assert lines[1].split()[_TABLE_COLUMNS.index(field)] == "ab"
        assert lines == render_job_table(_result(_job(**{field: "ab"})))

    @pytest.mark.parametrize(
        "tail",
        [
            " ",
            "    ",
            _NBSP,
            " " + _NBSP + " ",
            _IDEOGRAPHIC_SPACE,
            " " + _IDEOGRAPHIC_SPACE + chr(0x2003),
            " " + _ZWSP + " ",
            " " + _LINE_SEPARATOR,
        ],
    )
    def test_trailing_whitespace_on_file_path_is_trimmed(self, tail: str) -> None:
        # R5: the value is shown without its trailing whitespace of any kind;
        # the interior space stays.
        lines = render_job_table(_result(_job(file_path="/docs/my report.pdf" + tail)))

        assert lines == [_BASE_HEADER, _BASE_ROW_PREFIX + "/docs/my report.pdf"]

    @pytest.mark.parametrize(
        "file_path",
        [
            " ",
            "     ",
            _NBSP,
            _IDEOGRAPHIC_SPACE,
            " " + _NBSP + _IDEOGRAPHIC_SPACE,
            " " + _ZWSP + " ",
            _TAB + " " + _LF,
        ],
    )
    def test_whitespace_only_file_path_renders_as_a_dash(self, file_path: str) -> None:
        # R6 ordering: strip, then substitute -- and no trailing whitespace is
        # left behind in place of the missing cell.
        lines = render_job_table(_result(_job(file_path=file_path)))

        assert lines == [_BASE_HEADER, _BASE_ROW_PREFIX + "-"]

    @pytest.mark.parametrize("field", _TEXT_COLUMNS)
    @pytest.mark.parametrize(
        "value",
        [
            _ZWSP,
            _LF + _TAB,
            _LINE_SEPARATOR + chr(0x2029),
            chr(0xFEFF) + chr(0x202E) + chr(0x00AD),
            chr(0xE000) + chr(0x0378),
            _NBSP,
            chr(0x202F) + chr(0x2007) + _NBSP,
        ],
    )
    def test_cell_of_only_stripped_characters_renders_as_a_dash(
        self, field: str, value: str
    ) -> None:
        # R6 ordering: a cell that is empty only after stripping is missing.
        lines = render_job_table(_result(_job(**{field: value})))

        assert lines[1].split()[_TABLE_COLUMNS.index(field)] == "-"
        assert lines == render_job_table(_result(_job(**{field: ""})))

    @pytest.mark.parametrize("field", _TEXT_COLUMNS[:-1])
    @pytest.mark.parametrize(
        "padding_code_point", [0x200B, 0x00AD, 0x2028, 0xE000, 0x001B, *_NO_BREAK_SPACE_CODE_POINTS]
    )
    def test_removed_characters_do_not_widen_a_column(
        self, field: str, padding_code_point: int
    ) -> None:
        # Width is measured after stripping: forty removed characters around
        # an "x" leave the column exactly as wide as a bare "x" does.
        padding = chr(padding_code_point) * 20
        padded = _job(**{field: padding + "x" + padding})
        other = _job(document_id="doc-2", request_id="req-2")

        lines = render_job_table(_result(padded, other))

        assert lines == render_job_table(_result(_job(**{field: "x"}), other))

    def test_padded_document_id_renders_exact_lines(self) -> None:
        # The same clause as exact text: the document_id column stays at its
        # header's width (11), not the 41 characters the raw value holds.
        document_id = "x" + _ZWSP * 20 + _NBSP * 20

        lines = render_job_table(_result(_job(document_id=document_id, file_path="/a.pdf")))

        assert lines == [
            _BASE_HEADER,
            "succeeded  2026-09-13T10:00:00+00:00  x            "
            + "req-base    src-base           /a.pdf",
        ]

    def test_empty_result_is_the_header_line_only(self) -> None:
        # R8.
        assert render_job_table(OcrListJobsResult(jobs=[], total=0)) == [_EMPTY_TABLE_HEADER]


class TestListTableOutput:
    """``ocr list`` prints the text table by default; ``--json`` prints the
    result object as JSON, as ``list`` always did (R2, R3, R8, R9)."""

    @staticmethod
    def _invoke(cli_runner: CliRunner, list_result: OcrListJobsResult, argv: list[str]):
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(list_result)
            result = cli_runner.invoke(main, argv)
        return result, mock_start

    def test_default_stdout_is_exactly_the_table(self, cli_runner: CliRunner) -> None:
        # R3: header, one line per job in result order, and nothing else --
        # no total line, no blank line, one terminating newline.
        result, _ = self._invoke(cli_runner, _example_result(), ["list"])

        assert result.exit_code == 0
        assert result.stdout == _LF.join(_EXAMPLE_TABLE) + _LF

    def test_default_stdout_is_not_the_json_form(self, cli_runner: CliRunner) -> None:
        # R2/R3: the default moved off JSON.
        result, _ = self._invoke(cli_runner, _example_result(), ["list"])

        assert result.exit_code == 0
        with pytest.raises(json.JSONDecodeError):
            json.loads(result.stdout)
        assert '"jobs"' not in result.stdout
        assert '"total"' not in result.stdout

    def test_default_empty_result_prints_header_only_and_exits_zero(
        self, cli_runner: CliRunner
    ) -> None:
        # R8.
        result, _ = self._invoke(cli_runner, OcrListJobsResult(jobs=[], total=0), ["list"])

        assert result.exit_code == 0
        assert result.stdout == _EMPTY_TABLE_HEADER + _LF

    def test_default_keeps_one_line_per_job_when_a_path_has_newline_and_tab(
        self, cli_runner: CliRunner
    ) -> None:
        # R7 end to end: stdout holds exactly 1 + N newline characters.
        jobs = _result(
            _job(file_path="/dir" + _LF + "na" + _TAB + "me.pdf"),
            _job(document_id="doc-2", request_id="req-2", file_path="/x" + chr(13) + ".pdf"),
        )

        result, _ = self._invoke(cli_runner, jobs, ["list"])

        assert result.exit_code == 0
        assert result.stdout.count(_LF) == 3
        assert result.stdout.endswith(_LF)
        assert not _NON_PRINTING.intersection(result.stdout.replace(_LF, ""))
        rows = result.stdout.split(_LF)
        assert rows[1].split()[-1] == "/dirname.pdf"
        assert rows[2].split()[-1] == "/x.pdf"

    def test_json_prints_the_result_object_with_request_id(self, cli_runner: CliRunner) -> None:
        # R2: the whole OcrListJobsResult, every field of every job, each job
        # now carrying request_id; chunk_count and source_s3_key live here.
        result, _ = self._invoke(cli_runner, _example_result(), ["list", "--json"])

        assert result.exit_code == 0
        assert json.loads(result.stdout) == {
            "jobs": [
                {
                    "file_path": "/d/a.pdf",
                    "document_id": "doc-1",
                    "request_id": "req-aaaa-1",
                    "status": "succeeded",
                    "chunk_count": 3,
                    "created_at": "2026-09-13T10:00:00Z",
                    "source_content_id": "src-1",
                    "source_s3_key": "ocr/src-1",
                },
                {
                    "file_path": "/b.pdf",
                    "document_id": "doc-22-longer",
                    "request_id": "r2",
                    "status": "processing",
                    "chunk_count": 1,
                    "created_at": "",
                    "source_content_id": None,
                    "source_s3_key": None,
                },
                {
                    "file_path": "/c",
                    "document_id": "d3",
                    "request_id": "req-3",
                    "status": "errored",
                    "chunk_count": 1,
                    "created_at": "2026-09-14T08:30:00Z",
                    "source_content_id": "src-content-id-long",
                    "source_s3_key": "ocr/src-3",
                },
            ],
            "total": 3,
        }

    def test_json_does_not_print_the_table(self, cli_runner: CliRunner) -> None:
        # R2: --json is JSON alone -- no table header rides along.
        result, _ = self._invoke(cli_runner, _example_result(), ["list", "--json"])

        assert result.exit_code == 0
        assert _EXAMPLE_TABLE[0] not in result.stdout
        assert "source_content_id    file_path" not in result.stdout

    def test_json_keeps_non_printing_characters_as_data(self, cli_runner: CliRunner) -> None:
        # R7 strips table cells only; R2's JSON is the unaltered result.
        path = "/dir" + _LF + "na" + _TAB + "me.pdf"

        result, _ = self._invoke(cli_runner, _result(_job(file_path=path)), ["list", "--json"])

        assert result.exit_code == 0
        assert json.loads(result.stdout)["jobs"][0]["file_path"] == path

    def test_json_keeps_separators_no_break_and_trailing_spaces_as_data(
        self, cli_runner: CliRunner
    ) -> None:
        # R4: --json is neither stripped nor trimmed -- U+2028, U+00A0, a
        # zero-width space and a trailing space all arrive as stored.
        path = "/a" + _LINE_SEPARATOR + "b" + _NBSP + "c.pdf "
        document_id = "doc" + _ZWSP + "-1" + _NBSP
        job = _job(file_path=path, document_id=document_id)

        result, _ = self._invoke(cli_runner, _result(job), ["list", "--json"])

        assert result.exit_code == 0
        entry = json.loads(result.stdout)["jobs"][0]
        assert entry["file_path"] == path
        assert entry["document_id"] == document_id

    def test_default_keeps_one_line_per_job_when_a_path_has_a_line_separator(
        self, cli_runner: CliRunner
    ) -> None:
        # R7 end to end: U+2028 and U+2029 are line boundaries to
        # ``str.splitlines`` and to terminals, so they must not reach stdout.
        jobs = _result(
            _job(file_path="/dir" + _LINE_SEPARATOR + "name.pdf"),
            _job(document_id="doc-2", request_id="req-2", file_path="/x" + chr(0x2029) + ".pdf"),
        )

        result, _ = self._invoke(cli_runner, jobs, ["list"])

        assert result.exit_code == 0
        assert len(result.stdout.splitlines()) == 1 + len(jobs.jobs)
        rows = result.stdout.splitlines()
        assert rows[1].split()[-1] == "/dirname.pdf"
        assert rows[2].split()[-1] == "/x.pdf"

    def test_default_stdout_trims_and_strips_what_json_keeps(self, cli_runner: CliRunner) -> None:
        # R5 + R7 through the CLI: trailing spaces trimmed, a no-break space
        # deleted, an interior space kept; exactly these two lines.
        job = _job(file_path="/docs/my" + _NBSP + " report.pdf  " + _NBSP)

        result, _ = self._invoke(cli_runner, _result(job), ["list"])

        assert result.exit_code == 0
        assert result.stdout == (
            _BASE_HEADER + _LF + _BASE_ROW_PREFIX + "/docs/my report.pdf" + _LF
        )

    @pytest.mark.parametrize(
        ("argv", "scope", "limit", "status_filter"),
        [
            (["list", "--json"], OcrMarkScope.UNMARKED, 50, ""),
            (["list", "marked", "--json"], OcrMarkScope.MARKED, 50, ""),
            (["list", "--json", "all"], OcrMarkScope.ALL, 50, ""),
            (
                ["list", "all", "--limit", "5", "--status", "succeeded", "--json"],
                OcrMarkScope.ALL,
                5,
                "succeeded",
            ),
            (
                ["list", "--json", "--limit", "10", "--status", "errored"],
                OcrMarkScope.UNMARKED,
                10,
                "errored",
            ),
        ],
    )
    def test_json_flag_leaves_the_workflow_input_unchanged(
        self,
        cli_runner: CliRunner,
        argv: list[str],
        scope: OcrMarkScope,
        limit: int,
        status_filter: str,
    ) -> None:
        # R9: --json selects the rendering only.
        result, mock_start = self._invoke(cli_runner, OcrListJobsResult(jobs=[], total=0), argv)

        assert result.exit_code == 0
        assert json.loads(result.stdout) == {"jobs": [], "total": 0}
        call_args, call_kwargs = mock_start.call_args
        assert call_args[0] == "OcrListJobsWorkflow"
        wf_input = call_args[1]
        assert wf_input.mark_scope is scope
        assert wf_input.limit == limit
        assert wf_input.status_filter == status_filter
        assert call_kwargs["workflow_id"].startswith("ocr-list-")

    @pytest.mark.parametrize("argv", [["list"], ["list", "--json"]])
    def test_error_exits_with_infrastructure_code_in_both_modes(
        self, cli_runner: CliRunner, argv: list[str]
    ) -> None:
        # R9: a failed listing prints neither a table header nor JSON.
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = RuntimeError("boom")
            result = cli_runner.invoke(main, argv)

        assert result.exit_code == EXIT_INFRASTRUCTURE_ERROR
        assert "Error: boom" in result.output
        assert "document_id" not in result.stdout
        assert '"jobs"' not in result.stdout

    def test_unknown_keyword_with_json_is_still_a_usage_error(self, cli_runner: CliRunner) -> None:
        # R9.
        result, mock_start = self._invoke(
            cli_runner, OcrListJobsResult(jobs=[], total=0), ["list", "bogus", "--json"]
        )

        assert result.exit_code == 2
        mock_start.assert_not_called()


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


class TestExportCommand:
    def test_success_uses_default_output_dir(self, cli_runner: CliRunner) -> None:
        export_result = OcrExportResult(
            document_id="doc-1",
            export_dir="/data/export/doc-1",
            markdown_path="/data/export/doc-1/doc.md",
            image_count=2,
        )
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(export_result)
            result = cli_runner.invoke(main, ["export", "doc-1"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert parsed["document_id"] == "doc-1"
        assert parsed["image_count"] == 2

        call_args, call_kwargs = mock_start.call_args
        assert call_args[0] == "OcrExportWorkflow"
        wf_input = call_args[1]
        assert wf_input.document_id == "doc-1"
        assert wf_input.output_dir == ""
        assert call_kwargs["workflow_id"].startswith("ocr-export-")

    def test_custom_output_dir(self, cli_runner: CliRunner) -> None:
        export_result = OcrExportResult(
            document_id="doc-1",
            export_dir="/custom/out",
            markdown_path="/custom/out/doc.md",
            image_count=0,
        )
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(export_result)
            result = cli_runner.invoke(main, ["export", "doc-1", "--output-dir", "/custom/out"])

        assert result.exit_code == 0
        wf_input = mock_start.call_args[0][1]
        assert wf_input.output_dir == str(Path("/custom/out").resolve())

    def test_error_exits_with_infrastructure_code(self, cli_runner: CliRunner) -> None:
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = RuntimeError("not found")
            result = cli_runner.invoke(main, ["export", "doc-1"])

        assert result.exit_code == EXIT_INFRASTRUCTURE_ERROR
        assert "Error: not found" in result.output

    @pytest.mark.parametrize("relative_arg", ["out", "./sub/out", "sub/out"])
    def test_relative_output_dir_is_made_absolute(
        self,
        cli_runner: CliRunner,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        relative_arg: str,
    ) -> None:
        # Same rationale as submit: the worker, not the operator's shell, would
        # otherwise resolve a relative --output-dir against its own cwd.
        monkeypatch.chdir(tmp_path)
        export_result = OcrExportResult(
            document_id="doc-1",
            export_dir="/data/export/doc-1",
            markdown_path="/data/export/doc-1/doc.md",
            image_count=0,
        )
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(export_result)
            result = cli_runner.invoke(main, ["export", "doc-1", "--output-dir", relative_arg])

        assert result.exit_code == 0
        wf_input = mock_start.call_args[0][1]
        # tmp_path itself may traverse a symlink on macOS (/tmp -> /private/tmp),
        # so resolve the expectation the same way rather than string-concatenating.
        assert wf_input.output_dir == str((tmp_path / relative_arg).resolve())

    def test_source_fields_included_when_present(self, cli_runner: CliRunner) -> None:
        """The retained original upload's fields (owner directive 2026-09-13)
        appear in the printed JSON when the workflow result carries them."""
        export_result = OcrExportResult(
            document_id="doc-1",
            export_dir="/data/export/doc-1",
            markdown_path="/data/export/doc-1/doc.md",
            image_count=0,
            source_content_id="src-1",
            source_s3_key="ocr/src-1",
            source_path="/data/export/doc-1/source.pdf",
        )
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(export_result)
            result = cli_runner.invoke(main, ["export", "doc-1"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert parsed["source_content_id"] == "src-1"
        assert parsed["source_s3_key"] == "ocr/src-1"
        assert parsed["source_path"] == "/data/export/doc-1/source.pdf"

    def test_source_fields_print_as_null_when_absent(self, cli_runner: CliRunner) -> None:
        """A document with no retained source blob prints the three fields as
        JSON ``null``, not omitted."""
        export_result = OcrExportResult(
            document_id="doc-1",
            export_dir="/data/export/doc-1",
            markdown_path="/data/export/doc-1/doc.md",
            image_count=0,
        )
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(export_result)
            result = cli_runner.invoke(main, ["export", "doc-1"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert parsed["source_content_id"] is None
        assert parsed["source_s3_key"] is None
        assert parsed["source_path"] is None

    def test_omitted_output_dir_stays_empty_not_cwd(
        self,
        cli_runner: CliRunner,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # R3: the empty string is the sentinel for "use the XDG default export
        # directory" — it must not silently become the operator's cwd.
        monkeypatch.chdir(tmp_path)
        export_result = OcrExportResult(
            document_id="doc-1",
            export_dir="/data/export/doc-1",
            markdown_path="/data/export/doc-1/doc.md",
            image_count=0,
        )
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(export_result)
            result = cli_runner.invoke(main, ["export", "doc-1"])

        assert result.exit_code == 0
        wf_input = mock_start.call_args[0][1]
        assert wf_input.output_dir == ""
        assert wf_input.output_dir != str(tmp_path.resolve())


# ---------------------------------------------------------------------------
# mark / unmark
# ---------------------------------------------------------------------------


class TestMarkCommand:
    def test_success(self, cli_runner: CliRunner) -> None:
        mark_result = OcrMarkResult(document_id="doc-1", found=True)
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(mark_result)
            result = cli_runner.invoke(main, ["mark", "doc-1"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert parsed == {
            "document_id": "doc-1",
            "found": True,
            "source_content_id": None,
            "source_s3_key": None,
        }

        call_args, call_kwargs = mock_start.call_args
        assert call_args[0] == "OcrMarkForRemovalWorkflow"
        assert call_args[1].document_id == "doc-1"
        assert call_kwargs["workflow_id"].startswith("ocr-mark-")

    def test_source_fields_included_when_present(self, cli_runner: CliRunner) -> None:
        """The retained original upload's fields (owner directive 2026-09-13)
        appear in the printed JSON when the workflow result carries them."""
        mark_result = OcrMarkResult(
            document_id="doc-1",
            found=True,
            source_content_id="src-1",
            source_s3_key="ocr/src-1",
        )
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(mark_result)
            result = cli_runner.invoke(main, ["mark", "doc-1"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert parsed == {
            "document_id": "doc-1",
            "found": True,
            "source_content_id": "src-1",
            "source_s3_key": "ocr/src-1",
        }

    def test_error_exits_with_infrastructure_code(self, cli_runner: CliRunner) -> None:
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = RuntimeError("unavailable")
            result = cli_runner.invoke(main, ["mark", "doc-1"])

        assert result.exit_code == EXIT_INFRASTRUCTURE_ERROR
        assert "Error: unavailable" in result.output


class TestUnmarkCommand:
    def test_success(self, cli_runner: CliRunner) -> None:
        mark_result = OcrMarkResult(document_id="doc-1", found=False)
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(mark_result)
            result = cli_runner.invoke(main, ["unmark", "doc-1"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert parsed == {
            "document_id": "doc-1",
            "found": False,
            "source_content_id": None,
            "source_s3_key": None,
        }

        call_args, call_kwargs = mock_start.call_args
        assert call_args[0] == "OcrClearRemovalMarkWorkflow"
        assert call_args[1].document_id == "doc-1"
        assert call_kwargs["workflow_id"].startswith("ocr-unmark-")

    def test_source_fields_included_when_present(self, cli_runner: CliRunner) -> None:
        """The retained original upload's fields (owner directive 2026-09-13)
        appear in the printed JSON when the workflow result carries them."""
        mark_result = OcrMarkResult(
            document_id="doc-1",
            found=False,
            source_content_id="src-1",
            source_s3_key="ocr/src-1",
        )
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(mark_result)
            result = cli_runner.invoke(main, ["unmark", "doc-1"])

        assert result.exit_code == 0
        parsed = json.loads(result.output)
        assert parsed == {
            "document_id": "doc-1",
            "found": False,
            "source_content_id": "src-1",
            "source_s3_key": "ocr/src-1",
        }

    def test_error_exits_with_infrastructure_code(self, cli_runner: CliRunner) -> None:
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = RuntimeError("unavailable")
            result = cli_runner.invoke(main, ["unmark", "doc-1"])

        assert result.exit_code == EXIT_INFRASTRUCTURE_ERROR
        assert "Error: unavailable" in result.output


# ---------------------------------------------------------------------------
# tracker-status: pure verdict derivation (functional core)
# ---------------------------------------------------------------------------

_NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def _heartbeat(
    last_run_at: datetime,
    *,
    live_jobs: int = 2,
    hints_sent: int = 1,
    cycles_total: int = 5,
) -> dict[str, object]:
    """A raw ``get_tracker_heartbeat`` row shaped like the store returns it."""
    return {
        "id": 1,
        "last_run_at": last_run_at,
        "live_jobs": live_jobs,
        "hints_sent": hints_sent,
        "cycles_total": cycles_total,
    }


class TestDeriveTrackerStatus:
    @pytest.mark.parametrize(
        ("heartbeat", "live_jobs_now", "expected_status", "expected_exit", "expected_age"),
        [
            # No heartbeat row: never-ran. Exit 2 only when work is waiting.
            (None, 0, "never-ran", 1, None),
            (None, 3, "never-ran", 2, None),
            # Fresh (age <= threshold): healthy regardless of live-job count.
            (_heartbeat(_NOW - timedelta(seconds=10)), 0, "fresh", 0, 10),
            (_heartbeat(_NOW - timedelta(seconds=10)), 5, "fresh", 0, 10),
            (_heartbeat(_NOW), 9, "fresh", 0, 0),
            # Exactly at the threshold is still fresh (<=).
            (_heartbeat(_NOW - timedelta(seconds=300)), 0, "fresh", 0, 300),
            # Stale (age > threshold): exit 1 with no live jobs, exit 2 with live jobs.
            (_heartbeat(_NOW - timedelta(seconds=400)), 0, "stale", 1, 400),
            (_heartbeat(_NOW - timedelta(seconds=400)), 2, "stale", 2, 400),
        ],
    )
    def test_verdict_table(
        self,
        heartbeat: dict[str, object] | None,
        live_jobs_now: int,
        expected_status: str,
        expected_exit: int,
        expected_age: int | None,
    ) -> None:
        report = derive_tracker_status(
            heartbeat, now=_NOW, stale_after_seconds=300, live_jobs_now=live_jobs_now
        )
        assert report.status == expected_status
        assert report.exit_code == expected_exit
        assert report.heartbeat_age_seconds == expected_age
        assert report.live_jobs_now == live_jobs_now

    def test_never_ran_nulls_all_heartbeat_fields(self) -> None:
        report = derive_tracker_status(None, now=_NOW, stale_after_seconds=300, live_jobs_now=0)
        assert report.last_run_at is None
        assert report.cycles_total is None
        assert report.live_jobs_last_cycle is None
        assert report.hints_sent_last_cycle is None

    def test_heartbeat_fields_pass_through(self) -> None:
        row = _heartbeat(_NOW - timedelta(seconds=30), live_jobs=7, hints_sent=4, cycles_total=99)
        report = derive_tracker_status(row, now=_NOW, stale_after_seconds=300, live_jobs_now=1)
        assert report.cycles_total == 99
        assert report.live_jobs_last_cycle == 7
        assert report.hints_sent_last_cycle == 4

    def test_naive_last_run_at_is_treated_as_utc(self) -> None:
        """A naive ``last_run_at`` (as SQLite reads it) is normalized to UTC, not crashed."""
        naive = datetime(2026, 1, 1, 11, 50, 0)  # deliberately naive (sqlite readback)
        report = derive_tracker_status(
            _heartbeat(naive), now=_NOW, stale_after_seconds=300, live_jobs_now=0
        )
        assert report.heartbeat_age_seconds == 600
        assert report.status == "stale"
        assert report.last_run_at == datetime(2026, 1, 1, 11, 50, 0, tzinfo=UTC)

    def test_aware_non_utc_last_run_at_is_normalized(self) -> None:
        """An aware, non-UTC ``last_run_at`` (Postgres-style) is converted to UTC."""
        aware = datetime(2026, 1, 1, 13, 55, 0, tzinfo=timezone(timedelta(hours=2)))  # 11:55 UTC
        report = derive_tracker_status(
            _heartbeat(aware), now=_NOW, stale_after_seconds=300, live_jobs_now=0
        )
        assert report.last_run_at == datetime(2026, 1, 1, 11, 55, 0, tzinfo=UTC)
        assert report.heartbeat_age_seconds == 300
        assert report.status == "fresh"


class TestTrackerStatusLines:
    def test_never_ran_renders_none_placeholders(self) -> None:
        report = TrackerStatusReport(
            last_run_at=None,
            heartbeat_age_seconds=None,
            cycles_total=None,
            live_jobs_last_cycle=None,
            hints_sent_last_cycle=None,
            live_jobs_now=0,
            status="never-ran",
            exit_code=1,
        )
        lines = tracker_status_lines(report)
        assert lines[0] == "last_run_at: none"
        assert "heartbeat_age_seconds: none" in lines
        assert "cycles_total: none" in lines
        assert "status: never-ran" in lines


# ---------------------------------------------------------------------------
# tracker-status: CLI shell (direct DB read; no Temporal)
# ---------------------------------------------------------------------------


def _create_batch_jobs(engine: sa.Engine) -> None:
    """Create the platform-owned ``batch_jobs`` table the live-job query LEFT-joins."""
    from sax_platform.contracts.batch_jobs import metadata as bj_metadata

    bj_metadata.create_all(engine)


def _seed_heartbeat(
    engine: sa.Engine,
    *,
    last_run_at: datetime,
    live_jobs: int = 0,
    hints_sent: int = 0,
) -> None:
    from ocr.store import record_tracker_heartbeat

    record_tracker_heartbeat(engine, now=last_run_at, live_jobs=live_jobs, hints_sent=hints_sent)


def _seed_live_job(engine: sa.Engine, *, request_id: str, batch_id: str, workflow_id: str) -> None:
    """A live ``ocr_job_status`` row plus its routable ``batch_jobs`` ledger row."""
    from sax_platform.contracts.batch_jobs import batch_jobs

    from ocr.store import upsert_ocr_job_status

    upsert_ocr_job_status(
        engine,
        request_id=request_id,
        document_id=f"d-{request_id}",
        file_path=f"/{request_id}.pdf",
        status="submitted",
    )
    with engine.begin() as conn:
        conn.execute(
            sa.insert(batch_jobs).values(
                id=request_id,
                batch_id=batch_id,
                workflow_id=workflow_id,
                status="submitted",
                provider="mistral",
            )
        )


def _parse_report(output: str) -> dict[str, str]:
    """Parse ``key: value`` report lines into a dict."""
    report: dict[str, str] = {}
    for line in output.splitlines():
        if ": " in line:
            key, _, value = line.partition(": ")
            report[key] = value
    return report


class TestTrackerStatusCommand:
    def test_fresh_heartbeat_exit_zero_all_fields(
        self, cli_runner: CliRunner, store_engine: sa.Engine
    ) -> None:
        _create_batch_jobs(store_engine)
        _seed_heartbeat(store_engine, last_run_at=datetime.now(UTC), live_jobs=2, hints_sent=1)

        result = cli_runner.invoke(main, ["tracker-status"])

        assert result.exit_code == 0
        report = _parse_report(result.output)
        assert report["status"] == "fresh"
        assert report["cycles_total"] == "1"
        assert report["live_jobs_last_cycle"] == "2"
        assert report["hints_sent_last_cycle"] == "1"
        assert report["live_jobs_now"] == "0"
        for field in (
            "checked_at_gmt",
            "last_run_at",
            "heartbeat_age_seconds",
            "cycles_total",
            "live_jobs_last_cycle",
            "hints_sent_last_cycle",
            "live_jobs_now",
            "status",
        ):
            assert field in report

    def test_stale_heartbeat_no_live_jobs_exit_one(
        self, cli_runner: CliRunner, store_engine: sa.Engine
    ) -> None:
        _create_batch_jobs(store_engine)
        _seed_heartbeat(store_engine, last_run_at=datetime.now(UTC) - timedelta(seconds=1000))

        result = cli_runner.invoke(main, ["tracker-status"])

        assert result.exit_code == 1
        report = _parse_report(result.output)
        assert report["status"] == "stale"
        assert report["live_jobs_now"] == "0"

    def test_stale_heartbeat_with_live_job_exit_two(
        self, cli_runner: CliRunner, store_engine: sa.Engine
    ) -> None:
        _create_batch_jobs(store_engine)
        _seed_heartbeat(store_engine, last_run_at=datetime.now(UTC) - timedelta(seconds=1000))
        _seed_live_job(store_engine, request_id="r1", batch_id="batch-1", workflow_id="wf-1")

        result = cli_runner.invoke(main, ["tracker-status"])

        assert result.exit_code == 2
        report = _parse_report(result.output)
        assert report["status"] == "stale"
        assert report["live_jobs_now"] == "1"

    def test_no_heartbeat_row_never_ran_exit_one(
        self, cli_runner: CliRunner, store_engine: sa.Engine
    ) -> None:
        _create_batch_jobs(store_engine)  # no heartbeat seeded

        result = cli_runner.invoke(main, ["tracker-status"])

        assert result.exit_code == 1
        report = _parse_report(result.output)
        assert report["status"] == "never-ran"
        assert report["last_run_at"] == "none"
        assert report["heartbeat_age_seconds"] == "none"
        assert report["cycles_total"] == "none"

    def test_checked_at_gmt_always_first_and_aware_utc(
        self, cli_runner: CliRunner, store_engine: sa.Engine
    ) -> None:
        _create_batch_jobs(store_engine)
        _seed_heartbeat(store_engine, last_run_at=datetime.now(UTC))

        result = cli_runner.invoke(main, ["tracker-status"])

        lines = result.output.splitlines()
        assert lines[0].startswith("checked_at_gmt: ")
        parsed = datetime.fromisoformat(lines[0].split(": ", 1)[1])
        assert parsed.tzinfo is not None
        assert parsed.utcoffset() == timedelta(0)

    def test_unreachable_store_fails_probe_exit_three(self, cli_runner: CliRunner) -> None:
        """An unreachable store fails the probe: exit 3, ``status: error`` on stdout,
        the exception message on stderr, and ``checked_at_gmt`` still printed first."""
        with patch("sax_platform.db.get_store_engine", side_effect=RuntimeError("db down")):
            result = cli_runner.invoke(main, ["tracker-status"])

        assert result.exit_code == EXIT_PROBE_ERROR
        out_lines = result.stdout.splitlines()
        assert out_lines[0].startswith("checked_at_gmt: ")
        assert "status: error" in out_lines
        # The reason goes to stderr as the bare exception message (no "Error:" prefix).
        assert "db down" in result.stderr
        assert "status: error" not in result.stderr

    def test_missing_forge_db_url_fails_fast_exit_three(
        self, cli_runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No FORGE_DB_URL: config fail-fast — exit 3, ``status: error`` on stdout,
        an actionable FORGE_DB_URL one-liner on stderr, ``checked_at_gmt`` still first.

        The autouse ``forge_db_url`` fixture exported a tmp sqlite URL; delete it to
        simulate a shell that was never pointed at the shared forge database.
        """
        monkeypatch.delenv("FORGE_DB_URL", raising=False)

        result = cli_runner.invoke(main, ["tracker-status"])

        assert result.exit_code == EXIT_PROBE_ERROR
        out_lines = result.stdout.splitlines()
        assert out_lines[0].startswith("checked_at_gmt: ")
        assert "status: error" in out_lines
        assert "FORGE_DB_URL is not set" in result.stderr
        assert "envs/<env>.env" in result.stderr
        assert "5434" not in result.stderr

    def test_rejects_non_positive_stale_after(
        self, cli_runner: CliRunner, store_engine: sa.Engine
    ) -> None:
        result = cli_runner.invoke(main, ["tracker-status", "--stale-after", "0"])
        assert result.exit_code != 0
        assert "stale-after" in result.output.lower()


# ---------------------------------------------------------------------------
# ST-G2 environment guard (T0.9)
# ---------------------------------------------------------------------------


class TestEnvGuard:
    """Every ocr command refuses to run without an explicitly declared FORGE_ENV.

    Since ``--env`` became position-independent the guard runs at the per-command
    seam (``_EnvCommand.invoke``), immediately before the command body — not in
    the group callback. So ``--help`` and other parse-only paths work env-less,
    while any actual command execution without a declared FORGE_ENV exits
    ``EXIT_CONFIG_ERROR`` (78) — outside the ``tracker-status`` 0/1/2/3 contract —
    with the guard's actionable message on stderr. For ``tracker-status`` a guard
    failure means the probe never ran, so no ``checked_at_gmt`` line is printed.
    ``FORGE_ENV=test`` comes from the autouse ``forge_env`` fixture; the failure
    cases override it.
    """

    def test_help_succeeds_without_env(
        self, cli_runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Re-pinned contract: help is a parse-only path, so it works env-less at
        # both the group and command levels (the guard no longer fires for it).
        monkeypatch.delenv("FORGE_ENV", raising=False)
        top = cli_runner.invoke(main, ["--help"])
        assert top.exit_code == 0
        sub = cli_runner.invoke(main, ["tracker-status", "--help"])
        assert sub.exit_code == 0
        assert "--env" in sub.output

    def test_missing_forge_env_exits_78_probe_never_runs(
        self, cli_runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("FORGE_ENV", raising=False)
        result = cli_runner.invoke(main, ["tracker-status"])
        assert result.exit_code == EXIT_CONFIG_ERROR
        assert "no default environment" in result.stderr
        # A guard failure short-circuits before the probe body: no report line.
        assert "checked_at_gmt" not in result.output

    def test_invalid_forge_env_exits_78(
        self, cli_runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FORGE_ENV", "staging")
        # Real execution (not --help): the guard fires before the command body,
        # ahead of any Temporal connect.
        result = cli_runner.invoke(main, ["list"])
        assert result.exit_code == EXIT_CONFIG_ERROR
        assert "not a valid environment" in result.stderr

    def test_prod_without_ack_refused(
        self, cli_runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FORGE_ENV", "prod")
        monkeypatch.delenv("FORGE_ENV_TAG", raising=False)
        monkeypatch.delenv("FORGE_PROD_ACK", raising=False)
        result = cli_runner.invoke(main, ["list"])
        assert result.exit_code == EXIT_CONFIG_ERROR
        assert "explicit act" in result.stderr

    def test_test_env_proceeds_probe_runs(
        self, cli_runner: CliRunner, store_engine: sa.Engine
    ) -> None:
        # FORGE_ENV=test (autouse) passes the guard, so tracker-status runs to a
        # real verdict and prints checked_at_gmt first — never exit 78.
        _create_batch_jobs(store_engine)
        result = cli_runner.invoke(main, ["tracker-status"])
        assert result.exit_code != EXIT_CONFIG_ERROR
        assert result.output.splitlines()[0].startswith("checked_at_gmt: ")


# ---------------------------------------------------------------------------
# --env profile flag (T0.9 follow-up)
# ---------------------------------------------------------------------------


@pytest.fixture
def restore_environ() -> Iterator[None]:
    """Snapshot ``os.environ`` and restore it on teardown.

    ``--env`` mutates the real process environment (that is the whole feature),
    and those writes are not tracked by ``monkeypatch``, so they would leak
    between tests. This fixture restores a full snapshot afterward.
    """
    snapshot = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


class TestEnvProfileFlag:
    """``ocr --env NAME|PATH`` loads a profile before the guard runs.

    It applies the parsed KEY=VALUE pairs to the process environment (overwriting
    ambient values), declares FORGE_ENV, then the guard runs unchanged. It never
    sets FORGE_PROD_ACK — ``--env prod`` still fails without a separately-exported
    ack. All cases use ``restore_environ`` so the direct ``os.environ`` writes
    don't leak.
    """

    def test_path_profile_applies_vars_and_proceeds(
        self, cli_runner: CliRunner, tmp_path: Path, restore_environ: None
    ) -> None:
        profile = tmp_path / "dev.env"
        profile.write_text('export FORGE_ENV_TAG="dev"\nFORGE_DB_URL=sqlite:///from-profile.db\n')

        result = cli_runner.invoke(main, ["--env", str(profile), "list", "--help"])

        assert result.exit_code == 0
        assert os.environ["FORGE_DB_URL"] == "sqlite:///from-profile.db"
        assert os.environ["FORGE_ENV"] == "dev"

    def test_name_resolves_under_xdg_config_home(
        self,
        cli_runner: CliRunner,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        restore_environ: None,
    ) -> None:
        envs = tmp_path / "config" / "forge" / "envs"
        envs.mkdir(parents=True)
        (envs / "dev.env").write_text("FORGE_ENV_TAG=dev\nFORGE_DB_URL=sqlite:///named.db\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

        result = cli_runner.invoke(main, ["--env", "dev", "list", "--help"])

        assert result.exit_code == 0
        assert os.environ["FORGE_DB_URL"] == "sqlite:///named.db"
        assert os.environ["FORGE_ENV"] == "dev"

    def test_profile_overrides_ambient_var(
        self, cli_runner: CliRunner, tmp_path: Path, restore_environ: None
    ) -> None:
        os.environ["FORGE_DB_URL"] = "sqlite:///ambient.db"
        profile = tmp_path / "dev.env"
        profile.write_text("FORGE_ENV_TAG=dev\nFORGE_DB_URL=sqlite:///override.db\n")

        result = cli_runner.invoke(main, ["--env", str(profile), "list", "--help"])

        assert result.exit_code == 0
        assert os.environ["FORGE_DB_URL"] == "sqlite:///override.db"

    def test_tag_mismatch_exits_78(
        self,
        cli_runner: CliRunner,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        restore_environ: None,
    ) -> None:
        envs = tmp_path / "config" / "forge" / "envs"
        envs.mkdir(parents=True)
        (envs / "dev.env").write_text("FORGE_ENV_TAG=prod\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

        # Real execution (not --help), so the per-command guard actually runs.
        result = cli_runner.invoke(main, ["--env", "dev", "list"])

        assert result.exit_code == EXIT_CONFIG_ERROR
        assert "does not match" in result.stderr

    def test_env_prod_still_requires_ack_both_positions(
        self,
        cli_runner: CliRunner,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        restore_environ: None,
    ) -> None:
        # The non-bypass proof, in BOTH positions: --env prod loads a prod-tagged
        # profile but never supplies FORGE_PROD_ACK, so the guard still refuses
        # whether --env sits before or after the subcommand.
        envs = tmp_path / "config" / "forge" / "envs"
        envs.mkdir(parents=True)
        (envs / "prod.env").write_text("FORGE_ENV_TAG=prod\nFORGE_DB_URL=sqlite:///prod.db\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
        monkeypatch.delenv("FORGE_PROD_ACK", raising=False)

        for argv in (["--env", "prod", "list"], ["list", "--env", "prod"]):
            result = cli_runner.invoke(main, argv)
            assert result.exit_code == EXIT_CONFIG_ERROR, argv
            assert "explicit act" in result.stderr, argv

    def test_applies_in_subcommand_position(
        self,
        cli_runner: CliRunner,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        restore_environ: None,
    ) -> None:
        # --env after the subcommand is parsed by the command (not the group), so
        # its profile is applied and guarded there. A tag mismatch proves it took
        # effect: without the subcommand-position apply the autouse FORGE_ENV=test
        # would pass the guard and the probe would print checked_at_gmt.
        envs = tmp_path / "config" / "forge" / "envs"
        envs.mkdir(parents=True)
        (envs / "dev.env").write_text("FORGE_ENV_TAG=prod\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))

        result = cli_runner.invoke(main, ["tracker-status", "--env", "dev"])

        assert result.exit_code == EXIT_CONFIG_ERROR
        assert "does not match" in result.stderr
        assert "checked_at_gmt" not in result.output

    def test_subcommand_env_wins_over_group_env(
        self, cli_runner: CliRunner, tmp_path: Path, restore_environ: None
    ) -> None:
        # --env at both levels: the command-level profile applies last, so its
        # value wins. Both are dev-tagged so the guard passes; the applied
        # FORGE_DB_URL reflects the winner regardless of the probe's own verdict.
        group_profile = tmp_path / "group.env"
        group_profile.write_text(f"FORGE_ENV_TAG=dev\nFORGE_DB_URL=sqlite:///{tmp_path}/group.db\n")
        cmd_profile = tmp_path / "cmd.env"
        cmd_profile.write_text(f"FORGE_ENV_TAG=dev\nFORGE_DB_URL=sqlite:///{tmp_path}/cmd.db\n")

        result = cli_runner.invoke(
            main, ["--env", str(group_profile), "tracker-status", "--env", str(cmd_profile)]
        )

        assert result.exit_code != EXIT_CONFIG_ERROR
        assert os.environ["FORGE_DB_URL"] == f"sqlite:///{tmp_path}/cmd.db"

    def test_missing_file_exits_78(
        self, cli_runner: CliRunner, tmp_path: Path, restore_environ: None
    ) -> None:
        missing = tmp_path / "nope.env"
        # apply-profile fails inside the group callback, before any subcommand.
        result = cli_runner.invoke(main, ["--env", str(missing), "list"])
        assert result.exit_code == EXIT_CONFIG_ERROR
        assert str(missing) in result.stderr

    def test_path_profile_without_tag_exits_78(
        self, cli_runner: CliRunner, tmp_path: Path, restore_environ: None
    ) -> None:
        profile = tmp_path / "notag.env"
        profile.write_text("FORGE_DB_URL=sqlite:///x.db\n")
        result = cli_runner.invoke(main, ["--env", str(profile), "list"])
        assert result.exit_code == EXIT_CONFIG_ERROR
        assert "FORGE_ENV_TAG" in result.stderr


# ---------------------------------------------------------------------------
# Staging-lane isolation: --env dev threads its namespace into the connect,
# and a dev env without a declared namespace is refused before connecting.
# ---------------------------------------------------------------------------


class TestNamespaceCoherence:
    """A ``--env dev`` profile carries its Temporal namespace into every connect."""

    def test_dev_profile_derives_the_dev_namespace(
        self,
        cli_runner: CliRunner,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        restore_environ: None,
    ) -> None:
        # The profile declares only the environment: a connecting command (list)
        # must derive forge-dev and the dev server from it.
        monkeypatch.delenv("FORGE_TEMPORAL_ADDRESS", raising=False)
        profile = tmp_path / "dev.env"
        profile.write_text("FORGE_ENV_TAG=dev\nFORGE_DB_URL=sqlite:///x.db\n")

        mock_handle = AsyncMock()
        mock_handle.result.return_value = {"jobs": []}
        mock_client = AsyncMock()
        mock_client.start_workflow.return_value = mock_handle

        with patch(
            "ocr.cli.connect_temporal", new=AsyncMock(return_value=mock_client)
        ) as mock_connect:
            result = cli_runner.invoke(main, ["--env", str(profile), "list"])

        assert result.exit_code == 0
        mock_connect.assert_awaited_once()
        assert mock_connect.await_args.kwargs["namespace"] == "forge-dev"
        assert mock_connect.await_args.args[0] == "127.0.0.1:7236"

    def test_dev_pointed_at_the_prod_server_refuses_to_connect(
        self, cli_runner: CliRunner, monkeypatch: pytest.MonkeyPatch, restore_environ: None
    ) -> None:
        # The environment is coherent; the *server* is production's. The old
        # namespace-name check never read the address and could not see this.
        monkeypatch.setenv("FORGE_ENV", "dev")
        monkeypatch.setenv("FORGE_TEMPORAL_ADDRESS", "127.0.0.1:7243")

        with patch("ocr.cli.connect_temporal", new=AsyncMock()) as mock_connect:
            result = cli_runner.invoke(main, ["list"])

        assert result.exit_code == EXIT_CONFIG_ERROR
        assert "FORGE_TEMPORAL_ADDRESS" in result.stderr
        mock_connect.assert_not_awaited()

    def test_direct_db_commands_unaffected_by_namespace(
        self, cli_runner: CliRunner, monkeypatch: pytest.MonkeyPatch, restore_environ: None
    ) -> None:
        # tracker-status and migrate never connect to Temporal, so a dev env with
        # no namespace (which would fail a Temporal command) leaves them alone.
        monkeypatch.setenv("FORGE_ENV", "dev")
        monkeypatch.delenv("FORGE_TEMPORAL_NAMESPACE", raising=False)

        status_result = cli_runner.invoke(main, ["tracker-status"])
        migrate_result = cli_runner.invoke(main, ["migrate"])

        assert status_result.exit_code != EXIT_CONFIG_ERROR
        assert migrate_result.exit_code != EXIT_CONFIG_ERROR


# ---------------------------------------------------------------------------
# migrate — pure target-line formatter (functional core)
# ---------------------------------------------------------------------------


class TestFormatMigrationTarget:
    def test_postgres_url_hides_credentials(self) -> None:
        line = format_migration_target("postgresql+psycopg2://u:secretpw@db.host:5432/forge")
        assert "secretpw" not in line
        assert "u:" not in line
        assert "db.host:5432/forge" in line
        assert line.startswith("alembic_version_ocr -> ")

    def test_sqlite_url_shows_file_path(self) -> None:
        line = format_migration_target("sqlite:////var/data/ocr.db")
        assert line == "alembic_version_ocr -> /var/data/ocr.db"

    def test_postgres_without_port(self) -> None:
        line = format_migration_target("postgresql://u:p@host/forge")
        assert line == "alembic_version_ocr -> host/forge"


# ---------------------------------------------------------------------------
# migrate — CLI shell
# ---------------------------------------------------------------------------


class TestMigrateCommand:
    def test_creates_tables_on_sqlite(self, cli_runner: CliRunner, forge_db_url: str) -> None:
        result = cli_runner.invoke(main, ["migrate"])

        assert result.exit_code == 0
        engine = sa.create_engine(forge_db_url)
        try:
            table_names = sa.inspect(engine).get_table_names()
        finally:
            engine.dispose()
        assert "ocr_tracker_heartbeat" in table_names

    def test_prints_credential_free_target_line(
        self, cli_runner: CliRunner, forge_db_url: str
    ) -> None:
        result = cli_runner.invoke(main, ["migrate"])

        assert result.exit_code == 0
        last_line = result.output.strip().splitlines()[-1]
        assert last_line.startswith("alembic_version_ocr -> ")
        # The autouse forge_db_url is a sqlite file URL — no credentials to leak,
        # but assert the chain name and that no user:pass fragment appears.
        assert "://" not in last_line

    def test_missing_forge_db_url_exits_78(
        self, cli_runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("FORGE_DB_URL", raising=False)
        result = cli_runner.invoke(main, ["migrate"])
        assert result.exit_code == EXIT_CONFIG_ERROR
        assert "FORGE_DB_URL is not set" in result.stderr


# ---------------------------------------------------------------------------
# db-change — the production apply path's front door
# ---------------------------------------------------------------------------


class TestDbChangeCommand:
    """``ocr db-change`` generates a sax-datastores request for the ocr chain.

    The generator is tested in ``libs/sax-platform``; these cover the wiring
    that is specific to ocr — the chain it reads, the product it files under
    (``forge``: ocr is not a registered product and its tables live in forge's
    database), and that it is outside the ``FORGE_ENV`` guard.
    """

    def test_generates_a_request_for_the_ocr_chain(
        self, cli_runner: CliRunner, tmp_path: Path
    ) -> None:
        result = cli_runner.invoke(
            main,
            [
                "db-change",
                "--from",
                "001",
                "--to",
                "002",
                "--title",
                "tracker-heartbeat",
                "--output-root",
                str(tmp_path),
                "--no-lint",
            ],
        )

        assert result.exit_code == 0, result.output
        directory = tmp_path / "0001-tracker-heartbeat"
        assert "CREATE TABLE ocr_tracker_heartbeat" in (directory / "change-1.sql").read_text()
        request = (directory / "request.md").read_text()
        # ocr files under forge's product and database; only the version table
        # distinguishes the chain.
        assert "| Product | `forge` |" in request
        assert "| Database | `forge_prod` (prod) |" in request
        assert "| Version table | `alembic_version_ocr` |" in request

    def test_an_unusable_range_exits_1_and_writes_nothing(
        self, cli_runner: CliRunner, tmp_path: Path
    ) -> None:
        result = cli_runner.invoke(
            main,
            [
                "db-change",
                "--from",
                "nope",
                "--title",
                "doomed",
                "--output-root",
                str(tmp_path),
                "--no-lint",
            ],
        )

        assert result.exit_code == 1
        assert "Cannot walk nope" in result.stderr
        assert list(tmp_path.iterdir()) == []

    def test_runs_without_a_declared_environment(
        self, cli_runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """It opens no database, so the FORGE_ENV guard does not apply to it."""
        monkeypatch.delenv("FORGE_ENV", raising=False)

        result = cli_runner.invoke(
            main,
            [
                "db-change",
                "--from",
                "001",
                "--title",
                "no-env-needed",
                "--output-root",
                str(tmp_path),
                "--no-lint",
            ],
        )

        assert result.exit_code == 0, result.output
        assert (tmp_path / "0001-no-env-needed" / "change-1.sql").exists()


# ---------------------------------------------------------------------------
# Log-file isolation: a CLI invocation under the suite's default environment
# ---------------------------------------------------------------------------


class TestCliLogFileIsolation:
    """A CLI command run by the suite never touches a log file in the XDG state dir.

    ``XDG_STATE_HOME`` is pointed at ``tmp_path`` only so a creation would be
    observable (and would land somewhere disposable); the two isolation tests set
    nothing else log-related. The third test is the control: asked for a log
    directory, the same invocation does attach a file handler there, so the
    isolation tests are not passing merely because logging setup was never reached.
    """

    @pytest.fixture
    def ocr_logger(self) -> Iterator[logging.Logger]:
        """The global ``ocr`` logger, with its handler list restored on teardown."""
        logger = logging.getLogger("ocr")
        before = list(logger.handlers)
        try:
            yield logger
        finally:
            for handler in logger.handlers:
                if handler not in before:
                    handler.close()
            logger.handlers[:] = before

    @staticmethod
    def _invoke_list(cli_runner: CliRunner) -> None:
        with patch("ocr.cli._start_and_wait") as mock_start:
            mock_start.side_effect = _async_result(OcrListJobsResult(jobs=[], total=0))
            result = cli_runner.invoke(main, ["list"])
        assert result.exit_code == 0, result.output

    def test_default_invocation_creates_nothing_under_xdg_state_home(
        self,
        cli_runner: CliRunner,
        ocr_logger: logging.Logger,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        state_home = tmp_path / "state"
        state_home.mkdir()
        monkeypatch.setenv("XDG_STATE_HOME", str(state_home))

        self._invoke_list(cli_runner)

        assert not (state_home / "ocr").exists()
        assert list(state_home.iterdir()) == []

    def test_default_invocation_attaches_no_file_handler(
        self,
        cli_runner: CliRunner,
        ocr_logger: logging.Logger,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

        self._invoke_list(cli_runner)

        file_handlers = [h for h in ocr_logger.handlers if isinstance(h, logging.FileHandler)]
        assert file_handlers == []

    def test_explicit_log_dir_attaches_a_file_handler_there(
        self,
        cli_runner: CliRunner,
        ocr_logger: logging.Logger,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        log_dir = tmp_path / "logs"
        state_home = tmp_path / "state"
        state_home.mkdir()
        monkeypatch.setenv("OCR_LOG_DIR", str(log_dir))
        monkeypatch.setenv("XDG_STATE_HOME", str(state_home))

        self._invoke_list(cli_runner)

        file_handlers = [h for h in ocr_logger.handlers if isinstance(h, logging.FileHandler)]
        assert len(file_handlers) == 1
        assert Path(file_handlers[0].baseFilename) == (log_dir / "ocr.log").resolve()
        assert (log_dir / "ocr.log").is_file()
        assert list(state_home.iterdir()) == []
