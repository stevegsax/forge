"""``ocr purge`` CLI — authored from the acceptance criteria.

Source of truth: ``development-plans/tasks/ocr-purge-marked-documents.md``
(Design "CLI", "Confirmation" and "One purge at a time"; AC1, AC11, AC15) plus
the binding exit-code amendment: 0 when no document failed (a skipped document
is not a failure); ``EXIT_PURGE_INCOMPLETE`` (1) when any document failed;
``EXIT_INFRASTRUCTURE_ERROR`` (2) when the workflow could not start or a purge
is already running; Click's usage error (2) for neither flag or both.

The command is driven through Click's ``CliRunner`` with the one submission
helper every ocr command funnels through (``ocr.cli._start_and_wait``) mocked,
so "starts no workflow" is "the helper was never called". The helper hands the
CLI what the workflow engine hands it: the result as decoded JSON.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner
from temporalio.exceptions import WorkflowAlreadyStartedError

from ocr.cli import (
    EXIT_INFRASTRUCTURE_ERROR,
    EXIT_PURGE_INCOMPLETE,
    main,
    purge_exit_code,
    purge_flags_error,
    render_purge_account,
)
from ocr.models import (
    OcrPurgeCounts,
    OcrPurgeFailed,
    OcrPurgeFailureReason,
    OcrPurgeInput,
    OcrPurgeOutcome,
    OcrPurgePlanned,
    OcrPurgePurged,
    OcrPurgeResult,
    OcrPurgeSkipped,
    OcrPurgeSkipReason,
)
from ocr.workflow_purge import PURGE_WORKFLOW_ID

if TYPE_CHECKING:
    from collections.abc import Iterator

#: Click's exit status for a usage error.
CLICK_USAGE_ERROR = 2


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


def _path(document_id: str) -> str:
    """The fixture file path of a document — deliberately not containing its id."""
    return f"/in/{document_id.upper()}.pdf"


def _purged(document_id: str) -> OcrPurgePurged:
    return OcrPurgePurged(document_id=document_id, file_path=_path(document_id), counts=_counts(2))


def _planned(document_id: str) -> OcrPurgePlanned:
    return OcrPurgePlanned(document_id=document_id, file_path=_path(document_id), counts=_counts(2))


def _skipped(document_id: str, reason: OcrPurgeSkipReason) -> OcrPurgeSkipped:
    return OcrPurgeSkipped(document_id=document_id, reason=reason)


def _activity_failed(document_id: str) -> OcrPurgeFailed:
    return OcrPurgeFailed(
        document_id=document_id,
        reason=OcrPurgeFailureReason.ACTIVITY_FAILED,
        error_type="BlobStoreDown",
        error_message="boom",
    )


def _shared_file(document_id: str) -> OcrPurgeFailed:
    return OcrPurgeFailed(
        document_id=document_id,
        reason=OcrPurgeFailureReason.SHARED_STORED_FILE,
    )


def _async_result(value: object):
    """An async function returning *value* (the suite's CLI-mock convention)."""

    async def _fn(*_args: object, **_kwargs: object) -> object:
        return value

    return _fn


def _async_raise(error: BaseException):
    async def _fn(*_args: object, **_kwargs: object) -> object:
        raise error

    return _fn


def _wire(result: OcrPurgeResult) -> object:
    """The workflow result as the CLI receives it from the engine: decoded JSON."""
    return json.loads(result.model_dump_json())


@pytest.fixture
def cli_runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def start() -> Iterator[MagicMock]:
    """The mocked submission helper; returns an empty real-purge account by default."""
    with patch("ocr.cli._start_and_wait") as mock_start:
        mock_start.side_effect = _async_result(_wire(OcrPurgeResult(dry_run=False, outcomes=[])))
        yield mock_start


# ---------------------------------------------------------------------------
# AC15 — the confirmation flags
# ---------------------------------------------------------------------------


class TestConfirmation:
    @pytest.mark.parametrize(
        "args",
        [
            ["purge"],
            ["purge", "--json"],
            ["purge", "--yes", "--dry-run"],
            ["purge", "--dry-run", "--yes"],
            ["purge", "--yes", "--dry-run", "--json"],
        ],
        ids=["neither", "neither-json", "both", "both-reversed", "both-json"],
    )
    def test_neither_flag_or_both_starts_no_workflow_and_is_a_usage_error(
        self, cli_runner: CliRunner, start: MagicMock, args: list[str]
    ) -> None:
        """AC15 + amendment: ``ocr purge`` with neither ``--yes`` nor
        ``--dry-run``, or with both, starts no workflow and exits with Click's
        usage error."""
        result = cli_runner.invoke(main, args)

        start.assert_not_called()
        assert result.exit_code != 0
        assert result.exit_code == CLICK_USAGE_ERROR

    def test_yes_starts_the_real_purge_under_the_fixed_id(
        self, cli_runner: CliRunner, start: MagicMock
    ) -> None:
        """AC15 / Design "One purge at a time": ``--yes`` starts the purge
        workflow as a real purge (``dry_run`` false) under the fixed id."""
        result = cli_runner.invoke(main, ["purge", "--yes"])

        assert result.exit_code == 0
        start.assert_called_once()
        call_args, call_kwargs = start.call_args
        assert call_args[0] == "OcrPurgeMarkedWorkflow"
        assert isinstance(call_args[1], OcrPurgeInput)
        assert call_args[1].dry_run is False
        assert PURGE_WORKFLOW_ID == "ocr-purge"
        assert call_kwargs["workflow_id"] == PURGE_WORKFLOW_ID

    def test_dry_run_starts_a_dry_run_under_its_own_id(
        self, cli_runner: CliRunner, start: MagicMock
    ) -> None:
        """AC15 / Design: ``--dry-run`` starts the same workflow with
        ``dry_run`` true, under an auto-generated id — never the fixed id, so a
        dry run may run at any time, and never the same id twice."""
        start.side_effect = _async_result(_wire(OcrPurgeResult(dry_run=True, outcomes=[])))

        first = cli_runner.invoke(main, ["purge", "--dry-run"])
        second = cli_runner.invoke(main, ["purge", "--dry-run"])

        assert first.exit_code == 0
        assert second.exit_code == 0
        assert start.call_count == 2
        ids = []
        for call_args, call_kwargs in start.call_args_list:
            assert call_args[0] == "OcrPurgeMarkedWorkflow"
            assert isinstance(call_args[1], OcrPurgeInput)
            assert call_args[1].dry_run is True
            ids.append(call_kwargs["workflow_id"])
        assert PURGE_WORKFLOW_ID not in ids
        assert ids[0] != ids[1]

    @pytest.mark.parametrize(
        ("dry_run", "confirmed", "refused"),
        [(False, False, True), (True, True, True), (True, False, False), (False, True, False)],
    )
    def test_flag_pair_rule(self, dry_run: bool, confirmed: bool, refused: bool) -> None:
        """AC15: exactly one of the two flags may run; neither and both are
        refused. (The pure rule the command applies before any connection.)"""
        error = purge_flags_error(dry_run=dry_run, confirmed=confirmed)

        assert (error is not None) is refused


# ---------------------------------------------------------------------------
# AC1 / AC11 — exit codes
# ---------------------------------------------------------------------------

_NO_FAILURE_ACCOUNTS: list[tuple[str, bool, list[OcrPurgeOutcome]]] = [
    ("empty", False, []),
    ("empty-dry-run", True, []),
    ("all-purged", False, [_purged("a"), _purged("b")]),
    ("all-planned", True, [_planned("a"), _planned("b")]),
    ("purged-and-skipped", False, [_purged("a"), _skipped("b", OcrPurgeSkipReason.NOT_MARKED)]),
    ("only-skipped-not-found", False, [_skipped("a", OcrPurgeSkipReason.NOT_FOUND)]),
    ("planned-and-skipped", True, [_planned("a"), _skipped("b", OcrPurgeSkipReason.NOT_MARKED)]),
]

_FAILURE_ACCOUNTS: list[tuple[str, bool, list[OcrPurgeOutcome]]] = [
    ("one-activity-failed", False, [_activity_failed("a")]),
    ("one-shared-file", False, [_shared_file("a")]),
    ("failed-among-purged", False, [_purged("a"), _activity_failed("b"), _purged("c")]),
    (
        "failed-last",
        False,
        [_purged("a"), _skipped("b", OcrPurgeSkipReason.NOT_MARKED), _shared_file("c")],
    ),
    ("dry-run-failed", True, [_planned("a"), _shared_file("b")]),
]


def _flag(dry_run: bool) -> str:
    return "--dry-run" if dry_run else "--yes"


class TestExitCodes:
    @pytest.mark.parametrize(
        ("dry_run", "outcomes"),
        [pytest.param(d, o, id=name) for name, d, o in _NO_FAILURE_ACCOUNTS],
    )
    @pytest.mark.parametrize("extra", [[], ["--json"]], ids=["summary", "json"])
    def test_exit_zero_when_no_document_failed(
        self,
        cli_runner: CliRunner,
        start: MagicMock,
        dry_run: bool,
        outcomes: list[OcrPurgeOutcome],
        extra: list[str],
    ) -> None:
        """AC1 / AC11 + amendment: exit zero when no document failed — an empty
        account, all purged, all planned, and accounts with skipped documents
        (a skip is not a failure)."""
        account = OcrPurgeResult(dry_run=dry_run, outcomes=outcomes)
        start.side_effect = _async_result(_wire(account))

        result = cli_runner.invoke(main, ["purge", _flag(dry_run), *extra])

        start.assert_called_once()
        assert result.exit_code == 0
        assert purge_exit_code(account) == 0

    @pytest.mark.parametrize(
        ("dry_run", "outcomes"),
        [pytest.param(d, o, id=name) for name, d, o in _FAILURE_ACCOUNTS],
    )
    @pytest.mark.parametrize("extra", [[], ["--json"]], ids=["summary", "json"])
    def test_exit_purge_incomplete_when_any_document_failed(
        self,
        cli_runner: CliRunner,
        start: MagicMock,
        dry_run: bool,
        outcomes: list[OcrPurgeOutcome],
        extra: list[str],
    ) -> None:
        """AC11 + amendment: any failed document — either reason, anywhere in
        the account, real purge or dry run — exits ``EXIT_PURGE_INCOMPLETE``."""
        account = OcrPurgeResult(dry_run=dry_run, outcomes=outcomes)
        start.side_effect = _async_result(_wire(account))

        result = cli_runner.invoke(main, ["purge", _flag(dry_run), *extra])

        assert result.exit_code != 0
        assert result.exit_code == EXIT_PURGE_INCOMPLETE
        assert purge_exit_code(account) == EXIT_PURGE_INCOMPLETE

    def test_exit_code_constants_keep_a_failed_document_distinct(self) -> None:
        """Amendment: a failed document has its own exit code (1), distinct
        from the infrastructure code (2) and from success."""
        assert EXIT_PURGE_INCOMPLETE == 1
        assert EXIT_INFRASTRUCTURE_ERROR == 2

    @pytest.mark.parametrize("flag", ["--yes", "--dry-run"])
    def test_workflow_that_could_not_start_exits_infrastructure_error(
        self, cli_runner: CliRunner, start: MagicMock, flag: str
    ) -> None:
        """Amendment: when the workflow could not start, the exit code is
        ``EXIT_INFRASTRUCTURE_ERROR`` — not the failed-document code."""
        start.side_effect = _async_raise(RuntimeError("no server"))

        result = cli_runner.invoke(main, ["purge", flag])

        assert result.exit_code == EXIT_INFRASTRUCTURE_ERROR

    def test_purge_already_running_exits_infrastructure_error(
        self, cli_runner: CliRunner, start: MagicMock
    ) -> None:
        """Amendment / Design "One purge at a time": the engine's refusal of a
        second real purge exits ``EXIT_INFRASTRUCTURE_ERROR``."""
        start.side_effect = _async_raise(
            WorkflowAlreadyStartedError(PURGE_WORKFLOW_ID, "OcrPurgeMarkedWorkflow")
        )

        result = cli_runner.invoke(main, ["purge", "--yes"])

        assert result.exit_code == EXIT_INFRASTRUCTURE_ERROR


# ---------------------------------------------------------------------------
# The account the command prints (Design "CLI": summary by default, full
# account behind --json)
# ---------------------------------------------------------------------------


class TestAccountOutput:
    def test_json_prints_the_full_account(self, cli_runner: CliRunner, start: MagicMock) -> None:
        """Design "CLI": ``--json`` prints the full account — every document's
        typed outcome, round-tripping to the result the workflow returned."""
        account = OcrPurgeResult(
            dry_run=False,
            outcomes=[
                _purged("a"),
                _skipped("b", OcrPurgeSkipReason.NOT_MARKED),
                _shared_file("c"),
                _activity_failed("d"),
            ],
        )
        start.side_effect = _async_result(_wire(account))

        result = cli_runner.invoke(main, ["purge", "--yes", "--json"])

        assert OcrPurgeResult.model_validate_json(result.stdout) == account

    def test_empty_account_is_reported_as_empty(
        self, cli_runner: CliRunner, start: MagicMock
    ) -> None:
        """AC1: with no marked documents the command reports an empty account
        and exits zero."""
        result = cli_runner.invoke(main, ["purge", "--yes", "--json"])

        assert result.exit_code == 0
        assert OcrPurgeResult.model_validate_json(result.stdout) == OcrPurgeResult(
            dry_run=False, outcomes=[]
        )

    def test_summary_accounts_for_every_document(self) -> None:
        """Background: the printed account is the only record of what was
        destroyed, so every document in the account is named in the summary."""
        account = OcrPurgeResult(
            dry_run=False,
            outcomes=[
                _purged("doc-alpha"),
                _skipped("doc-bravo", OcrPurgeSkipReason.NOT_MARKED),
                _skipped("doc-charlie", OcrPurgeSkipReason.NOT_FOUND),
                _shared_file("doc-delta"),
                _activity_failed("doc-echo"),
            ],
        )

        text = "\n".join(render_purge_account(account))

        for outcome in account.outcomes:
            assert text.count(outcome.document_id) == 1


# ---------------------------------------------------------------------------
# AC17 — the printed account names the file
# ---------------------------------------------------------------------------


class TestAccountShowsFilePath:
    @pytest.mark.parametrize("dry_run", [False, True], ids=["purge", "dry-run"])
    def test_summary_shows_each_documents_file_path(self, dry_run: bool) -> None:
        """AC17: the account the CLI prints shows the file path of every
        planned or purged document."""
        make = _planned if dry_run else _purged
        account = OcrPurgeResult(
            dry_run=dry_run,
            outcomes=[
                make("doc-alpha"),
                _skipped("doc-bravo", OcrPurgeSkipReason.NOT_MARKED),
                make("doc-charlie"),
            ],
        )

        text = "\n".join(render_purge_account(account))

        assert text.count(_path("doc-alpha")) == 1
        assert text.count(_path("doc-charlie")) == 1

    @pytest.mark.parametrize("dry_run", [False, True], ids=["purge", "dry-run"])
    @pytest.mark.parametrize("extra", [[], ["--json"]], ids=["summary", "json"])
    def test_command_output_shows_each_documents_file_path(
        self, cli_runner: CliRunner, start: MagicMock, dry_run: bool, extra: list[str]
    ) -> None:
        """AC17: ``ocr purge`` prints the file path of every planned or purged
        document, in the summary and behind ``--json``."""
        make = _planned if dry_run else _purged
        account = OcrPurgeResult(dry_run=dry_run, outcomes=[make("doc-alpha"), make("doc-bravo")])
        start.side_effect = _async_result(_wire(account))

        result = cli_runner.invoke(main, ["purge", _flag(dry_run), *extra])

        assert result.exit_code == 0
        assert _path("doc-alpha") in result.stdout
        assert _path("doc-bravo") in result.stdout

    def test_json_account_carries_the_file_path_as_a_field(
        self, cli_runner: CliRunner, start: MagicMock
    ) -> None:
        """AC17: behind ``--json`` the file path is a field of the planned and
        purged outcomes."""
        account = OcrPurgeResult(dry_run=False, outcomes=[_purged("doc-alpha")])
        start.side_effect = _async_result(_wire(account))

        result = cli_runner.invoke(main, ["purge", "--yes", "--json"])

        printed = json.loads(result.stdout)
        assert printed["outcomes"][0]["file_path"] == _path("doc-alpha")


class TestAccountNamesNoStoredFileKey:
    @pytest.mark.parametrize("extra", [[], ["--json"]], ids=["summary", "json"])
    def test_printed_account_of_a_shared_file_failure_names_no_stored_file_key(
        self, cli_runner: CliRunner, start: MagicMock, extra: list[str]
    ) -> None:
        """AC17 (as resolved 2026-12-13): no stored-file key appears in any
        outcome, so the account printed for a shared-file refusal names the
        document and its reason but no key — the failed outcome has no field
        to carry one. (Weak by construction: with the field gone, this fails
        only if the outcome model regains a key-bearing field.)"""
        failed = _shared_file("doc-delta")
        account = OcrPurgeResult(dry_run=False, outcomes=[_purged("doc-alpha"), failed])
        start.side_effect = _async_result(_wire(account))

        result = cli_runner.invoke(main, ["purge", "--yes", *extra])

        assert result.exit_code == EXIT_PURGE_INCOMPLETE
        assert "doc-delta" in result.stdout
        assert set(type(failed).model_fields) == {
            "kind",
            "document_id",
            "reason",
            "error_type",
            "error_message",
        }
        for marker in ("images/", "uploads/", "ocr-request-"):
            assert marker not in result.stdout
