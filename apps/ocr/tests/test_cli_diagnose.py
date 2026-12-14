"""``ocr diagnose`` CLI — authored from the acceptance criteria.

Source of truth: ``development-plans/tasks/ocr-diagnose-command.md``, Design
"CLI" and D5 (with D1's "the command exits zero"). The command is driven
through Click's ``CliRunner`` with the one submission helper every ocr command
funnels through (``ocr.cli._start_and_wait``) mocked; the helper hands the CLI
what the workflow engine hands it — the report as decoded JSON.

Assertions are on exit codes, on the report parsed back from what was printed
or written, on enum identity, and — for the one error path — on the errno
symbol and the path only. Never on wording.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from ocr.cli import (
    EXIT_DIAGNOSE_FINDINGS,
    EXIT_INFRASTRUCTURE_ERROR,
    diagnose_exit_code,
    main,
    render_diagnose_report,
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
    render_diagnose_check,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

TAKEN_AT = datetime(2026, 12, 13, 10, 20, 30, tzinfo=UTC)


def _row(n: int) -> OcrDiagnoseRow:
    return OcrDiagnoseRow(
        table=OcrTable.OCR_FILE_CONTENT_BLOBS,
        row_id=f"src-{n}",
        document_id=None,
        s3_key=f"uploads/src-{n}",
    )


def _report(totals: dict[OcrDiagnoseCheck, int] | None = None) -> OcrDiagnoseReport:
    """A report naming all six checks; *totals* gives the checks with findings.

    A check's listed rows are capped at two here, so a total above two is a
    capped check (the true total is still the total).
    """
    totals = totals or {}
    return OcrDiagnoseReport(
        taken_at=TAKEN_AT,
        rows_per_check=DIAGNOSE_ROWS_PER_CHECK,
        checks=[
            OcrDiagnoseCheckResult(
                check=check,
                total=totals.get(check, 0),
                rows=[_row(n) for n in range(min(totals.get(check, 0), 2))],
            )
            for check in OcrDiagnoseCheck
        ],
        not_checked=list(OcrDiagnoseNotChecked),
    )


CLEAN = _report()
ONE_FINDING = _report({OcrDiagnoseCheck.SOURCE_ROW_WITHOUT_DOCUMENT: 1})
#: Two checks with findings; the derived grand total is 137 + 204 = 341.
TWO_CHECKS = _report(
    {
        OcrDiagnoseCheck.STORED_ROW_WITHOUT_TEXT: 137,
        OcrDiagnoseCheck.SHARED_STORED_FILE_KEY: 204,
    }
)


def _wire(report: OcrDiagnoseReport) -> object:
    """The workflow result as the CLI receives it from the engine: decoded JSON."""
    return json.loads(report.model_dump_json())


def _async_result(value: object):
    async def _fn(*_args: object, **_kwargs: object) -> object:
        return value

    return _fn


def _async_raise(error: BaseException):
    async def _fn(*_args: object, **_kwargs: object) -> object:
        raise error

    return _fn


@pytest.fixture
def cli_runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def start() -> Iterator[MagicMock]:
    """The mocked submission helper; returns a clean report by default."""
    with patch("ocr.cli._start_and_wait") as mock_start:
        mock_start.side_effect = _async_result(_wire(CLEAN))
        yield mock_start


@pytest.fixture
def in_tmp_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run with the caller's working directory set to a fresh temp directory."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


class TestExitCodes:
    @pytest.mark.parametrize("extra", [[], ["--json"]], ids=["summary", "json"])
    def test_exit_zero_with_no_finding(
        self, cli_runner: CliRunner, start: MagicMock, extra: list[str]
    ) -> None:
        """D1 / D5: with no finding the command exits zero."""
        result = cli_runner.invoke(main, ["diagnose", *extra])

        start.assert_called_once()
        assert result.exit_code == 0
        assert diagnose_exit_code(CLEAN) == 0

    @pytest.mark.parametrize("report", [ONE_FINDING, TWO_CHECKS], ids=["one", "two-checks"])
    @pytest.mark.parametrize("extra", [[], ["--json"]], ids=["summary", "json"])
    def test_exit_findings_code_with_any_finding(
        self, cli_runner: CliRunner, start: MagicMock, report: OcrDiagnoseReport, extra: list[str]
    ) -> None:
        """D5: with any finding — a single row under one check is enough — the
        command exits with the findings code, which is non-zero and distinct
        from the infrastructure code."""
        start.side_effect = _async_result(_wire(report))

        result = cli_runner.invoke(main, ["diagnose", *extra])

        assert result.exit_code == EXIT_DIAGNOSE_FINDINGS
        assert diagnose_exit_code(report) == EXIT_DIAGNOSE_FINDINGS
        assert EXIT_DIAGNOSE_FINDINGS not in (0, EXIT_INFRASTRUCTURE_ERROR)

    @pytest.mark.parametrize("extra", [[], ["--json"], ["--output", "report.json"]])
    def test_exit_infrastructure_code_when_the_workflow_cannot_start(
        self,
        cli_runner: CliRunner,
        start: MagicMock,
        in_tmp_cwd: Path,
        extra: list[str],
    ) -> None:
        """D5: when the workflow cannot start, the command exits with the
        infrastructure code — and writes no report file."""
        start.side_effect = _async_raise(RuntimeError("no server"))

        result = cli_runner.invoke(main, ["diagnose", *extra])

        assert result.exit_code == EXIT_INFRASTRUCTURE_ERROR
        assert not (in_tmp_cwd / "report.json").exists()

    def test_the_command_starts_the_diagnose_workflow(
        self, cli_runner: CliRunner, start: MagicMock
    ) -> None:
        """Design "Routing": ``ocr diagnose`` starts the diagnose workflow
        (application access is through Temporal)."""
        cli_runner.invoke(main, ["diagnose"])

        call_args, _call_kwargs = start.call_args
        assert call_args[0] == "OcrDiagnoseWorkflow"
        assert isinstance(call_args[1], OcrDiagnoseInput)


class TestJsonOutput:
    @pytest.mark.parametrize(
        "report", [CLEAN, ONE_FINDING, TWO_CHECKS], ids=["clean", "one", "two"]
    )
    def test_json_prints_the_report(
        self, cli_runner: CliRunner, start: MagicMock, report: OcrDiagnoseReport
    ) -> None:
        """D5: ``--json`` prints the report — what is printed parses back to
        the report the workflow returned, every check, total, row, the
        snapshot time and the not-checked list."""
        start.side_effect = _async_result(_wire(report))

        result = cli_runner.invoke(main, ["diagnose", "--json"])

        assert OcrDiagnoseReport.model_validate_json(result.stdout) == report


class TestOutputFile:
    @pytest.mark.parametrize("report", [CLEAN, TWO_CHECKS], ids=["clean", "findings"])
    def test_output_writes_the_same_report_json_prints(
        self,
        cli_runner: CliRunner,
        start: MagicMock,
        in_tmp_cwd: Path,
        report: OcrDiagnoseReport,
    ) -> None:
        """D5: ``--output`` writes the same report to the named file — its
        parsed content equals the parsed ``--json`` output and the report the
        workflow returned — and the exit code is unchanged by it."""
        start.side_effect = _async_result(_wire(report))

        result = cli_runner.invoke(main, ["diagnose", "--json", "--output", "report.json"])

        written = (in_tmp_cwd / "report.json").read_text(encoding="utf-8")
        assert json.loads(written) == json.loads(result.stdout)
        assert OcrDiagnoseReport.model_validate_json(written) == report
        assert result.exit_code == diagnose_exit_code(report)

    def test_output_without_json_still_writes_the_full_report(
        self, cli_runner: CliRunner, start: MagicMock, in_tmp_cwd: Path
    ) -> None:
        """D5 / Design: ``--output`` *also* writes the report — with the human
        summary on screen, the file still holds the full report."""
        start.side_effect = _async_result(_wire(TWO_CHECKS))

        result = cli_runner.invoke(main, ["diagnose", "--output", "report.json"])

        written = (in_tmp_cwd / "report.json").read_text(encoding="utf-8")
        assert OcrDiagnoseReport.model_validate_json(written) == TWO_CHECKS
        assert result.exit_code == EXIT_DIAGNOSE_FINDINGS

    def test_a_relative_output_path_is_resolved_against_the_callers_directory(
        self, cli_runner: CliRunner, start: MagicMock, in_tmp_cwd: Path
    ) -> None:
        """Design "CLI": the ``--output`` path is made absolute client-side — a
        relative path lands under the caller's working directory."""
        (in_tmp_cwd / "reports").mkdir()

        result = cli_runner.invoke(main, ["diagnose", "--output", "reports/today.json"])

        assert result.exit_code == 0
        target = in_tmp_cwd / "reports" / "today.json"
        assert OcrDiagnoseReport.model_validate_json(target.read_text(encoding="utf-8")) == CLEAN
        assert [p.name for p in in_tmp_cwd.iterdir()] == ["reports"]

    def test_an_absolute_output_path_is_used_as_given(
        self, cli_runner: CliRunner, start: MagicMock, in_tmp_cwd: Path, tmp_path_factory: object
    ) -> None:
        """D5: an absolute ``--output`` path names the file directly, wherever
        the caller's working directory is."""
        elsewhere = tmp_path_factory.mktemp("elsewhere") / "report.json"  # type: ignore[attr-defined]

        result = cli_runner.invoke(main, ["diagnose", "--output", str(elsewhere)])

        assert result.exit_code == 0
        assert OcrDiagnoseReport.model_validate_json(elsewhere.read_text(encoding="utf-8")) == CLEAN
        assert list(in_tmp_cwd.iterdir()) == []

    @pytest.mark.parametrize("report", [CLEAN, ONE_FINDING], ids=["clean", "findings"])
    def test_an_unwritable_output_path_exits_infrastructure_code_and_names_the_cause(
        self,
        cli_runner: CliRunner,
        start: MagicMock,
        in_tmp_cwd: Path,
        report: OcrDiagnoseReport,
    ) -> None:
        """D5 (as briefed; ADR-0028): when the ``--output`` file cannot be
        written — here a path under a directory that does not exist — the
        command exits with the infrastructure code, with or without findings,
        and the error names the OS cause by its errno symbol and the path."""
        start.side_effect = _async_result(_wire(report))

        result = cli_runner.invoke(main, ["diagnose", "--output", "no-such-dir/report.json"])

        assert result.exit_code == EXIT_INFRASTRUCTURE_ERROR
        assert "ENOENT" in result.output
        assert str(in_tmp_cwd / "no-such-dir" / "report.json") in result.output.replace("\n", "")
        assert not (in_tmp_cwd / "no-such-dir").exists()


class TestHumanSummary:
    def test_summary_names_every_check_with_findings_and_the_derived_total(self) -> None:
        """Design "CLI": the human summary names every check that has findings
        (by the checks' one prose renderer) and none that has not, and shows
        the total number of findings derived from the per-check totals."""
        text = "\n".join(render_diagnose_report(TWO_CHECKS))

        with_findings = {
            OcrDiagnoseCheck.STORED_ROW_WITHOUT_TEXT,
            OcrDiagnoseCheck.SHARED_STORED_FILE_KEY,
        }
        for check in OcrDiagnoseCheck:
            assert (render_diagnose_check(check) in text) is (check in with_findings), check
        assert "137" in text
        assert "204" in text
        assert "341" in text

    def test_the_command_prints_that_summary_by_default(
        self, cli_runner: CliRunner, start: MagicMock
    ) -> None:
        """Design "CLI": human summary by default — the command's output
        carries each line of the summary, and is not the JSON report."""
        start.side_effect = _async_result(_wire(TWO_CHECKS))

        result = cli_runner.invoke(main, ["diagnose"])

        for line in render_diagnose_report(TWO_CHECKS):
            assert line in result.stdout
        with pytest.raises(json.JSONDecodeError):
            json.loads(result.stdout)

    def test_summary_of_a_clean_report_shows_zero_findings(self) -> None:
        """D1: the summary of a clean report names no check as having findings."""
        text = "\n".join(render_diagnose_report(CLEAN))

        for check in OcrDiagnoseCheck:
            assert render_diagnose_check(check) not in text
