"""Log rotation for the launchd and dev-lane worker logs.

Written from the acceptance criteria of
``development-plans/tasks/launchd-worker-log-rotation.md`` (R1 to R9, R11, R12),
by a different agent than the author of the scripts. Every test drives the
shipped scripts as real processes:

- ``deploy/launchd/rotate-log.zsh`` (the writer) — R1 to R6 and R12;
- ``deploy/launchd/run-worker.sh`` (the launcher) — R7, R8, R9;
- the root ``Makefile``'s ``dev-worker`` recipe, read through ``make -n`` and
  never run — R11.

The expected rollover layout comes from ``expected_generations``, a model of the
task file's Design paragraph ("before writing a line that would take the file
past ``<max-bytes>``, it rolls over"), not from the writer's code.

The worker is substituted, never started: a stand-in script named ``uv`` (see
``FAKE_UV``) is put where the launcher's own ``PATH`` finds it, and records what
the launcher handed it. The launcher tests need a host where a process can run
``lsof`` on itself and where bash can stat ``/dev/fd/N``; in a sandbox that
forbids either, the launcher falls back to "rotation off" and those tests FAIL
(they assert that rotation engaged) — they never pass vacuously and never skip.
"""

import contextlib
import os
import random
import re
import resource
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sax_platform.logging import DEFAULT_BACKUP_COUNT, DEFAULT_MAX_BYTES

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHD_DIR = REPO_ROOT / "deploy" / "launchd"
WRITER = LAUNCHD_DIR / "rotate-log.zsh"
LAUNCHER = LAUNCHD_DIR / "run-worker.sh"

SYSTEM_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"
PROCESS_TIMEOUT = 60.0
WAIT_TIMEOUT = 20.0

# Lines chosen to break a writer that decodes, re-encodes, or lets its shell
# interpret data: a NUL, invalid UTF-8, the 0x83..0xa0 range zsh uses for its
# internal "meta" encoding, option-like and format-like text, an empty line, a
# carriage return, and a final line with no newline.
NASTY_LINES: tuple[bytes, ...] = (
    b"plain ascii",
    b"nul\x00inside",
    b"\xff\xfe\xc3\x28 not valid utf-8 \xe2\x82",
    b"\x83\x84\x9b\xa0 shell meta range",
    b"-n --tee \\n \\x41 %s %d $HOME `id` * ?",
    b"",
    b"carriage\rreturn\r",
    b"last line without newline",
)
NASTY = b"\n".join(NASTY_LINES)


# --- model of the requirement -------------------------------------------------


def split_lines(data: bytes) -> tuple[bytes, ...]:
    """Split on line feed only, keeping it; a final unterminated line is a line."""
    parts = data.split(b"\n")
    lines = [part + b"\n" for part in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return tuple(lines)


def expected_generations(
    initial: bytes, data: bytes, max_bytes: int, backup_count: int
) -> dict[int, bytes]:
    """The files the Design requires: ``{0: log, 1: log.1, ...}``.

    A line that would take a non-empty log past ``max_bytes`` closes the log
    first; only the newest ``backup_count`` closed logs survive.
    """
    closed: list[bytes] = []
    current = initial
    for line in split_lines(data):
        if current and len(current) + len(line) > max_bytes:
            closed.append(current)
            current = b""
        current += line
    kept = closed[max(0, len(closed) - backup_count) :]
    generations = {0: current}
    for age, content in enumerate(reversed(kept), start=1):
        generations[age] = content
    return generations


def read_generations(log: Path) -> dict[int, bytes]:
    """What is on disk: ``{0: log, N: log.N}``; any other sibling is an error."""
    found: dict[int, bytes] = {}
    for entry in log.parent.iterdir():
        if entry.name == log.name:
            found[0] = entry.read_bytes()
        elif entry.name.startswith(log.name + "."):
            suffix = entry.name[len(log.name) + 1 :]
            assert suffix.isdigit(), f"unexpected file beside the log: {entry.name}"
            found[int(suffix)] = entry.read_bytes()
    found.setdefault(0, b"")
    return found


def oldest_to_newest(generations: Mapping[int, bytes]) -> bytes:
    return b"".join(generations[age] for age in sorted(generations, reverse=True))


# --- driving the writer -------------------------------------------------------


def clean_env(home: Path, **extra: str) -> dict[str, str]:
    """A hermetic environment; a UTF-8 locale so a decoding writer would show."""
    return {
        "PATH": SYSTEM_PATH,
        "HOME": str(home),
        "LANG": "en_US.UTF-8",
        "LC_ALL": "en_US.UTF-8",
        **extra,
    }


def run_writer(
    log: Path,
    max_bytes: int,
    backup_count: int,
    data: bytes,
    *,
    tee: bool,
    preexec_fn: Callable[[], None] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    args = [str(WRITER), *(["--tee"] if tee else []), str(log), str(max_bytes), str(backup_count)]
    return subprocess.run(
        args,
        input=data,
        capture_output=True,
        timeout=PROCESS_TIMEOUT,
        env=clean_env(log.parent),
        preexec_fn=preexec_fn,
        check=False,
    )


def assert_copy(result: subprocess.CompletedProcess[bytes], data: bytes, *, tee: bool) -> None:
    """R12: with ``--tee`` stdout is the input, byte for byte; without, nothing."""
    assert result.stdout == (data if tee else b"")


BOTH_MODES = pytest.mark.parametrize("tee", [False, True], ids=["plain", "tee"])


@pytest.fixture
def log(tmp_path: Path) -> Path:
    directory = tmp_path / "logs"
    directory.mkdir()
    return directory / "worker.log"


# --- R1: below the limit ------------------------------------------------------


@BOTH_MODES
def test_r1_input_below_limit_is_appended_unchanged_without_backup(log: Path, tee: bool) -> None:
    result = run_writer(log, 4096, 5, NASTY, tee=tee)

    assert result.returncode == 0
    assert result.stderr == b""
    assert read_generations(log) == {0: NASTY}
    assert_copy(result, NASTY, tee=tee)


@BOTH_MODES
def test_r1_input_is_appended_after_existing_content(log: Path, tee: bool) -> None:
    existing = b"earlier run\n\x00\xff kept\n"
    log.write_bytes(existing)

    result = run_writer(log, 4096, 5, NASTY, tee=tee)

    assert result.returncode == 0
    assert read_generations(log) == {0: existing + NASTY}
    assert_copy(result, NASTY, tee=tee)


@BOTH_MODES
def test_r1_log_filled_exactly_to_the_limit_does_not_roll(log: Path, tee: bool) -> None:
    data = b"12345678\n" + b"abcdefg\n"  # 17 bytes: reaches the limit, not past it

    result = run_writer(log, len(data), 5, data, tee=tee)

    assert result.returncode == 0
    assert read_generations(log) == {0: data}
    assert_copy(result, data, tee=tee)


# --- R2: rollover keeps every byte --------------------------------------------


@BOTH_MODES
def test_r2_rolls_before_the_line_that_would_pass_the_limit(log: Path, tee: bool) -> None:
    first, second, third = b"a" * 9 + b"\n", b"b" * 9 + b"\n", b"c" * 9 + b"\n"
    data = first + second + third

    result = run_writer(log, 25, 5, data, tee=tee)

    assert result.returncode == 0
    assert result.stderr == b""
    # 20 bytes fit in 25; the third line would make 30, so the log rolls first.
    assert read_generations(log) == {1: first + second, 0: third}
    assert_copy(result, data, tee=tee)


@BOTH_MODES
def test_r2_binary_input_survives_rollover_byte_for_byte(log: Path, tee: bool) -> None:
    max_bytes = 40
    assert not NASTY.endswith(b"\n")
    assert b"\x00" in NASTY

    result = run_writer(log, max_bytes, 50, NASTY, tee=tee)

    assert result.returncode == 0
    assert result.stderr == b""
    on_disk = read_generations(log)
    assert len(on_disk) > 2, "the input must have forced more than one rollover"
    assert oldest_to_newest(on_disk) == NASTY
    assert on_disk == expected_generations(b"", NASTY, max_bytes, 50)
    assert_copy(result, NASTY, tee=tee)


@BOTH_MODES
def test_r2_large_random_input_survives_rollover_byte_for_byte(log: Path, tee: bool) -> None:
    # Larger than a pipe buffer and than any plausible read size, so lines are
    # split across the writer's reads.
    data = random.Random(20261214).randbytes(300_000)
    max_bytes, backup_count = 4096, 400

    result = run_writer(log, max_bytes, backup_count, data, tee=tee)

    assert result.returncode == 0
    assert result.stderr == b""
    on_disk = read_generations(log)
    assert oldest_to_newest(on_disk) == data
    assert on_disk == expected_generations(b"", data, max_bytes, backup_count)
    assert_copy(result, data, tee=tee)


@BOTH_MODES
def test_r2_line_delivered_in_pieces_is_written_whole_and_once(log: Path, tee: bool) -> None:
    pieces = (b"first line\nsecond li", b"ne, finished late", b"r\nthird \xff\x00", b" tail")
    data = b"".join(pieces)
    args = [str(WRITER), *(["--tee"] if tee else []), str(log), "30", "9"]
    proc = subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=clean_env(log.parent),
    )
    try:
        assert proc.stdin is not None
        for piece in pieces:
            proc.stdin.write(piece)
            proc.stdin.flush()
            time.sleep(0.2)
        stdout, stderr = proc.communicate(timeout=PROCESS_TIMEOUT)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    assert proc.returncode == 0
    assert stderr == b""
    on_disk = read_generations(log)
    assert oldest_to_newest(on_disk) == data
    assert on_disk == expected_generations(b"", data, 30, 9)
    assert stdout == (data if tee else b"")


_HOSTILE_BYTES = (0x00, 0x0D, 0x20, 0x25, 0x2D, 0x5C, 0x80, 0x83, 0x84, 0x9B, 0xA0, 0xC3, 0xFF)
_line = st.lists(
    st.sampled_from(_HOSTILE_BYTES) | st.integers(0, 255).filter(lambda b: b != 0x0A),
    max_size=40,
).map(bytes)
_payload = st.builds(
    lambda lines, newline_at_end: b"\n".join(lines) + (b"\n" if newline_at_end else b""),
    st.lists(_line, max_size=12),
    st.booleans(),
)


@BOTH_MODES
@settings(
    max_examples=30,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    initial=st.binary(max_size=80),
    data=_payload,
    max_bytes=st.integers(1, 64),
    backup_count=st.integers(0, 3),
)
def test_r2_r3_r4_r5_any_input_matches_the_required_layout(
    tmp_path: Path, tee: bool, initial: bytes, data: bytes, max_bytes: int, backup_count: int
) -> None:
    """Property over R2 to R5 (and R12 under ``--tee``).

    For any existing log, any byte input, any limit and any backup count, the
    files on disk are exactly the ones the Design describes: nothing lost,
    duplicated or reordered, at most ``backup_count`` backups, oldest dropped.
    """
    case_log = Path(tempfile.mkdtemp(dir=tmp_path)) / "worker.log"
    if initial:
        case_log.write_bytes(initial)

    result = run_writer(case_log, max_bytes, backup_count, data, tee=tee)

    assert result.returncode == 0
    assert result.stderr == b""
    on_disk = read_generations(case_log)
    assert on_disk == expected_generations(initial, data, max_bytes, backup_count)
    assert all(age <= backup_count for age in on_disk)
    assert (initial + data).endswith(oldest_to_newest(on_disk))
    assert_copy(result, data, tee=tee)


# --- R3: the backup count is a ceiling; the oldest goes -----------------------


@BOTH_MODES
@pytest.mark.parametrize("backup_count", [0, 1, 2, 5])
def test_r3_never_more_than_backup_count_backups_and_oldest_is_dropped(
    log: Path, tee: bool, backup_count: int
) -> None:
    lines = [f"line-{n:02d}".encode() + b"\xff" * 12 + b"\n" for n in range(12)]
    data = b"".join(lines)
    max_bytes = len(lines[0])  # every line fills a log, so every line rolls

    result = run_writer(log, max_bytes, backup_count, data, tee=tee)

    assert result.returncode == 0
    assert result.stderr == b""
    on_disk = read_generations(log)
    assert sorted(on_disk) == list(range(backup_count + 1))
    # Newest first: the log holds the last line, log.N the Nth line before it.
    assert [on_disk[age] for age in sorted(on_disk)] == lines[::-1][: backup_count + 1]
    assert_copy(result, data, tee=tee)


def test_r3_backups_left_by_an_earlier_run_are_shifted_not_overwritten(log: Path) -> None:
    log.write_bytes(b"live\n")
    log.with_name(log.name + ".1").write_bytes(b"backup one\n")
    log.with_name(log.name + ".2").write_bytes(b"backup two\n")

    result = run_writer(log, 6, 2, b"fresh\n", tee=False)

    assert result.returncode == 0
    assert result.stderr == b""
    # "backup two" was the oldest: it is the content that is dropped.
    assert read_generations(log) == {0: b"fresh\n", 1: b"live\n", 2: b"backup one\n"}


# --- R4: an oversized existing log --------------------------------------------


@BOTH_MODES
def test_r4_existing_oversized_log_rolls_at_the_first_write(log: Path, tee: bool) -> None:
    oversized = b"old \x00\xff content\n" * 20
    log.write_bytes(oversized)
    data = b"new\n"

    result = run_writer(log, 50, 5, data, tee=tee)

    assert result.returncode == 0
    assert result.stderr == b""
    assert read_generations(log) == {1: oversized, 0: data}
    assert_copy(result, data, tee=tee)


# --- R5: a line longer than the limit -----------------------------------------


@BOTH_MODES
def test_r5_overlong_line_is_written_whole_to_an_empty_log(log: Path, tee: bool) -> None:
    data = b"\xfe" * 500 + b"\n"

    result = run_writer(log, 50, 5, data, tee=tee)

    assert result.returncode == 0
    assert result.stderr == b""
    assert read_generations(log) == {0: data}
    assert_copy(result, data, tee=tee)


@BOTH_MODES
def test_r5_overlong_line_between_short_lines_is_written_whole(log: Path, tee: bool) -> None:
    before, overlong, after = b"short\n", b"x\x00" * 300 + b"\n", b"after\n"
    data = before + overlong + after

    result = run_writer(log, 50, 5, data, tee=tee)

    assert result.returncode == 0
    assert result.stderr == b""
    assert read_generations(log) == {2: before, 1: overlong, 0: after}
    assert_copy(result, data, tee=tee)


@BOTH_MODES
def test_r5_overlong_final_line_without_newline_is_written_whole(log: Path, tee: bool) -> None:
    data = b"short\n" + b"\x80" * 700

    result = run_writer(log, 64, 5, data, tee=tee)

    assert result.returncode == 0
    assert read_generations(log) == {1: b"short\n", 0: b"\x80" * 700}
    assert_copy(result, data, tee=tee)


# --- R6: a log that cannot be opened or written -------------------------------


def _unwritable_parent_is_a_file(tmp_path: Path) -> Path:
    blocker = tmp_path / "not-a-directory"
    blocker.write_bytes(b"")
    return blocker / "worker.log"


def _unwritable_log_is_a_directory(tmp_path: Path) -> Path:
    target = tmp_path / "worker.log"
    target.mkdir()
    return target


def _unwritable_parent_is_missing(tmp_path: Path) -> Path:
    return tmp_path / "no-such-directory" / "worker.log"


def _unwritable_parent_is_read_only(tmp_path: Path) -> Path:
    directory = tmp_path / "read-only"
    directory.mkdir()
    directory.chmod(0o555)
    return directory / "worker.log"


OPEN_FAILURES = pytest.mark.parametrize(
    ("make_log", "symbol"),
    [
        (_unwritable_parent_is_a_file, "ENOTDIR"),
        (_unwritable_log_is_a_directory, "EISDIR"),
        (_unwritable_parent_is_missing, "ENOENT"),
        (_unwritable_parent_is_read_only, "EACCES"),
    ],
    ids=["parent-is-a-file", "log-is-a-directory", "parent-missing", "parent-read-only"],
)


@pytest.fixture
def writable_again(tmp_path: Path) -> Iterator[None]:
    """Restore write permission so pytest can remove the temp directory."""
    yield
    for directory in tmp_path.rglob("*"):
        if directory.is_dir() and not directory.is_symlink():
            directory.chmod(0o755)


def assert_names_failure(stderr: bytes, *, operation: str, path: Path, symbol: str) -> None:
    """The report carries the operation word, the path and the errno symbol, once."""
    text = stderr.decode("utf-8", errors="replace")
    assert re.search(rf"\b{operation}\b", text), text
    assert str(path) in text, text
    assert re.search(rf"\b{symbol}\b", text), text
    reports = [line for line in text.splitlines() if re.search(rf"\b{symbol}\b", line)]
    assert len(reports) == 1, text


def run_writer_from_file(
    log: Path, source: Path, *, tee: bool, preexec_fn: Callable[[], None] | None = None
) -> tuple[subprocess.CompletedProcess[bytes], int]:
    """Run the writer with stdin on a regular file; also return the read offset.

    The child shares the open file description, so the offset after it exits is
    the number of bytes it actually consumed from stdin.
    """
    args = [str(WRITER), *(["--tee"] if tee else []), str(log), "1000", "3"]
    fd = os.open(source, os.O_RDONLY)
    try:
        result = subprocess.run(
            args,
            stdin=fd,
            capture_output=True,
            timeout=PROCESS_TIMEOUT,
            env=clean_env(source.parent),
            preexec_fn=preexec_fn,
            check=False,
        )
        consumed = os.lseek(fd, 0, os.SEEK_CUR)
    finally:
        os.close(fd)
    return result, consumed


@OPEN_FAILURES
@BOTH_MODES
@pytest.mark.usefixtures("writable_again")
def test_r6_unopenable_log_reads_all_stdin_exits_zero_and_names_the_failure(
    tmp_path: Path, make_log: Callable[[Path], Path], symbol: str, tee: bool
) -> None:
    target = make_log(tmp_path)
    # Many lines, far more bytes than a pipe holds: a writer that stopped
    # reading would leave the offset short.
    data = b"".join(b"line %06d \xff\x00 padding padding padding\n" % n for n in range(8000))
    source = tmp_path / "stdin.bin"
    source.write_bytes(data)

    result, consumed = run_writer_from_file(target, source, tee=tee)

    assert result.returncode == 0
    assert consumed == len(data)
    assert_names_failure(result.stderr, operation="open", path=target, symbol=symbol)
    assert_copy(result, data, tee=tee)


@OPEN_FAILURES
@pytest.mark.usefixtures("writable_again")
def test_r6_unopenable_log_drains_a_pipe_without_blocking(
    tmp_path: Path, make_log: Callable[[Path], Path], symbol: str
) -> None:
    target = make_log(tmp_path)
    data = b"x" * 99 + b"\n"

    # 400 KB through a pipe: the call returns only if the writer keeps reading.
    result = run_writer(target, 1000, 3, data * 4000, tee=False)

    assert result.returncode == 0
    assert_names_failure(result.stderr, operation="open", path=target, symbol=symbol)


def _file_size_limit_of(limit: int) -> Callable[[], None]:
    def apply() -> None:
        # Past the limit the kernel raises SIGXFSZ, then fails the write with
        # EFBIG once the signal is ignored. Ignored dispositions survive exec.
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, hard))

    return apply


@BOTH_MODES
def test_r6_unwritable_log_reads_all_stdin_exits_zero_and_names_the_failure(
    tmp_path: Path, log: Path, tee: bool
) -> None:
    data = b"".join(b"line %06d \xff\x00 padding padding padding\n" % n for n in range(8000))
    source = tmp_path / "stdin.bin"
    source.write_bytes(data)
    size_limit = 2048  # writes fail once the log reaches about 2 KB; no rollover is due

    args = [str(WRITER), *(["--tee"] if tee else []), str(log), str(10**9), "3"]
    fd = os.open(source, os.O_RDONLY)
    try:
        result = subprocess.run(
            args,
            stdin=fd,
            capture_output=True,
            timeout=PROCESS_TIMEOUT,
            env=clean_env(tmp_path),
            preexec_fn=_file_size_limit_of(size_limit),
            check=False,
        )
        consumed = os.lseek(fd, 0, os.SEEK_CUR)
    finally:
        os.close(fd)

    assert result.returncode == 0
    assert consumed == len(data)
    assert_names_failure(result.stderr, operation="write", path=log, symbol="EFBIG")
    # Nothing is asserted about the log's content here: the criterion is silent
    # on it, and macOS lets some bytes through after the limit is reached.
    assert_copy(result, data, tee=tee)


@pytest.mark.usefixtures("writable_again")
def test_r6_failed_rollover_reads_all_stdin_exits_zero_and_names_the_failure(
    tmp_path: Path,
) -> None:
    """Design, "it never loses the worker": a rename that fails is reported too."""
    directory = tmp_path / "read-only"
    directory.mkdir()
    target = directory / "worker.log"
    target.write_bytes(b"already over the limit\n" * 100)
    directory.chmod(0o555)  # the log stays writable; it cannot be renamed
    data = b"".join(b"line %06d\n" % n for n in range(800))
    source = tmp_path / "stdin.bin"
    source.write_bytes(data)

    result, consumed = run_writer_from_file(target, source, tee=False)

    assert result.returncode == 0
    assert consumed == len(data)
    assert_names_failure(result.stderr, operation="rename", path=target, symbol="EACCES")


# --- R9: one plan, stated twice, pinned equal ---------------------------------


def launcher_constant(name: str) -> int:
    """The launcher's one statement of ``name`` (an assignment starting a line)."""
    values = re.findall(rf"(?m)^{name}=(\d+)\b", LAUNCHER.read_text(encoding="utf-8"))
    assert len(values) == 1, f"{name} must be stated exactly once in {LAUNCHER}: {values}"
    return int(values[0])


def test_r9_launcher_size_equals_the_python_constant() -> None:
    assert launcher_constant("LOG_MAX_BYTES") == DEFAULT_MAX_BYTES


def test_r9_launcher_count_equals_the_python_constant() -> None:
    assert launcher_constant("LOG_BACKUP_COUNT") == DEFAULT_BACKUP_COUNT


# --- the substitute worker ----------------------------------------------------

# Stands in for `uv`: the launcher's last act is `exec uv run ... worker`, so
# this script IS the worker process from the launcher's point of view. It
# records its argv, what kind of file its stdout and stderr are, and its pid,
# prints one line per stream, and waits for SIGTERM. It ends by itself after
# about 60 s, so an aborted test run cannot leave it behind for long.
FAKE_UV = r"""#!/bin/bash
dir="$FAKE_WORKER_DIR"
printf '%s\n' "$@" > "$dir/argv"
printf '%s\n' "${FORGE_WORKER_IDENTITY:-}" > "$dir/identity"
# No command substitution here: inside one, fd 1 is the substitution's own pipe.
kind() {
  if [ -p "/dev/fd/$1" ]; then kind=pipe
  elif [ -f "/dev/fd/$1" ]; then kind=file
  else kind=other
  fi
}
kind 1; out_kind=$kind
kind 2; err_kind=$kind
echo "$out_kind $err_kind" > "$dir/fds"
case "${FAKE_WORKER_MODE:-wait}" in
  flood)
    yes "$FAKE_WORKER_FLOOD_LINE" | head -n "$FAKE_WORKER_FLOOD_COUNT"
    echo "fake-worker stderr after flood" >&2
    exit 0
    ;;
  exit)
    echo "fake-worker stdout pid=$$"
    echo "fake-worker stderr pid=$$" >&2
    exit 0
    ;;
esac
trap 'echo "fake-worker stdout after TERM"; echo term > "$dir/got-term"; exit 0' TERM
echo "fake-worker stdout pid=$$"
echo "fake-worker stderr pid=$$" >&2
echo $$ > "$dir/pid.tmp" && mv "$dir/pid.tmp" "$dir/pid"
i=0
while [ "$i" -lt 600 ]; do sleep 0.1; i=$((i + 1)); done
exit 3
"""


@dataclass(frozen=True, slots=True, kw_only=True)
class Rig:
    """Everything a launcher run needs, all under one temp directory."""

    env: Mapping[str, str]
    probe: Path  # where the substitute worker records what it saw
    scratch: Path

    def with_env(self, **extra: str) -> Mapping[str, str]:
        return {**self.env, **extra}


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    # The launcher prepends /opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin to
    # PATH. With HOME pointed at a temp directory the substitute at
    # $HOME/.local/bin/uv is what `uv` resolves to — unless a real uv sits in
    # one of the two directories ahead of it, in which case the launcher would
    # start a real worker. Refuse loudly instead.
    for directory in ("/opt/homebrew/bin", "/usr/local/bin"):
        if (Path(directory) / "uv").exists():
            pytest.fail(
                f"{directory}/uv is ahead of the substitute worker on the launcher's PATH; "
                "these tests would start a real worker, so they refuse to run"
            )
    home = tmp_path / "home"
    fake_uv = home / ".local" / "bin" / "uv"
    fake_uv.parent.mkdir(parents=True)
    fake_uv.write_text(FAKE_UV, encoding="utf-8")
    fake_uv.chmod(0o755)
    profile = tmp_path / "cfg" / "forge" / "envs" / "test.env"
    profile.parent.mkdir(parents=True)
    profile.write_text("FORGE_ENV_TAG=test\n", encoding="utf-8")
    profile.chmod(0o600)
    probe = tmp_path / "probe"
    probe.mkdir()
    env = {
        "PATH": SYSTEM_PATH,
        "HOME": str(home),
        "FORGE_ENV": "test",
        "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
        "FAKE_WORKER_DIR": str(probe),
    }
    return Rig(env=env, probe=probe, scratch=tmp_path)


def wait_for(condition: Callable[[], bool], what: str, context: Callable[[], str]) -> None:
    deadline = time.monotonic() + WAIT_TIMEOUT
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.05)
    pytest.fail(f"timed out after {WAIT_TIMEOUT}s waiting for {what}\n{context()}")


def processes_mentioning(*needles: str) -> list[int]:
    """Pids whose command line contains every needle (fails if ps cannot run)."""
    listing = subprocess.run(
        ["/bin/ps", "-axo", "pid=,command="],
        capture_output=True,
        text=True,
        timeout=PROCESS_TIMEOUT,
        check=True,
    ).stdout
    pids: list[int] = []
    for line in listing.splitlines():
        pid, _, command = line.strip().partition(" ")
        if all(needle in command for needle in needles):
            pids.append(int(pid))
    return pids


@contextlib.contextmanager
def launched(
    launcher: Path,
    args: Sequence[str],
    env: Mapping[str, str],
    log: Path | None,
    scratch: Path,
) -> Iterator[subprocess.Popen[bytes]]:
    """Start the launcher; whatever happens, leave no process behind.

    With ``log``, stdout and stderr are one open regular file — what launchd
    hands a worker. Without, both go to one pipe.
    """
    if log is not None:
        with log.open("ab") as sink:
            proc = subprocess.Popen(
                [str(launcher), *args],
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=sink,
                env=dict(env),
            )
    else:
        proc = subprocess.Popen(
            [str(launcher), *args],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=dict(env),
        )
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=10)
        # The writer runs in its own process group and ignores TERM; it ends at
        # end of input. If one is still alive for this test's directory, kill it.
        with contextlib.suppress(subprocess.SubprocessError, OSError):
            for pid in processes_mentioning("rotate-log.zsh", str(scratch)):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)


def text_of(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace") if path.exists() else "<absent>"


def lines_of(path: Path) -> list[str]:
    return text_of(path).splitlines()


# --- R7: through the launcher -------------------------------------------------


def test_r7_launcher_execs_the_worker_term_reaches_it_and_both_streams_are_rotated(
    rig: Rig,
) -> None:
    log = rig.scratch / "agent.log"
    pid_file = rig.probe / "pid"

    def context() -> str:
        return f"--- log ---\n{text_of(log)}"

    with launched(LAUNCHER, ["forge", "prod-test-agent"], rig.env, log, rig.scratch) as proc:
        wait_for(pid_file.exists, "the substitute worker to start", context)

        # The worker is the process that was started: exec, not a child.
        worker_pid = int(pid_file.read_text())
        assert worker_pid == proc.pid
        assert (rig.probe / "argv").read_text().split() == ["run", "forge", "worker"]
        assert (rig.probe / "identity").read_text().strip() == "prod-test-agent"

        # Rotation engaged: the worker writes to a pipe, not to the file. (In a
        # sandbox that forces the launcher's fallback this is where it fails.)
        assert (rig.probe / "fds").read_text().split() == ["pipe", "pipe"], context()
        assert not any("log rotation off" in line for line in lines_of(log)), context()

        out_line = f"fake-worker stdout pid={worker_pid}"
        err_line = f"fake-worker stderr pid={worker_pid}"
        wait_for(
            lambda: out_line in lines_of(log) and err_line in lines_of(log),
            "both worker streams to arrive in the log",
            context,
        )

        # A SIGTERM to the launcher's pid is handled by the worker's own trap.
        os.kill(proc.pid, signal.SIGTERM)
        assert proc.wait(timeout=WAIT_TIMEOUT) == 0
        assert (rig.probe / "got-term").read_text().strip() == "term"

        # Output written while exiting still lands, and the writer then ends.
        wait_for(
            lambda: "fake-worker stdout after TERM" in lines_of(log),
            "the worker's last line to arrive in the log",
            context,
        )
        wait_for(
            lambda: not processes_mentioning("rotate-log.zsh", str(rig.scratch)),
            "the writer to exit at end of input",
            context,
        )

    lines = lines_of(log)
    for expected in (out_line, err_line, "fake-worker stdout after TERM"):
        assert lines.count(expected) == 1, context()
    assert any(line.startswith("run-worker.sh: rotating ") for line in lines), context()
    assert read_generations(log).keys() == {0}


@pytest.mark.parametrize(
    ("worker", "argv"),
    [
        ("forge", ["run", "forge", "worker"]),
        ("pbook", ["run", "pbook", "worker"]),
        ("ocr", ["run", "--package", "ocr", "ocr", "worker"]),
    ],
)
def test_r7_launcher_starts_each_worker_with_its_unchanged_command(
    rig: Rig, worker: str, argv: list[str]
) -> None:
    log = rig.scratch / "agent.log"
    env = rig.with_env(FAKE_WORKER_MODE="exit")

    with launched(LAUNCHER, [worker], env, log, rig.scratch) as proc:
        assert proc.wait(timeout=WAIT_TIMEOUT) == 0
        assert (rig.probe / "argv").read_text().split() == argv
        assert (rig.probe / "fds").read_text().split() == ["pipe", "pipe"], text_of(log)
        wait_for(
            lambda: (
                f"fake-worker stderr pid={proc.pid}" in lines_of(log)
                and f"fake-worker stdout pid={proc.pid}" in lines_of(log)
            ),
            "both worker streams to arrive in the log",
            lambda: text_of(log),
        )


def test_r7_launcher_log_rolls_over_at_the_launcher_size(rig: Rig) -> None:
    """The log behind the launcher really rotates, at LOG_MAX_BYTES."""
    max_bytes = launcher_constant("LOG_MAX_BYTES")
    backup_count = launcher_constant("LOG_BACKUP_COUNT")
    flood_line = "f" * 199
    flood_count = max_bytes // 200 + 2500  # half a megabyte past one full log
    log = rig.scratch / "agent.log"
    backup = log.with_name(log.name + ".1")
    env = rig.with_env(
        FAKE_WORKER_MODE="flood",
        FAKE_WORKER_FLOOD_LINE=flood_line,
        FAKE_WORKER_FLOOD_COUNT=str(flood_count),
    )

    def sizes() -> str:
        return f"log={log.stat().st_size if log.exists() else None} " + (
            f"log.1={backup.stat().st_size if backup.exists() else None}"
        )

    with launched(LAUNCHER, ["forge"], env, log, rig.scratch) as proc:
        assert proc.wait(timeout=PROCESS_TIMEOUT) == 0
        assert (rig.probe / "fds").read_text().split() == ["pipe", "pipe"], sizes()
        wait_for(
            lambda: not processes_mentioning("rotate-log.zsh", str(rig.scratch)),
            "the writer to finish the flood and exit",
            sizes,
        )

    on_disk = read_generations(log)
    stored = oldest_to_newest(on_disk)
    assert on_disk.keys() == {0, 1}, sizes()
    assert len(on_disk[1]) <= max_bytes
    assert stored.count(flood_line.encode() + b"\n") == flood_count
    assert stored.count(b"fake-worker stderr after flood\n") == 1
    assert on_disk == expected_generations(b"", stored, max_bytes, backup_count)


# --- R8: the fallback ---------------------------------------------------------


@pytest.fixture
def launcher_without_writer(tmp_path: Path) -> Path:
    """A copy of the launcher directory with the writer left out.

    The real script is never moved. The launcher derives its repo root from its
    own location, so this copy's root is ``<tmp>/checkout`` — which only decides
    the directory the substitute worker starts in.
    """
    directory = tmp_path / "checkout" / "deploy" / "launchd"
    directory.mkdir(parents=True)
    for name in ("run-worker.sh", "load-env.sh"):
        shutil.copy2(LAUNCHD_DIR / name, directory / name)
    assert not (directory / WRITER.name).exists()
    return directory / "run-worker.sh"


def test_r8_without_the_writer_the_worker_starts_and_writes_straight_to_the_log(
    rig: Rig, launcher_without_writer: Path
) -> None:
    log = rig.scratch / "agent.log"
    pid_file = rig.probe / "pid"

    def context() -> str:
        return f"--- log ---\n{text_of(log)}"

    with launched(launcher_without_writer, ["forge", "prod-x"], rig.env, log, rig.scratch) as proc:
        wait_for(pid_file.exists, "the substitute worker to start", context)
        worker_pid = int(pid_file.read_text())
        assert worker_pid == proc.pid
        assert (rig.probe / "argv").read_text().split() == ["run", "forge", "worker"]
        # Where it goes today: the worker holds the file itself, no pipe between.
        assert (rig.probe / "fds").read_text().split() == ["file", "file"], context()

        os.kill(proc.pid, signal.SIGTERM)
        assert proc.wait(timeout=WAIT_TIMEOUT) == 0
        assert (rig.probe / "got-term").read_text().strip() == "term"

    lines = lines_of(log)
    for expected in (
        f"fake-worker stdout pid={worker_pid}",
        f"fake-worker stderr pid={worker_pid}",
        "fake-worker stdout after TERM",
    ):
        assert lines.count(expected) == 1, context()
    assert sum(line.startswith("run-worker.sh: log rotation off") for line in lines) == 1
    assert read_generations(log).keys() == {0}
    assert not processes_mentioning("rotate-log.zsh", str(rig.scratch))


def test_r8_when_output_is_not_one_regular_file_the_worker_starts_unrotated(rig: Rig) -> None:
    """Design, "Fallback": the log path cannot be determined (output is a pipe)."""
    pid_file = rig.probe / "pid"

    with launched(LAUNCHER, ["forge"], rig.env, None, rig.scratch) as proc:
        wait_for(pid_file.exists, "the substitute worker to start", lambda: "")
        worker_pid = int(pid_file.read_text())
        assert worker_pid == proc.pid
        os.kill(proc.pid, signal.SIGTERM)
        output, _ = proc.communicate(timeout=WAIT_TIMEOUT)

    assert proc.returncode == 0
    lines = output.decode("utf-8", errors="replace").splitlines()
    assert lines.count(f"fake-worker stdout pid={worker_pid}") == 1
    assert lines.count(f"fake-worker stderr pid={worker_pid}") == 1
    assert sum(line.startswith("run-worker.sh: log rotation off") for line in lines) == 1
    assert not processes_mentioning("rotate-log.zsh", str(rig.scratch))


# --- R11: the dev lane --------------------------------------------------------

DEV_WORKERS = pytest.mark.parametrize("worker", ["ocr", "forge", "pbook"])


def dev_worker_tmux_command(worker: str) -> str:
    """The shell command the recipe hands to tmux, read from ``make -n``.

    ``make -n`` prints the expanded recipe and runs none of it.
    """
    env = {k: v for k, v in os.environ.items() if k not in {"MAKEFLAGS", "MFLAGS", "MAKELEVEL"}}
    printed = subprocess.run(
        ["make", "-n", "dev-worker", f"WORKER={worker}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=PROCESS_TIMEOUT,
        env=env,
        check=True,
    ).stdout
    commands = re.findall(
        rf"tmux new-session -d -s dev-{worker}-worker\s*\\\n\s*'([^']*)'", printed
    )
    assert len(commands) == 1, printed
    return str(commands[0])


@DEV_WORKERS
def test_r11_dev_recipe_pipes_both_streams_through_the_writer_with_tee(worker: str) -> None:
    command = dev_worker_tmux_command(worker)

    pipeline = re.search(
        r"worker\s+2>&1\s*\|[^|]*?\"?(?P<writer>[^\s\"]*rotate-log\.zsh)\"?\s+--tee\s+"
        r"\"?(?P<log>[^\s\"]+)\"?\s+(?P<max>\d+)\s+(?P<count>\d+)(?P<rest>.*)$",
        command,
    )
    assert pipeline is not None, command
    # The writer is the shipped script, the log is the dev lane's, the numbers
    # are the launcher's — and nothing redirects the writer's copy off the pane.
    assert Path(pipeline["writer"]).samefile(WRITER)
    assert pipeline["log"].endswith(f"/forge/logs/dev-{worker}-worker.log")
    assert int(pipeline["max"]) == launcher_constant("LOG_MAX_BYTES")
    assert int(pipeline["count"]) == launcher_constant("LOG_BACKUP_COUNT")
    assert ">" not in pipeline["rest"], command


@DEV_WORKERS
def test_r11_dev_command_delivers_both_streams_to_the_pane_and_to_the_log(
    tmp_path: Path, worker: str
) -> None:
    """Run the recipe's tmux command itself, with the worker substituted.

    No tmux is involved: the command runs under ``/bin/zsh -c`` (tmux's
    default-shell on this host) and a captured pipe stands in for the pane.
    ``PATH`` holds only the substitute ``uv`` and the system directories, so no
    real worker can start; the profile and the log live under ``tmp_path``.
    """
    command = dev_worker_tmux_command(worker)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(FAKE_UV, encoding="utf-8")
    fake_uv.chmod(0o755)
    profile = tmp_path / "cfg" / "forge" / "envs" / "dev.env"
    profile.parent.mkdir(parents=True)
    profile.write_text("FORGE_ENV_TAG=dev\n", encoding="utf-8")
    log = tmp_path / "state" / "forge" / "logs" / f"dev-{worker}-worker.log"
    log.parent.mkdir(parents=True)  # the recipe's own mkdir -p, done here
    probe = tmp_path / "probe"
    probe.mkdir()
    env = {
        "PATH": f"{fake_bin}:{SYSTEM_PATH}",
        "HOME": str(tmp_path / "home"),
        "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "FAKE_WORKER_DIR": str(probe),
        "FAKE_WORKER_MODE": "exit",
    }

    pane = subprocess.run(
        ["/bin/zsh", "-c", command],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=PROCESS_TIMEOUT,
        env=env,
        check=False,
    )

    assert (probe / "identity").read_text().strip() == f"dev-{worker}-worker", pane.stderr
    shown = pane.stdout.decode("utf-8", errors="replace").splitlines()
    assert sum(line.startswith("fake-worker stdout pid=") for line in shown) == 1, pane
    assert sum(line.startswith("fake-worker stderr pid=") for line in shown) == 1, pane
    assert pane.stderr == b""
    assert read_generations(log) == {0: pane.stdout}
