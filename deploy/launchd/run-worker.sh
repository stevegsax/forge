#!/usr/bin/env bash
#
# run-worker.sh <forge|pbook|ocr> [worker-identity]
#
# launchd entry point for a Forge, pbook, or ocr worker. FORGE_ENV comes from
# the agent's launchd plist (EnvironmentVariables: FORGE_ENV=prod, and for the
# workers FORGE_PROD_ACK=yes). load-env.sh then selects and loads the matching
# per-env profile $XDG_CONFIG_HOME/forge/envs/$FORGE_ENV.env (chmod 600), and
# this script execs the worker from the repo root so uv resolves the workspace
# venv.
#
# The profile is parsed line-by-line and NEVER shell-evaluated (G35, T0.7):
# values containing `&`, `;`, `$(...)` etc. are inert. This file stays bash
# (matching install.sh) to minimize churn; the shared load-env.sh avoids
# bashisms, a habit left from when the retired backup job (zsh) sourced it too.
#
# Just before the exec, the worker's stdout and stderr are routed through
# rotate-log.zsh so the launchd log rolls over at 10 MB with 5 backups (see
# start_log_rotation below). If rotation cannot be set up, the worker starts
# exactly as before, unrotated, and a line on stderr says why.
set -euo pipefail

# launchd starts agents with a minimal PATH; uv and podman live in the usual
# user-install locations.
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Require FORGE_ENV (from the plist), load + validate the per-env profile, and
# verify FORGE_ENV_TAG matches. Never sets FORGE_PROD_ACK (plist-only).
# shellcheck source=deploy/launchd/load-env.sh
. "$SCRIPT_DIR/load-env.sh"

worker="${1:?usage: run-worker.sh <forge|pbook|ocr> [worker-identity]}"
cd "$REPO_ROOT"

# Optional base identity, for every worker (install.sh passes prod-<agent-name>).
# Each CLI reads FORGE_WORKER_IDENTITY through its own --worker-identity option,
# and the worker appends the launch-time git version, so a poller reports e.g.
# prod-ocr-worker@<sha>. Exported AFTER load-env.sh so the plist argument — the
# thing that names this specific agent — wins over any profile value.
[[ -n "${2:-}" ]] && export FORGE_WORKER_IDENTITY="$2"

case "$worker" in
  forge)
    cmd=(uv run forge worker)
    ;;
  pbook)
    cmd=(uv run pbook worker)
    ;;
  ocr)
    # ocr is a workspace member, not a forge dependency — --package syncs
    # it into the shared venv (inexactly: nothing else is removed).
    cmd=(uv run --package ocr ocr worker)
    ;;
  *)
    echo "run-worker.sh: unknown worker '$worker' (expected forge|pbook|ocr)" >&2
    exit 64  # EX_USAGE
    ;;
esac

# --- Log rotation -------------------------------------------------------------
# launchd opens the plist's StandardOutPath/StandardErrorPath itself and hands
# the open file to this script, so that file can never be rotated from outside
# (an open descriptor follows a rename). Instead, the worker's stdout and stderr
# go through a pipe into rotate-log.zsh, which appends to the same path and rolls
# it over by size. The numbers are "the same plan" as the Python file handler
# (owner directive 2026-12-14) and must equal sax_platform.logging's
# DEFAULT_MAX_BYTES and DEFAULT_BACKUP_COUNT — a second statement is unavoidable
# because those cannot be read before uv runs; a test pins that they agree.
LOG_MAX_BYTES=10485760  # 10 MB
LOG_BACKUP_COUNT=5

# start_log_rotation: point this process's stdout and stderr at the rotating
# writer, or leave them untouched and say why. It never fails: a worker must
# never fail to start because of log rotation.
#
# The log path is the file launchd actually opened, read back from the open
# descriptor (lsof), not rebuilt from the agent name — so it needs no plist
# change (a deploy alone activates it) and cannot disagree with the plist.
# Rotation engages only when stdout and stderr are one regular file, which is
# launchd's configuration; on a terminal or a pipe nothing changes.
#
# Everything that can fail above this point (load-env.sh's exit 78, the unknown
# worker's exit 64) has already written straight to launchd's file.
start_log_rotation() {
  local writer="$SCRIPT_DIR/rotate-log.zsh" out="" line="" log_path=""
  local inode="" path_inode=""
  local off="run-worker.sh: log rotation off"
  if [[ ! -x "$writer" ]]; then
    echo "$off: $writer is missing or not executable; output goes to the launchd log unrotated" >&2
    return 0
  fi
  if [[ ! -f /dev/fd/1 || ! /dev/fd/1 -ef /dev/fd/2 ]]; then
    echo "$off: stdout and stderr are not one regular file (launchd's log); output is left where it goes" >&2
    return 0
  fi
  out="$(/usr/sbin/lsof -a -p $$ -d 1 -Fin 2>/dev/null)" || out=""
  while IFS= read -r line; do
    case "$line" in
      i*) inode="${line#i}" ;;
      n/*) log_path="${line#n}" ;;
    esac
  done <<< "$out"
  # The name lsof reported must carry the inode we hold open. (Not `-ef`
  # against /dev/fd/1: macOS reports the fd filesystem's device there, so
  # -ef between /dev/fd/1 and the real path is always false.)
  if [[ -n "$log_path" && -f "$log_path" ]]; then
    path_inode="$(/usr/bin/stat -f %i "$log_path" 2>/dev/null)" || path_inode=""
  fi
  if [[ -z "$inode" || "$inode" != "$path_inode" ]]; then
    echo "$off: could not name the file behind stdout (lsof); output goes to the launchd log unrotated" >&2
    return 0
  fi

  # The writer's stdin is the pipe; its stdout and stderr stay on launchd's
  # file, which is where it reports a log it cannot write. stdout is redirected
  # first and stderr in a separate statement, so the writer can never inherit
  # the pipe as its own stderr (it would then block writing into itself).
  #
  # /usr/bin/perl, when present, moves the writer into its own process group.
  # When the worker exits, launchd kills the job's remaining process group
  # (launchd.plist(5), AbandonProcessGroup); a separate group lets the writer
  # drain the worker's last output — a crash traceback — before it exits at end
  # of input. Without perl the writer still runs, in the job's group.
  #
  # `exec cat` after the writer is the passthrough: if the writer exits early
  # (a usage error, a missing zsh module, a crash), whatever is left in the
  # pipe is copied to launchd's file unrotated, so the worker never meets a
  # pipe without a reader (SIGPIPE). After a normal writer exit, cat sees end
  # of input at once. `|| true` keeps errexit from skipping the passthrough.
  #
  # A failed redirection on `exec` ends a non-interactive bash outright, which
  # would stop the worker from starting. So the same redirection is tried first
  # in a throwaway subshell, where a failure ends only the subshell.
  if ! ( exec > >(cat >/dev/null) ) 2>/dev/null; then
    echo "$off: this shell cannot open a process-substitution pipe; output goes to the launchd log unrotated" >&2
    return 0
  fi
  exec > >(
    if [[ -x /usr/bin/perl ]]; then
      /usr/bin/perl -e 'setpgrp(0, 0); exec { $ARGV[0] } @ARGV; exit 127' \
        "$writer" "$log_path" "$LOG_MAX_BYTES" "$LOG_BACKUP_COUNT" || true
    else
      "$writer" "$log_path" "$LOG_MAX_BYTES" "$LOG_BACKUP_COUNT" || true
    fi
    exec cat
  )
  exec 2>&1
  echo "run-worker.sh: rotating $log_path at $LOG_MAX_BYTES bytes, keeping $LOG_BACKUP_COUNT backups" >&2
}

start_log_rotation
# exec keeps the worker the process launchd tracks: a SIGTERM to this pid (the
# graceful drain used by make prod-deploy and make workers-restart) reaches it.
exec "${cmd[@]}"
