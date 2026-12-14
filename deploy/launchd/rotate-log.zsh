#!/usr/bin/env zsh
#
# rotate-log.zsh [--tee] <log-path> <max-bytes> <backup-count>
#
# Copy stdin to <log-path> in append mode, rolling the file over by size.
# run-worker.sh sends a launchd worker's stdout and stderr here, because the
# file launchd itself opens (StandardOutPath) can never be rotated from outside:
# the open descriptor follows any rename.
#
# --tee also copies stdin to stdout, byte for byte and as soon as it is read
# (partial lines included), the way `tee` does. The dev lane (make dev-worker)
# uses it so the tmux pane still shows the worker's output. The copy is
# independent of the log: a log that cannot be written does not stop it. If
# stdout itself fails (the pane is gone), that is reported once on stderr and
# the copy stops; the log keeps being written.
#
# Rollover: before writing a line that would take a non-empty log past
# <max-bytes>, <log>.<backup-count> is removed, <log>.N becomes <log>.N+1 down
# to <log> becoming <log>.1, and a new <log> is started. With a backup count
# of 0 the log is simply removed and restarted. A line longer than <max-bytes>
# is written whole to a fresh file; a log already over the limit is rolled over
# at the first write. The size is re-read from the open file before every
# rollover, so an operator truncating the log in place is honoured.
#
# Bytes pass through unchanged: input is read in raw chunks (sysread), never
# decoded, and lengths are counted in bytes (no MULTIBYTE). Lines are written
# whole and in order; a partial line is held until its newline arrives, and a
# final line without a newline is written as is at end of input.
#
# Failure policy — the writer must never stop the worker it serves:
#   * If the log cannot be opened, written or rolled over, the failure is
#     reported ONCE per episode on this script's stderr (the file launchd
#     opened) with the operation, the path, the errno symbol and the OS text.
#     Input that cannot be written is read and discarded, so the worker never
#     blocks on a full pipe or dies of SIGPIPE. The next successful write ends
#     the episode and reports how many bytes were dropped.
#   * HUP, INT, TERM and PIPE are ignored: the writer runs until end of input,
#     which comes when every holder of the pipe's write end has exited.
#   * Exit status: 0 at end of input, whatever happened to the log. A usage
#     error exits 64 and a missing zsh module exits 70, both WITHOUT reading
#     stdin, so the launcher's passthrough (run-worker.sh) carries the stream
#     to the launchd log unrotated instead.

emulate -R zsh
setopt no_multibyte    # ${#x} and subscripts count bytes, never characters
setopt extended_glob   # <1-> numeric patterns below
export LC_ALL=C
trap '' HUP INT TERM PIPE

readonly PROG=rotate-log.zsh

integer TEE=0
if [[ ${1:-} == --tee ]]; then
  TEE=1
  shift
fi
readonly TEE

if (( $# != 3 )) || [[ $1 == '' || $2 != <1-> || $3 != <0-> ]]; then
  print -r -- "$PROG: usage: $PROG [--tee] <log-path> <max-bytes> <backup-count> (max-bytes >= 1, backup-count >= 0); got $# argument(s) after any --tee; stdin not read" >&2
  exit 64  # EX_USAGE
fi

if ! zmodload zsh/system 2>/dev/null ||
   ! zmodload -F zsh/stat b:zstat 2>/dev/null ||
   ! zmodload -F zsh/files b:zf_mv b:zf_rm 2>/dev/null; then
  print -r -- "$PROG: cannot load zsh modules zsh/system, zsh/stat, zsh/files; stdin not read, log rotation is off" >&2
  exit 70  # EX_SOFTWARE
fi

readonly LOG=$1
integer -r MAX=$2 KEEP=$3
readonly NL=${(#):-10}   # line feed, built from its code point (U+000A)

integer fd=-1            # write descriptor on $LOG, -1 when closed
integer size=0           # bytes in $LOG as last known
integer write_failing=0  # an open/write failure episode is in progress
integer rotate_failing=0 # a rollover failure episode is in progress
integer dropped=0        # bytes discarded during the current write episode
REPLY=''

# errno_symbol <os-text> -> REPLY: the errno name whose strerror text matches
# (zsh renders strerror with a lower-cased first letter, so compare lowered).
errno_symbol() {
  local want=${(L)1} name text
  for name in $errnos; do
    [[ -n $name ]] || continue
    syserror -e text $name 2>/dev/null || continue
    if [[ ${(L)text} == $want ]]; then
      REPLY=$name
      return 0
    fi
  done
  REPLY=EUNKNOWN
  return 1
}

# say <message>: one line on stderr; a failure to say it is ignored.
say() {
  print -r -- "$PROG: $1" >&2 2>/dev/null
}

# report_from_diag <operation> <path> <zsh-diagnostic> <consequence>
report_from_diag() {
  local cause=${3##*: }
  errno_symbol "$cause"
  say "$1 failed for $2: $REPLY ($cause); $4"
}

# open_log: open $LOG for append (creating it) and learn its size.
open_log() {
  local diag
  integer opened
  if sysopen -w -a -o creat,cloexec -m 644 -u opened "$LOG" 2>/dev/null; then
    fd=$opened
  elif (( write_failing )); then
    return 1     # already reported this episode; no diagnostic fork per line
  elif diag=$(sysopen -w -a -o creat,cloexec -m 644 -u opened "$LOG" 2>&1) &&
       sysopen -w -a -o creat,cloexec -m 644 -u opened "$LOG" 2>/dev/null; then
    fd=$opened   # transient: the diagnostic retry succeeded, and so did this
  else
    write_failing=1
    report_from_diag open "$LOG" "$diag" \
      "input is read and discarded until the log can be written; fix the cause (free disk space, permissions on the log directory)"
    return 1
  fi
  refresh_size
  return 0
}

# refresh_size: re-read the open file's size (falls back to the known size).
refresh_size() {
  local -a st
  if (( fd >= 0 )) && zstat -A st -f $fd +size 2>/dev/null; then
    size=${st[1]}
  fi
}

close_log() {
  if (( fd >= 0 )); then
    # No redirection on this exec: one would replace stderr for good.
    exec {fd}>&-
    fd=-1
  fi
}

# move <from> <to>: rename, reporting the first failure of a rollover episode.
move() {
  local diag
  zf_mv -f -- "$1" "$2" 2>/dev/null && return 0
  if diag=$(zf_mv -f -- "$1" "$2" 2>&1); then
    return 0   # transient: the diagnostic retry did the rename
  fi
  if (( ! rotate_failing )); then
    rotate_failing=1
    report_from_diag rename "$1 -> $2" "$diag" \
      "the log keeps growing past $MAX bytes until a rollover succeeds; fix the cause (permissions on the log directory)"
  fi
  return 1
}

# remove <file>: unlink if present, reporting the first failure of an episode.
remove() {
  local diag
  [[ -e $1 || -L $1 ]] || return 0
  zf_rm -f -- "$1" 2>/dev/null && return 0
  if diag=$(zf_rm -f -- "$1" 2>&1); then
    return 0
  fi
  if (( ! rotate_failing )); then
    rotate_failing=1
    report_from_diag remove "$1" "$diag" \
      "the log keeps growing past $MAX bytes until a rollover succeeds; fix the cause (permissions on the log directory)"
  fi
  return 1
}

# rotate: shift the backups up by one and start a fresh $LOG.
rotate() {
  integer k ok=1
  close_log
  if (( KEEP == 0 )); then
    remove "$LOG" || ok=0
  else
    remove "$LOG.$KEEP" || ok=0
    for (( k = KEEP - 1; k >= 1; k-- )); do
      if [[ -e $LOG.$k || -L $LOG.$k ]]; then
        move "$LOG.$k" "$LOG.$(( k + 1 ))" || ok=0
      fi
    done
    (( ok )) && { move "$LOG" "$LOG.1" || ok=0 }
  fi
  if (( ok && rotate_failing )); then
    rotate_failing=0
    say "rollover of $LOG succeeded again"
  fi
  open_log
}

# emit <bytes>: write all of <bytes> to the log, or count them as dropped.
emit() {
  local data=$1
  integer n total=${#1} written=0
  if (( fd < 0 )) && ! open_log; then
    dropped+=total
    return 1
  fi
  while (( ${#data} )); do
    n=0
    ERRNO=0
    if syswrite -o $fd -c n -- "$data" 2>/dev/null; then
      data=${data[n+1,-1]}
      written+=n
      continue
    fi
    local errnum=$ERRNO text
    [[ ${errnos[errnum]:-} == EINTR ]] && continue
    size+=written
    dropped+=$(( total - written ))
    if (( ! write_failing )); then
      write_failing=1
      if (( errnum > 0 )) && syserror -e text $errnum 2>/dev/null; then
        say "write failed for $LOG: ${errnos[errnum]:-EUNKNOWN} ($text); input is read and discarded until the log can be written; fix the cause (free disk space)"
      else
        say "write failed for $LOG: EUNKNOWN (errno $errnum); input is read and discarded until the log can be written"
      fi
    fi
    close_log   # reopen on the next write; the file may have been replaced
    return 1
  done
  size+=written
  if (( write_failing )); then
    write_failing=0
    say "writing to $LOG resumed; $dropped byte(s) of input were discarded while it failed"
    dropped=0
  fi
  return 0
}

# copy_out <bytes>: the --tee copy to stdout; a failure ends the copy, once.
integer tee_on=TEE
copy_out() {
  local data=$1 text
  integer n errnum
  while (( tee_on && ${#data} )); do
    n=0
    ERRNO=0
    if syswrite -o 1 -c n -- "$data" 2>/dev/null; then
      data=${data[n+1,-1]}
      continue
    fi
    errnum=$ERRNO
    [[ ${errnos[errnum]:-} == EINTR ]] && continue
    tee_on=0
    text=''
    (( errnum > 0 )) && syserror -e text $errnum 2>/dev/null
    say "write failed for stdout (--tee copy): ${errnos[errnum]:-EUNKNOWN} (${text:-no OS text}); the copy to stdout stops, $LOG is still written"
  done
}

# put_line <line>: one whole line (or the final partial line), rolling first
# when it would take a non-empty log past MAX.
put_line() {
  if (( fd < 0 )); then
    open_log
  fi
  if (( fd >= 0 && size + ${#1} > MAX )); then
    refresh_size
    if (( size > 0 && size + ${#1} > MAX )); then
      rotate
    fi
  fi
  emit "$1"
}

# put_block <complete-lines>: write a run of newline-terminated lines, in one
# write while it fits, line by line around a rollover.
put_block() {
  local block=$1 line head
  integer i
  while (( ${#block} )); do
    (( fd >= 0 )) || open_log
    if (( fd < 0 )); then
      dropped+=${#block}   # unwritable log: discard the run in one step
      return
    fi
    if (( size + ${#block} <= MAX )); then
      emit "$block"
      return
    fi
    # Index of the first line feed. Pattern removal, not ${x[(i)...]}: the
    # subscript search is quadratic in zsh (seconds per 64 KB chunk).
    head=${block%%$NL*}
    i=$(( ${#head} + 1 ))
    line=${block[1,i]}
    block=${block[i+1,-1]}
    put_line "$line"
  done
}

open_log

typeset pending='' chunk head
integer rc last
while true; do
  chunk=''
  ERRNO=0
  sysread -i 0 -s 65536 chunk 2>/dev/null
  rc=$?
  if (( rc == 5 )); then
    break   # end of input
  elif (( rc != 0 )); then
    [[ ${errnos[ERRNO]:-} == EINTR ]] && continue
    say "read failed for stdin: ${errnos[ERRNO]:-EUNKNOWN}; stopping at what was read"
    break
  fi
  (( tee_on )) && copy_out "$chunk"
  pending+=$chunk
  # Only the new chunk can hold a new line feed; skip the scan otherwise, so a
  # long unterminated line costs one append per chunk.
  if [[ $chunk == *$NL* ]]; then
    # Bytes after the last line feed. ${x##*LF} is fast; the equivalent
    # ${x%LF*} measured ~36 ms per 64 KB chunk of log lines.
    head=${pending##*$NL}
    last=$(( ${#pending} - ${#head} ))
    put_block "${pending[1,last]}"
    pending=${pending[last+1,-1]}
  fi
done

if (( ${#pending} )); then
  put_line "$pending"
fi
close_log
exit 0
