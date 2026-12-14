#!/usr/bin/env zsh
#
# prod-ocr-find.zsh [REGEX]
#
# List PRODUCTION ocr jobs whose file_path matches REGEX (default: claire) and
# print file_path, status, and document_id for each, tab-separated. Jobs whose
# document is marked for removal (`ocr mark`) are NOT reported; the summary line
# on stderr says how many matches were left out for that reason.
#
# REGEX is a jq (Oniguruma) regular expression, matched case-sensitively
# anywhere in file_path. It is not a glob: "*claire*" is a regex error, and the
# glob's meaning is the plain regex "claire".
#
# How marked jobs are found: the first call is `ocr list all` (plain `ocr list`
# leaves marked documents out, which would hide them from the left-out count).
# Its output carries no marked field, so this
# makes a second call, `ocr list marked`, and drops every match whose
# document_id appears there. That needs a production checkout whose ocr CLI has
# the `marked` keyword (53c750e or later); on an older checkout the second call
# fails and so does this script, rather than reporting marked jobs silently.
#
# Environment:
#   PROD_OCR        the wrapper to run (default ~/repos-sax/forge-prod/deploy/prod-ocr)
#   OCR_LIST_LIMIT  --limit passed to both `ocr list` calls (default 10000)
#
# Exit codes: 0 all jobs examined (zero matches is still 0); 3 the list filled
# its limit, so jobs beyond it were not examined (the marked list is a subset of
# the full list under the same limit, so it can only be cut short when the full
# list is too); otherwise the failing command's own code.
set -euo pipefail

pattern="${1:-claire}"
limit="${OCR_LIST_LIMIT:-10000}"
prod_ocr="${PROD_OCR:-$HOME/repos-sax/forge-prod/deploy/prod-ocr}"

# Both listings go to files: a few thousand rows of JSON is too large to pass
# to jq as a command-line argument.
workdir="$(mktemp -d "${TMPDIR:-/tmp}/prod-ocr-find.XXXXXX")"
trap 'rm -rf -- "$workdir"' EXIT

"$prod_ocr" list all --json --limit "$limit" > "$workdir/all.json" || {
  code=$?
  print -u2 "prod-ocr-find: '$prod_ocr list' failed (exit $code); no jobs were examined"
  exit $code
}

"$prod_ocr" list marked --json --limit "$limit" > "$workdir/marked.json" || {
  code=$?
  print -u2 "prod-ocr-find: '$prod_ocr list marked' failed (exit $code); marked jobs could not be identified, so nothing was reported"
  exit $code
}

# One jq pass: refuse a document without a jobs array, drop the matches whose
# document is marked, emit the rest, and report the counts on the last line so
# truncation and the number left out can be judged.
result="$(jq -r --arg re "$pattern" --slurpfile marked "$workdir/marked.json" '
  $marked[0] as $m
  | if (.jobs | type) != "array" then error("no jobs array in list output") else . end
  | if ($m.jobs | type) != "array" then error("no jobs array in list marked output") else . end
  | ($m.jobs | map({key: (.document_id // ""), value: true}) | from_entries) as $is_marked
  | [.jobs[] | select((.file_path // "") | test($re))] as $hits
  | [$hits[] | select($is_marked[.document_id // ""] | not)] as $kept
  | ($kept[] | [.file_path, .status, .document_id] | @tsv),
    "examined=\(.jobs | length) left_out=\(($hits | length) - ($kept | length))"
' "$workdir/all.json")" || {
  code=$?
  print -u2 "prod-ocr-find: could not filter the list output with regex '$pattern' (jq exit $code)"
  exit $code
}

lines=("${(@f)result}")
counts=("${(@s: :)lines[-1]}")
examined="${counts[1]#examined=}"
left_out="${counts[2]#left_out=}"
matches=("${(@)lines[1,-2]}")

(( ${#matches} )) && print -l -- "${matches[@]}"
print -u2 "prod-ocr-find: ${#matches} of $examined jobs match '$pattern' ($left_out more matched but are marked for removal and were left out)"

if (( examined >= limit )); then
  print -u2 "prod-ocr-find: the list returned its limit ($limit); later jobs were NOT examined. Raise OCR_LIST_LIMIT."
  exit 3
fi
