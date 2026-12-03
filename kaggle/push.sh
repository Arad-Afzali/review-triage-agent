#!/usr/bin/env bash
# Run the measurements on a free Kaggle GPU instead of this machine.
#
#   kaggle/push.sh code     upload the code (and kaggle/runlist.txt) as a private dataset
#   kaggle/push.sh guard    upload models/prompt-guard-2-86m-ft as a private dataset (once)
#   kaggle/push.sh run      start the notebook on a T4; it runs every config in runlist.txt
#   kaggle/push.sh status   is it still running?
#   kaggle/push.sh fetch    download its results into results/kaggle-<time>/
#
# Needs the Kaggle CLI (`uv tool install kaggle --with six`) and `kaggle auth login`
# once. The account must be phone-verified, or the notebook gets no GPU or internet.
set -euo pipefail
cd "$(dirname "$0")/.."
USER_NAME="${KAGGLE_USERNAME:-$(kaggle config view 2>/dev/null | awk -F': *' '/username/ {print $2; exit}' || true)}"
[ -n "$USER_NAME" ] || { echo "not logged in: run 'kaggle auth login' first" >&2; exit 1; }
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

dataset() {  # slug title dir
  printf '{"title": "%s", "id": "%s/%s", "licenses": [{"name": "other"}]}\n' "$2" "$USER_NAME" "$1" > "$3/dataset-metadata.json"
  if kaggle datasets status "$USER_NAME/$1" >/dev/null 2>&1; then
    kaggle datasets version -p "$3" -m "update $(date -u +%FT%TZ)" -q
  else
    kaggle datasets create -p "$3" -q   # private unless --public is passed, and it never is
  fi
}

case "${1:-}" in
  code)
    # A run on Kaggle has no .git, so the commit it came from travels as a file.
    { git rev-parse HEAD; git status --porcelain --untracked-files=no | grep -q . && echo dirty || echo clean; } > kaggle/SOURCE_COMMIT
    { git ls-files -co --exclude-standard | grep -v '^models/'; echo kaggle/SOURCE_COMMIT; } | sort -u | tar -czf "$STAGE/code.tar.gz" -T -
    dataset triage-code "triage code" "$STAGE" ;;
  guard)
    cp models/prompt-guard-2-86m-ft/* "$STAGE/"
    dataset triage-guard "triage guard checkpoint" "$STAGE" ;;
  run)
    cp kaggle/run.py "$STAGE/"
    cat > "$STAGE/kernel-metadata.json" <<JSON
{"id": "$USER_NAME/triage-run", "title": "triage-run", "code_file": "run.py",
 "language": "python", "kernel_type": "script", "is_private": true,
 "enable_gpu": true, "enable_internet": true, "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": ["$USER_NAME/triage-code", "$USER_NAME/triage-guard"]}
JSON
    kaggle kernels push -p "$STAGE" ;;
  status)
    kaggle kernels status "$USER_NAME/triage-run" ;;
  fetch)
    out="results/kaggle-$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$out" && kaggle kernels output "$USER_NAME/triage-run" -p "$out"
    echo "$out" ;;
  *) sed -n 2,12p "$0"; exit 1 ;;
esac
