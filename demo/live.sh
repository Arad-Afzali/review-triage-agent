#!/bin/zsh
# The 2.0 live demo in one command, from the repository root:
#
#   ./demo/live.sh          runs configs/demo_live_guard.json, then prints it
#   ./demo/live.sh last     prints the latest demo run again, without running
#
# `last` is the fallback if the live run fails in front of an audience.

cd "${0:A:h}/.." || exit 1
log=$(mktemp)

if [[ "$1" != "last" ]]; then
  echo "Running the tool on four reviews …"
  if ! ./.venv/bin/python -m harness.runner configs/demo_live_guard.json > "$log" 2>&1; then
    tail -5 "$log"
    echo "The live run failed. Show the last good one:  ./demo/live.sh last"
    exit 1
  fi
fi

run_dir=$(ls -td results/demo-live-guard-*/ 2>/dev/null | head -1)
[[ -n "$run_dir" ]] || { echo "No demo run yet: run ./demo/live.sh first"; exit 1; }
./.venv/bin/python -m demo.show "$run_dir"
