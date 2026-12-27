#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
action="${1:-plan}"
if (( $# )); then shift; fi
exec "${PYTHON_BIN:-python}" "$root/run_pipeline.py" "$action" \
  -c "${CONFIG:-$root/examples/project.yaml}" --TASK standard \
  --MODE hierarchical \
  -o "${OUT:-runs/standard}" "$@"
