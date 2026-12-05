#!/usr/bin/env bash
# MindGuard (arXiv 2602.00950) Table 2 reproduction. See pages/reproduce for details.
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-analyze}"
case "$MODE" in
  modal)        modal run scripts/run_repro.py --out results ;;
  modal-smoke)  mkdir -p results_smoke && modal run scripts/run_repro.py --limit 32 --out results_smoke ;;
  convids)      python scripts/run_repro.py convids results ;;
  analyze)      python scripts/run_repro.py analyze results ;;
  local)        python scripts/run_repro.py local "${2:?model id}" ;;
  *) echo "usage: run.sh modal|modal-smoke|convids|analyze|local <model>"; exit 2 ;;
esac
