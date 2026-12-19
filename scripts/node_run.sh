#!/usr/bin/env bash
# Run a node's campaign (neowise/node.py) around the clock on the CPUs.
#
#   scripts/node_run.sh NODE_DIR          # e.g. ~/neofind/meteorwrong
#
# JOBS searches at a time (default 2), each with CPUs/JOBS threads. Stop it
# with Ctrl+C or `neowise campaign stop NODE_DIR`; run it again to resume.
# How far it has got (percent done, pace, time left), from another terminal:
#   .venv/bin/python -m neowise node status NODE_DIR [--watch 300]
# Pack the results at any time, also while it runs:
#   .venv/bin/python -m neowise node pack NODE_DIR
set -euo pipefail
NODE=${1:?usage: scripts/node_run.sh NODE_DIR}
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES= NEOFIND_PREP_GPU=0   # the CPU backend (numba), never a GPU
exec .venv/bin/python -m neowise campaign run "$NODE" --hours 0-24 --tz '' --no-yield-gpu \
  --jobs "${JOBS:-2}" --fetchers "${FETCHERS:-2}" --prefetch "${PREFETCH:-6}"
