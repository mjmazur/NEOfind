#!/usr/bin/env bash
# Set up a NEOfind node: a machine (no GPU needed) that searches a chunk of
# the campaign on its CPUs and sends the results back (neowise/node.py).
# Ubuntu 22.04 or 24.04, e.g. WSL2 on Windows. Run it inside Ubuntu:
#
#   curl -fsSL https://raw.githubusercontent.com/mjmazur/NEOfind/BRANCH/scripts/node_setup.sh | BRANCH=... bash
#   # or, with the repository already cloned:  bash scripts/node_setup.sh
#
# Environment: DEST (default ~/NEOfind), BRANCH (default the repository's
# default branch), REPO.
set -euo pipefail
REPO=${REPO:-https://github.com/mjmazur/NEOfind.git}
DEST=${DEST:-$HOME/NEOfind}

sudo apt-get update
sudo apt-get install -y git python3-venv python3-dev build-essential tmux

if [ ! -d "$DEST/.git" ]; then
  git clone ${BRANCH:+--branch "$BRANCH"} "$REPO" "$DEST"
else
  git -C "$DEST" fetch origin
  [ -n "${BRANCH:-}" ] && git -C "$DEST" checkout "$BRANCH"
  git -C "$DEST" pull --ff-only
fi
cd "$DEST"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# the CPU backend: numba compiles the search kernels on first use
export CUDA_VISIBLE_DEVICES= NEOFIND_PREP_GPU=0
.venv/bin/python -c "import numba, neodetect, neowise.node; print('numba', numba.__version__, '- ready')"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_node.py
echo
echo "Set up in $DEST. Next: copy the assignment file here, then"
echo "  .venv/bin/python -m neowise node init ~/neofind/$(hostname) ASSIGNMENT.json"
echo "  scripts/node_run.sh ~/neofind/$(hostname)     # in tmux, so it keeps running"
