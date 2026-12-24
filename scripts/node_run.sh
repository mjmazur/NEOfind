#!/usr/bin/env bash
# Run a node's campaign (neowise/node.py) around the clock on the CPUs, and
# start it again when it crashes (a segmentation fault, or any exit but a
# clean one).
#
#   scripts/node_run.sh NODE_DIR          # e.g. ~/neofind/meteorwrong
#
# JOBS searches at a time (default 2), each with CPUs/JOBS threads. Stop it
# with Ctrl+C or `neowise campaign stop NODE_DIR`: a clean exit ends it, it
# isn't restarted. Run it again to resume.
#
# After a crash: the searches the crashed run left behind are killed, and the
# campaign starts again after RESTART_DELAY seconds (default 60; doubled for
# each crash in a row within 10 minutes of starting, up to 16x). The visits
# it was searching are searched again. Each crash goes in NODE_DIR/crashes.log
# with the signal and the end of the run's error output; with
# PYTHONFAULTHANDLER the Python stack at the crash is in it too (where it
# happened). All error output is in NODE_DIR/node_stderr.log.
#
# How far it has got (percent done, pace and time left), from another terminal:
#   .venv/bin/python -m neowise node status NODE_DIR [--watch 300]
# Crashes so far:
#   cat NODE_DIR/crashes.log
# Pack the results at any time, also while it runs:
#   .venv/bin/python -m neowise node pack NODE_DIR
{ # all read before it runs: a git pull while it runs doesn't change the running copy
set -uo pipefail
NODE=${1:?usage: scripts/node_run.sh NODE_DIR}
cd "$(dirname "$0")/.."
NODE=$(cd "$NODE" && pwd) || exit 1
export CUDA_VISIBLE_DEVICES= NEOFIND_PREP_GPU=0   # the CPU backend (numba), never a GPU
export PYTHONFAULTHANDLER=1                        # a crash prints the Python stack (searches too: their step logs)
DELAY=${RESTART_DELAY:-60}
CRASHES=$NODE/crashes.log
STDERR=$NODE/node_stderr.log
LAST=$NODE/.last_run_stderr
if [ -n "${NODE_RUN_CMD:-}" ]; then   # for testing this script
  read -r -a RUN <<<"$NODE_RUN_CMD"
else
  RUN=(.venv/bin/python -m neowise campaign run "$NODE" --hours 0-24 --tz '' --no-yield-gpu
       --jobs "${JOBS:-2}" --fetchers "${FETCHERS:-2}" --prefetch "${PREFETCH:-6}")
fi

stopping=0
trap 'stopping=1' INT TERM   # Ctrl+C reaches the campaign too; it stops cleanly and this doesn't restart it

say() { echo "$(date '+%Y-%m-%d %H:%M:%S') node_run: $*" | tee -a "$CRASHES" >&2; }

kill_leftovers() {   # searches of a crashed run (their own process groups) still running
  local f pid any=0
  for f in "$NODE"/running/worker*.pid; do
    [ -e "$f" ] || continue
    pid=$(cat "$f" 2>/dev/null)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM -- "-$pid" 2>/dev/null && any=1 && say "killed a search left running by the crashed run (pid $pid)"
    fi
  done
  if [ $any = 1 ]; then
    sleep 10
    for f in "$NODE"/running/worker*.pid; do
      [ -e "$f" ] || continue
      pid=$(cat "$f" 2>/dev/null)
      [ -n "$pid" ] && kill -KILL -- "-$pid" 2>/dev/null
    done
  fi
  rm -f "$NODE"/running/worker*.pid
}

fast=0
while :; do
  kill_leftovers
  t0=$(date +%s)
  "${RUN[@]}" 2> >(tee "$LAST" >&2)
  rc=$?
  wait 2>/dev/null   # the tee
  cat "$LAST" >> "$STDERR" 2>/dev/null
  ran=$(( $(date +%s) - t0 ))
  if [ $stopping = 1 ] || [ $rc = 0 ]; then
    echo "node_run: the campaign exited cleanly (finished or stopped); not restarting" >&2
    exit 0
  fi
  if grep -q "already running" "$LAST" 2>/dev/null; then
    echo "node_run: another campaign is already running in $NODE; not starting a second" >&2
    exit 1
  fi
  why="exit code $rc"
  [ $rc -gt 128 ] && why="killed by SIG$(kill -l $((rc - 128)) 2>/dev/null || echo $((rc - 128))) (exit code $rc)"
  if [ $ran -lt 600 ]; then fast=$((fast + 1)); else fast=0; fi
  wait_s=$(( DELAY * (1 << (fast > 4 ? 4 : (fast > 0 ? fast - 1 : 0))) ))
  say "campaign crashed after ${ran} s: $why; restarting in ${wait_s} s"
  { echo "---- end of its error output:"; tail -n 40 "$LAST" 2>/dev/null; echo "----"; } >> "$CRASHES"
  sleep "$wait_s" &
  wait $! 2>/dev/null
  if [ $stopping = 1 ]; then echo "node_run: stopped while waiting to restart" >&2; exit 0; fi
done
exit
}
