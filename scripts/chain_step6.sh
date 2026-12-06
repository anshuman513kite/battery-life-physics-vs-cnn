#!/usr/bin/env bash
# Step 6A chain (Ansh, 16 Nov 2026): wait for the baseline fits (PID given as $1) to exit,
# check they finished without error, and only then start the 65-run network launcher
# (4 threads, set in scripts/launch_step6.py). If the check fails, nothing is launched and
# the reason is written to runs/step6/chain.log.
# Start detached:  setsid nohup bash scripts/chain_step6.sh <baseline pid> > /dev/null 2>&1 < /dev/null &
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python}"   # set PYTHON to use a specific interpreter
B="$ROOT/runs/step6_baselines"
mkdir -p "$ROOT/runs/step6"
LOG="$ROOT/runs/step6/chain.log"
PID="${1:?baseline pid}"
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG"; }
say "chain pid $$ waiting for baseline pid $PID"
while kill -0 "$PID" 2>/dev/null && grep -q fit_baselines "/proc/$PID/cmdline" 2>/dev/null; do sleep 30; done
say "baseline pid $PID has exited"
fail() { say "NOT LAUNCHED: $*"; exit 1; }
tail -n 1 "$B/fit.log" | grep -qx "all baseline fits finished" || fail "fit.log does not end with 'all baseline fits finished' (last line: $(tail -n 1 "$B/fit.log"))"
grep -qiE "traceback|error" "$B/fit.log" && fail "fit.log contains an error or traceback"
n_lines=$(($(wc -l < "$B/fits.csv") - 1))
[ "$n_lines" -eq 240 ] || fail "fits.csv has $n_lines fit lines, expected 240"
n_files=$(find "$B" -name 'preds_test_*.npz' ! -name '*.tmp.npz' | wc -l)
[ "$n_files" -eq 240 ] || fail "$n_files prediction files, expected 240"
say "baselines OK: 240 fits, 240 prediction files; starting the network launcher"
cd "$ROOT"
setsid nohup "$PY" -I scripts/launch_step6.py > runs/step6/launcher.log 2>&1 < /dev/null &
say "network launcher started, pid $!"
