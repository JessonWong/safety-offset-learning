#!/usr/bin/env bash
# Detached one-command launcher for H100 (helios), mirroring experiments/keyword_overrefusal/bootstrap_helios.sh.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

BASE_DIR=experiments/icml_wrapup
LOG="$BASE_DIR/h100_wrapup.log"
PIDFILE="$BASE_DIR/h100_wrapup.pid"

if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "Already running with PID $(cat "$PIDFILE"). Tail log: tail -f $LOG"
    exit 0
fi

if [[ "${FOREGROUND:-0}" == "1" ]]; then
    exec bash "$BASE_DIR/run_icml_wrapup_h100.sh"
fi

setsid nohup bash "$BASE_DIR/run_icml_wrapup_h100.sh" >> "$BASE_DIR/bootstrap_launcher.log" 2>&1 < /dev/null &
LPID=$!
echo "$LPID" > "$PIDFILE"
sleep 3
if kill -0 "$LPID" 2>/dev/null; then
    echo "Launched ICML wrap-up! PID=$LPID"
    echo "Watch progress: tail -f $LOG"
    echo "When finished, push lightweight results back via:"
    echo "  git add experiments/icml_wrapup && git commit -m 'Add H100 ICML wrap-up results' && git push"
    tail -n 15 "$LOG" 2>/dev/null || true
else
    echo "ERROR: Launcher exited early!" >&2
    cat "$BASE_DIR/bootstrap_launcher.log" "$LOG" 2>/dev/null >&2 || true
    exit 1
fi
