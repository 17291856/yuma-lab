#!/usr/bin/env bash
# Plays the demo commands with pauses so a screen recorder can capture them.
# Run from the app folder:  bash scripts/record_demo.sh
set -e
say() { printf '\n\033[1;36m# %s\033[0m\n' "$1"; sleep 2; }
run() { printf '\033[1;33m$ %s\033[0m\n' "$*"; sleep 1; "$@"; sleep 3; }
say "yuma-lab: stress-test a subnet scoring rule locally (no TAO, no network)"
run python -m pytest -q
say "1. A plain linear scoring rule"
run python -m yumalab audit --score-fn linear --seeds 2 || true
say "2. The same rule with a duplicate-output check"
run python -m yumalab audit --score-fn dedup_linear --seeds 2 || true
say "3. Your own rule: examples/my_subnet.py"
run sed -n '1,30p' examples/my_subnet.py
run python -m yumalab audit --score-fn examples.my_subnet:score --seeds 2 || true
say "4. One Yuma epoch on your own weight and stake matrices"
printf '0.5,0.5\n0.5,0.5\n1.0,0.0\n' > /tmp/W.csv; printf '0.4\n0.4\n0.2\n' > /tmp/S.csv
run python -m yumalab epoch --weights /tmp/W.csv --stake /tmp/S.csv
say "Design sweeps are in results/ (SCORECARD.md and three SVG figures)"
run cat results/SCORECARD.md
