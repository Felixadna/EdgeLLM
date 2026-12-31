#!/usr/bin/env bash
set -euo pipefail
dir=${1:-build}
model=${2:-0.6B}
mkdir -p runs
python tests/fixture.py
python tests/invalid.py "$dir/edgellm-cli"
"$dir/test-batch" runs/fixture/0/{0,128}.edge models/"$model"/{0,128}.edge
status=0
python tests/compare.py "$dir/edgellm-cli" || status=1
python tests/audit.py "$dir/edgellm-cli" "models/$model" "runs/audit-$model" 0 64 128 || status=1
python tests/text.py "$dir/edgellm-cli" "$model" 0 64 128
python tests/quality.py "$dir/edgellm-cli" "models/$model" "runs/quality-$model.json"
exit "$status"