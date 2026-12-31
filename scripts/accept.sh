#!/usr/bin/env bash
# Run after the sweeps to avoid concurrent timing noise. Use a new build directory.
set -euo pipefail
dir=${1:-verify-build}
mkdir -p runs
GPU=ON bash scripts/build.sh "$dir"
"$dir/edgellm-bench" > runs/w4-strict.csv
"$dir/edgellm-gemm" > runs/gemm-strict.csv
"$dir/test-operators" > runs/ops-final.csv
"$dir/test-batch" runs/fixture/0/{0,128}.edge models/{0.6B,4B}/{0,128}.edge
python tests/invalid.py "$dir/edgellm-cli"
python tests/http_test.py models/0.6B/128.edge "$dir/edgellm-worker" >runs/http-final.log 2>&1
for model in 0.6B 4B; do
    mkdir -p "runs/sweep-$model"
    "$dir/edgellm-throughput" "models/$model/128.edge" 1 128 32 5 64 8 hybrid 1 >"runs/sweep-$model/hybrid-final.csv"
    for group in 0 128; do
        "$dir/edgellm-cli" --model "models/$model/$group.edge" --profile-layer 8 --w4 vector --splits 8 --ids 10,11,12,13 --new 64 >"runs/layer-$model-$group.ids" 2>"runs/layer-$model-$group.jsonl"
    done
done
echo ACCEPT_COMPLETE