#!/usr/bin/env bash
set -euo pipefail
size=${1:-0.6B}
bin=${BIN:-build}/edgellm-throughput
out=${OUT:-runs/sweep-$size}
mkdir -p "$out"
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv > "$out/device.txt"
run() {
    local group=$1 batches=$2 ctx=$3 length=$4 reps=$5 chunk=$6 splits=$7 mode=$8 graph=$9
    local id=${group}_${batches}_${ctx}_${length}_${chunk}_${splits}_${mode}_$graph
    echo "$id"
    "$bin" "models/$size/$group.edge" "$batches" "$ctx" "$length" "$reps" "$chunk" "$splits" "$mode" "$graph" > "$out/$id.csv"
}
for g in 0 128; do
    run "$g" 1 128 32 5 64 1 baseline 0
    run "$g" 1 128 32 5 64 1 baseline 1
    run "$g" 1 128 32 5 64 1 unfused 0
    run "$g" 1 128 32 5 64 1 contiguous 0
    run "$g" 1 128 32 5 64 8 baseline 1
done
run 128 1 128 32 5 64 1 explicit 0
run 128 1 128 32 5 64 1 vector 0
run 128 1 128 32 5 64 8 small 1
run 64 1 128 32 5 64 8 small 1
for g in 0 128; do
    run "$g" 1,2,4,8,16 128 32 4 64 8 small 1
    run "$g" 1 512,1024,2048 32 3 64 8 small 1
    run "$g" 1 512 128 3 64 1 small 1
    run "$g" 1 512 128 3 64 16 small 1
    run "$g" 1 128 256 2 64 8 small 1
done
if [[ ${HYBRID:-0} == 1 ]]; then
    run 128 1 128 32 5 64 8 hybrid 1
    run 128 1 512 128 3 64 16 hybrid 1
fi
if [[ ${LONG:-0} == 1 ]]; then
    for g in 0 128; do run "$g" 1 4096,8192,16384 32 3 128 32 small 1; done
fi