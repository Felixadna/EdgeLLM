#!/usr/bin/env bash
set -eu
mkdir -p runs
source .venv/bin/activate
python tests/http_test.py models/0.6B/128.edge >runs/http.log 2>&1 || tail -10 runs/http.log
for tool in memcheck racecheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 9 build/edgellm-cli --model runs/fixture/0/128.edge --chunk 4 --ids 1,2,3,4,5 --new 18 --graph --splits 4 --w4 small >runs/$tool.log 2>&1 || tail -10 runs/$tool.log
done
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 9 build/test-gpu >runs/leaks.log 2>&1
if command -v nsys >/dev/null;then
    for graph in eager graph;do
        flag=""
        if [ "$graph" = graph ];then flag=--graph;fi
        nsys profile --trace=cuda,cublas --sample=none --cpuctxsw=none --stats=true --force-overwrite=true -o runs/$graph build/edgellm-cli --model models/0.6B/128.edge --ids 10,11,12,13 --new 32 --w4 vector --splits 8 $flag >runs/$graph.log 2>&1 || tail -10 runs/$graph.log
    done
fi
ncu --section LaunchStats --kernel-name residual build/test-gpu >runs/ncu.log 2>&1 || true
echo done