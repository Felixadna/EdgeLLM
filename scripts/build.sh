#!/usr/bin/env bash
set -euo pipefail
dir=${1:-build}
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE="${TYPE:-Release}" -DEDGE_GPU_TESTS="${GPU:-OFF}" -DEDGE_SANITIZE="${SAN:-OFF}"
cmake --build "$dir" --parallel "${JOBS:-4}"
ctest --test-dir "$dir" --output-on-failure