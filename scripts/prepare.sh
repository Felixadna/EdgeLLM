#!/usr/bin/env bash
set -euo pipefail
size=${1:-0.6B}
case "$size" in 0.6B|4B) ;; *) exit 2 ;; esac
dir=models/$size
mkdir -p "$dir"
while read -r hash name; do
    if [ "$name" = "vocab.json" ]; then continue; fi
    file=$dir/$name
    if ! echo "$hash  $file" | sha256sum -c - 2>/dev/null; then
        for url in "https://modelscope.cn/models/Qwen/Qwen3-$size/resolve/master" "https://hf-mirror.com/Qwen/Qwen3-$size/resolve/main"; do
            if curl -fsSL --connect-timeout 10 --retry 2 "$url/$name" -o "$file.part" && echo "$hash  $file.part" | sha256sum -c -; then
                mv "$file.part" "$file"
                break
            fi
        done
        echo "$hash  $file" | sha256sum -c -
    fi
done < tools/$size.txt
python tools/vocab.py "$dir"
export OMP_NUM_THREADS=4
for g in 0 128 64; do
    python tools/convert.py "$dir" "$dir/$g.edge" --group "$g"
    ls -l "$dir/$g.edge"
done