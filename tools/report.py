"""Rebuild summaries directly from all steady-state rows and retain cold samples."""
import argparse
import collections
import csv
import json
import math
from pathlib import Path
import statistics as st

p = argparse.ArgumentParser()
p.add_argument("root", nargs="?", type=Path, default=Path("evidence/runs"))
p.add_argument("--out", type=Path, default=Path("docs"))
args = p.parse_args()
out = args.out
out.mkdir(exist_ok=True, parents=True)


def grouped(path, keys):
    groups = collections.defaultdict(list)
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            groups[tuple(row[k] for k in keys)].append(row)
    return groups


def percentile(x, q):
    return sorted(x)[math.ceil(len(x) * q) - 1]


def table(path, records):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def summarize(size, folder):
    keys = "group batch context length chunk splits backend graph".split()
    result = []
    for path in sorted(folder.glob("*.csv")):
        for config, rows in grouped(path, keys).items():
            r = dict(zip(keys, config))
            keep = [x for x in rows if int(x["trial"]) >= 0]
            if not keep or r["graph"] == "1" and any(int(x["replays"]) == 0 for x in keep):
                raise ValueError(path)
            b, n, l = map(int, (r["batch"], r["context"], r["length"]))
            ttft = [float(x["ttft_ms"]) for x in keep]
            dec = [float(x["decode_ms"]) for x in keep]
            itl = [float(y) for x in keep for y in x["itl_ms"].split()]
            assert len(itl) == (l - 1) * len(keep)
            rates = [1000 * b * (l - 1) / x for x in dec]
            cold = next(x for x in rows if x["trial"] == "-2")
            r.update(
                trials=len(keep),
                cold_ttft=float(cold["ttft_ms"]),
                capture_ms=float(cold["capture_ms"]),
                ttft_ms=st.median(ttft),
                prefill_tps=b * n * 1000 / st.median(ttft),
                tpot_ms=st.median(dec) / (l - 1),
                decode_tps=st.median(rates),
                mean_tps=st.mean(rates),
                std_tps=st.pstdev(rates),
                total_tps=st.median([1000 * b * l / (a + d) for a, d in zip(ttft, dec)]),
                itl_p50=st.median(itl),
                itl_p95=percentile(itl, 0.95),
                itl_p99=percentile(itl, 0.99) if len(itl) >= 100 else "",
                engine_mib=int(keep[0]["peak_alloc"]) / 2**20,
                kv_mib=int(keep[0]["kv_bytes"]) / 2**20,
                weight_mib=int(keep[0]["weight_bytes"]) / 2**20,
                source=path.name,
            )
            result.append({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    table(out / f"{size}.csv", result)
    return result


def draw(size, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for group, label, color in [("0", "FP16", "#185986"), ("128", "W4A16 g128", "#b64427")]:
        common = [
            r
            for r in rows
            if r["group"] == group
            and r["length"] == "32"
            and r["backend"] == "small"
            and r["graph"] == "1"
            and r["splits"] == "8"
            and (r["context"] != "128" or r["trials"] == 4)
        ]
        for ax, key, metric, title, xlabel, ylabel in [
            (axes[0], "context", "decode_tps", "Single request", "Input tokens", "Decode tokens/s"),
            (axes[1], "batch", "decode_tps", "Batched decode", "Batch size", "Total decode tokens/s"),
            (axes[2], "batch", "engine_mib", "Device allocations", "Batch size", "Engine peak (MiB)"),
        ]:
            points = {
                int(r[key]): r[metric]
                for r in common
                if (r["batch"] == "1" if key == "context" else r["context"] == "128")
            }
            x = sorted(points)
            ax.plot(x, [points[k] for k in x], marker="o", lw=2.3, label=label, color=color)
            ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xscale("log", base=2)
            ax.set_xticks(x, labels=x)
            ax.grid(axis="y", alpha=0.2)
    for ax in axes:
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(
        f"Qwen3-{size}    /    RTX 4090    /    32 output tokens, Graph on, 8 KV partitions", fontsize=13
    )
    fig.savefig(out / f"{size}.png", dpi=160)
    plt.close(fig)


if (args.root / "sweep").is_dir():
    summarize("laptop", args.root / "sweep")

for folder in sorted(args.root.glob("sweep-*")):
    size = folder.name[6:]
    result = summarize(size, folder)
    draw(size, result)
    print(size, len(result), "configurations")
for name, keys in [
    ("gemm", "m n k op"),
    ("w4", "n k group backend"),
    ("ops", "length op"),
    ("linear", "m n k op"),
]:
    source = args.root / f"{name}.csv"
    strict = args.root / f"{name}-strict.csv"
    if strict.exists():
        source = strict
    if not source.exists():
        continue
    results = []
    for config, rows in grouped(source, keys.split()).items():
        times = [float(r["us"]) for r in rows]
        record = dict(zip(keys.split(), config))
        record.update(
            samples=len(times),
            median_us=st.median(times),
            mean_us=round(st.mean(times), 5),
            std_us=round(st.pstdev(times), 5),
        )
        if "tflops" in rows[0]:
            record.update(
                tflops=st.median(float(r["tflops"]) for r in rows),
                min_GBs=st.median(float(r["min_GBs"]) for r in rows),
            )
        results.append(record)
    table(out / f"{name}.csv", results)
for path in sorted(args.root.glob("quality*.json")):
    losses = collections.defaultdict(list)
    for r in json.loads(path.read_text()):
        losses[r["group"]].extend(r["losses"])
    print(path.name, [(k, len(v), round(math.exp(st.mean(v)), 4)) for k, v in losses.items()])
