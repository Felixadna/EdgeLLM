"""Release figures derived only from checked CSV summaries."""
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

docs = Path("docs")


def rows(name):
    with (docs / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def lookup(data, metric, **keys):
    matches = [r for r in data if all(r[k] == str(v) for k, v in keys.items())]
    assert len(matches) == 1, keys
    return float(matches[0][metric])


navy = "#194765"
green = "#067d76"
red = "#BD542F"
gray = "#8C9BA9"
plt.rcParams.update(
    {"text.color": "#132D40", "axes.labelcolor": "#365466", "axes.titleweight": "bold", "font.size": 10}
)


def panel(ax, title, labels, values, colors):
    bars = ax.barh(labels, values, color=colors, height=0.62)
    ax.bar_label(bars, labels=[f"{x:,.2f}" for x in values], padding=4, fontsize=9)
    ax.set_xlim(0, max(values) * 1.32)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=11, pad=12)
    ax.tick_params(length=0)
    ax.set_xticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def save(fig, name, title):
    fig.suptitle(title, fontweight="bold", fontsize=14)
    fig.savefig(docs / (name + ".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
gem = rows("gemm")
ops = ["cublas"] + [f"gemm{i}" for i in range(6)]
panel(
    ax[0],
    "4090   /   FP16 GEMM, M = 32",
    ["cuBLAS"] + [f"V{i}" for i in range(6)],
    [lookup(gem, "median_us", m=32, n=4096, k=2560, op=op) for op in ops],
    [navy] + [gray] * 4 + [green, gray],
)
lin = rows("linear")
panel(
    ax[1],
    "3060 Laptop   /   FP16, M = 1",
    ["cuBLAS", "Warp", "4 warps + vec8"],
    [lookup(lin, "median_us", m=1, n=4096, k=2560, op=op) for op in ["cublas", "warp", "cta8"]],
    [navy, gray, green],
)
w4 = rows("w4")
panel(
    ax[2],
    "4090   /   W4 g128, M = 1",
    ["FP16 cuBLAS", "Expand + cuBLAS", "Fused scalar", "Fused vector"],
    [
        lookup(w4, "median_us", n=4096, k=2560, group=128, backend=op)
        for op in ["cublas", "unpack+cublas", "w4", "w4vec"]
    ],
    [navy, red, gray, green],
)
save(
    fig,
    "kernels",
    "Projection latency    /    N = 4096, K = 2560    /    median microseconds, lower is better",
)
fig, ax = plt.subplots(2, 3, figsize=(12, 5.4), layout="constrained")
data = rows("4B")
src = ["0_1_128_32_64_8_baseline_1.csv", "128_1_128_32_64_8_small_1.csv", "hybrid-final.csv"]
for a, (metric, title) in zip(
    ax.flat,
    [
        ("decode_tps", "Decode  ·  tokens/s"),
        ("total_tps", "End to end  ·  tokens/s"),
        ("ttft_ms", "TTFT  ·  ms"),
        ("weight_mib", "Weights  ·  MiB"),
        ("engine_mib", "Engine peak  ·  MiB"),
        ("kv_mib", "Reserved KV  ·  MiB"),
    ],
):
    panel(
        a,
        title,
        ["FP16", "W4 small", "W4 hybrid"],
        [lookup(data, metric, source=x) for x in src],
        [navy, gray, green],
    )
save(
    fig,
    "tradeoffs",
    "Qwen3-4B    /    RTX 4090    /    1 request, 128 in, 32 out, graph on, 8 KV partitions",
)
