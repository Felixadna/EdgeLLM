"""Build the GitHub diagrams and check headline values against the archived samples."""
import csv
import json
from math import exp
from pathlib import Path
from statistics import median, mean
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


root = Path(__file__).resolve().parents[2]
old = root / "evidence/runs"
new = root / "evidence/final"
dest = Path(__file__).resolve().parent
navy = "#193754"
green = "#00796F"
rust = "#B14727"
grey = "#52687C"
pale = "#E4EAF0"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": navy,
        "axes.labelcolor": grey,
        "xtick.color": grey,
        "ytick.color": navy,
    }
)


def read(path, **keys):
    with path.open(encoding="utf8", newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in keys.items())]


def steady(path, group, chunk, mode, ctx=128, length=32, splits=8):
    rows = read(
        path,
        group=group,
        batch=1,
        context=ctx,
        length=length,
        chunk=chunk,
        splits=splits,
        backend=mode,
        graph=1,
    )
    assert [int(r["trial"]) for r in rows] == list(range(-2, 3 if length == 128 else 5))
    keep = rows[2:]
    assert all(int(r["replays"]) == length - 1 for r in keep)
    return [
        median(float(r["ttft_ms"]) for r in keep),
        median(1000 * (length - 1) / float(r["decode_ms"]) for r in keep),
        median(1000 * length / (float(r["ttft_ms"]) + float(r["decode_ms"])) for r in keep),
        int(keep[0]["weight_bytes"]) / 1e9,
        int(keep[0]["peak_alloc"]) / 2**20,
    ]


def save(fig, name):
    fig.savefig(dest / (name + ".png"), dpi=160, facecolor="white")
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(12, 4.3))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 12), ylim=(0, 4.3))
    ax.axis("off")

    def box(x, y, title, detail, color=navy):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                3.22,
                0.93,
                boxstyle="round,pad=0.04,rounding_size=0.09",
                ec=color,
                fc={navy: "#EFF4F9", green: "#E5F5F1", grey: "#F5F6F8"}[color],
                lw=1,
            )
        )
        ax.text(x + 0.16, y + 0.62, title, color=color, weight="bold", fontsize=12)
        ax.text(x + 0.16, y + 0.23, detail, color=grey, fontsize=9.4)

    def link(x, y, u, v):
        ax.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops=dict(arrowstyle="-|>", lw=1.5, color=grey, shrinkA=0, shrinkB=0),
        )

    for x, label in zip([0.25, 4.38, 8.51], ["01    INPUTS", "02    C++ RUNTIME", "03    CUDA STREAM"]):
        ax.text(x, 3.96, label, color=grey, weight="bold", fontsize=10)
    for y in [2.68, 1.45, 0.22]:
        link(3.57, y + 0.46, 4.28, y + 0.46)
        link(7.70, y + 0.46, 8.41, y + 0.46)
    box(0.25, 2.68, "Offline conversion", "Config + shards → .edge", grey)
    box(0.25, 1.45, "CLI or local worker", "Native BPE or HTTP token IDs", grey)
    box(0.25, 0.22, "Request state", "Length, prefix and page leases", grey)
    box(4.38, 2.68, "Model", "Shapes and weight storage")
    box(4.38, 1.45, "Engine::run", "Chunked prefill or batch decode")
    box(4.38, 0.22, "PagePool", "Physical slots and copy-on-write")
    box(8.51, 2.68, "Linear dispatch", "cuBLAS or fused W4A16", green)
    box(8.51, 1.45, "Transformer layers", "Eager or decode graph replay", green)
    box(8.51, 0.22, "Paged GQA", "KV writes, split and merge", green)
    save(fig, "architecture")


def bars(ax, labels, values, colors, title, unit, fmt):
    b = ax.barh(labels, values, height=0.53, color=colors)
    ax.set_xlim(0, max(values) * 1.36)
    ax.invert_yaxis()
    ax.bar_label(b, labels=[format(v, fmt) for v in values], padding=5, weight="bold")
    ax.set_title(title, loc="left", fontsize=12, weight="bold", color=navy, pad=5)
    ax.set_xlabel(unit, loc="left", fontsize=9)
    ax.set_xticks([])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def headline():
    src = old / "sweep-4B"
    fp = steady(src / "0_1_128_32_64_8_baseline_1.csv", 0, 64, "baseline")
    w4 = steady(src / "hybrid-final.csv", 128, 64, "hybrid")
    assert [round(v, 2) for v in fp] == [29.72, 92.54, 87.73, 8.04, 7725.99]
    assert [round(v, 2) for v in w4] == [46.77, 174.02, 142.25, 2.65, 2630.13]
    assert round((w4[1] / fp[1] - 1) * 100, 1) == 88.1 and round((1 - w4[3] / fp[3]) * 100, 2) == 67.04
    for s, t in [(1, 28.38), (16, 82.04)]:
        assert (
            round(steady(src / f"0_1_512_128_64_{s}_small_1.csv", 0, 64, "small", 512, 128, s)[1], 2)
            == t
        )
    fig, axs = plt.subplots(1, 3, figsize=(12, 2.55))
    fig.subplots_adjust(left=0.075, right=0.99, wspace=0.43, top=0.69, bottom=0.19)
    fig.text(
        0.02,
        0.88,
        "Qwen3-4B    /    RTX 4090    •    1 request, 128 in, 32 out    •    5 steady trials",
        weight="bold",
        fontsize=13,
    )
    for ax, i, title, unit in zip(
        axs,
        [1, 3, 0],
        ["Decode rate", "Weight storage", "Time to first token"],
        ["tokens/s   ·   higher is better", "GB   ·   lower is better", "ms   ·   lower is better"],
    ):
        bars(
            ax, ["FP16", "W4A16"], [fp[i], w4[i]], [navy, rust if i == 0 else green], title, unit, ".2f"
        )
    save(fig, "headline")


def matrices():
    dims = [(2048, 1024), (3072, 1024), (1024, 3072), (4096, 2560)]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    fig.subplots_adjust(left=0.16, right=0.95, top=0.72, bottom=0.16)
    fig.text(
        0.04, 0.90, "W4A16 GEMV    /    RTX 4090    •    M = 1, group 128", weight="bold", fontsize=14
    )
    for i, (op, label, c) in enumerate(
        [
            ("cublas", "FP16 cuBLAS", navy),
            ("w4", "W4 fused scalar", rust),
            ("w4vec", "W4 fused vector", green),
        ]
    ):
        vals = []
        for n, k in dims:
            rows = read(old / "w4-strict.csv", n=n, k=k, group=128, backend=op)
            assert len(rows) == 31
            vals.append(median(float(r["us"]) for r in rows))
        assert round(vals[-1], 2) == [13.31, 15.00, 7.27][i]
        lines = ax.barh(
            [j + (i - 1) * 0.235 for j in range(4)], vals, height=0.205, label=label, color=c
        )
        ax.bar_label(lines, fmt="%.2f", padding=4, fontsize=9)
    ax.set_yticks(range(4), [f"{n} × {k}" for n, k in dims])
    ax.invert_yaxis()
    ax.set_xlim(0, 17)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False)
    ax.set_xlabel("Median latency (µs)   ·   lower is better", loc="left")
    ax.set_ylabel("N × K")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(pale)
    ax.tick_params(length=0)
    save(fig, "matrices")


def laptop():
    results = [
        steady(new / f"sweep/4B-128-{mode}-{chunk}-128_512-1-32.csv", 128, chunk, mode)
        for mode, chunk in [("hybrid", 64), ("hybrid8", 64), ("hybrid", 128), ("hybrid8", 128)]
    ]
    assert round((1 - results[-1][0] / results[0][0]) * 100, 2) == 56.59
    assert round(results[-1][4] - results[0][4], 2) == 12.69
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.55))
    fig.subplots_adjust(left=0.16, right=0.99, wspace=0.50, top=0.71, bottom=0.20)
    fig.text(
        0.03,
        0.88,
        "RTX 3060 Laptop    /    Qwen3-4B g128    •    separate latency and scoring experiments",
        fontsize=13,
        weight="bold",
    )
    bars(
        axs[0],
        ["hybrid  /  64", "hybrid8  /  64", "hybrid  /  128", "hybrid8  /  128"],
        [r[0] for r in results],
        [navy, grey, grey, green],
        "Warm TTFT   ·   128 in, 32 out",
        "ms   ·   labels show backend / chunk size",
        ".2f",
    )
    ppl = []
    extra = []
    for key in ["128", "fit", "v", "down"]:
        data = json.loads((new / f"score-{key}.json").read_text())
        losses = sum(data["losses"], [])
        assert len(losses) == 314
        ppl.append(exp(mean(losses)))
        extra.append(data["file_bytes"])
    assert [round(x, 2) for x in ppl] == [44.21, 44.09, 43.44, 42.84]
    assert extra[-1] - extra[0] == 147865600
    labels = ["g128", "Scale fit", "FP16 V", "FP16 Down"]
    for i, v in enumerate(ppl):
        axs[1].plot(v, i, marker="o", ms=9, color=[navy, grey, grey, green][i])
        axs[1].text(v + 0.07, i, f"{v:.2f}", va="center", weight="bold")
    axs[1].set_yticks(range(4), [f"{n}  (+{(e-extra[0])/1e6:.0f} MB)" for n, e in zip(labels, extra)])
    axs[1].set_ylim(3.5, -0.5)
    axs[1].set_xlim(42.5, 44.75)
    axs[1].set_xticks([42.5, 43, 43.5, 44, 44.5])
    axs[1].set_title(
        "Perplexity   ·   314 targets", loc="left", fontsize=12, color=navy, weight="bold", pad=5
    )
    axs[1].set_xlabel("PPL   ·   lower is better", loc="left", fontsize=9)
    axs[1].spines[:].set_visible(False)
    axs[1].tick_params(length=0)
    axs[1].grid(axis="x", alpha=0.25)
    save(fig, "laptop")
    quality = json.loads((old / "quality4.json").read_text())
    assert [
        round(exp(mean(t for r in quality if r["group"] == g for t in r["losses"])), 2) for g in [0, 128]
    ] == [37.24, 44.21]


if __name__ == "__main__":
    architecture()
    headline()
    matrices()
    laptop()
    print("Four figures regenerated, raw headline checks passed.")
