"""Stratified deterministic sample of 32 output rows in every 4B projection."""
import csv, json, sys
from pathlib import Path
import numpy as np
from convert import layout, read_rows, pack, unpack

folder = Path(sys.argv[1])
cfg = json.loads((folder / "config.json").read_text())
shards = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]


def energy(x):
    return float(np.square(x, dtype="f8").sum())


def measure(name, shape):
    path = folder / shards[name]
    if path.resolve().parent != folder.resolve():
        raise ValueError(name)
    n, k = shape
    idx = (np.arange(32) * 2 + 1) * n // 64
    sample = []
    start = 0
    for rows in read_rows(path, name, shape, 256):
        mask = idx[(idx >= start) & (idx < start + len(rows))] - start
        sample.append(rows[mask])
        start += len(rows)
    w = np.concatenate(sample).astype("f4")
    assert w.shape == (32, k)

    def error(g, fit=False):
        u, s = pack(w, g, fit)
        return w - unpack(u, s, k, g)

    groups = w.reshape(-1, 128)
    peak = np.abs(groups).max(1, keepdims=True)
    rms = np.sqrt(np.mean(groups**2, axis=1))
    far = peak[:, 0] >= 4 * rms
    scale = np.where(peak == 0, 1, peak / 7)
    diff = groups - np.rint(groups / scale).clip(-7, 7) * scale
    base = error(128).reshape(-1, 128)
    fit = error(128, True)
    assert energy(fit) <= energy(base) + 1e-10
    return dict(
        layer=name.split(".")[2],
        op=name.split(".")[4],
        n=n,
        k=k,
        sample_rows=len(w),
        energy=energy(w),
        err64=energy(error(64)),
        err128=energy(base),
        err_fit=energy(fit),
        err_scale32=energy(diff),
        outliers=int(far.sum()),
        groups=len(far),
        outlier_err=energy(base[far]),
        outlier_energy=energy(groups[far]),
    )


with Path(sys.argv[2]).open("w", newline="") as f:
    writer = None
    for name, shape in layout(cfg):
        if "_proj." not in name:
            continue
        row = measure(name, shape)
        if writer is None:
            writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
