"""Offline audit. Run from the project root with ordinary Python (asserts enabled)."""
import csv, json, math, statistics
from pathlib import Path


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


old = Path("evidence/runs")
final = Path("evidence/final")
for ext in ("*.txt", "*.log", "*.json", "*.jsonl", "*.csv"):
    files = list(old.rglob(ext))
    for f in files:
        data = f.read_text(encoding="utf8")
        assert data.strip(), f
        if ext == "*.json":
            json.loads(data)
        if ext == "*.jsonl":
            for line in data.splitlines():
                json.loads(line)
        if ext == "*.csv":
            rows = read(f)
            assert rows and all(None not in r and None not in r.values() for r in rows), f
    print(ext, len(files))
for size in ["0.6B", "4B"]:
    raw = [r for f in (old / ("sweep-" + size)).glob("*.csv") for r in read(f)]
    print(size, len(raw), sum(int(x["trial"]) >= 0 for x in raw))
    for group in ("0", "64", "128"):
        rows = [r for r in raw if r["group"] == group]
        print(group, *(sorted({int(r[k]) for r in rows}) for k in ("context", "length", "batch")))
rank = json.loads((final / "rank.json").read_text())
assert rank["strict_mismatches"] == [13] and not rank["matched_mismatches"] and rank["layouts_equal"]
assert rank["matched_cuda_max_all_and_t"]["0.input"] == [0, 0]
assert rank["ranks"]["cuda"]["top5"] == rank["ranks"]["matched"]["top5"]
files = sorted((final / "sweep").glob("*.csv"))
assert len(files) == 7
seen = {}
total = warm = 0
for path in files:
    for r in read(path):
        total += 1
        l = int(r["length"])
        assert l == 32 and len(r["ids"].split()) == l
        times = [float(x) for x in r["itl_ms"].split()]
        assert len(times) == l - 1 and abs(sum(times) - float(r["decode_ms"])) < 0.001
        if int(r["trial"]) < 0:
            warm += 1
            continue
        assert int(r["replays"]) == l - 1 and float(r["capture_ms"]) == 0
        key = (path.name.split("-")[0], r["group"], r["batch"], r["context"], r["chunk"])
        assert r["ids"] == seen.setdefault(key, r["ids"]), key
print("3060", total, "steady", total - warm, "same first-request IDs at fixed chunk")
linear = read(final / "linear.csv")
assert len(linear) == (4 * 22 + 12) * 15
assert all(float(r["us"]) > 0 for r in linear)
print(len(linear), "linear Event groups")
rows = read(final / "sensitivity.csv")
assert len(rows) == 252 and all(float(r["err_fit"]) <= float(r["err128"]) for r in rows)


def rel(rows, key="err128"):
    s = lambda k: sum(float(r[k]) for r in rows)
    return 100 * math.sqrt(s(key) / s("energy"))


for key in ["err64", "err128", "err_fit", "err_scale32"]:
    print(key, rel(rows, key))
for op in sorted({r["op"] for r in rows}):
    print(op, rel([r for r in rows if r["op"] == op]))
by_layer = [rel([r for r in rows if int(r["layer"]) == i]) for i in range(36)]
print(
    "layer extremes",
    min(by_layer),
    by_layer.index(min(by_layer)),
    max(by_layer),
    by_layer.index(max(by_layer)),
)
s = lambda k: sum(float(r[k]) for r in rows)
print(
    "outlier fraction, relative errors",
    s("outliers") / s("groups"),
    math.sqrt(s("outlier_err") / s("outlier_energy")),
    math.sqrt((s("err128") - s("outlier_err")) / (s("energy") - s("outlier_energy"))),
)
scores = {}
for f in sorted(final.glob("score-*.json")):
    obj = json.loads(f.read_text())
    scores[f.stem] = obj
    losses = [x for row in obj["losses"] for x in row]
    assert len(losses) == 314 and len(obj["ids"]) == len(obj["losses"]) == 7
    assert all(len(x) == len(y) + 1 for x, y in zip(obj["ids"], obj["losses"]))
    assert obj["ids"] == scores["score-128"]["ids"]
    assert abs(math.exp(statistics.mean(losses)) - obj["ppl"]) < 1e-9
    print(
        f.name,
        obj["ppl"],
        "vs g128, lower loss passages",
        sum(sum(a) < sum(b) for a, b in zip(obj["losses"], scores["score-128"]["losses"])),
    )
assert len(scores) == 4
assert len(json.loads((final / "roundtrip.json").read_text())) == 7
