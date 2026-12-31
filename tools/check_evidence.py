"""Check saved experiment invariants without loading a model or importing torch."""
import csv
import json
import math
import statistics
from pathlib import Path

root = Path("evidence/runs")
for name, tag, layers in [("0.6B", "06", 28), ("4B", "4", 36)]:
    for group in (0, 64, 128):
        data = json.loads((root / f"q{tag}-{group}.json").read_text())
        summary = data["summary"]
        assert summary["group"] == group and summary["layouts_bitwise_equal"]
        assert summary["reference"]["top1_errors"] == 0
        assert len(summary["ids"]) == summary["reference"]["top1_count"] == 22
        assert len(data["modules"]) == 12 * layers + 3
        for item in data["modules"].values():
            assert item["min_cos"] >= 0.999 and item["relative_l2"] <= 0.025 and not item["nonfinite"]
    samples = json.loads((root / f"quality{tag}.json").read_text())
    assert len(samples) == 21
    for group in (0, 64, 128):
        losses = [v for s in samples if s["group"] == group for v in s["losses"]]
        assert len(losses) == 314 and all(math.isfinite(x) for x in losses)
        print(name, group, "PPL", round(math.exp(statistics.mean(losses)), 4))
    text = (root / f"text{tag}.log").read_text(encoding="utf8").splitlines()
    cases = [json.loads(r) for r in text[1:]]
    assert len(cases) == 12
    for a, b in zip(cases[::2], cases[1::2]):
        assert a["prompt"] == b["prompt"] and a["group"] == b["group"]
        assert a["answer"] and a["answer"] == b["answer"]
        assert b["graph_replays"] > 0 or b["generated"] <= 2
    folder = root / ("sweep-" + name)
    count = 0
    for f in folder.glob("*.csv"):
        with f.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert rows and any(int(row["trial"]) >= 0 for row in rows), f
        for r in rows:
            n = int(r["length"])
            times = list(map(float, r["itl_ms"].split()))
            assert len(r["ids"].split()) == n and len(times) == n - 1
            assert abs(sum(times) - float(r["decode_ms"])) < 0.001
            if int(r["trial"]) >= 0 and int(r["graph"]):
                assert int(r["replays"]) >= n - 1
            count += 1
    for group in (0, 128):
        runs = []
        for graph in (0, 1):
            with (folder / f"{group}_1_128_32_64_1_baseline_{graph}.csv").open() as f:
                runs.append([r["ids"] for r in csv.DictReader(f)])
        assert len(runs[0]) == 7 and runs[0] == runs[1]
    print(name, count, "raw rows, eager and graph baseline token sequences equal")
