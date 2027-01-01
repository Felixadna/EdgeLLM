"""Fixed-corpus regression. Retain every loss and every target ID."""
import sys, subprocess, json, math, statistics
from pathlib import Path
from tokenizers import Tokenizer

exe, folder, out, *names = sys.argv[1:]
folder = Path(folder)
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
rows = [tok.encode(t).ids for t in Path("tests/corpus.txt").read_text(encoding="utf8").splitlines()]
assert len(rows) == 7 and sum(len(x) - 1 for x in rows) == 314
payload = "".join(" ".join(map(str, r)) + "\n" for r in rows)
for name in names:
    model = folder / (name + ".edge")
    lines = subprocess.check_output([exe, str(model)], input=payload, text=True).splitlines()
    losses = [list(map(float, r.split())) for r in lines]
    assert len(losses) == len(rows) and all(len(l) == len(r) - 1 for r, l in zip(rows, losses))
    ppl = math.exp(statistics.mean(x for l in losses for x in l))
    assert math.isfinite(ppl)
    print(name, ppl, flush=True)
    (out / ("score-" + name + ".json")).write_text(
        json.dumps(dict(ids=rows, losses=losses, ppl=ppl, file_bytes=model.stat().st_size), indent=2)
        + "\n"
    )
