"""Teacher-forced negative log-likelihood on seven fixed, original passages."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("cli")
p.add_argument("folder", type=Path)
p.add_argument("output")
args = p.parse_args()
tok = Tokenizer.from_file(str(args.folder / "tokenizer.json"))
samples = Path("tests/corpus.txt").read_text(encoding="utf8").splitlines()
records = []
for group in (0, 64, 128):
    losses = []
    for i, text in enumerate(samples):
        ids = tok.encode(text).ids
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "trace.bin"
            subprocess.run(
                [
                    args.cli,
                    "--model",
                    str(args.folder / f"{group}.edge"),
                    "--ids",
                    ",".join(map(str, ids[:-1])),
                    "--trace",
                    str(path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            sample = []
            with path.open("rb") as f:
                while header := f.readline():
                    pos, name, n = header.decode().split()
                    if name != "logits":
                        f.seek(int(n) * 2, 1)
                        continue
                    row = np.frombuffer(f.read(int(n) * 2), dtype="<f2").astype("f8")
                    assert len(sample) == int(pos) and np.isfinite(row).all()
                    row -= row.max()
                    sample.append(float(np.log(np.exp(row).sum()) - row[ids[int(pos) + 1]]))
            assert len(sample) == len(ids) - 1
            losses.extend(sample)
            records.append(dict(group=group, sample=i, losses=sample))
    print(group, len(losses), float(np.exp(np.mean(losses))), flush=True)
Path(args.output).write_text(json.dumps(records, indent=2))
