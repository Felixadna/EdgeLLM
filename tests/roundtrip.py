"""Compare converter output to existing trusted pre-release files byte for byte."""
import hashlib, json, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from convert import convert


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


results = {}
with tempfile.TemporaryDirectory() as td:
    for folder in (Path("runs/fixture/0"), Path("models/0.6B"), Path("models/4B")):
        for g in [128] if folder.name == "4B" else [0, 64, 128]:
            tmp = Path(td) / "copy.edge"
            convert(folder, tmp, g)
            src = folder / f"{g}.edge"
            value = digest(tmp)
            assert digest(src) == value, src
            print(src, value, flush=True)
            results[src.as_posix()] = value
Path(sys.argv[1]).write_text(json.dumps(results, indent=2) + "\n")
