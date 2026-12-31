"""Download pinned public checkpoints without credentials or remote code."""
import hashlib
import sys
from pathlib import Path
import requests

REVS = {
    "0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "4B": "1cfa9a7208912126459214e8b04321603b3df60c",
}


def fetch(size):
    repo = "Qwen/Qwen3-" + size
    dest = Path("models") / size
    dest.mkdir(parents=True, exist_ok=True)
    info = requests.get(
        f"https://huggingface.co/api/models/{repo}/revision/{REVS[size]}?blobs=true", timeout=40
    )
    info.raise_for_status()
    meta = info.json()
    if meta["sha"] != REVS[size]:
        raise ValueError("revision mismatch")
    checks = {
        n: h for h, n in (s.split() for s in Path("tools", size + ".txt").read_text().splitlines())
    }
    for f in sorted(meta["siblings"], key=lambda x: x["size"]):
        name = f["rfilename"]
        if "/" in name or "\\" in name or not name.endswith((".json", ".safetensors")):
            continue
        path = dest / name
        digest = checks[name]
        if path.exists() and path.stat().st_size == f["size"]:
            with path.open("rb") as stream:
                if not digest or hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                    continue
        tmp = path.with_suffix(path.suffix + ".part")
        print("fetch", path, f["size"], flush=True)
        with requests.get(
            f"https://huggingface.co/{repo}/resolve/{REVS[size]}/{name}", stream=True, timeout=90
        ) as r:
            r.raise_for_status()
            h = hashlib.sha256()
            with tmp.open("wb") as out:
                for chunk in r.iter_content(2**20):
                    h.update(chunk)
                    out.write(chunk)
        if tmp.stat().st_size != f["size"] or (digest and h.hexdigest() != digest):
            raise ValueError("bad payload " + name)
        tmp.replace(path)
        print(h.hexdigest(), flush=True)


if __name__ == "__main__":
    for size in sys.argv[1:] or ["0.6B"]:
        fetch(size)
