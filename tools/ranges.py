"""Resume large public ModelScope files with bounded parallel range requests."""
import concurrent.futures
import hashlib
import sys
import time
from pathlib import Path
import requests


def download(size, workers=8):
    folder = Path("models") / size
    folder.mkdir(parents=True, exist_ok=True)
    chunk = 16 << 20
    for line in Path("tools", size + ".txt").read_text().splitlines():
        digest, name = line.split()
        if not name.endswith("safetensors"):
            continue
        path = folder / name
        if path.exists():
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == digest:
                    continue
        url = f"https://modelscope.cn/models/Qwen/Qwen3-{size}/resolve/master/{name}"
        with requests.get(url, headers={"Range": "bytes=0-0"}, timeout=30, stream=True) as head:
            total = int(head.headers["Content-Range"].split("/")[-1])
        tmp = path.with_suffix(".safetensors.part")
        tmp.touch()
        start = min(tmp.stat().st_size, total) // chunk * chunk
        # Only a contiguous prefix is trusted on restart. The final SHA is mandatory.
        cursor = tmp.with_suffix(".cursor")
        if cursor.exists():
            start = int(cursor.read_text())
        cursor.write_text(str(start))

        def fetch(off):
            stop = min(total, off + chunk) - 1
            for attempt in range(6):
                try:
                    with requests.get(url, headers={"Range": f"bytes={off}-{stop}"}, timeout=60) as r:
                        if (
                            r.status_code != 206
                            or r.headers["Content-Range"] != f"bytes {off}-{stop}/{total}"
                            or len(r.content) != stop - off + 1
                        ):
                            raise ValueError("invalid range response")
                        with tmp.open("r+b") as out:
                            out.seek(off)
                            out.write(r.content)
                    return stop + 1
                except (requests.RequestException, ValueError, KeyError):
                    if attempt == 5:
                        raise
                    time.sleep(2**attempt)

        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            for end in pool.map(fetch, range(start, total, chunk)):
                cursor.write_text(str(end))
                print(name, end, total, flush=True)
        with tmp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                cursor.write_text("0")
                raise ValueError("digest mismatch")
        tmp.replace(path)
        cursor.unlink()


if __name__ == "__main__":
    download(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
