import concurrent.futures
import json
import subprocess
import sys
import time
import urllib.request
from urllib.error import HTTPError, URLError

url = "http://127.0.0.1:18791"
proc = subprocess.Popen(
    [
        sys.executable,
        "tools/server.py",
        "--worker",
        sys.argv[2] if len(sys.argv) > 2 else "build/edgellm-worker",
        "--port",
        "18791",
        "--model",
        sys.argv[1],
        "--context",
        "256",
        "--max-batch-size",
        "4",
    ]
)


def health():
    with urllib.request.urlopen(url + "/health", timeout=5) as response:
        return json.load(response)


def ask(index, stream=False, cancel=False):
    data = dict(
        messages=[dict(role="user", content="请解释什么是 GPU，并说明它有哪些用途。")],
        stream=stream,
        max_tokens=48 if index >= 0 else -1,
    )
    with urllib.request.urlopen(
        url + "/v1/chat/completions", json.dumps(data).encode(), timeout=60
    ) as response:
        if not stream:
            return json.load(response)["choices"][0]["message"]["content"]
        answer = ""
        for line in response:
            if line.startswith(b"data: "):
                if cancel:
                    return
                if line.strip() == b"data: [DONE]":
                    return answer
                answer += json.loads(line[6:])["choices"][0]["delta"].get("content", "")
        raise RuntimeError("incomplete SSE")


try:
    for _ in range(120):
        try:
            health()
            break
        except URLError:
            if proc.poll() is not None:
                raise RuntimeError("server startup")
            time.sleep(0.25)
    else:
        raise RuntimeError("timeout")
    try:
        ask(-1)
        raise AssertionError("bad request accepted")
    except HTTPError as e:
        assert e.code == 400
    first = ask(0)
    assert first and first == ask(0, True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        replies = list(pool.map(lambda i: ask(i, True, i % 3 == 0), range(12)))
    assert sum(s is not None for s in replies) == 8
    assert all(s and "\ufffd" not in s for s in replies if s is not None)
    assert first == ask(0)
    info = health()
    print(info, first)
    assert info["peak_batch"] >= 2 and info["free_pages_at_last_release"] == 64
finally:
    proc.terminate()
    proc.wait(timeout=10)
