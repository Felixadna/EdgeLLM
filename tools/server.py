"""Local JSON/SSE transport. A persistent C++ worker owns all inference and KV."""
import argparse
import http.server
import itertools
import json
import queue
import subprocess
import threading
from pathlib import Path
from tokenizers import Tokenizer


class Job:
    ids = itertools.count(1)

    def __init__(self, prompt, length):
        self.id = next(self.ids)
        self.prompt = prompt
        self.length = length
        self.token = prompt[-1]
        self.out = queue.Queue()
        self.cancel = threading.Event()
        self.count = 0


class Scheduler:
    def __init__(self, args):
        self.pending = queue.Queue(maxsize=64)
        self.batch = args.max_batch_size
        self.worker = subprocess.Popen(
            [args.worker, args.model, str(self.batch), str(args.context)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        hello = self.worker.stdout.readline().split()
        if not hello or hello[0] != "READY":
            raise RuntimeError("C++ worker initialization failed")
        self.stop = {int(hello[1]), 151643}
        self.failed = threading.Event()
        self.peak = 0
        self.pages = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def rpc(self, message):
        print(message, file=self.worker.stdin, flush=True)
        response = self.worker.stdout.readline()
        if not response:
            raise RuntimeError("C++ worker exited")
        return response.split()

    def run(self):
        active = {}
        try:
            while True:
                while len(active) < self.batch:
                    try:
                        job = self.pending.get(block=not active)
                    except queue.Empty:
                        break
                    if job.cancel.is_set():
                        continue
                    active[job.id] = job
                    self.rpc(f"A {job.id} " + " ".join(map(str, job.prompt[:-1])))
                for job in list(active.values()):
                    if job.cancel.is_set():
                        self.pages = int(self.rpc(f"D {job.id}")[1])
                        del active[job.id]
                if not active:
                    continue
                self.peak = max(self.peak, len(active))
                words = self.rpc("B " + " ".join(f"{j.id} {j.token}" for j in active.values()))
                for job, word in zip(list(active.values()), words, strict=True):
                    job.token = int(word)
                    job.count += 1
                    if job.token not in self.stop:
                        job.out.put(job.token)
                    if job.token in self.stop or job.count >= job.length:
                        self.pages = int(self.rpc(f"D {job.id}")[1])
                        del active[job.id]
                        job.out.put("stop" if job.token in self.stop else "length")
        finally:
            self.failed.set()
            for job in active.values():
                job.out.put("error")


def render(data):
    if not isinstance(data, dict) or set(data) - {
        "model",
        "messages",
        "stream",
        "max_tokens",
        "temperature",
    }:
        raise ValueError("unsupported fields")
    if data.get("temperature", 0) != 0 or type(data.get("stream", False)) is not bool:
        raise ValueError("greedy decoding only")
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages required")
    text = ""
    for m in messages:
        if (
            not isinstance(m, dict)
            or m.get("role") not in ("system", "user", "assistant")
            or not isinstance(m.get("content"), str)
        ):
            raise ValueError("invalid message")
        text += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    return text + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Handler(http.server.BaseHTTPRequestHandler):
    def reply(self, code, body):
        raw = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path != "/health":
            return self.reply(404, {})
        self.reply(
            503 if scheduler.failed.is_set() else 200,
            dict(peak_batch=scheduler.peak, free_pages_at_last_release=scheduler.pages),
        )

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.reply(404, {})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                raise ValueError("invalid request length")
            data = json.loads(self.rfile.read(size))
            prompt = tokenizer.encode(render(data)).ids
            count = data.get("max_tokens", 128)
            if type(count) is not int or count < 1 or len(prompt) + count - 1 > args.context:
                raise ValueError("invalid max_tokens or context overflow")
            job = Job(prompt, count)
            if scheduler.failed.is_set():
                return self.reply(503, dict(error="worker unavailable"))
            scheduler.pending.put_nowait(job)
        except (ValueError, TypeError) as exc:
            return self.reply(400, dict(error=str(exc)))
        except queue.Full:
            return self.reply(429, dict(error="queue full"))
        streaming = data.get("stream", False)

        def send(delta, finish=None):
            piece = dict(
                id=f"edge-{job.id}",
                object="chat.completion.chunk",
                choices=[dict(index=0, delta=delta, finish_reason=finish)],
            )
            self.wfile.write(("data: " + json.dumps(piece, ensure_ascii=False) + "\n\n").encode())
            self.wfile.flush()

        try:
            if streaming:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                send(dict(role="assistant"))
            ids = []
            sent = ""
            while True:
                try:
                    item = job.out.get(timeout=1)
                except queue.Empty:
                    if scheduler.failed.is_set():
                        item = "error"
                    else:
                        continue
                if isinstance(item, int):
                    ids.append(item)
                    if streaming:
                        text = tokenizer.decode(ids, skip_special_tokens=False)
                        if not text.endswith("\ufffd") and text != sent:
                            send(dict(content=text[len(sent) :]))
                            sent = text
                else:
                    text = tokenizer.decode(ids, skip_special_tokens=False)
                    if streaming:
                        if len(text) > len(sent):
                            send(dict(content=text[len(sent) :]))
                        send({}, item)
                        self.wfile.write(b"data: [DONE]\n\n")
                    elif item == "error":
                        self.reply(503, dict(error="worker failed"))
                    else:
                        msg = dict(role="assistant", content=text)
                        self.reply(
                            200,
                            dict(
                                id=f"edge-{job.id}",
                                object="chat.completion",
                                choices=[dict(index=0, message=msg, finish_reason=item)],
                                usage=dict(
                                    prompt_tokens=len(prompt),
                                    completion_tokens=job.count,
                                    total_tokens=len(prompt) + job.count,
                                ),
                            ),
                        )
                    return
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            job.cancel.set()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--worker", default="build/edgellm-worker")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--context", type=int, default=2048)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.model.parent / "tokenizer.json"))
    scheduler = Scheduler(args)
    try:
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.serve_forever()
    finally:
        scheduler.worker.stdin.close()
        scheduler.worker.wait()
