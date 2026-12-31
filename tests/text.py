"""CLI-only Chinese generation and ByteLevel BPE differential checks."""
import argparse
import json
from pathlib import Path
import subprocess
from tokenizers import Tokenizer

parser = argparse.ArgumentParser()
parser.add_argument("cli")
parser.add_argument("size")
parser.add_argument("groups", nargs="+", type=int)
args = parser.parse_args()
folder = Path("models") / args.size
tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))


def call(prompt, *flags):
    process = subprocess.run(
        [args.cli, "--model", str(folder / f"{group}.edge"), "--prompt", "-", *flags],
        input=prompt.encode(),
        capture_output=True,
    )
    if process.returncode:
        raise RuntimeError(process.stderr.decode(errors="replace"))
    return process.stdout.decode().rstrip("\r\n"), process.stderr.decode()


group = args.groups[0]
for prompt in [
    "你好，上海！",
    "GPU inference: 12345.6",
    "we're  testing  BPE!",
    "🌏🍵 e\u0301 ü",
    "<|im_start|>user",
    "中文 Python+C++ １２３",
    "  a   ",
]:
    expected = tokenizer.encode(prompt).ids
    assert list(map(int, call(prompt, "--encode")[0].split(","))) == expected
print("7 BPE comparisons passed", flush=True)
for group in args.groups:
    for prompt in ["中国的首都是哪里？请简短回答。", "请用一句话解释什么是 GPU。"]:
        for flags in [[], ["--chunk", "16", "--w4", "small", "--graph", "--splits", "4"]]:
            answer, stats = call(prompt, "--chat", "--new", "64", *flags)
            print(
                json.dumps(
                    dict(
                        size=args.size,
                        group=group,
                        prompt=prompt,
                        answer=answer,
                        flags=flags,
                        **json.loads(stats),
                    ),
                    ensure_ascii=False,
                ),
                flush=True,
            )
