"""Export Qwen ByteLevel BPE. Pair ranks are independent of token IDs."""
import json
from pathlib import Path
import struct
import sys


def export(path):
    doc = json.loads((path / "tokenizer.json").read_text(encoding="utf8"))
    model = doc["model"]
    assert model["type"] == "BPE" and doc["normalizer"]["type"] == "NFC"
    pattern = doc["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    mapping = {chr(x): x for x in visible}
    for i, b in enumerate(sorted(set(range(256)) - set(visible))):
        mapping[chr(256 + i)] = b
    ids = model["vocab"]
    vocab = {i: bytes(mapping[c] for c in word) for word, i in ids.items()}
    for t in doc["added_tokens"]:
        vocab[t["id"]] = t["content"].encode()
    with (path / "tokenizer.bin").open("wb") as f:

        def ints(*values):
            f.write(struct.pack("<" + "I" * len(values), *values))

        def blob(value):
            ints(len(value))
            f.write(value)

        f.write(b"EDGEBPE1")
        blob(pattern.encode())
        ints(len(ids), len(vocab), len(model["merges"]))
        for i in range(len(vocab)):
            blob(vocab[i])
        for rule in model["merges"]:
            a, b = rule if isinstance(rule, list) else rule.split(" ")
            ints(ids[a], ids[b], ids[a + b])


if __name__ == "__main__":
    for directory in sys.argv[1:]:
        export(Path(directory))
