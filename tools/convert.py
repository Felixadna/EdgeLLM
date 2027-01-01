"""Offline HF Qwen3 -> little-endian EdgeLLM. Never imports remote code."""
import argparse
import json
import struct
from pathlib import Path
import numpy as np
import math
import os


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate header key")
    return result


def metadata(src):
    # Only accept the dense floating-point subset used by these checkpoints.
    size = os.fstat(src.fileno()).st_size
    (length,) = struct.unpack("<Q", src.read(8))
    if length > min(100_000_000, size - 8):
        raise ValueError("invalid header length")
    header = json.loads(src.read(length), object_pairs_hook=unique)
    header.pop("__metadata__", None)
    cursor = 0
    for item in sorted(header.values(), key=lambda m: m["data_offsets"]):
        shape = item["shape"]
        unit = {"BF16": 2, "F16": 2, "F32": 4}[item["dtype"]]
        start, end = item["data_offsets"]
        if (
            any(type(d) != int or d < 0 for d in shape)
            or type(start) != int
            or type(end) != int
            or start != cursor
            or end - start != math.prod(shape) * unit
        ):
            raise ValueError("invalid tensor bounds")
        cursor = end
    if cursor != size - 8 - length:
        raise ValueError("invalid payload length")
    return header, 8 + length


def read_rows(path, name, shape, step):
    # Even a metadata-only mmap may exhaust Windows commit for large shards.
    with path.open("rb") as src:
        header, base = metadata(src)
        meta = header[name]
        dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}[meta["dtype"]]
        start, end = meta["data_offsets"]
        n, k = shape if len(shape) == 2 else (1, shape[0])
        if meta["shape"] != list(shape) or end - start != n * k * np.dtype(dtype).itemsize:
            raise ValueError(name)
        src.seek(base + start)
        for i in range(0, n, step):
            rows = min(step, n - i)
            arr = np.fromfile(src, dtype=dtype, count=rows * k).reshape(rows, k)
            if dtype == "<u2":
                arr = (arr.astype("<u4") << 16).view("<f4")
            w = arr.astype("<f2", copy=False)
            if not np.isfinite(w).all():
                raise ValueError(name)
            yield w


def pack(w, group, fit=False):
    if group not in (64, 128) or w.ndim != 2 or not w.size or not np.isfinite(w).all():
        raise ValueError("bad matrix")
    n, k = w.shape
    blocks = np.pad(w.astype("f4"), ((0, 0), (0, -k % group))).reshape(n, -1, group)
    peak = np.abs(blocks).max(2)
    s = np.where(peak == 0, 1, np.maximum(peak / 7, 2**-24)).astype("<f2")
    if not np.isfinite(s).all():
        raise OverflowError("scale")
    q = np.rint(blocks / s[:, :, None].astype("f4")).clip(-7, 7)
    if fit:
        # One least-squares scale update at fixed integer codes, then requantize.
        # Keep the original group whenever rounding the new scale hurts L2.
        dot = lambda a, b: np.einsum("ijk,ijk->ij", a, b)

        def error(codes, scale):
            residual = blocks - codes * scale[:, :, None].astype("f4")
            return dot(residual, residual)

        denom = dot(q, q)
        candidate = np.where(
            denom > 0, np.maximum(dot(blocks, q) / np.maximum(denom, 1), 2**-24), 1
        ).astype("<f2")
        alternative = np.rint(blocks / candidate[:, :, None].astype("f4")).clip(-7, 7)
        use = error(alternative, candidate) < error(q, s)
        s = np.where(use, candidate, s)
        q = np.where(use[:, :, None], alternative, q)
    u = (q.reshape(n, -1)[:, : k + k % 2] + 8).astype("u1")
    return u[:, ::2] | (u[:, 1::2] << 4), s


def unpack(u, s, k, group):
    a = np.stack((u & 15, u >> 4), axis=2).reshape(len(u), -1)
    return (a[:, :k].astype("f4") - 8) * s.repeat(group, axis=1)[:, :k]


def layout(c):
    h, d, f = c["hidden_size"], c["head_dim"], c["intermediate_size"]
    q, b = c["num_attention_heads"] * d, c["num_key_value_heads"] * d
    yield "model.embed_tokens.weight", (c["vocab_size"], h)
    for i in range(c["num_hidden_layers"]):
        for name, shape in [
            ("input_layernorm", (h,)),
            ("self_attn.q_proj", (q, h)),
            ("self_attn.k_proj", (b, h)),
            ("self_attn.v_proj", (b, h)),
            ("self_attn.q_norm", (d,)),
            ("self_attn.k_norm", (d,)),
            ("self_attn.o_proj", (h, q)),
            ("post_attention_layernorm", (h,)),
            ("mlp.gate_proj", (f, h)),
            ("mlp.up_proj", (f, h)),
            ("mlp.down_proj", (h, f)),
        ]:
            yield f"model.layers.{i}.{name}.weight", shape
    yield "model.norm.weight", (h,)
    if not c.get("tie_word_embeddings", False):
        yield "lm_head.weight", (c["vocab_size"], h)


def convert(folder, dst, group=0, fit=False):
    if fit and not group:
        raise ValueError("scale fitting requires quantization")
    folder, dst = Path(folder), Path(dst)
    c = json.loads((folder / "config.json").read_text(encoding="utf8"))
    rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
    if (
        c["model_type"] != "qwen3"
        or c.get("attention_bias")
        or c.get("use_sliding_window")
        or c.get("hidden_act", "silu") != "silu"
        or rope.get("rope_type", "default") != "default"
        or group not in (0, 64, 128)
    ):
        raise ValueError("unsupported architecture")
    theta = rope.get("rope_theta", c.get("rope_theta"))
    if (
        c["num_key_value_heads"] <= 0
        or c["num_attention_heads"] % c["num_key_value_heads"]
        or c["head_dim"] % 2
    ):
        raise ValueError("invalid grouped attention dimensions")
    if not theta:
        raise ValueError("missing rope_theta")
    index = folder / "model.safetensors.index.json"
    shards = json.loads(index.read_text())["weight_map"] if index.exists() else None
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("wb") as out:
        keys = [
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "max_position_embeddings",
        ]
        eos = c.get("eos_token_id")
        if isinstance(eos, list):
            eos = eos[0]
        out.write(
            struct.pack(
                "<8s11I2f",
                b"EDGEQ301",
                *(c[k] for k in keys),
                int(c.get("tie_word_embeddings", False)),
                group,
                0xFFFFFFFF if eos is None else eos,
                c["rms_norm_eps"],
                theta,
            )
        )
        for name, shape in layout(c):
            path = folder / (shards[name] if shards else "model.safetensors")
            if path.resolve().parent != folder.resolve():
                raise ValueError("invalid shard path")
            n, k = shape if len(shape) == 2 else (1, shape[0])
            g = group if "_proj.weight" in name else 0
            out.write(struct.pack("<III", n, k, g))
            scales = []
            for w in read_rows(path, name, shape, 128):
                if g:
                    u, s = pack(w, g, fit)
                    out.write(u.tobytes())
                    scales.append(s)
                else:
                    out.write(w.tobytes())
            for s in scales:
                out.write(s.tobytes())
    tmp.replace(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("dst")
    p.add_argument("--group", type=int, choices=(0, 64, 128), default=0)
    p.add_argument("--fit", action="store_true")
    args = p.parse_args()
    convert(**vars(args))
