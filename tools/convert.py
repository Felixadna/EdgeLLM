"""Offline HF Qwen3 -> little-endian EdgeLLM. Never imports remote code."""
import argparse
import json
import struct
from pathlib import Path
import numpy as np
from safetensors import safe_open


def pack(w, group):
    if group not in (64, 128) or w.ndim != 2 or not w.size or not np.isfinite(w).all():
        raise ValueError("bad matrix")
    n, k = w.shape
    blocks = np.pad(w.astype("f4"), ((0, 0), (0, -k % group))).reshape(n, -1, group)
    peak = np.abs(blocks).max(2)
    s = np.where(peak == 0, 1, np.maximum(peak / 7, 2**-24)).astype("<f2")
    if not np.isfinite(s).all():
        raise OverflowError("scale")
    q = np.rint(blocks / s[:, :, None].astype("f4")).clip(-7, 7)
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


def convert(folder, dst, group=0):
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
            with safe_open(str(path), framework="pt", device="cpu") as f:
                t = f.get_tensor(name)
                if tuple(t.shape) != shape or str(t.dtype) not in (
                    "torch.float16",
                    "torch.float32",
                    "torch.bfloat16",
                ):
                    raise ValueError(name)
                n, k = shape if len(shape) == 2 else (1, shape[0])
                g = group if "_proj.weight" in name else 0
                out.write(struct.pack("<III", n, k, g))
                scales = []
                for part in t.reshape(n, k).split(512):
                    w = part.half().numpy().astype("<f2", copy=False)
                    if not np.isfinite(w).all():
                        raise ValueError(name)
                    if g:
                        u, s = pack(w, g)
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
    args = p.parse_args()
    convert(**vars(args))
