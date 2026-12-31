"""Cross-check a fixed token stream against eager PyTorch and the HF model."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch
import torch.nn.functional as F
import numpy as np
from transformers import Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from convert import pack, unpack


def read_trace(path):
    out = {}
    with path.open("rb") as f:
        while line := f.readline():
            t, name, n = line.decode().split()
            a = np.frombuffer(f.read(int(n) * 2), dtype="<f2").astype("f4")
            assert a.size == int(n) and np.isfinite(a).all()
            out.setdefault(name, []).append(a)
            assert len(out[name]) == int(t) + 1
    return {k: np.stack(v) for k, v in out.items()}


@torch.no_grad()
def reference(hf, tokens):
    m = hf.model
    x = m.embed_tokens(tokens)
    traces = {"embed": x}
    pos = torch.arange(tokens.shape[1])[None, :]
    cos, sin = m.rotary_emb(x, pos)

    def rotate(x):
        a, b = x.chunk(2, -1)
        return x * cos[:, :, None, :] + torch.cat((-b, a), -1) * sin[:, :, None, :]

    for i, layer in enumerate(m.layers):
        att = layer.self_attn
        h = layer.input_layernorm(x)
        d = hf.config.head_dim
        q, k, v = [op(h).reshape(1, len(pos[0]), -1, d) for op in (att.q_proj, att.k_proj, att.v_proj)]
        qn, kn = att.q_norm(q), att.k_norm(k)
        qr, kr = rotate(qn), rotate(kn)
        repeat = q.size(2) // k.size(2)
        ctx = (
            F.scaled_dot_product_attention(
                qr.transpose(1, 2),
                kr.repeat_interleave(repeat, 2).transpose(1, 2),
                v.repeat_interleave(repeat, 2).transpose(1, 2),
                is_causal=True,
            )
            .transpose(1, 2)
            .flatten(2)
        )
        residual = x + att.o_proj(ctx)
        mlp = layer.mlp(layer.post_attention_layernorm(residual))
        x = residual + mlp
        for key, val in dict(
            input=h,
            q=q,
            k=k,
            v=v,
            qn=qn,
            kn=kn,
            qr=qr,
            kr=kr,
            attention=ctx,
            residual=residual,
            mlp=mlp,
            hidden=x,
        ).items():
            traces[f"{i}.{key}"] = val
    traces["final"] = m.norm(x)
    traces["logits"] = hf.lm_head(traces["final"])
    full = hf(tokens, use_cache=False).logits
    torch.testing.assert_close(full, traces["logits"], rtol=1e-4, atol=2e-5)
    return {key: v.reshape(tokens.shape[1], -1).numpy() for key, v in traces.items()}


def run(cli, path, group, tokens):
    path = Path(path)
    hf = Qwen3ForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    with torch.no_grad():
        for name, w in hf.named_parameters():
            w.copy_(w.half().float())
            if group and "_proj.weight" in name:
                u, s = pack(w.numpy(), group)
                w.copy_(torch.from_numpy(unpack(u, s, w.shape[1], group)))
    ref = reference(hf, torch.tensor([tokens]))
    report = []
    disagreements = []
    for contiguous in (False, True):
        trace = path / f"{group}-{int(contiguous)}.bin"
        cmd = [
            cli,
            "--model",
            str(path / f"{group}.edge"),
            "--ids",
            ",".join(map(str, tokens)),
            "--trace",
            str(trace),
        ]
        if contiguous:
            cmd += ["--contiguous"]
        result = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE)
        got = read_trace(trace)
        assert got.keys() == ref.keys()
        if not contiguous:
            paged = got
        for name, a in ref.items():
            b = got[name]
            assert a.shape == b.shape
            np.testing.assert_array_equal(paged[name], b)
            err = np.abs(a - b)
            cosine = (a * b).sum(1) / np.maximum(
                1e-12, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            )
            record = dict(
                module=name,
                contiguous=contiguous,
                shape=list(a.shape),
                dtype="fp16",
                minimum=float(b.min()),
                maximum=float(b.max()),
                mean=float(b.mean()),
                max_abs=float(err.max()),
                max_relative=float((err / np.maximum(1e-4, np.abs(a))).max()),
                min_cos=float(cosine.min()),
                finite=bool(np.isfinite(b).all()),
            )
            report.append(record)
            if record["min_cos"] < 0.999 or not np.allclose(a, b, rtol=0.025, atol=0.015):
                raise AssertionError(record)
        pred = got["logits"].argmax(1)
        assert int(result.stdout) == pred[-1]
        expected = ref["logits"].argmax(1)
        for t in np.flatnonzero(pred != expected):
            row = ref["logits"][t]
            a, b = expected[t], pred[t]
            disagreements.append(
                dict(
                    t=int(t),
                    expected=int(a),
                    actual=int(b),
                    contiguous=contiguous,
                    ref_logits=[float(row[a]), float(row[b])],
                    gpu_logits=got["logits"][t, [a, b]].tolist(),
                )
            )
        report[-1]["top1_mismatches"] = int(np.sum(pred != expected))
        report[-1]["top5_overlap"] = float(
            np.mean(
                [
                    len(set(a) & set(b)) / 5
                    for a, b in zip(ref["logits"].argsort(1)[:, -5:], got["logits"].argsort(1)[:, -5:])
                ]
            )
        )
    (path / f"{group}-report.json").write_text(json.dumps(report, indent=2))
    print(
        path, group, len(report), "comparisons", max(r["max_abs"] for r in report), "max abs", flush=True
    )

    if disagreements:
        print("Greedy mismatch", disagreements, flush=True)
    return len(disagreements)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cli")
    args = p.parse_args()
    torch.set_num_threads(1)
    failures = 0
    for tied in (0, 1):
        for group in (0, 64, 128):
            failures += run(
                args.cli, f"runs/fixture/{tied}", group, [(i * 13 + 5) % 257 for i in range(35)]
            )

    if failures:
        raise AssertionError(f"{failures} greedy mismatches across both layouts")
