"""Full Qwen3 differential audit, fixed inputs. No sampling in the comparison."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import torch
from transformers import Qwen3ForCausalLM
from compare import read_trace, pack, unpack

TEXT = "The capital of France is Paris. 上海是一座国际化城市。A GPU can process many operations in parallel."
torch.set_num_threads(min(8, os.cpu_count() or 1))


def rounded(x):
    return x.half().float()


@torch.inference_mode()
def trace_model(hf, ids):
    # PyTorch reference with the same activation storage boundaries as the CUDA model.
    model = hf.model
    x = model.embed_tokens(ids)
    cos, sin = model.rotary_emb(x, torch.arange(ids.shape[1])[None, :])

    def rotate(t):
        a, b = t.chunk(2, -1)
        return rounded(t * cos[:, :, None, :] + torch.cat((-b, a), -1) * sin[:, :, None, :])

    def save(name, t):
        result[name] = t.reshape(ids.numel(), -1).numpy()

    result = {}
    save("embed", x)
    d = hf.config.head_dim
    for i, layer in enumerate(model.layers):
        att = layer.self_attn
        norm = rounded(layer.input_layernorm(x))
        q, k, v = [
            rounded(fn(norm)).reshape(1, ids.numel(), -1, d)
            for fn in (att.q_proj, att.k_proj, att.v_proj)
        ]
        qn, kn = rounded(att.q_norm(q)), rounded(att.k_norm(k))
        qr, kr = rotate(qn), rotate(kn)
        repeat = q.size(2) // k.size(2)
        ctx = rounded(
            torch.nn.functional.scaled_dot_product_attention(
                qr.transpose(1, 2),
                kr.repeat_interleave(repeat, 2).transpose(1, 2),
                v.repeat_interleave(repeat, 2).transpose(1, 2),
                is_causal=True,
            )
            .transpose(1, 2)
            .flatten(2)
        )
        residual = rounded(x + rounded(att.o_proj(ctx)))
        z = rounded(layer.post_attention_layernorm(residual))
        ff = layer.mlp
        act = rounded(torch.nn.functional.silu(rounded(ff.gate_proj(z))) * rounded(ff.up_proj(z)))
        mlp = rounded(ff.down_proj(act))
        x = rounded(residual + mlp)
        for key, val in dict(
            input=norm,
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
            save(f"{i}.{key}", val)
    final = rounded(model.norm(x))
    save("final", final)
    save("logits", rounded(hf.lm_head(final)))
    return result


def stats(a, b):
    assert a.shape == b.shape
    delta = np.abs(a - b)
    norm = lambda x: np.linalg.norm(x, axis=1)
    cosine = (a * b).sum(1) / np.maximum(1.0e-20, norm(a) * norm(b))
    return dict(
        shape=list(a.shape),
        dtype="fp16",
        minimum=float(b.min()),
        maximum=float(b.max()),
        mean=float(b.mean()),
        max_abs=float(delta.max()),
        max_relative=float(np.max(delta / np.maximum(1e-4, np.abs(a)))),
        relative_l2=float(np.linalg.norm(delta) / max(1e-20, np.linalg.norm(a))),
        min_cos=float(cosine.min()),
        nonfinite=int((~np.isfinite(b)).sum()),
    )


def top(a, b):
    pred = a.argmax(1)
    actual = b.argmax(1)
    diff = np.flatnonzero(pred != actual)
    first = np.argpartition(a, -5, axis=1)[:, -5:]
    second = np.argpartition(b, -5, axis=1)[:, -5:]
    return dict(
        **stats(a, b),
        top1_errors=len(diff),
        top1_count=len(pred),
        disagreements=[
            dict(
                pos=int(i),
                ref=int(pred[i]),
                gpu=int(actual[i]),
                margin=float(a[i, pred[i]] - a[i, actual[i]]),
            )
            for i in diff
        ],
        top5_overlap=float(np.mean([len(set(x) & set(y)) / 5 for x, y in zip(first, second)])),
    )


def run_gpu(cli, folder, group, tokens, flags):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dump.bin"
        cmd = [
            cli,
            "--model",
            str(folder / f"{group}.edge"),
            "--ids",
            ",".join(map(str, tokens)),
            "--trace",
            str(path),
            *flags,
        ]
        token = int(subprocess.check_output(cmd))
        trace = read_trace(path)
        assert token == trace["logits"][-1].argmax()
        return trace


@torch.inference_mode()
def audit(cli, folder, groups, report):
    torch.set_float32_matmul_precision("highest")
    hf = Qwen3ForCausalLM.from_pretrained(
        folder, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    if (folder / "tokenizer.json").exists():
        from tokenizers import Tokenizer

        tokens = Tokenizer.from_file(str(folder / "tokenizer.json")).encode(TEXT).ids
    else:
        tokens = [(i * 13 + 5) % 257 for i in range(35)]
    ids = torch.tensor([tokens])
    print("input", tokens, flush=True)
    base = hf(ids, use_cache=False).logits[0].numpy()
    baseline = None
    failed = []
    for group in groups:
        # Restore each projection from its original BF16/FP16 file before quantizing again.
        from safetensors import safe_open

        index = folder / "model.safetensors.index.json"
        shards = json.loads(index.read_text())["weight_map"] if index.exists() else {}
        error = energy = 0.0
        for name, w in hf.named_parameters():
            if "_proj.weight" not in name:
                for part in w.split(512):
                    part.copy_(rounded(part))
                continue
            with safe_open(str(folder / shards.get(name, "model.safetensors")), framework="pt") as f:
                raw = f.get_tensor(name)
                for orig, part in zip(raw.split(512), w.split(512)):
                    fit = rounded(orig)
                    if group:
                        u, s = pack(fit.numpy(), group)
                        restored = torch.from_numpy(unpack(u, s, w.shape[1], group))
                        error += float((restored - fit).square().sum())
                        energy += float(fit.square().sum())
                        fit = restored
                    part.copy_(fit)
        ref = trace_model(hf, ids)
        got = run_gpu(cli, folder, group, tokens, [])
        contiguous = run_gpu(cli, folder, group, tokens, ["--contiguous", "--unfused"])
        assert got.keys() == ref.keys() == contiguous.keys()
        modules = {}
        for name, a in ref.items():
            b = got[name]
            np.testing.assert_array_equal(b, contiguous[name])
            modules[name] = stats(a, b)
        # This is a separate precision-matched diagnostic. The original strict
        # float32 fixture comparison remains in compare.py with its own verdict.
        first = next(
            (
                k
                for k, v in modules.items()
                if v["min_cos"] < 0.999 or v["relative_l2"] > 0.025 or v["nonfinite"]
            ),
            None,
        )
        if baseline is None:
            assert group == 0
            baseline = got["logits"]
        gpu = got["logits"]
        loss = lambda a: float(
            torch.nn.functional.cross_entropy(torch.from_numpy(a[:-1]), ids[0, 1:]).exp()
        )
        summary = dict(
            ids=tokens,
            group=group,
            first_failure=first,
            layouts_bitwise_equal=True,
            projection_rel_l2=math.sqrt(error / energy) if energy else 0.0,
            reference=top(ref["logits"], gpu),
            original_hf=top(base, gpu),
            vs_fp16=top(baseline, gpu),
            short_sample_ppl=loss(gpu),
            hf_ppl=loss(base),
        )
        out = Path(report + f"-{group}.json")
        out.write_text(json.dumps(dict(summary=summary, modules=modules), indent=2))
        print(out, first, summary["reference"], summary["short_sample_ppl"], flush=True)
        if first or summary["reference"]["top1_errors"]:
            failed.append(group)
    if failed:
        raise AssertionError(f"precision-matched discrepancies: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cli")
    parser.add_argument("folder", type=Path)
    parser.add_argument("report")
    parser.add_argument("groups", nargs="+", type=int)
    audit(**vars(parser.parse_args()))
