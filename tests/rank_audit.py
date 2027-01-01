"""Diagnose the strict greedy discrepancy without changing compare.py."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from audit import run_gpu, trace_model, Qwen3ForCausalLM
from compare import reference

torch.set_num_threads(1)
folder = Path("runs/fixture/0")
tokens = [(i * 13 + 5) % 257 for i in range(35)]
ids = torch.tensor([tokens])
hf = Qwen3ForCausalLM.from_pretrained(
    folder, dtype=torch.float32, attn_implementation="eager", local_files_only=True
).eval()
with torch.no_grad():
    for w in hf.parameters():
        w.copy_(w.half().float())
    strict = reference(hf, ids)
    rounded = trace_model(hf, ids)
    gpu = run_gpu(sys.argv[1], folder, 0, tokens, [])
    contig = run_gpu(sys.argv[1], folder, 0, tokens, ["--contiguous", "--unfused"])
    assert strict.keys() == rounded.keys() == gpu.keys() == contig.keys()
    for k in gpu:
        np.testing.assert_array_equal(gpu[k], contig[k])
    t = 13

    def compare(a, b):
        return {k: [float(np.abs(a[k] - b[k]).max()), float(np.abs(a[k][t] - b[k][t]).max())] for k in a}

    def rank(row):
        top = np.argsort(-row, kind="stable")[:5]
        return dict(top5=[[int(i), float(row[i])] for i in top], gap189_221=float(row[189] - row[221]))

    paths = dict(
        fp32=strict["logits"][t],
        final_cast_only=strict["logits"][t].astype("f2").astype("f4"),
        matched=rounded["logits"][t],
        cuda=gpu["logits"][t],
    )
    for key, trace in [("rounded", rounded), ("gpu", gpu)]:
        paths[key + "_before_last_cast"] = hf.lm_head(torch.from_numpy(trace["final"][t])).numpy()
    mismatches = lambda x: np.flatnonzero(x["logits"].argmax(1) != gpu["logits"].argmax(1)).tolist()
    result = dict(
        tokens=tokens,
        t=t,
        strict_mismatches=mismatches(strict),
        matched_mismatches=mismatches(rounded),
        layouts_equal=True,
        ranks={k: rank(v) for k, v in paths.items()},
        strict_cuda_max_all_and_t=compare(strict, gpu),
        matched_cuda_max_all_and_t=compare(rounded, gpu),
    )
    print(json.dumps(result, indent=2))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
