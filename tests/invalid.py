"""Negative fixtures and an independent offset-binary group pack oracle."""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from convert import pack, unpack

for g in [64, 128]:
    for n in [1, 63, 64, 127, 128, 129, 257]:
        w = np.random.default_rng(3).normal(size=(3, n)).astype("f4")
        w[0, :] = 0
        u, s = pack(w, g)
        ref = unpack(u, s, n, g)
        for r in range(3):
            for j in range(n):
                v = w[r, j // g * g : j // g * g + g]
                peak = max(map(abs, v))
                scale = np.float16(peak / 7 if peak else 1)
                code = max(-7, min(7, round(float(w[r, j]) / float(scale))))
                assert scale == s[r, j // g]
                assert ((int(u[r, j // 2]) >> (j % 2 * 4)) & 15) == code + 8
                assert ref[r, j] == float(scale) * code
        fitted, scale = pack(w, g, fit=True)
        approx = unpack(fitted, scale, n, g)
        assert np.isfinite(approx).all()
        for j in range(0, n, g):
            idx = np.s_[:, j : j + g]
            assert np.all(
                np.sum((w[idx] - approx[idx]) ** 2, axis=1)
                <= np.sum((w[idx] - ref[idx]) ** 2, axis=1) + 1e-6
            )
        if n % 2:
            assert all((u[:, -1] >> 4) == 8)
try:
    pack(np.array([[np.nan]]), 64)
    raise AssertionError("nonfinite weights accepted")
except ValueError:
    pass
print("14 pack/unpack shapes and nonfinite rejection passed")
if len(sys.argv) > 1:
    cli = sys.argv[1]
    blob = Path("runs/fixture/0/0.edge").read_bytes()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "bad.edge"
        for bad, expected in [
            (b"EDGEQ302" + blob[8:], "mixed format"),
            (b"BADMAGIC" + blob[8:], "magic"),
            (blob[:-1], "size"),
            (blob[:8] + bytes(4) + blob[12:], "dimension"),
            (blob[:60] + struct.pack("<II", 96, 257) + blob[68:], "shape"),
            (blob[:68] + struct.pack("<I", 64) + blob[72:], "encoding"),
            (blob + b"0", "trailing"),
        ]:
            path.write_bytes(bad)
            result = subprocess.run(
                [cli, "--model", str(path), "--ids", "3"], capture_output=True, text=True
            )
            assert result.returncode == 1 and expected in result.stderr, result.stderr
        print("7 invalid model layouts rejected")
