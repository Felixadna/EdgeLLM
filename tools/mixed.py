"""Controlled Qwen3-4B sensitivity ablations on top of the original g128 file."""
import json, struct, sys
from pathlib import Path
from convert import read_rows, layout

folder = Path(sys.argv[1])
cfg = json.loads((folder / "config.json").read_text())
assert (cfg["num_hidden_layers"], cfg["hidden_size"], cfg["intermediate_size"]) == (36, 2560, 9728)
shards = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
for variant in ("v", "down"):
    dest = folder / (variant + ".edge")
    tmp = dest.with_suffix(".edge.tmp")
    with (folder / "128.edge").open("rb") as src, tmp.open("wb") as dst:
        header = src.read(60)
        assert header[:8] == b"EDGEQ301" and struct.unpack_from("<I", header, 44)[0] == 128
        dst.write(b"EDGEQ302" + header[8:])
        for name, shape in layout(cfg):
            dims = src.read(12)
            n, k, g = struct.unpack("<III", dims)
            assert (n, k) == (shape if len(shape) == 2 else (1, shape[0]))
            assert g == (128 if "_proj.weight" in name else 0)
            size = n * ((k + 1) // 2 + 2 * ((k + 127) // 128)) if g else 2 * n * k
            keep = (variant == "v" and ".v_proj." in name) or (
                variant == "down"
                and ".down_proj." in name
                and int(name.split(".")[2]) in (0, 12, 23, 35)
            )
            if keep:
                src.seek(size, 1)
                dst.write(struct.pack("<III", n, k, 0))
                shard = folder / shards[name]
                if shard.resolve().parent != folder.resolve():
                    raise ValueError("invalid path")
                for rows in read_rows(shard, name, shape, 128):
                    dst.write(rows.tobytes())
            else:
                dst.write(dims)
                while size:
                    data = src.read(min(8 << 20, size))
                    if not data:
                        raise EOFError(name)
                    dst.write(data)
                    size -= len(data)
        assert not src.read(1)
    tmp.replace(dest)
    print(variant, dest.stat().st_size, flush=True)
