"""Exercise the bounded SafeTensors reader without a model download."""
from pathlib import Path
import tempfile, sys, struct, json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from convert import read_rows

with tempfile.TemporaryDirectory() as td:
    path = Path(td) / "shard"

    def write(header, payload):
        data = header.encode()
        path.write_bytes(struct.pack("<Q", len(data)) + data + payload)

    for dtype, typ in (("F32", "<f4"), ("F16", "<f2"), ("BF16", "<u2")):
        x = np.array([1, -2, 0.5, 0], dtype="f4")
        data = ((x.view("<u4") >> 16) if dtype == "BF16" else x).astype(typ).tobytes()
        obj = dict(dtype=dtype, shape=[2, 2], data_offsets=[0, len(data)])
        write(json.dumps({"a": obj}), data)
        np.testing.assert_array_equal(np.concatenate(list(read_rows(path, "a", (2, 2), 1))).ravel(), x)
    for bad in [
        json.dumps({"a": dict(obj, data_offsets=[1, 9])}),
        json.dumps({"a": obj, "b": obj}),
        json.dumps({"a": dict(obj, shape=[2, 3])}),
        json.dumps({"a": dict(obj, data_offsets=[0, 7])}),
        '{"a":{},"a":' + json.dumps(obj) + "}",
    ]:
        write(bad, data)
        try:
            list(read_rows(path, "a", (2, 2), 1))
        except ValueError:
            continue
        raise AssertionError(bad)
print("3 storage types and 5 malformed headers OK")
