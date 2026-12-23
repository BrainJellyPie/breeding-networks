"""Convert the published weights of PVTv2-B0 to a file that contains tensors only.

Usage: python convert_weights.py INPUT OUTPUT"""

import pickle
import struct
import sys
from collections import OrderedDict

import numpy as np
import torch

TYPES = {
    "FloatStorage": np.float32,
    "LongStorage": np.int64,
    "HalfStorage": np.float16,
    "IntStorage": np.int32,
}


class TensorReference:

    def __init__(s, st, off, size, stride):
        s.a = st, off, size, stride


class TensorUnpickler(pickle.Unpickler):
    """Reader that accepts tensors and plain containers."""

    def __init__(s, f):
        super().__init__(f)
        s.st = {}

    def find_class(s, m, n):
        if (m, n) == ("collections", "OrderedDict"):
            return OrderedDict
        if (m, n) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda st, off, size, stride, *a: TensorReference(st, off, size, stride)
        if m == "torch" and n in TYPES:
            return n
        raise pickle.UnpicklingError(f"unsupported type: {m}.{n}")

    def persistent_load(s, p):
        kind, typ, key, loc, n = p[:5]
        assert kind == "storage"
        return s.st.setdefault(key, dict(type=TYPES[typ], n=n))


def load(path):
    """Read all tensors of the file."""
    with open(path, "rb") as f:
        assert TensorUnpickler(f).load() == 119547037146038801333356, "unknown file format"
        TensorUnpickler(f).load()
        TensorUnpickler(f).load()
        u = TensorUnpickler(f)
        d = u.load()
        keys = TensorUnpickler(f).load()
        for k in keys:
            n = struct.unpack("<q", f.read(8))[0]
            t = u.st[k]
            assert n == t["n"]
            t["data"] = np.frombuffer(f.read(n * np.dtype(t["type"]).itemsize), t["type"])
    return OrderedDict(
        (
            k,
            torch.from_numpy(
                np.lib.stride_tricks.as_strided(
                    r.a[0]["data"][r.a[1] :], r.a[2], [q * r.a[0]["data"].itemsize for q in r.a[3]]
                ).copy()
            ),
        )
        for k, r in d.items()
    )


if __name__ == "__main__":
    d = load(sys.argv[1])
    torch.save(d, sys.argv[2])
    print(len(d), "tensors,", sum(v.numel() for v in d.values()), "numbers")
