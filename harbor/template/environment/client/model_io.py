"""Minimal safetensors reader/writer on numpy only (no torch), with bfloat16 support.

Used inside the sandbox kernel (`/model` is read through it) and by the driver locally (re-validation
of edits and assembly of the safetensors bytes sent to the forward service). The format: 8-byte little
endian header length N, N bytes of JSON {name: {dtype, shape, data_offsets:[a,b]}, "__metadata__": {...}},
then the raw tensor bytes.
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np

_DTYPES = {
    "BF16": ("bf16", np.dtype("<u2"), 2),
    "F16": ("f16", np.dtype("<f2"), 2),
    "F32": ("f32", np.dtype("<f4"), 4),
    "F64": ("f64", np.dtype("<f8"), 8),
    "I64": ("i64", np.dtype("<i8"), 8),
    "I32": ("i32", np.dtype("<i4"), 4),
    "I16": ("i16", np.dtype("<i2"), 2),
    "I8": ("i8", np.dtype("<i1"), 1),
    "U8": ("u8", np.dtype("<u1"), 1),
    "BOOL": ("bool", np.dtype("?"), 1),
}


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    """bfloat16 (as uint16 bit patterns) -> float32, exact."""
    u16 = np.ascontiguousarray(u16, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(f32: np.ndarray) -> np.ndarray:
    """float32 -> bfloat16 bit patterns (uint16), round to nearest even; NaN kept as NaN."""
    f32 = np.ascontiguousarray(f32, dtype=np.float32)
    u = f32.view(np.uint32)
    nan = np.isnan(f32)
    rounding_bias = ((u >> 16) & 1) + np.uint32(0x7FFF)
    out = ((u + rounding_bias) >> 16).astype(np.uint16)
    out[nan] = np.uint16(0x7FC0)
    return out


def read_header(path: str | os.PathLike) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n).decode("utf-8"))
    return header, 8 + n


class SafetensorsReader:
    """Random access to one safetensors file through a memmap; tensors come back as float32 for float
    dtypes (bf16 is widened exactly) and as their own dtype otherwise."""

    def __init__(self, path: str | os.PathLike):
        self.path = str(path)
        header, start = read_header(path)
        self.metadata = header.pop("__metadata__", {})
        self.header = header
        self.start = start
        self.names = sorted(header)
        self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")

    def dtype(self, name: str) -> str:
        return _DTYPES[self.header[name]["dtype"]][0]

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self.header[name]["shape"])

    def raw(self, name: str) -> np.ndarray:
        info = self.header[name]
        a, b = info["data_offsets"]
        _, npdt, _ = _DTYPES[info["dtype"]]
        buf = self._mm[self.start + a:self.start + b]
        return buf.view(npdt).reshape(info["shape"])

    def tensor(self, name: str, dtype=np.float32) -> np.ndarray:
        info = self.header[name]
        raw = self.raw(name)
        if info["dtype"] == "BF16":
            out = bf16_to_f32(raw)
        elif info["dtype"] in ("F16", "F32", "F64"):
            out = raw.astype(np.float32)
        else:
            return np.array(raw)
        return out.astype(dtype, copy=False) if dtype is not np.float32 else np.ascontiguousarray(out)

    def nbytes(self, name: str) -> int:
        a, b = self.header[name]["data_offsets"]
        return b - a


def write_safetensors(tensors: dict[str, np.ndarray], dtypes: dict[str, str] | None = None,
                      metadata: dict | None = None) -> bytes:
    """Serialise {name: float32 array} to safetensors bytes. `dtypes[name]` in {"bf16","f32","f16"}
    picks the stored dtype (default bf16: the base checkpoint's dtype)."""
    dtypes = dtypes or {}
    header: dict = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    blobs = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        kind = dtypes.get(name, "bf16")
        if kind == "bf16":
            data = f32_to_bf16(arr.astype(np.float32)).tobytes()
            st = "BF16"
        elif kind == "f16":
            data = arr.astype("<f2").tobytes()
            st = "F16"
        else:
            data = arr.astype("<f4").tobytes()
            st = "F32"
        header[name] = {"dtype": st, "shape": list(arr.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    hjson = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - len(hjson) % 8) % 8
    hjson += b" " * pad
    return struct.pack("<Q", len(hjson)) + hjson + b"".join(blobs)


def find_model_files(root: str | os.PathLike) -> tuple[Path, Path | None]:
    """Locate the checkpoint under `root` whatever the layout (flat snapshot or HF cache): the largest
    *.safetensors file (ties broken by path) and the config.json next to it (or anywhere under root)."""
    root = Path(root)
    cands = sorted(root.rglob("*.safetensors"), key=lambda p: (-p.stat().st_size, str(p)))
    if not cands:
        raise FileNotFoundError(f"no *.safetensors under {root}")
    st = cands[0]
    cfg = st.parent / "config.json"
    if not cfg.exists():
        cfgs = sorted(root.rglob("config.json"))
        cfg = cfgs[0] if cfgs else None
    return st, cfg
