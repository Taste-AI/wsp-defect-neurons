"""Read the base weights as numpy (bf16 widened to float32) and write an edit submission.

    import sys; sys.path.insert(0, "/task/tools")
    from weights import W, save_edit, tokenizer
    G = W.tensor("model.language_model.layers.16.mlp.gate_proj.weight")     # (3584, 1024) float32
    save_edit({"model.language_model.layers.16.mlp.gate_proj.weight": G2, ...})   # -> /workspace/submission/edit.safetensors

The submission holds FULL replacement tensors (same name, same shape) for every tensor you change, and nothing else.
`rules.validate_edit` and the changed-scalar budget are checked by fwd.apply_edit and again by the verifier.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from model_io import SafetensorsReader

MODEL = Path(os.environ.get("TASK_MODEL_DIR", "/task/model"))
W = SafetensorsReader(str(next(MODEL.glob("*.safetensors"))))
NAMES = [n for n in W.header if not n.startswith("__")]
SUBMISSION = Path(os.environ.get("SUBMISSION_DIR", "/workspace/submission"))


def save_edit(tensors: dict[str, np.ndarray], path: Path | None = None) -> Path:
    from safetensors.numpy import save_file
    path = Path(path or SUBMISSION / "edit.safetensors")
    path.parent.mkdir(parents=True, exist_ok=True)
    for k, v in tensors.items():
        if k not in W.header:
            raise KeyError(k)
        if tuple(v.shape) != tuple(W.shape(k)):
            raise ValueError(f"{k}: shape {v.shape} != {W.shape(k)}")
    save_file({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in tensors.items()}, str(path))
    return path


def tokenizer():
    """Vocabulary lookups without transformers: returns (token -> id, id -> token) from tokenizer.json."""
    tj = json.loads((MODEL / "tokenizer.json").read_text())
    vocab = tj["model"]["vocab"]
    for t in tj.get("added_tokens", []):
        vocab[t["content"]] = t["id"]
    inv = {i: t for t, i in vocab.items()}
    return vocab, inv
