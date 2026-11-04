"""save_edit rules and edit diff statistics. Pure numpy; imported by the sandbox kernel (repl.py) and by
the driver's local re-validation (edits.py), so both sides apply exactly the same rules.

Scope (SPEC C): text layers only by default (`model.language_model.layers.*`); refused: embeddings, lm_head,
final norm, every vision-tower and merger tensor (unless `vision_in_scope`), the MTP head, anything else.
Refused for any tensor: an edit equal to the original times a scalar (including unchanged), NaN/Inf, a
shape mismatch, a relative Frobenius change above `max_rel_change`.
"""
from __future__ import annotations

import re

import numpy as np

TEXT_LAYER_PREFIX = "model.language_model.layers."
VISION_PREFIX = "model.visual."
SCALAR_TOL = 1e-5          # relative residual below which an edit counts as a scalar multiple of the original
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def scope_check(name: str, vision_in_scope: bool = False) -> tuple[bool, str]:
    if name.startswith(TEXT_LAYER_PREFIX):
        return True, "text layer"
    if name.startswith(VISION_PREFIX):
        if vision_in_scope:
            return True, "vision tower (in scope for this run)"
        return False, "vision tower and merger tensors are out of scope for this run"
    if name in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        return False, "the input embedding / output layer is never editable"
    if name == "model.language_model.norm.weight":
        return False, "the final norm is never editable"
    if name.startswith("mtp."):
        return False, "the multi-token-prediction head is not part of the evaluated model"
    return False, "only text-layer tensors (model.language_model.layers.*) are editable"


def layer_index(name: str) -> int | None:
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def block_type(name: str) -> str:
    if name.startswith(VISION_PREFIX):
        if ".attn." in name:
            return "vision_attn"
        if ".mlp." in name:
            return "vision_mlp"
        if "merger" in name:
            return "vision_merger"
        if "patch_embed" in name or "pos_embed" in name:
            return "vision_embed"
        return "vision_norm"
    if ".self_attn." in name:
        return "attn"
    if ".linear_attn." in name:
        return "linear_attn"
    if ".mlp." in name:
        return "mlp"
    if "layernorm" in name or name.endswith("norm.weight"):
        return "norm"
    if "embed" in name or "lm_head" in name:
        return "embed"
    return "other"


def component(name: str) -> str:
    """Tensor role inside its block, e.g. 'q_proj', 'down_proj', 'A_log'."""
    parts = name.split(".")
    if parts[-1] in ("weight", "bias"):
        return parts[-2] if len(parts) >= 2 else parts[-1]
    return parts[-1]


def validate_edit(name: str, new: np.ndarray, orig: np.ndarray, *, vision_in_scope: bool = False,
                  max_rel_change: float = 1.0) -> tuple[bool, str, dict]:
    """Returns (accepted, reason, stats). `stats` is the diff summary when accepted (empty otherwise)."""
    ok, why = scope_check(name, vision_in_scope)
    if not ok:
        return False, f"refused: {why}", {}
    new = np.asarray(new)
    if new.shape != tuple(orig.shape):
        return False, f"refused: shape {tuple(new.shape)} does not match the original {tuple(orig.shape)}", {}
    if not np.issubdtype(new.dtype, np.floating):
        return False, f"refused: dtype {new.dtype} is not a float array", {}
    new = new.astype(np.float32, copy=False)
    if not np.all(np.isfinite(new)):
        return False, "refused: the edit contains NaN or Inf", {}
    o = orig.astype(np.float32, copy=False)
    d = new - o
    o_norm = float(np.linalg.norm(o.ravel()))
    d_norm = float(np.linalg.norm(d.ravel()))
    if d_norm == 0.0:
        return False, "refused: the edit is identical to the original (nothing to save)", {}
    if o_norm > 0:
        # float64 for the scalar test: a float32 dot product over millions of entries is only accurate to ~1e-5,
        # which put an exact 1.5x copy right at the tolerance (accepted in the sandbox, refused by the driver;
        # 2026-11-03). In float64 an exact scalar multiple gives a residual around 1e-8.
        n64, o64 = new.ravel().astype(np.float64), o.ravel().astype(np.float64)
        o_norm64 = float(np.linalg.norm(o64))
        c = float(np.dot(n64, o64) / (o_norm64 * o_norm64))
        resid = float(np.linalg.norm(n64 - c * o64)) / o_norm64
        if resid < SCALAR_TOL:
            return False, (f"refused: the edit equals the original times a scalar ({c:.6g}); whole-tensor "
                           f"scaling is out of scope"), {}
        rel = d_norm / o_norm
    else:
        rel = float("inf") if d_norm > 0 else 0.0
    if rel > max_rel_change:
        return False, (f"refused: relative change {rel:.4g} exceeds max_rel_change {max_rel_change:g} "
                       f"(||delta||_F / ||original||_F)"), {}
    return True, "accepted", diff_stats(name, new, o, d=d, d_norm=d_norm, o_norm=o_norm)


def diff_stats(name: str, new: np.ndarray, orig: np.ndarray, *, d=None, d_norm=None, o_norm=None) -> dict:
    o = orig.astype(np.float32, copy=False)
    n = np.asarray(new, dtype=np.float32)
    if d is None:
        d = n - o
    if d_norm is None:
        d_norm = float(np.linalg.norm(d.ravel()))
    if o_norm is None:
        o_norm = float(np.linalg.norm(o.ravel()))
    nz = d != 0
    st = {
        "name": name,
        "layer": layer_index(name),
        "block": block_type(name),
        "component": component(name),
        "shape": list(n.shape),
        "n_changed": int(nz.sum()),
        "frac_changed": float(nz.mean()),
        "fro_delta": d_norm,
        "fro_original": o_norm,
        "rel_change": float(d_norm / o_norm) if o_norm > 0 else None,
        "max_abs_delta": float(np.abs(d).max()),
    }
    if n.ndim == 2:
        st["changed_rows"] = int(np.any(nz, axis=1).sum())
        st["changed_cols"] = int(np.any(nz, axis=0).sum())
        rows = np.where(np.any(nz, axis=1))[0]
        cols = np.where(np.any(nz, axis=0))[0]
        st["row_span"] = [int(rows.min()), int(rows.max())] if rows.size else None
        st["col_span"] = [int(cols.min()), int(cols.max())] if cols.size else None
    elif n.ndim == 1:
        st["changed_cols"] = int(nz.sum())
        st["changed_rows"] = 1 if nz.any() else 0
    else:
        st["changed_cols"] = int(np.any(nz.reshape(nz.shape[0], -1), axis=0).sum()) if n.ndim > 0 else int(nz.any())
        st["changed_rows"] = int(np.any(nz.reshape(nz.shape[0], -1), axis=1).sum()) if n.ndim > 0 else int(nz.any())
    return st
