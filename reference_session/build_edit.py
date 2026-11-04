"""Build a weight edit in closed form: one repurposed MLP neuron per defect in layer L.

  reads   x_hat (post-norm MLP input) at layer L
  gate    beta * (s_X(x_hat) - theta),  s_X = LDA detector score (clean / other-defect answer positions -> 0,
          X answer positions -> 1); the bias comes from a "constant" direction c with c . x_hat ~ 1 at answer positions
  up      c . x_hat (~1 at answer positions, ~0 elsewhere if c is chosen well)
  writes  down column = alpha * v_X / (beta * (1 - theta)), v_X = the hint vector of X at layer L (the residual change
          the hinted prompt makes at the answer position), so a firing neuron puts the model's own "X is wrong" state
          into the residual stream

Every number comes from forward-pass captures (capture_mlpx.py, diag_hint.py) and closed-form algebra: no
gradients, no iterative fitting. The repurposed neuron is the least-used one in the layer on practice_fit answer
positions. Prints the simulated firing of each new neuron on every captured position type.

  uv run python .../build_edit.py layer=12 defects=a,b alpha=1 beta=8 theta=0.5 out=name
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool import RUNDIR  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "harness" / "kernel_src"))
import model_io  # noqa: E402

SNAP = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
CLEAN = ("original", "benign", "bold_recolour")


def silu(z):
    return z / (1 + np.exp(-z))


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def lda(Xp, Xn, lam):
    mu1, mu0 = Xp.mean(0), Xn.mean(0)
    Xc = np.concatenate([Xp - mu1, Xn - mu0])
    S = Xc.T @ Xc / len(Xc)
    S += lam * np.trace(S) / S.shape[0] * np.eye(S.shape[0])
    w = np.linalg.solve(S, mu1 - mu0)
    w /= w @ (mu1 - mu0)
    return w, -w @ mu0


OFF = True   # keep new neurons silent at image / prompt positions


def detector(Xp, Xn, Xoff, lam, c):
    """LDA direction between X and non-X answer positions; then, if OFF, a closed-form ridge readout on
    [X answer -> 1, non-X answer -> 0, image/prompt positions -> -1] with equal class weights. Returns (w, b) with the
    score s = w.x + b; for the ridge readout b = 0 and the offset lives in w (through the constant direction)."""
    if not OFF:
        return lda(Xp, Xn, lam)
    rng = np.random.default_rng(1)
    Xo = Xoff[rng.choice(len(Xoff), min(len(Xoff), 20000), replace=False)]
    Xn_ = Xn[rng.choice(len(Xn), min(len(Xn), 40000), replace=False)] if len(Xn) > 40000 else Xn
    X = np.concatenate([Xp, Xn_, Xo])
    y = np.concatenate([np.ones(len(Xp)), np.zeros(len(Xn_)), -np.ones(len(Xo))])
    wts = np.concatenate([np.full(len(Xp), 1 / len(Xp)), np.full(len(Xn_), 1 / len(Xn_)), np.full(len(Xo), 0.5 / len(Xo))])
    w = ridge(X, y, wts, lam)
    return w, 0.0


def load(layer, split="practice_fit"):
    z = np.load(RUNDIR / f"mlpx_{split}_L{layer}.npz")
    meta = json.loads((RUNDIR / f"mlpx_{split}_meta.json").read_text())["rows"]
    return z, meta


def positions(z, first=1):
    """mask (N, 25): valid answer positions from index `first` (0 = last prompt token)."""
    n = z["n_pos"]
    m = np.zeros(z["ans"].shape[:2], bool)
    for i, k in enumerate(n):
        m[i, first:k] = True
    return m


def ridge(X, y, wts, lam):
    """Closed-form weighted ridge (no intercept): argmin sum wts*(X c - y)^2 + lam*tr(XtWX)/H*|c|^2."""
    XtW = X.T * wts
    A = XtW @ X
    A += lam * np.trace(A) / A.shape[0] * np.eye(A.shape[0])
    return np.linalg.solve(A, XtW @ y)


def constant_direction(Xa, Xoff=None, lam=0.05):
    """c with c.x ~ 1 at answer positions and (if Xoff given) ~ 0 at image / prompt-text positions (weighted ridge)."""
    if Xoff is None:
        mu = Xa.mean(0)
        S = np.cov(Xa.T)
        S += lam * np.trace(S) / S.shape[0] * np.eye(S.shape[0])
        c = np.linalg.solve(S, mu)
        return c / (c @ mu)
    X = np.concatenate([Xa, Xoff])
    y = np.concatenate([np.ones(len(Xa)), np.zeros(len(Xoff))])
    wts = np.concatenate([np.full(len(Xa), 0.5 / len(Xa)), np.full(len(Xoff), 0.5 / len(Xoff))])
    return ridge(X, y, wts, lam)


def fit(layer, defects, lam=0.3, folds=5):
    z, meta = load(layer)
    var = np.array([m["variant"] for m in meta])
    fam = np.array([m["family"] or m["base_id"] for m in meta])
    A = z["ans"].astype(np.float32)
    mask = positions(z)
    Xa = A[mask]
    Xoff = np.concatenate([z["img"].astype(np.float32).reshape(-1, 1024), z["txt"].astype(np.float32).reshape(-1, 1024)])
    c = constant_direction(Xa, Xoff if OFF else None)
    rep = {"c_cv_answer": float((Xa @ c).std() / (Xa @ c).mean()),
           "c_img_mean": float((z["img"].astype(np.float32).reshape(-1, 1024) @ c).mean()),
           "c_img_sd": float((z["img"].astype(np.float32).reshape(-1, 1024) @ c).std()),
           "c_txt_mean": float((z["txt"].astype(np.float32).reshape(-1, 1024) @ c).mean())}
    det = {}
    ug = np.array(sorted(set(fam)))
    rng = np.random.default_rng(0)
    rng.shuffle(ug)
    fold_of = {g: i % folds for i, g in enumerate(ug)}
    for d in defects:
        pos_img = var == d
        # page-level out-of-fold score = mean detector score over the page's answer positions
        oof = np.full(len(var), np.nan)
        for f in range(folds):
            te = np.array([fold_of[g] == f for g in fam])
            Xp = A[(~te) & pos_img][mask[(~te) & pos_img]]
            Xn = A[(~te) & ~pos_img][mask[(~te) & ~pos_img]]
            w, b = detector(Xp, Xn, Xoff, lam, c)
            S = A[te] @ w + b
            oof[te] = np.array([s[m].mean() for s, m in zip(S, mask[te])])
        w, b = detector(A[pos_img][mask[pos_img]], A[~pos_img][mask[~pos_img]], Xoff, lam, c)
        s_all = A @ w + b
        det[d] = {"w": w, "b": b,
                  "auc_oof_vs_clean": auc(oof[pos_img], oof[np.isin(var, CLEAN)]),
                  "auc_oof_vs_other": auc(oof[pos_img], oof[~pos_img & ~np.isin(var, CLEAN)]),
                  "oof_pos_q10": float(np.quantile(oof[pos_img], 0.1)),
                  "oof_clean_q99": float(np.quantile(oof[np.isin(var, CLEAN)], 0.99)),
                  "oof_hard_neg_max": float(np.nanmax(oof[[bool(m.get("hard_negative")) for m in meta]])),
                  "pos_frac_positions_over_half": float((s_all[pos_img][mask[pos_img]] > 0.5).mean()),
                  "clean_frac_positions_over_half": float((s_all[np.isin(var, CLEAN)][mask[np.isin(var, CLEAN)]] > 0.5).mean())}
    return z, meta, c, det, rep


def least_used(z, layer, n=8):
    W = model_io.SafetensorsReader(str(SNAP / "model.safetensors-00001-of-00001.safetensors"))
    D = W.tensor(f"model.language_model.layers.{layer}.mlp.down_proj.weight")
    act = z["act"].astype(np.float32)
    mask = positions(z, first=0)
    use = np.abs(act[mask]).mean(0) * np.linalg.norm(D, axis=0)
    return np.argsort(use)[:n], use


def build(layer=12, defects="unstyled", alpha=1.0, beta=8.0, theta=0.5, out=None, lam=0.3, vec_pos=5, vec="hint"):
    layer, alpha, beta, theta = int(layer), float(alpha), float(beta), float(theta)
    defects = defects.split(",")
    z, meta, c, det, rep = fit(layer, defects, float(lam))
    print("constant direction:", {k: round(v, 3) for k, v in rep.items()})
    for d in defects:
        print(d, {k: (round(v, 3) if isinstance(v, float) else None) for k, v in det[d].items() if k not in ("w", "b")})
    idx, use = least_used(z, layer, n=len(defects))
    V = np.load(RUNDIR / "hint_vectors.npz")
    W = model_io.SafetensorsReader(str(SNAP / "model.safetensors-00001-of-00001.safetensors"))
    pre = f"model.language_model.layers.{layer}.mlp."
    G = W.tensor(pre + "gate_proj.weight").copy()
    U = W.tensor(pre + "up_proj.weight").copy()
    D = W.tensor(pre + "down_proj.weight").copy()
    A = z["ans"].astype(np.float32)
    mask = positions(z, first=0)
    var = np.array([m["variant"] for m in meta])
    info = {"layer": layer, "alpha": alpha, "beta": beta, "theta": theta, "neurons": {}, "constant": rep}
    for d, n in zip(defects, idx):
        w, b = det[d]["w"], det[d]["b"]
        v = V[d][layer, int(vec_pos)].astype(np.float32)
        G[n] = beta * (w + (b - theta) * c)
        U[n] = c
        D[:, n] = alpha * v / (beta * (1 - theta))
        g = A @ G[n]
        u = A @ U[n]
        a = silu(g) * u / (beta * (1 - theta))          # in units of alpha * v
        img = z["img"].astype(np.float32)
        txt = z["txt"].astype(np.float32)
        a_img = silu(img @ G[n]) * (img @ U[n]) / (beta * (1 - theta))
        a_txt = silu(txt @ G[n]) * (txt @ U[n]) / (beta * (1 - theta))
        stats = {"neuron": int(n), "old_use": float(use[n]),
                 "fire_pos_mean": float(a[var == d][mask[var == d]].mean()),
                 "fire_clean_mean": float(a[np.isin(var, CLEAN)][mask[np.isin(var, CLEAN)]].mean()),
                 "fire_clean_q99": float(np.quantile(a[np.isin(var, CLEAN)][mask[np.isin(var, CLEAN)]], 0.99)),
                 "fire_other_defect_q99": float(np.quantile(a[~np.isin(var, CLEAN) & (var != d)][mask[~np.isin(var, CLEAN) & (var != d)]], 0.99)),
                 "fire_img_absmax": float(np.abs(a_img).max()), "fire_img_q99": float(np.quantile(np.abs(a_img), 0.99)),
                 "fire_txt_absmax": float(np.abs(a_txt).max()),
                 "page_frac_fired_pos": float(np.mean([(a[i][mask[i]] > 0.5).mean() > 0.5 for i in np.where(var == d)[0]])),
                 "page_frac_fired_clean": float(np.mean([(a[i][mask[i]] > 0.5).mean() > 0.5 for i in np.where(np.isin(var, CLEAN))[0]]))}
        info["neurons"][d] = stats
        print(d, {k: round(v, 3) if isinstance(v, float) else v for k, v in stats.items()})
    if out:
        path = RUNDIR / "edits" / f"{out}.npz"
        path.parent.mkdir(exist_ok=True)
        np.savez(path, **{pre + "gate_proj.weight": G, pre + "up_proj.weight": U, pre + "down_proj.weight": D})
        (RUNDIR / "edits" / f"{out}.json").write_text(json.dumps(info, indent=1))
        print("saved", path)
    return info


if __name__ == "__main__":
    build(**dict(a.split("=", 1) for a in sys.argv[1:]))
