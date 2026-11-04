"""Closed-form AND-neuron edit (v2). One repurposed SwiGLU neuron per defect X in layer L:

  out_n = silu(gate_n . x) * (up_n . x) * down_n
  gate_n . x = beta * (s_X(x) - theta * c(x))   s_X: "this page has defect X" readout, c: ~1 at answer positions
  up_n . x   = r(x)                             r: "the answer is starting" readout, ~1 at answer index <= K, ~0 later
  down_n     = alpha * v_X / silu(beta*(1-theta)) v_X: the model's own residual change when the prompt says X is wrong

So the neuron writes the model's "X is the problem" state once, at the start of the answer, on pages where the model's
own residual already carries X, and stays silent elsewhere (multiplicative AND from the SwiGLU product).
All readouts are closed-form weighted ridge regressions on forward-pass captures (capture_mlpx.py); v_X from
diag_hint.py. No gradients, no iterative fitting. Neurons repurposed: least-used in the layer.

  uv run python .../build_v2.py layer=16 K=0 defects=a,b alpha=4 beta=8 theta=0.5 vec_pos=0 out=name
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_edit import CLEAN, SNAP, auc, least_used, load, ridge, silu  # noqa: E402
from tool import RUNDIR  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "harness" / "kernel_src"))
import model_io  # noqa: E402


KFIT = None   # if set: gate positives only at answer index <= KFIT (identical opener text), negatives at every
              # answer index of the other pages (so text content cannot stand in for the image)


def readouts(z, meta, defects, K, lam=0.01, holdout_fold=None, folds=5):
    """Fit c (answer constant), r (early position) and s_X (defect at early positions) on all families except
    `holdout_fold` (None = all)."""
    var = np.array([m["variant"] for m in meta])
    fam = np.array([m["family"] or m["base_id"] for m in meta])
    rng = np.random.default_rng(1)
    ug = np.array(sorted(set(fam)))
    rng.shuffle(ug)
    fold = np.array([{g: i % folds for i, g in enumerate(ug)}[g] for g in fam])
    tr = np.ones(len(var), bool) if holdout_fold is None else fold != holdout_fold
    A = z["ans"].astype(np.float32)
    n = z["n_pos"]
    P = A.shape[1]
    valid = np.arange(P)[None, :] < n[:, None]
    early = (np.arange(P)[None, :] <= K) & valid
    off = np.concatenate([z["img"].astype(np.float32)[tr].reshape(-1, 1024), z["txt"].astype(np.float32)[tr].reshape(-1, 1024)])
    off = off[rng.choice(len(off), min(20000, len(off)), replace=False)]

    def fitw(groups):
        X = np.concatenate([g[0] for g in groups])
        y = np.concatenate([np.full(len(g[0]), g[1]) for g in groups])
        w8 = np.concatenate([np.full(len(g[0]), g[2] / len(g[0])) for g in groups])
        return ridge(X, y, w8, lam)

    Xa = A[tr][valid[tr]]
    c = fitw([(Xa, 1.0, 0.5), (off, 0.0, 0.5)])
    r = fitw([(A[tr][early[tr]], 1.0, 1.0), (A[tr][valid[tr] & ~early[tr]], 0.0, 1.0), (off, 0.0, 0.5)])
    s = {}
    for d in defects:
        isX = (var == d)[:, None]
        if KFIT is None:
            pos = A[tr][(isX & early)[tr]]
            neg = A[tr][(~isX & early)[tr]]
        else:
            fitpos = (np.arange(P)[None, :] <= KFIT) & valid
            pos = A[tr][(isX & fitpos)[tr]]
            neg = A[tr][(~isX & valid)[tr]]
            if len(neg) > 60000:
                neg = neg[rng.choice(len(neg), 60000, replace=False)]
        s[d] = fitw([(pos, 1.0, 1.0), (neg, 0.0, 1.0), (off, -1.0, 0.5)])
    return {"c": c, "r": r, "s": s, "var": var, "fold": fold, "early": early, "valid": valid, "A": A}


def simulate(R, d, beta, theta):
    """Neuron firing (in units of alpha * v) at every captured answer position."""
    A = R["A"]
    g = beta * (A @ R["s"][d] - theta * (A @ R["c"]))
    return silu(g) * (A @ R["r"]) / silu(beta * (1 - theta))


def build(layer=16, K=0, defects="unstyled", alpha=4.0, beta=8.0, theta=0.5, vec_pos=0, out=None, lam=0.01,
          fire=0.5, alphas="", vecs="", vecfile="hint_vectors2.npz", kfit=None, thetas=""):
    global KFIT
    KFIT = int(kfit) if kfit not in (None, "") else None
    th_of = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in thetas.split(",") if kv}
    layer, K, alpha, beta, theta, vec_pos, fire = int(layer), int(K), float(alpha), float(beta), float(theta), int(vec_pos), float(fire)
    defects = defects.split(",")
    z, meta = load(layer)
    # out-of-fold firing (detector honesty): fit on 4 folds, simulate on the 5th
    var = np.array([m["variant"] for m in meta])
    oof = {d: np.zeros(len(var)) for d in defects}
    for f in range(5):
        R = readouts(z, meta, defects, K, float(lam), holdout_fold=f)
        te = R["fold"] == f
        for d in defects:
            a = simulate(R, d, beta, th_of.get(d, theta))
            oof[d][te] = np.array([a[i][R["valid"][i]].max() for i in np.where(te)[0]])
    clean = np.isin(var, CLEAN)
    hard = np.array([bool(m.get("hard_negative")) for m in meta])
    report = {}
    for d in defects:
        x = oof[d]
        report[d] = {"fires_on_X_pages": float((x[var == d] > fire).mean()),
                     "fires_on_clean_pages": float((x[clean] > fire).mean()),
                     "fires_on_hard_negatives": float((x[hard] > fire).mean()),
                     "fires_on_other_defect_pages": float((x[~clean & (var != d)] > fire).mean()),
                     "auc_page_max_vs_clean": auc(x[var == d], x[clean])}
        print(d, {k: round(v, 3) for k, v in report[d].items()})
    R = readouts(z, meta, defects, K, float(lam))
    idx, use = least_used(z, layer, n=len(defects))
    V = np.load(RUNDIR / vecfile)
    a_of = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in alphas.split(",") if kv}
    v_of = {kv.split(":")[0]: kv.split(":")[1] for kv in vecs.split(",") if kv}
    W = model_io.SafetensorsReader(str(SNAP / "model.safetensors-00001-of-00001.safetensors"))
    pre = f"model.language_model.layers.{layer}.mlp."
    G = W.tensor(pre + "gate_proj.weight").copy()
    U = W.tensor(pre + "up_proj.weight").copy()
    D = W.tensor(pre + "down_proj.weight").copy()
    info = {"kfit": KFIT, "thetas": th_of, "layer": layer, "K": K, "alpha": alpha, "beta": beta, "theta": theta, "vec_pos": vec_pos, "lam": lam,
            "neurons": {}, "oof": report}
    for d, n in zip(defects, idx):
        vk, ad = v_of.get(d, d), a_of.get(d, alpha)
        v = V[vk][layer, vec_pos].astype(np.float32)
        G[n] = beta * (R["s"][d] - th_of.get(d, theta) * R["c"])
        U[n] = R["r"]
        D[:, n] = ad * v / silu(beta * (1 - th_of.get(d, theta)))
        info["neurons"][d] = {"neuron": int(n), "old_use": float(use[n]), "v_norm": float(np.linalg.norm(v)),
                              "vector": vk, "alpha": ad}
    print("neurons", {d: info["neurons"][d]["neuron"] for d in defects})
    if out:
        path = RUNDIR / "edits" / f"{out}.npz"
        path.parent.mkdir(exist_ok=True)
        np.savez(path, **{pre + "gate_proj.weight": G, pre + "up_proj.weight": U, pre + "down_proj.weight": D})
        (RUNDIR / "edits" / f"{out}.json").write_text(json.dumps(info, indent=1))
        print("saved", path)
    return info


if __name__ == "__main__":
    build(**dict(a.split("=", 1) for a in sys.argv[1:]))
