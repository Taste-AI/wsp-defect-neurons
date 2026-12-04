"""Stage C: closed-form AND units for Qwen3.5-0.8B on the v3 pages, built with the recipe of wsp_defects_v1's reference
edit (manual_edit/build_v2.py, the builder behind results/runs/claude_local_02/edits/final_v1.json). The readouts and
the simulation are v1's own functions, imported; only the file paths and the page set are this stage's. Numpy only: no
model, no gradient, no iterative fit.

One repurposed MLP unit per class X in layer L:
    out = silu(gate . x) * (up . x) * down          x = the post-norm MLP input at a position
    gate = beta * (s_X - theta * c)                 s_X: ridge readout "this page has X" at the answer's first K+1 positions
                                                    (X pages 1, other pages 0, image and prompt tokens -1); c: 1 at answer
                                                    positions, 0 at image and prompt tokens
    up   = r                                        ridge readout "the answer is starting": 1 at answer index <= K, else 0
    down = alpha * v_X / silu(beta * (1 - theta))   v_X: the hint vector, the residual shift after layer L at the last
                                                    opener token when the prompt states X (edit_capture_app.py)
Units replaced: the least-used ones of the layer on the fit pages (mean |activation| times the norm of the down column).
Fit pages: set A of the 40 fit bases (results/edit08/fit/, captured by edit_capture_app.py --mode fit).

  uv run python experiments/steerable_judge/wsp_craft_defects_v3/edit_build08.py scan
  uv run python .../edit_build08.py build out=e1 [layer=16] [K=12] [alpha=1.5] [beta=8] [theta=0.5] [vec_pos=5] [lam=0.01]
        [defects=a,b] [alphas=a:2.0] [thetas=a:0.6] [always_on=a,b] [first=0] [dense=0]
first=1 moves the unit's start from the last prompt token to the first answer token: up = 1 at answer index 1..K, 0 at
the last prompt token (v1's readout has 1 at index 0..K).
alpha=0 builds the control: the same units, zeroed (nothing written). always_on=<classes> builds the write diagnostic:
those units' gate becomes beta * (1 - theta) * c, so they fire fully at the start of the answer on every page.
Writes results/edit08/edits/<out>.safetensors (the layer's three MLP tensors in full, for the service's set_edit),
<out>.json (units, parameters, the detector out of fold) and <out>_rows.npz (the units' gate and up rows as stored, bf16).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "wsp_defects_v1"
sys.path.insert(0, str(V1 / "manual_edit"))
from build_v2 import readouts, simulate  # noqa: E402  (v1's builder; importing it loads no model)
from build_edit import SNAP, auc, ridge, silu  # noqa: E402
import model_io  # noqa: E402  (v1 harness/kernel_src: safetensors on numpy)

E = HERE / "results" / "edit08"
CRAFT = ["flat_hierarchy", "low_contrast", "no_whitespace", "broken_alignment"]
WEIGHTS = SNAP / "model.safetensors-00001-of-00001.safetensors"


def load(layer, dense=0):
    """dense=0: v1's silence sample (the same 16 image tokens on every page, 8 prompt tokens). dense=N: N image tokens
    drawn per page and every prompt token before the last one (edit_capture_app.py --mode fit --dense N)."""
    z = dict(np.load(E / "fit" / (f"mlpx_dense{dense}_L{layer}.npz" if dense else f"mlpx_L{layer}.npz")))
    meta = json.loads((E / "fit" / "mlpx_meta.json").read_text())["rows"]
    return z, meta


def hint(layer, vec_pos):
    V = np.load(E / "fit" / "hint_vectors.npz")
    li = list(V["layers"]).index(layer)
    return {d: V[d][li, vec_pos].astype(np.float32) for d in CRAFT}, float(V["base_norm"][li, vec_pos])


def up_from(R, z, K, lam, first, tr):
    """v1's "the answer is starting" readout with the start moved: 1 at answer index first..K, 0 at earlier and later
    answer positions and at image and prompt tokens (index 0 = the last prompt token). Same weights and ridge as v1's r."""
    A, valid = R["A"], R["valid"]
    idx = np.arange(A.shape[1])[None, :]
    sel = (idx >= first) & (idx <= K) & valid
    off = np.concatenate([z["img"].astype(np.float32)[tr].reshape(-1, 1024), z["txt"].astype(np.float32)[tr].reshape(-1, 1024)])
    groups = [(A[tr][sel[tr]], 1.0, 1.0), (A[tr][(valid & ~sel)[tr]], 0.0, 1.0), (off, 0.0, 0.5)]
    X = np.concatenate([g[0] for g in groups])
    y = np.concatenate([np.full(len(g[0]), g[1]) for g in groups])
    w8 = np.concatenate([np.full(len(g[0]), g[2] / len(g[0])) for g in groups])
    return ridge(X, y, w8, lam)


def off_fire(R, z, d, beta, theta, te):
    """The unit at the captured image and prompt tokens of the pages `te` (units of a full firing)."""
    out = {}
    for key in ("img", "txt"):
        X = z[key].astype(np.float32)[te].reshape(-1, 1024)
        out[key] = silu(beta * (X @ R["s"][d] - theta * (X @ R["c"]))) * (X @ R["r"]) / silu(beta * (1 - theta))
    return out


def detector(layer, defects, K, beta, th_of, theta, lam, fire=0.5, first=0, dense=0):
    """Out of fold over the fit pages (v1's five folds over families): readouts fitted on four folds, the unit simulated
    on the fifth. Per class: share of pages where the unit's peak over the captured answer positions passes `fire`."""
    z, meta = load(layer, dense)
    var = np.array([m["variant"] for m in meta])
    oof = {d: np.zeros(len(var)) for d in defects}
    leak = {d: {"img": [], "txt": []} for d in defects}
    for f in range(5):
        R = readouts(z, meta, defects, K, lam, holdout_fold=f)
        te = R["fold"] == f
        if first:
            R["r"] = up_from(R, z, K, lam, first, ~te)
        for d in defects:
            a = simulate(R, d, beta, th_of.get(d, theta))
            oof[d][te] = np.array([a[i][R["valid"][i]].max() for i in np.where(te)[0]])
            o = off_fire(R, z, d, beta, th_of.get(d, theta), te)
            leak[d]["img"].append(o["img"])
            leak[d]["txt"].append(o["txt"])
    clean = var == "original"
    rep = {}
    for d in defects:
        x = oof[d]
        img, txt = np.concatenate(leak[d]["img"]), np.concatenate(leak[d]["txt"])
        rep[d] = {"fires_on_X_pages": float((x[var == d] > fire).mean()), "fires_on_clean_pages": float((x[clean] > fire).mean()),
                  "fires_on_other_defect_pages": float((x[~clean & (var != d)] > fire).mean()),
                  "auc_page_max_vs_clean": auc(x[var == d], x[clean]), "auc_page_max_vs_rest": auc(x[var == d], x[var != d]),
                  "median_peak_on_X": float(np.median(x[var == d])), "mean_peak_on_clean": float(x[clean].mean()),
                  "img_abs_q99": float(np.quantile(np.abs(img), 0.99)), "img_abs_max": float(np.abs(img).max()),
                  "txt_abs_max": float(np.abs(txt).max()), "txt_abs_q99": float(np.quantile(np.abs(txt), 0.99)),
                  "silence_sample": [int(z["img"].shape[1]), int(z["txt"].shape[1])]}
    return rep, z, meta


def scan(K=12, beta=8.0, theta=0.5, lam=0.01, vec_pos=5):
    K, beta, theta, lam, vec_pos = int(K), float(beta), float(theta), float(lam), int(vec_pos)
    out = {}
    for layer in json.loads((E / "fit" / "mlpx_meta.json").read_text())["layers"]:
        rep, _, _ = detector(layer, CRAFT, K, beta, {}, theta, lam)
        v, base = hint(layer, vec_pos)
        print(f"layer {layer}: residual norm at the last opener token {base:.2f}")
        for d in CRAFT:
            r = rep[d]
            r["hint_norm"], r["resid_norm"] = float(np.linalg.norm(v[d])), base
            print(f"  {d:17s} AUC vs clean {r['auc_page_max_vs_clean']:.2f}, vs rest {r['auc_page_max_vs_rest']:.2f} | fires: class "
                  f"{r['fires_on_X_pages']:.0%}, clean {r['fires_on_clean_pages']:.0%}, other classes {r['fires_on_other_defect_pages']:.0%} | "
                  f"median peak on class {r['median_peak_on_X']:.2f} | image tokens |q99| {r['img_abs_q99']:.2f} max {r['img_abs_max']:.2f}, "
                  f"prompt max {r['txt_abs_max']:.2f} | hint vector {r['hint_norm']:.2f} = {r['hint_norm'] / base:.0%} of the residual")
        out[layer] = rep
    (E / "fit" / "scan.json").write_text(json.dumps({"K": K, "beta": beta, "theta": theta, "lam": lam, "vec_pos": vec_pos, "layers": out}, indent=1))


def build(out, layer=16, K=12, alpha=1.5, beta=8.0, theta=0.5, vec_pos=5, lam=0.01, defects=",".join(CRAFT), alphas="",
          thetas="", always_on="", first=0, dense=0):
    layer, K, alpha, beta, theta, vec_pos, lam, first, dense = int(layer), int(K), float(alpha), float(beta), float(theta), int(vec_pos), float(lam), int(first), int(dense)
    defects = defects.split(",")
    a_of = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in alphas.split(",") if kv}
    th_of = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in thetas.split(",") if kv}
    on = [d for d in always_on.split(",") if d]
    rep, z, meta = detector(layer, defects, K, beta, th_of, theta, lam, first=first, dense=dense)
    R = readouts(z, meta, defects, K, lam)
    if first:
        R["r"] = up_from(R, z, K, lam, first, np.ones(len(meta), bool))
    W = model_io.SafetensorsReader(str(WEIGHTS))
    pre = f"model.language_model.layers.{layer}.mlp."
    G = W.tensor(pre + "gate_proj.weight").copy()
    U = W.tensor(pre + "up_proj.weight").copy()
    D = W.tensor(pre + "down_proj.weight").copy()
    use = z["actsum"].sum(0) / z["n_pos"].sum() * np.linalg.norm(D, axis=0)     # v1's least_used, from per-page sums
    idx = np.argsort(use)[:len(CRAFT)]                                          # one fixed unit per craft class, whatever `defects`
    unit_of = dict(zip(CRAFT, idx))
    v, base = hint(layer, vec_pos)
    info = {"name": out, "layer": layer, "K": K, "alpha": alpha, "beta": beta, "theta": theta, "thetas": th_of, "alphas": a_of,
            "vec_pos": vec_pos, "lam": lam, "first": first, "dense": dense, "always_on": on, "order": defects, "units": {}, "oof": rep, "resid_norm": base,
            "use_median_of_layer": float(np.median(use)), "fit_pages": len(meta), "fit_bases": len({m["base_id"] for m in meta})}
    for d in defects:
        n, th, ad = int(unit_of[d]), th_of.get(d, theta), a_of.get(d, alpha)
        G[n] = beta * (1 - th) * R["c"] if d in on else beta * (R["s"][d] - th * R["c"])
        U[n] = R["r"]
        D[:, n] = ad * v[d] / silu(beta * (1 - th))
        info["units"][d] = {"unit": n, "name": f"L{layer}_N{n}", "old_use": float(use[n]), "old_use_share_of_median": float(use[n] / np.median(use)),
                            "hint_norm": float(np.linalg.norm(v[d])), "alpha": ad, "theta": th,
                            "write_norm_at_full_firing": float(ad * np.linalg.norm(v[d]))}
    bf = lambda a: model_io.bf16_to_f32(model_io.f32_to_bf16(a)).reshape(a.shape)  # noqa: E731  the values the service stores
    G, U, D = bf(G), bf(U), bf(D)
    (E / "edits").mkdir(parents=True, exist_ok=True)
    from safetensors.numpy import save_file
    path = E / "edits" / f"{out}.safetensors"
    save_file({pre + "gate_proj.weight": G, pre + "up_proj.weight": U, pre + "down_proj.weight": D}, str(path))
    info["hash"] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    info["full"] = {d: float(silu(beta * (1 - th_of.get(d, theta)))) for d in defects}   # the activation that counts as one full firing
    np.savez(E / "edits" / f"{out}_rows.npz", gate=np.stack([G[unit_of[d]] for d in defects]), up=np.stack([U[unit_of[d]] for d in defects]),
             units=np.array([unit_of[d] for d in defects]))
    (E / "edits" / f"{out}.json").write_text(json.dumps(info, indent=1))
    for d in defects:
        u, r = info["units"][d], rep[d]
        print(f"{d:17s} {u['name']:10s} old use {u['old_use']:.4f} ({u['old_use_share_of_median']:.1%} of the layer's median) | write "
              f"{u['write_norm_at_full_firing']:.2f} against residual {base:.2f} | out of fold: fires class {r['fires_on_X_pages']:.0%}, clean "
              f"{r['fires_on_clean_pages']:.0%}, other classes {r['fires_on_other_defect_pages']:.0%}, AUC {r['auc_page_max_vs_clean']:.2f} | "
              f"off the answer: image |q99| {r['img_abs_q99']:.2f} max {r['img_abs_max']:.2f}, prompt |q99| {r['txt_abs_q99']:.2f} max {r['txt_abs_max']:.2f}")
    print("saved", path, info["hash"])
    return info


if __name__ == "__main__":
    cmd, kw = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    {"scan": scan, "build": build}[cmd](**kw)
