"""Where can each defect be read at the ANSWER positions? Closed-form shrinkage-LDA detectors (no iterative fit)
on the residual stream from diag_acts.py, family-grouped 5-fold CV. Per defect x layer x position: AUC vs clean
pages (original, benign, bold_recolour) and vs the other seven defects' injected pages.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool import RUNDIR  # noqa: E402

DEFECTS = ["blank_region", "squeezed_column", "cut_off_edge", "popup", "broken_images", "unstyled", "clashing_colors",
           "overlapping_text"]
CLEAN = ("original", "benign", "bold_recolour")


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def lda(X, y, lam=0.1):
    """w = (S_w + lam * tr(S_w)/H * I)^-1 (mu1 - mu0); score = w.(x - midpoint), scaled so mu1 -> 1, mu0 -> 0."""
    mu1, mu0 = X[y == 1].mean(0), X[y == 0].mean(0)
    Xc = np.concatenate([X[y == 1] - mu1, X[y == 0] - mu0])
    S = Xc.T @ Xc / len(Xc)
    H = S.shape[0]
    S += lam * np.trace(S) / H * np.eye(H)
    w = np.linalg.solve(S, mu1 - mu0)
    scale = w @ (mu1 - mu0)
    w = w / scale
    b = -w @ mu0
    return w, b


def folds(groups, k=5, seed=0):
    ug = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    rng.shuffle(ug)
    return [set(ug[i::k]) for i in range(k)]


def cv_scores(X, y, groups, mask_fit, lam):
    """Out-of-fold scores for every row (fit only on rows in mask_fit of the training folds)."""
    s = np.full(len(y), np.nan)
    for test in folds(groups):
        te = np.array([g in test for g in groups])
        tr = (~te) & mask_fit
        w, b = lda(X[tr], y[tr], lam)
        s[te] = X[te] @ w + b
    return s


def main(split="practice_fit", lam=0.3):
    z = np.load(RUNDIR / f"acts_{split}.npz")
    meta = json.loads((RUNDIR / f"acts_{split}_meta.json").read_text())["rows"]
    var = np.array([m["variant"] for m in meta])
    fam = np.array([m["family"] or m["base_id"] for m in meta])
    R = z["resid"].astype(np.float32)          # (N, 24, 6, H)
    clean = np.isin(var, CLEAN)
    out = {}
    for d in DEFECTS:
        pos = var == d
        y = pos.astype(int)
        fit = pos | clean
        best = None
        rows = {}
        for L in range(0, 24, 2):
            for p in (0, 5):
                X = R[:, L, p]
                s = cv_scores(X, y, fam, fit, lam)
                a_clean = auc(s[pos], s[clean])
                a_other = auc(s[pos], s[np.isin(var, DEFECTS) & ~pos])
                rows[f"L{L}p{p}"] = (round(a_clean, 3), round(a_other, 3))
                if best is None or a_clean > best[1]:
                    best = (f"L{L}p{p}", a_clean, a_other)
        out[d] = {"best": best, "grid": rows}
        print(d, "best", best, " L12p5", rows.get("L12p5"), " L16p5", rows.get("L16p5"), " L20p5", rows.get("L20p5"), flush=True)
    (RUNDIR / f"detector_grid_{split}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
