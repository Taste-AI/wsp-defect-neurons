"""CPU check: can one neuron's gate fire only at EARLY answer positions (index <= K; 0 = last prompt token) of
X pages? Closed-form weighted ridge on x_hat at layer L, family-held-out (5 folds)."""
import sys
import numpy as np
from build_edit import load, ridge, CLEAN
import json

L = int(sys.argv[1]); K = int(sys.argv[2]); defects = sys.argv[3].split(",")
z, meta = load(L)
var = np.array([m["variant"] for m in meta]); fam = np.array([m["family"] or m["base_id"] for m in meta])
A = z["ans"].astype(np.float32); n = z["n_pos"]
P = A.shape[1]
valid = np.arange(P)[None, :] < n[:, None]
early = (np.arange(P)[None, :] <= K) & valid
Xoff = np.concatenate([z["img"].astype(np.float32).reshape(-1, 1024), z["txt"].astype(np.float32).reshape(-1, 1024)])
rng = np.random.default_rng(1); Xo = Xoff[rng.choice(len(Xoff), min(20000, len(Xoff)), replace=False)]
ug = np.array(sorted(set(fam))); rng.shuffle(ug); fold = {g: i % 5 for i, g in enumerate(ug)}
for d in defects:
    isX = var == d
    pos_m = isX[:, None] & early
    neg_m = valid & ~pos_m
    S = np.full(A.shape[:2], np.nan)
    for f in range(5):
        te = np.array([fold[g] == f for g in fam])
        Xp = A[~te][pos_m[~te]]; Xn = A[~te][neg_m[~te]]
        if len(Xn) > 40000: Xn = Xn[rng.choice(len(Xn), 40000, replace=False)]
        X = np.concatenate([Xp, Xn, Xo]); y = np.concatenate([np.ones(len(Xp)), np.zeros(len(Xn)), -np.ones(len(Xo))])
        w8 = np.concatenate([np.full(len(Xp), 1/len(Xp)), np.full(len(Xn), 1/len(Xn)), np.full(len(Xo), .5/len(Xo))])
        w = ridge(X, y, w8, 0.01)
        S[te] = A[te] @ w
    th = 0.5
    fire_early_X = np.mean([(S[i][early[i]] > th).any() for i in np.where(isX)[0]])
    fire_late_X = np.mean([(S[i][valid[i] & ~early[i]] > th).any() for i in np.where(isX)[0]])
    clean = np.isin(var, CLEAN)
    fire_clean_any = np.mean([(S[i][valid[i]] > th).any() for i in np.where(clean)[0]])
    fire_clean_early = np.mean([(S[i][early[i]] > th).any() for i in np.where(clean)[0]])
    other = ~clean & ~isX
    fire_other_any = np.mean([(S[i][valid[i]] > th).any() for i in np.where(other)[0]])
    print(f"L{L} K{K} {d:16s} X:early {fire_early_X:.2f} late {fire_late_X:.2f} | clean: any {fire_clean_any:.3f} early {fire_clean_early:.3f} | other-defect any {fire_other_any:.2f}")
