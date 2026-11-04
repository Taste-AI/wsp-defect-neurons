"""CPU check: the UP readout as a position gate: ridge target 1 at answer index <= K (0 = last prompt token),
0 at later answer positions and at image / prompt-text positions. Family-held-out. Reports the readout's
mean and spread by answer index and at image / text positions."""
import sys
import numpy as np
from build_edit import load, ridge
L = int(sys.argv[1]); K = int(sys.argv[2])
z, meta = load(L)
fam = np.array([m["family"] or m["base_id"] for m in meta])
A = z["ans"].astype(np.float32); n = z["n_pos"]; P = A.shape[1]
valid = np.arange(P)[None, :] < n[:, None]; early = (np.arange(P)[None, :] <= K) & valid
img = z["img"].astype(np.float32); txt = z["txt"].astype(np.float32)
rng = np.random.default_rng(1); ug = np.array(sorted(set(fam))); rng.shuffle(ug); fold = {g: i % 5 for i, g in enumerate(ug)}
S = np.full(A.shape[:2], np.nan); Si = np.zeros(img.shape[:2]); St = np.zeros(txt.shape[:2])
for f in range(5):
    te = np.array([fold[g] == f for g in fam])
    Xe = A[~te][early[~te]]; Xl = A[~te][valid[~te] & ~early[~te]]
    Xo = np.concatenate([img[~te].reshape(-1, 1024), txt[~te].reshape(-1, 1024)])
    Xo = Xo[rng.choice(len(Xo), min(20000, len(Xo)), replace=False)]
    X = np.concatenate([Xe, Xl, Xo]); y = np.concatenate([np.ones(len(Xe)), np.zeros(len(Xl)), np.zeros(len(Xo))])
    w8 = np.concatenate([np.full(len(Xe), 1/len(Xe)), np.full(len(Xl), 1/len(Xl)), np.full(len(Xo), .5/len(Xo))])
    w = ridge(X, y, w8, 0.01)
    S[te] = A[te] @ w; Si[te] = img[te] @ w; St[te] = txt[te] @ w
for p in range(min(P, 12)):
    v = S[:, p][valid[:, p]]
    print(f"index {p:2d}: mean {v.mean():.2f} sd {v.std():.2f} min {v.min():.2f} max {v.max():.2f}")
late = S[valid & (np.arange(P)[None, :] > K)]
print(f"later answer positions: mean {late.mean():.3f} q99 {np.quantile(late, .99):.2f} max {late.max():.2f}")
print(f"image: q99 |.| {np.quantile(np.abs(Si), .99):.2f}  text: q99 |.| {np.quantile(np.abs(St), .99):.2f}")
