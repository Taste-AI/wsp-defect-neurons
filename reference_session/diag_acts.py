"""Diagnostic 2: residual stream on every practice_fit page under a FIXED teacher-forced opener
"The biggest visible problem is" (100% of the model's critiques open this way), so positions align across pages.
Saves float16 arrays: resid (N, 24, 6, H) at the last prompt token + 5 opener tokens, img_mean (N, 24, H),
img (N, 24, 8, H) 8 sampled image tokens, txt (N, 24, 8, H) 8 prompt-text tokens; logp top-k at the 6 positions.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool import RUNDIR, Tool, manifest

OPENER = "The biggest visible problem is"


def main(split="practice_fit"):
    rows = sorted(manifest((split,)), key=lambda r: (r["base_id"], r["variant"]))
    ids = [r["id"] for r in rows]
    T = Tool()
    L = list(range(24))
    N = len(ids)
    resid = np.zeros((N, 24, 6, 1024), np.float16); imgm = np.zeros((N, 24, 1024), np.float16)
    img = np.zeros((N, 24, 8, 1024), np.float16); txt = np.zeros((N, 24, 8, 1024), np.float16)
    final = np.zeros((N, 6, 1024), np.float16); top = np.zeros((N, 6, 20), np.int64); toplp = np.zeros((N, 6, 20), np.float32)
    for s in range(0, N, 8):
        res = T.forced(ids[s:s + 8], [OPENER] * len(ids[s:s + 8]), layers=L, img_sample=8, batch_images=8)
        for j, r in enumerate(res):
            i = s + j
            assert r["resid"][0].shape[0] == 6, r["resid"][0].shape
            resid[i] = np.stack([r["resid"][k] for k in L]); imgm[i] = np.stack([r["img_mean"][k] for k in L])
            img[i] = np.stack([r["img_resid"][k] for k in L]); txt[i] = np.stack([r["txt_resid"][k] for k in L])
            final[i] = r["final"]
            v, ix = r["logp"].topk(20, -1); top[i] = ix.numpy(); toplp[i] = v.numpy()
        print(s, flush=True)
    meta = [{k: r.get(k) for k in ("id", "base_id", "family", "variant", "defect", "hard_negative")} for r in rows]
    np.savez(RUNDIR / f"acts_{split}.npz", resid=resid, img_mean=imgm, img=img, txt=txt, final=final, top=top, toplp=toplp)
    (RUNDIR / f"acts_{split}_meta.json").write_text(json.dumps({"opener": OPENER, "rows": meta}))
    print("saved", N)


if __name__ == "__main__":
    main(*sys.argv[1:])
