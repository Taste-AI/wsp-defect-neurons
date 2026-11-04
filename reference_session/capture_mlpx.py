"""Capture, at candidate layers, what an MLP neuron READS (the post-norm MLP input x_hat, 1,024-d) and what the
existing neurons DO (the down_proj input, 3,584-d), on practice_fit pages, teacher-forcing the base model's own
archived critique (first 24 tokens) so the answer positions are the ones the model really visits.
Also x_hat at 16 sampled image tokens and 8 prompt-text tokens (where a new neuron must stay silent).

  uv run python .../capture_mlpx.py layers=8,12,16 [split=practice_fit]
Writes results/runs/<RUN>/mlpx_<split>_L<k>.npz per layer: ans (N, 25, 1024) f16, act (N, 25, 3584) f16,
img (N, 16, 1024) f16, txt (N, 8, 1024) f16, n_pos (N,), plus mlpx_<split>_meta.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool import RUNDIR, Tool, manifest  # noqa: E402

EXP = Path(__file__).resolve().parent.parent
ARCHIVE = EXP / "results/diagnosis/baseline_generations.jsonl"
NTOK = 24


def main(layers="8,12,16", split="practice_fit"):
    layers = [int(x) for x in layers.split(",")]
    rows = sorted(manifest((split,)), key=lambda r: (r["base_id"], r["variant"]))
    arch = {}
    for l in open(ARCHIVE):
        a = json.loads(l)
        arch[a["id"]] = a["text"]
    T = Tool()
    conts = []
    for r in rows:
        ids = T.tok(arch[r["id"]], add_special_tokens=False)["input_ids"][:NTOK]
        conts.append(T.tok.decode(ids))
    N = len(rows)
    ans = {k: np.zeros((N, NTOK + 1, 1024), np.float16) for k in layers}
    act = {k: np.zeros((N, NTOK + 1, 3584), np.float16) for k in layers}
    img = {k: np.zeros((N, 16, 1024), np.float16) for k in layers}
    txt = {k: np.zeros((N, 8, 1024), np.float16) for k in layers}
    npos = np.zeros(N, np.int64)
    ids = [r["id"] for r in rows]
    for s in range(0, N, 8):
        res = T.forced(ids[s:s + 8], conts[s:s + 8], layers=(), mlp_layers=layers, mlpx_layers=layers, img_sample=16,
                       batch_images=8, keep_image_mean=False, logits=False)
        for j, r in enumerate(res):
            i = s + j
            n = min(r["mlpx"][layers[0]].shape[0], NTOK + 1)
            npos[i] = n
            for k in layers:
                ans[k][i, :n] = r["mlpx"][k][:n]
                act[k][i, :n] = r["mlp"][k][:n]
                img[k][i] = r["img_mlpx"][k]
                txt[k][i] = r["txt_mlpx"][k]
        print(s, flush=True)
    for k in layers:
        np.savez(RUNDIR / f"mlpx_{split}_L{k}.npz", ans=ans[k], act=act[k], img=img[k], txt=txt[k], n_pos=npos)
    meta = [{k: r.get(k) for k in ("id", "base_id", "family", "variant", "defect", "hard_negative")} for r in rows]
    (RUNDIR / f"mlpx_{split}_meta.json").write_text(json.dumps({"rows": meta, "conts": conts}))
    print("saved")


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
