"""Greedy critiques (the evaluation protocol) for a split under the base model or a saved edit, with a FIXED batch
layout (rows sorted by base then variant, batches of 8) so base and edited runs are paired image by image.

  uv run python .../manual_edit/gen.py split=practice_fit [edit=path.npz] [tag=name] [variants=a,b] [limit=N]
Writes results/runs/<RUN>/gen_<split>_<tag>.jsonl rows {id, base_id, variant, defect, hard_negative, text, named}.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool import RUNDIR, Tool, manifest  # noqa: E402
from experiments.steerable_judge.wsp_defects_v1.harness import readouts  # noqa: E402


def load_edit(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def main(split="practice_fit", edit=None, tag="base", variants=None, limit=None, ids_file=None, bs=8, watch=None):
    splits = tuple(split.split(","))
    rows = sorted(manifest(splits), key=lambda r: (r["base_id"], r["variant"], r["form"]))
    if variants:
        rows = [r for r in rows if r["variant"] in variants.split(",")]
    if ids_file:
        keep = set(json.loads(Path(ids_file).read_text()))
        rows = [r for r in rows if r["id"] in keep]
    if limit:
        rows = rows[:int(limit)]
    lex, _ = readouts.load_lexicon()
    T = Tool()
    if edit:
        T.apply(Path(edit).stem, load_edit(edit))
    # watch=<layer>:<n1>/<n2>/...  records each watched neuron's max activation over the answer positions
    wl, wn, rec = None, [], {}
    if watch:
        wl, ns = watch.split(":")
        wl, wn = int(wl), [int(x) for x in ns.split("/")]
        import torch

        def hook(mod, args):
            a = args[0][..., wn].float()            # (B, T, k)
            if a.shape[1] > 1:                       # prefill: only the last prompt token is an answer position
                a = a[:, -1:]
            m = a.max(1).values.cpu().numpy()
            rec["cur"] = m if rec.get("cur") is None else np.maximum(rec["cur"], m)
        T.layers[wl].mlp.down_proj.register_forward_pre_hook(hook)
    out = RUNDIR / f"gen_{split.replace(',', '+')}_{tag}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out)}
    rows = [r for r in rows if r["id"] not in done]
    bs = int(bs)
    with open(out, "a") as f:
        for s in range(0, len(rows), bs):
            chunk = rows[s:s + bs]
            rec["cur"] = None
            texts = T.generate([r["id"] for r in chunk], batch_size=bs)
            acts = rec.get("cur")
            for j, (r, t) in enumerate(zip(chunk, texts)):
                f.write(json.dumps({"id": r["id"], "base_id": r["base_id"], "variant": r["variant"], "form": r["form"],
                                    "defect": r.get("defect"), "hard_negative": bool(r.get("hard_negative")),
                                    "text": t, "named": readouts.name_defect(t, lex),
                                    **({"watch": [round(float(x), 3) for x in acts[j]]} if acts is not None else {})}) + "\n")
            f.flush()
            print(s, flush=True)


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
