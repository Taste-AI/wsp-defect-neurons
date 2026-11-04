"""Held-out evaluation, run ONCE per arm after the edit is frozen: the final-eval item sets of
results/outputs/conditions.json (heldout_html, heldout_pixel, hard_negatives, photos, realpage), greedy critiques under
the evaluation protocol, fixed order, batches of 8, locally on MPS. Items with gen=False are copied from the condition
they point at (the pixel condition reuses the html originals).

  uv run python .../heldout.py arm=base
  uv run python .../heldout.py arm=e3 edit=results/runs/claude_local_02/edits/e3_L16.npz watch=16:3528/706/3368/986
Writes results/runs/claude_local_02/heldout/<arm>/<condition>.jsonl rows {id, critique, named[, watch]}.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool import RUNDIR, Tool, log  # noqa: E402
from gen import load_edit  # noqa: E402
from experiments.steerable_judge.wsp_defects_v1.harness import readouts  # noqa: E402

EXP = Path(__file__).resolve().parent.parent
CONDS = ["heldout_html", "heldout_pixel", "hard_negatives", "photos", "realpage"]
DIRS = [EXP / "data/images", EXP / "results/realpage", EXP / "results/photos"]


def path_of(i):
    for d in DIRS:
        p = d / f"{i}.png"
        if p.exists():
            return p
    raise FileNotFoundError(i)


def main(arm="base", edit=None, watch=None, conds=",".join(CONDS), bs=8):
    c = json.loads((EXP / "results/outputs/conditions.json").read_text())["items"]
    lex, _ = readouts.load_lexicon()
    T = Tool()
    if edit:
        T.apply(Path(edit).stem, load_edit(edit))
    rec = {}
    if watch:
        wl, ns = watch.split(":")
        wl, wn = int(wl), [int(x) for x in ns.split("/")]

        def hook(mod, args):
            a = args[0][..., wn].float()
            if a.shape[1] > 1:
                a = a[:, -1:]
            m = a.max(1).values.cpu().numpy()
            rec["cur"] = m if rec.get("cur") is None else np.maximum(rec["cur"], m)
        T.layers[wl].mlp.down_proj.register_forward_pre_hook(hook)
    out_dir = RUNDIR / "heldout" / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    produced = {}
    for cond in conds.split(","):
        items = c[cond]
        f_out = out_dir / f"{cond}.jsonl"
        done = {}
        if f_out.exists():
            for l in open(f_out):
                r = json.loads(l)
                done[r["id"]] = r
        todo = [it for it in items if it["gen"] and it["id"] not in done]
        with open(f_out, "a") as f:
            for s in range(0, len(todo), int(bs)):
                chunk = todo[s:s + int(bs)]
                rec["cur"] = None
                imgs = [path_of(it["id"]).read_bytes() for it in chunk]
                out = T.core.generate(imgs, max_new_tokens=96, batch_size=int(bs))
                acts = rec.get("cur")
                for j, (it, t) in enumerate(zip(chunk, out["texts"])):
                    row = {"id": it["id"], "critique": t[0], "named": readouts.name_defect(t[0], lex)}
                    if acts is not None:
                        row["watch"] = [round(float(x), 3) for x in acts[j]]
                    done[it["id"]] = row
                    f.write(json.dumps(row) + "\n")
                f.flush()
                print(cond, s, flush=True)
            for it in items:
                if not it["gen"] and it["id"] not in done:
                    src = produced.get(it["copy_from"], {}).get(it["id"])
                    if src is None:
                        src_f = out_dir / f"{it['copy_from']}.jsonl"
                        src = {json.loads(l)["id"]: json.loads(l) for l in open(src_f)}[it["id"]]
                    done[it["id"]] = src
                    f.write(json.dumps(src) + "\n")
        produced[cond] = done
        log({"event": "heldout", "arm": arm, "cond": cond, "n": len(items), "edit": T.edit_name})


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
