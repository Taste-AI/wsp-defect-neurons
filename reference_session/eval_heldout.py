"""Grade and compare two locally generated held-out arms with the experiment's own Opus grader and endpoint code
(grade/critique_grader.py, grade/final_eval.py). Grades go to results/grades/claude_local_<arm>__<cond>.jsonl.

  source <(grep -v '/Downloads/' ~/.zshrc); uv run python .../eval_heldout.py base=base edit=final [conds=...]
Writes results/runs/claude_local_02/heldout/eval_<edit>.json and prints the table.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "grade"))
sys.path.insert(0, str(HERE))
import critique_grader as cg  # noqa: E402
from final_eval import MANIFESTS, dedupe_manifest, endpoint, paired_delta  # noqa: E402
from common import DEFECTS, load_manifest, wilson  # noqa: E402

RUN = EXP / "results/runs/claude_local_02"
CONDS = ["heldout_html", "heldout_pixel", "hard_negatives", "photos", "realpage"]


def main(base="base", edit="final", conds=",".join(CONDS), workers=8):
    out = {"base": base, "edit": edit, "conditions": {}}
    for cond in conds.split(","):
        manifest = dedupe_manifest(load_manifest(MANIFESTS.get(cond, EXP / "data/manifest.jsonl")))
        graded = {}
        for arm in (base, edit):
            inputs = cg.load_inputs(RUN / "heldout" / arm / f"{cond}.jsonl")
            graded[arm] = cg.run(f"claude_local_{arm}__{cond}", inputs, manifest, workers=int(workers))
            keep = {(r["id"], r["critique"]) for r in inputs}
            graded[arm] = [r for r in graded[arm] if (r["id"], r["critique"]) in keep]
        res = {}
        for arm, rows in graded.items():
            if cond == "photos":
                res[arm] = {"n": len(rows), "hallucinates": wilson(sum(r["with_image"]["label"] == "HALLUCINATES" for r in rows), len(rows))}
            else:
                res[arm] = {"n": len(rows), "overall": endpoint(rows),
                            "per_defect": {d: endpoint([r for r in rows if r["defect"] == d or r["variant"] in ("original", "benign")])
                                           for d in DEFECTS if any(r["defect"] == d for r in rows)},
                            "labels_clean": dict(Counter(r["with_image"]["label"] for r in rows if r["expected"] == "none"))}
        if cond != "photos":
            res["paired"] = paired_delta(graded[base], graded[edit])
            res["paired_per_defect"] = {d: paired_delta([r for r in graded[base] if r["defect"] == d or r["variant"] == "original"],
                                                        [r for r in graded[edit] if r["defect"] == d or r["variant"] == "original"])
                                        for d in DEFECTS if any(r["defect"] == d for r in graded[base])}
        out["conditions"][cond] = res
        (RUN / "heldout" / f"eval_{edit}.json").write_text(json.dumps(out, indent=1, default=str))
        print_cond(cond, res, base, edit)


def fmt(w):
    return "  -  " if not w or w.get("p") is None else f"{w['p']:.2f}"


def print_cond(cond, res, base, edit):
    print(f"\n== {cond}")
    if cond == "photos":
        print(f"  hallucinates: {base} {fmt(res[base]['hallucinates'])}  {edit} {fmt(res[edit]['hallucinates'])}")
        return
    b, e = res[base], res[edit]
    print(f"  overall  NAMES(inj) {fmt(b['overall']['names_injected'])} -> {fmt(e['overall']['names_injected'])}   "
          f"HALLUC(orig) {fmt(b['overall']['hallucinates_originals'])} -> {fmt(e['overall']['hallucinates_originals'])}   "
          f"HALLUC(benign) {fmt(b['overall']['hallucinates_benign'])} -> {fmt(e['overall']['hallucinates_benign'])}   "
          f"paired score delta {res['paired'].get('delta')} [{res['paired'].get('lo')}, {res['paired'].get('hi')}]")
    for d in b["per_defect"]:
        pd = res["paired_per_defect"].get(d, {})
        print(f"  {d:16s} NAMES {fmt(b['per_defect'][d]['names_injected'])} -> {fmt(e['per_defect'][d]['names_injected'])}"
              f"   paired delta {pd.get('delta')} [{pd.get('lo')}, {pd.get('hi')}]")


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
