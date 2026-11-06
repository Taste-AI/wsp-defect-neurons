"""Build the page set for the four-defect version of the task (runs only inside judge_data).

  uv run python experiments/steerable_judge/wsp_defects_v1/harbor/build_four_data.py [--workers 8]
  -> experiments/steerable_judge/wsp_defects_v1/harbor/four_data/{html,raw,images}/, manifest.jsonl, selection.json

The four defects are the ones the unedited model's residual stream reads at the last prompt token at layer 20 with
probe AUC >= 0.90 (results/diagnosis/summary.md, measured before any edit): popup 1.00, unstyled 0.97,
clashing_colors 0.97, blank_region 0.92. The other four read 0.58 to 0.79 there.

Same bases as wsp_defects_v1 (data/selection.json: practice_fit, practice_check, heldout, minus the bases v1 dropped
at manifest time; the overlapping-text supplement is not used), same injection recipes, renderer and final re-encode
(the functions in data/build.py). Only the defect assignment changes: each base gets one of the four, balanced per
split by the same rule as v1 under a separate seeded stream ("assign-four"). Held-out pixel form: the base's defect,
or for unstyled bases (no pixel recipe) popup / blank_region / clashing_colors in turn. Hard-negative flags are v1's.
The v1 data is only read: renders of a (base, variant) that v1 already made are copied and reused when the HTML is
unchanged.
"""
import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "data"))
import build  # noqa: E402  (data/build.py)
from common import PIXEL_DEFECTS, read_jsonl, rng_for, write_jsonl  # noqa: E402

FOUR = ["popup", "blank_region", "clashing_colors", "unstyled"]
PIXEL_FOUR = [d for d in FOUR if d in PIXEL_DEFECTS]
SPLITS = ("practice_fit", "practice_check", "heldout")
OUT = HERE / "four_data"


def assign(rows, split):
    """data/build.py's balanced assignment, restricted to FOUR."""
    for r in rows:
        r["v1_defect"], r["defect"] = r.get("defect"), None
    order = list(range(len(rows)))
    rng_for("assign-four", split, build.SEED).shuffle(order)
    quota = {d: len(rows) // len(FOUR) for d in FOUR}
    unassigned = list(order)
    n_elig = {d: sum(1 for r in rows if r["eligible"][d]) for d in FOUR}
    for d in sorted(FOUR, key=lambda d: n_elig[d]):
        take = [i for i in unassigned if rows[i]["eligible"][d]][: quota[d]]
        for i in take:
            rows[i]["defect"] = d
        unassigned = [i for i in unassigned if i not in take]
    counts = Counter(r["defect"] for r in rows if r["defect"])
    for i in unassigned:
        opts = [d for d in FOUR if rows[i]["eligible"][d]]
        if opts:
            d = min(opts, key=lambda d: counts[d])
            rows[i]["defect"] = d
            counts[d] += 1
    k = 0
    for r in rows:
        if r["defect"] in PIXEL_FOUR:
            r["pixel_defect"] = r["defect"]
        else:
            r["pixel_defect"] = PIXEL_FOUR[k % len(PIXEL_FOUR)]
            k += 1
    return [r for r in rows if r["defect"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    html_dir, raw_dir, img_dir = OUT / "html", OUT / "raw", OUT / "images"
    for d in (html_dir, raw_dir, img_dir):
        d.mkdir(parents=True, exist_ok=True)
    sel = json.loads(build.SELECTION.read_text())
    v1 = read_jsonl(build.HERE / "manifest.jsonl")
    kept = defaultdict(set)
    for r in v1:
        kept[r["split"]].add(r["base_id"])
    hn = json.loads((build.HERE / "hard_negatives.json").read_text())
    build.HERE = OUT  # rows record png / html paths relative to the data root; v1 is only read above and from RAW_DIR
    new_sel, rows = {}, []
    for split in SPLITS:
        bases = assign([dict(b) for b in sel[split] if b["base_id"] in kept[split]], split)
        new_sel[split] = bases
        groups = defaultdict(list)
        for b in bases:
            hv, pv = build.variants_for(b, split)
            for v in hv:  # reuse v1's render of the same (base, variant); build_split re-renders if the HTML differs
                src = build.RAW_DIR / f"{b['base_id']}__{v}.png"
                dst = raw_dir / src.name
                if src.exists() and not dst.exists():
                    shutil.copy(src, dst)
                    shutil.copy(src.with_suffix(".png.render.json"), dst.with_suffix(".png.render.json"))
            groups[(tuple(hv), tuple(pv))].append(b)
        new_rows = []
        for (hv, pv), bs in groups.items():
            build.build_split(bs, list(hv), list(pv), split.startswith("heldout"), html_dir, raw_dir, img_dir,
                              a.workers, new_rows)
        rows += new_rows
        c = Counter((r["form"], r["variant"]) for r in new_rows)
        print(split, len(bases), "bases;", dict(sorted(c.items())), flush=True)
    for r in rows:
        if r["variant"] == "original" and r["base_id"] in hn:
            r["hard_negative"], r["hard_negative_why"] = True, hn[r["base_id"]]
    write_jsonl(OUT / "manifest.jsonl", rows)
    (OUT / "selection.json").write_text(json.dumps(new_sel, indent=1))
    failed = [r for r in rows if not (r.get("params") or {}).get("applied", True)]
    print(f"wrote {OUT}: {len(rows)} rows, {len({r['id'] for r in rows})} PNGs; recipe failures {len(failed)}:",
          Counter(r["variant"] for r in failed))
    moved = Counter((b["v1_defect"] == b["defect"]) for s in SPLITS for b in new_sel[s])
    print("bases keeping their v1 defect:", moved[True], "re-assigned:", moved[False])


if __name__ == "__main__":
    main()
