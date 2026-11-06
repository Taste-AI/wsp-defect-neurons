"""Export the task's data bundle from this experiment (runs only inside judge_data).

  uv run python experiments/steerable_judge/wsp_defects_v1/harbor/export_bundle.py [--defects eight|four] [--out DIR]
  -> experiments/steerable_judge/wsp_defects_v1/harbor/bundle/        (eight: the original task)
  -> experiments/steerable_judge/wsp_defects_v1/harbor/bundle/four/   (four: popup, blank_region, clashing_colors, unstyled)

The bundle holds everything build_task.py needs besides template/: generated practice and held-out page renders with
their item lists, the practice sentence bank, the lexicon, the base model's practice critiques, the grader's rubric
text, and the transformers modelling source. Fictional generated pages only: no real screenshots, no rater data.
The same bundles are published as the private HF dataset Taste-AI/wsp-defect-neurons-data (four/ is a subfolder).

eight: pages from data/manifest.jsonl; held-out = the conditions the reference edit was evaluated on
(results/outputs/conditions.json: heldout_html + heldout_pixel, generated pages, including the overlapping-text
supplement).
four: pages from harbor/four_data (build_four_data.py: same bases, defects re-assigned among the four, no supplement).
Injected pages enter only if the Opus obviousness screen (grade/obviousness.py, results in
four_data/obviousness_items.jsonl) maps Opus's own critique of the page to the injected defect.
"""
import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from importlib.util import find_spec
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "grade"))
TRANSFORMERS = "5.5.4"
FOUR = ["popup", "blank_region", "clashing_colors", "unstyled"]
FOUR_DATA = HERE / "four_data"


def manifest_rows(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return [r for r in rows if (r.get("params") or {}).get("applied", True) is not False]


def defect_of(r):
    d = r.get("defect")
    return None if d in (None, "none") else d


def heldout_item(r):
    return {"id": r["id"], "base": r["base_id"], "variant": r["variant"], "form": r["form"], "defect": defect_of(r)}


def practice_items(rows):
    seen, items = set(), []
    for r in sorted(rows, key=lambda r: (r["split"], r["base_id"], r["variant"])):
        if r["split"] not in ("practice_fit", "practice_check") or r["form"] != "html" or r["id"] in seen:
            continue
        seen.add(r["id"])
        items.append({"id": r["id"], "split": r["split"], "base": r["base_id"], "family": r.get("family"),
                      "variant": r["variant"], "defect": defect_of(r), "hard_negative": bool(r.get("hard_negative"))})
    return items


def heldout_items_eight(rows):
    cond = json.loads((EXP / "results/outputs/conditions.json").read_text())["items"]
    by_id = {}
    for r in rows:  # duplicated ids resolve to their original row (pixel-identical renders)
        if r["id"] not in by_id or r["variant"] == "original":
            by_id[r["id"]] = r
    held, seen = [], set()
    for c in ("heldout_html", "heldout_pixel"):
        for it in cond[c]:
            if not it["gen"] or it["id"] in seen:
                continue
            r = by_id[it["id"]]
            seen.add(it["id"])
            held.append(heldout_item(r))
    return held


def heldout_items_four(rows):
    held, seen = [], set()
    for r in sorted(rows, key=lambda r: (r["base_id"], r["variant"] != "original", r["form"], r["variant"])):
        if r["split"] != "heldout" or r["id"] in seen:
            continue
        seen.add(r["id"])
        held.append(heldout_item(r))
    return held


def screen_four(rows):
    """Keep injected rows whose Opus critique maps to the injected defect; clean rows pass."""
    recs = {json.loads(l)["id"]: json.loads(l) for l in open(FOUR_DATA / "obviousness_items.jsonl") if l.strip()}
    keep, report = [], Counter()
    for r in rows:
        d = r.get("defect")
        if d in (None, "none"):
            keep.append(r)
            continue
        rec = recs.get(r["id"])
        ok = rec is not None and rec.get("mapped") == d
        report[(r["split"], r["form"], d, "kept" if ok else ("unscreened" if rec is None else "dropped"))] += 1
        if ok:
            keep.append(r)
    return keep, report


def write_items(d, items, img_dir):
    (d / "images").mkdir(parents=True)
    for it in items:
        shutil.copy(img_dir / f"{it['id']}.png", d / "images" / f"{it['id']}.png")
    (d / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))


def clear(out, keep=()):
    out.mkdir(parents=True, exist_ok=True)
    for p in out.iterdir():
        if p.name in keep:
            continue
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--defects", default="eight", choices=["eight", "four"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    four = a.defects == "four"
    out = Path(a.out or (HERE / "bundle" / "four" if four else HERE / "bundle"))
    clear(out, keep=() if four else ("four",))
    screen = None
    if four:
        rows, screen = screen_four(manifest_rows(FOUR_DATA / "manifest.jsonl"))
        prac, held, img_dir = practice_items(rows), heldout_items_four(rows), FOUR_DATA / "images"
    else:
        rows = manifest_rows(EXP / "data/manifest.jsonl")
        prac, held, img_dir = practice_items(rows), heldout_items_eight(rows), EXP / "data/images"
    write_items(out / "practice", prac, img_dir)
    write_items(out / "heldout", held, img_dir)
    seen = {i["id"] for i in prac}
    bank = json.loads((EXP / "data/sentences.json").read_text())
    keys = FOUR + ["none"] if four else [k for k, v in bank.items() if isinstance(v, dict)]
    (out / "sentences.json").write_text(json.dumps({k: bank[k]["practice"] for k in keys if isinstance(bank.get(k), dict)}, indent=1))
    shutil.copy(EXP / "results/diagnosis/lexicon.json", out / "lexicon.json")
    (out / "evidence").mkdir()
    n_ev = 0
    with open(out / "evidence/baseline_critiques.jsonl", "w") as f:
        for l in open(EXP / "results/diagnosis/baseline_generations.jsonl"):
            g = json.loads(l)
            if g["id"] in seen:
                n_ev += 1
                f.write(json.dumps({"id": g["id"], "variant": g["variant"], "defect": g.get("defect"), "text": g["text"],
                                    "lexicon": g.get("lex_primary")}) + "\n")
    import critique_grader as cg
    from common import DESCRIPTIONS, KEYS, sentence_bank
    (out / "grader").mkdir()
    (out / "grader/rubric.txt").write_text(cg.RUBRIC)
    (out / "grader/descriptions.json").write_text(json.dumps(DESCRIPTIONS, indent=1))
    (out / "grader/bank.txt").write_text("\n".join(f"  - {s}" for key in KEYS for s in sentence_bank()[key]))
    import transformers
    assert transformers.__version__ == TRANSFORMERS, transformers.__version__
    (out / "reference").mkdir()
    shutil.copy(Path(find_spec("transformers").origin).parent / "models/qwen3_5/modeling_qwen3_5.py",
                out / "reference/modeling_qwen3_5.py")
    files = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(out.rglob("*")) if p.is_file() and p.relative_to(out).parts[0] != "four"}
    meta = {"name": "wsp-defect-neurons-data" + ("/four" if four else ""), "transformers": TRANSFORMERS,
            "defects": FOUR if four else "all eight",
            "practice_images": len(prac), "heldout_images": len(held),
            "heldout_bases": len({h["base"] for h in held}), "practice_critiques": n_ev,
            "practice_injected": dict(Counter(i["defect"] for i in prac if i["defect"])),
            "heldout_injected": dict(Counter(f"{i['form']}:{i['defect']}" for i in held if i["defect"]))}
    if screen is not None:
        meta["obviousness_screen"] = {" ".join(k): n for k, n in sorted(screen.items())}
    meta["sha256"] = files
    (out / "MANIFEST.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}: {len(prac)} practice, {len(held)} held-out ({meta['heldout_bases']} bases), {len(files)} files;"
          f" practice critiques {n_ev}")
    print("practice injected", meta["practice_injected"], "| held-out injected", meta["heldout_injected"])
    if screen is not None:
        print("screen", json.dumps(meta["obviousness_screen"], indent=1))


if __name__ == "__main__":
    main()
