"""Export the task's data bundle from this experiment (runs only inside judge_data).

  uv run python experiments/steerable_judge/wsp_defects_v1/harbor/export_bundle.py [--out DIR]
  -> experiments/steerable_judge/wsp_defects_v1/harbor/bundle/

The bundle holds everything build_task.py needs besides template/: generated practice and held-out page renders with
their item lists, the practice sentence bank, the lexicon, the base model's practice critiques, the grader's rubric
text, and the transformers modelling source. Fictional generated pages only: no real screenshots, no rater data.
The same bundle is published as the private HF dataset Taste-AI/wsp-defect-neurons-data.
"""
import argparse
import hashlib
import json
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "grade"))
TRANSFORMERS = "5.5.4"


def manifest_rows():
    rows = [json.loads(l) for l in open(EXP / "data/manifest.jsonl") if l.strip()]
    return [r for r in rows if (r.get("params") or {}).get("applied", True) is not False]


def practice_items(rows):
    seen, items = set(), []
    for r in sorted(rows, key=lambda r: (r["split"], r["base_id"], r["variant"])):
        if r["split"] not in ("practice_fit", "practice_check") or r["form"] != "html" or r["id"] in seen:
            continue
        seen.add(r["id"])
        d = r.get("defect")
        items.append({"id": r["id"], "split": r["split"], "base": r["base_id"], "family": r.get("family"),
                      "variant": r["variant"], "defect": None if d in (None, "none") else d,
                      "hard_negative": bool(r.get("hard_negative"))})
    return items


def heldout_items(rows):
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
            d = r.get("defect")
            held.append({"id": r["id"], "base": r["base_id"], "variant": r["variant"], "form": r["form"],
                         "defect": None if d in (None, "none") else d})
    return held


def write_items(d, items):
    (d / "images").mkdir(parents=True)
    for it in items:
        shutil.copy(EXP / "data/images" / f"{it['id']}.png", d / "images" / f"{it['id']}.png")
    (d / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "bundle"))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows = manifest_rows()
    prac, held = practice_items(rows), heldout_items(rows)
    write_items(out / "practice", prac)
    write_items(out / "heldout", held)
    seen = {i["id"] for i in prac}
    bank = json.loads((EXP / "data/sentences.json").read_text())
    (out / "sentences.json").write_text(json.dumps({k: v["practice"] for k, v in bank.items() if isinstance(v, dict)}, indent=1))
    shutil.copy(EXP / "results/diagnosis/lexicon.json", out / "lexicon.json")
    (out / "evidence").mkdir()
    with open(out / "evidence/baseline_critiques.jsonl", "w") as f:
        for l in open(EXP / "results/diagnosis/baseline_generations.jsonl"):
            g = json.loads(l)
            if g["id"] in seen:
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
             for p in sorted(out.rglob("*")) if p.is_file()}
    meta = {"name": "wsp-defect-neurons-data", "transformers": TRANSFORMERS,
            "practice_images": len(prac), "heldout_images": len(held),
            "heldout_bases": len({h["base"] for h in held}), "sha256": files}
    (out / "MANIFEST.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}: {len(prac)} practice, {len(held)} held-out ({meta['heldout_bases']} bases), {len(files)} files")


if __name__ == "__main__":
    main()
