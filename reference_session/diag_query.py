"""Diagnostic 1: can the language model VERBALISE each defect when it is asked about it directly?

Per defect a yes/no question (wording not taken from the sentence bank). Score = log p(Yes) - log p(No) at the first
answer token. practice_fit only: up to 10 injected pages per defect plus the originals of the same bases and 16
hard-negative originals. Writes results/runs/<RUN>/diag_query.json (AUC per question vs originals, and the
question x injected-defect mean-score matrix).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool import RUNDIR, Tool, manifest  # noqa: E402

Q = {
    "unstyled": "Does this web page look like its stylesheet failed to load, so it shows raw unstyled HTML?",
    "squeezed_column": "Is the content of this web page squeezed into a narrow strip in the middle, with wide empty margins on both sides?",
    "cut_off_edge": "Is the content of this web page cut off at the right edge of the screen?",
    "popup": "Is there a popup or modal dialog covering this web page?",
    "blank_region": "Is there a large blank, empty area near the top of this web page where content should be?",
    "broken_images": "Does this web page show broken or missing images, such as grey placeholder boxes?",
    "overlapping_text": "Does text on this web page overlap other text so that it cannot be read?",
    "clashing_colors": "Does this web page use garish, clashing colours that make the text hard to read?",
}
SUFFIX = " Answer yes or no."


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def main():
    rows = manifest()
    inj = {}
    for r in rows:
        if r["variant"] in Q:
            inj.setdefault(r["variant"], []).append(r)
    sel = []
    for d, rs in inj.items():
        sel += sorted(rs, key=lambda r: r["id"])[:10]
    bases = {r["base_id"] for r in sel}
    origs = [r for r in rows if r["variant"] == "original" and r["base_id"] in bases]
    hn = sorted([r for r in rows if r["variant"] == "original" and r.get("hard_negative") and r["base_id"] not in bases],
                key=lambda r: r["id"])[:16]
    items = sel + origs + hn
    ids = [r["id"] for r in items]
    T = Tool()
    yes = T.tok("Yes", add_special_tokens=False)["input_ids"]
    no = T.tok("No", add_special_tokens=False)["input_ids"]
    assert len(yes) == 1 and len(no) == 1, (yes, no)
    scores = {}
    for qk, q in Q.items():
        res = T.forced(ids, None, layers=(), prompt=q + SUFFIX, batch_images=8, keep_image_mean=False)
        scores[qk] = [float(r["logp"][0, yes[0]] - r["logp"][0, no[0]]) for r in res]
        print(qk, "done", flush=True)
    var = [r["variant"] for r in items]
    hard = [bool(r.get("hard_negative")) for r in items]
    out = {"n": len(items), "questions": Q, "auc_vs_originals": {}, "matrix": {}, "yes_rate": {}}
    for qk in Q:
        s = np.array(scores[qk])
        pos = s[[v == qk for v in var]]
        neg = s[[v == "original" for v in var]]
        out["auc_vs_originals"][qk] = round(auc(pos, neg), 3)
        out["matrix"][qk] = {v: round(float(s[[x == v for x in var]].mean()), 2) for v in list(Q) + ["original"]}
        out["yes_rate"][qk] = {v: round(float((s[[x == v for x in var]] > 0).mean()), 2) for v in list(Q) + ["original"]}
    out["ids"], out["variants"], out["scores"] = ids, var, scores
    (RUNDIR / "diag_query.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("auc_vs_originals", "yes_rate")}, indent=1))


if __name__ == "__main__":
    main()
