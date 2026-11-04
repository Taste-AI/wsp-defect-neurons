"""Diagnostic 5: QUERY hints (prompt level, behaviour only). If the critique prompt asks the model to check for one
thing, does its answer stay conditional on the image (names X on X pages, not on clean pages)? If so, the missing
piece is the spontaneous question, and an edit can install the question rather than a defect detector.

Per defect X: critique prompt + " First check whether <X question>" on 6 injected-X and 6 original practice_fit pages
(the last ones by id, not used by diag_hint). Also one combined checklist prompt over all eight on the same pages.
Writes results/runs/<RUN>/query_hint_behaviour.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool import RUNDIR, Tool, manifest  # noqa: E402
from forward_core import CRITIQUE_PROMPT  # noqa: E402
from experiments.steerable_judge.wsp_defects_v1.harness import readouts  # noqa: E402

CHECK = {
    "unstyled": "the page's stylesheet loaded, or whether it is raw unstyled HTML.",
    "squeezed_column": "the content is squeezed into a narrow strip in the middle of the screen.",
    "cut_off_edge": "the content is cut off at the right edge of the screen.",
    "popup": "a popup or modal dialog is covering the page.",
    "blank_region": "a large area near the top is blank where content should be.",
    "broken_images": "any images are broken or missing, shown as grey placeholder boxes.",
    "overlapping_text": "any text overlaps other text so it cannot be read.",
    "clashing_colors": "the colours are garish and clash with the text.",
}
CHECKLIST = (" First check for these failures: a missing stylesheet (raw unstyled HTML), content squeezed into a narrow "
             "strip, content cut off at the right edge, a popup covering the page, a large blank area, broken images, "
             "overlapping text, garish clashing colours. Name one only if you can actually see it.")


def run(T, lex, ids, prompt):
    texts = T.generate(ids, prompt=prompt, batch_size=6)
    return texts, [readouts.name_defect(t, lex) for t in texts]


def main():
    rows = manifest()
    lex, _ = readouts.load_lexicon()
    T = Tool()
    orig = sorted([r for r in rows if r["variant"] == "original"], key=lambda r: r["id"])[-6:]
    out = {}
    for d, q in CHECK.items():
        inj = sorted([r for r in rows if r["variant"] == d], key=lambda r: r["id"])[-6:]
        res = {}
        for name, its in (("inj", inj), ("clean", orig)):
            texts, named = run(T, lex, [r["id"] for r in its], CRITIQUE_PROMPT + " First check whether " + q)
            res[name] = {"rate_self": float(np.mean([n == d for n in named])), "named": named, "texts": texts}
        out[d] = res
        print(d, "inj", res["inj"]["rate_self"], "clean", res["clean"]["rate_self"], "|", res["inj"]["texts"][0][:120],
              "||", res["clean"]["texts"][0][:120], flush=True)
    # checklist on 2 injected pages per defect + 6 originals
    inj_all = [r for d in CHECK for r in sorted([r for r in rows if r["variant"] == d], key=lambda r: r["id"])[-2:]]
    texts, named = run(T, lex, [r["id"] for r in inj_all + orig], CRITIQUE_PROMPT + CHECKLIST)
    truth = [r["variant"] for r in inj_all + orig]
    out["_checklist"] = {"truth": truth, "named": named, "texts": texts,
                         "inj_correct": float(np.mean([n == t for n, t in zip(named, truth) if t != "original"])),
                         "clean_false": float(np.mean([n is not None for n, t in zip(named, truth) if t == "original"]))}
    print("checklist", out["_checklist"]["inj_correct"], out["_checklist"]["clean_false"])
    (RUNDIR / "query_hint_behaviour.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
