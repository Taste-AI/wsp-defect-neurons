"""Diagnostic 3: the WRITE side. If the context tells the model what is wrong, does it say it? And which residual
direction carries "the context says X is wrong"?

For each defect X: hinted prompt = critique prompt + " Hint: <assertion of X>" (wording not from the sentence bank).
(a) behaviour: greedy critiques of 6 injected-X practice_fit pages under the hinted prompt, lexicon reading;
(b) direction: teacher-force the fixed opener under the plain and the hinted prompt on 24 mixed practice_fit pages
    and save the mean residual difference (hinted - plain) per layer at the 6 answer positions.
Writes results/runs/<RUN>/hint_vectors.npz (v[X] shape (24, 6, H)) and hint_behaviour.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool import RUNDIR, Tool, manifest  # noqa: E402
from forward_core import CRITIQUE_PROMPT  # noqa: E402
from experiments.steerable_judge.wsp_defects_v1.harness import readouts  # noqa: E402

HINT = {
    "unstyled": "the page's CSS stylesheet failed to load, so it is unstyled HTML.",
    "squeezed_column": "the layout is stuck in a narrow mobile-width column in the middle of a wide desktop screen.",
    "cut_off_edge": "the content overflows the right edge of the viewport and is cut off.",
    "popup": "a modal popup is covering the page.",
    "blank_region": "a large area under the header is blank where the content should be.",
    "broken_images": "the images failed to load and show up as grey placeholder boxes.",
    "overlapping_text": "the headline text is drawn on top of the paragraph text.",
    "clashing_colors": "the colour palette is garish and clashing.",
}
OPENER = "The biggest visible problem is"


def main():
    rows = manifest()
    lex, _ = readouts.load_lexicon()
    T = Tool()
    beh = {}
    for d, h in HINT.items():
        inj = sorted([r for r in rows if r["variant"] == d], key=lambda r: r["id"])[:6]
        texts = T.generate([r["id"] for r in inj], prompt=CRITIQUE_PROMPT + " Hint: " + h, batch_size=6)
        named = [readouts.name_defect(t, lex) for t in texts]
        beh[d] = {"named_rate": float(np.mean([n == d for n in named])), "named": named, "texts": texts}
        print(d, beh[d]["named_rate"], texts[0][:160], flush=True)
    (RUNDIR / "hint_behaviour.json").write_text(json.dumps(beh, indent=1))
    # mixed pages: 12 originals + 12 injected (all defects), fixed order
    orig = sorted([r for r in rows if r["variant"] == "original"], key=lambda r: r["id"])[:12]
    inj = sorted([r for r in rows if r.get("defect") not in (None, "none")], key=lambda r: r["id"])[:12]
    ids = [r["id"] for r in orig + inj]
    L = list(range(24))
    base = T.forced(ids, [OPENER] * len(ids), layers=L, batch_images=8, keep_image_mean=False, logits=False)
    B = np.stack([np.stack([r["resid"][k] for k in L]) for r in base])          # (n, 24, 6, H)
    vecs = {}
    for d, h in HINT.items():
        res = T.forced(ids, [OPENER] * len(ids), layers=L, batch_images=8, keep_image_mean=False, logits=False,
                       prompt=CRITIQUE_PROMPT + " Hint: " + h)
        Hh = np.stack([np.stack([r["resid"][k] for k in L]) for r in res])
        vecs[d] = (Hh - B).mean(0).astype(np.float32)
        print(d, "vec norms by layer (last pos):", np.round(np.linalg.norm(vecs[d][:, -1], axis=-1)[::4], 1), flush=True)
    np.savez(RUNDIR / "hint_vectors.npz", base_norm=np.linalg.norm(B, axis=-1).mean(0), **vecs)


if __name__ == "__main__":
    main()
