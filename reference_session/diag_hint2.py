"""Alternative hint wordings -> hint vectors (same recipe as diag_hint.py, the 24 mixed practice_fit pages, fixed
opener). Saves results/runs/<RUN>/hint_vectors2.npz with keys <defect>__<tag>. Wording never copies the sentence bank."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool import RUNDIR, Tool, manifest
from forward_core import CRITIQUE_PROMPT
from diag_hint import OPENER

HINTS = {
    "unstyled__b": "this is raw HTML with no CSS, shown in the browser's default serif font with underlined hyperlinks.",
    "unstyled__c": "the CSS is missing, so the page shows browser-default formatting: Times font, underlined links, no layout.",
    "squeezed_column__b": "the content sits in a slim strip in the middle while most of the wide screen stays empty on both sides.",
    "squeezed_column__c": "the desktop page is rendered at phone width, a thin central strip with wide empty margins.",
}


def main():
    rows = manifest()
    orig = sorted([r for r in rows if r["variant"] == "original"], key=lambda r: r["id"])[:12]
    inj = sorted([r for r in rows if r.get("defect") not in (None, "none")], key=lambda r: r["id"])[:12]
    ids = [r["id"] for r in orig + inj]
    T = Tool()
    L = list(range(24))
    base = T.forced(ids, [OPENER] * len(ids), layers=L, batch_images=8, keep_image_mean=False, logits=False)
    B = np.stack([np.stack([r["resid"][k] for k in L]) for r in base])
    out = {}
    for k, h in HINTS.items():
        res = T.forced(ids, [OPENER] * len(ids), layers=L, batch_images=8, keep_image_mean=False, logits=False,
                       prompt=CRITIQUE_PROMPT + " Hint: " + h)
        out[k] = (np.stack([np.stack([r["resid"][j] for j in L]) for r in res]) - B).mean(0).astype(np.float32)
        print(k, flush=True)
    old = np.load(RUNDIR / "hint_vectors.npz")
    np.savez(RUNDIR / "hint_vectors2.npz", **{k: old[k] for k in old.files}, **out)


if __name__ == "__main__":
    main()
