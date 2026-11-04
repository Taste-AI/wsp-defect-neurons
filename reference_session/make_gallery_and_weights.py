"""Defect gallery (one practice page per defect, plus a clean original) and the "where the edit lives" weight picture.
Practice pages only (screened for brand copy in the data repair). Plotting only; no model is loaded."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import BASE, EDIT, GRID, INK, INK2, MUTED, NICE, OUT, SURF, plt, save  # noqa: E402

EXP = Path(__file__).resolve().parent.parent
ORDER = ["popup", "unstyled", "blank_region", "clashing_colors", "broken_images", "squeezed_column", "cut_off_edge",
         "overlapping_text"]
PICK = {}   # defect -> image id (filled from argv overrides "defect=id")


def gallery(seed=3):
    rows = [json.loads(l) for l in open(EXP / "data/manifest.jsonl")]
    rows = [r for r in rows if r["split"] == "practice_fit" and r["form"] == "html" and (r.get("params") or {}).get("applied", True) is not False]
    rng = np.random.default_rng(seed)
    picks = {}
    for d in ORDER:
        c = sorted([r for r in rows if r["variant"] == d], key=lambda r: r["id"])
        picks[d] = PICK.get(d) or c[rng.integers(len(c))]["id"]
    orig = PICK.get("original") or sorted([r for r in rows if r["variant"] == "original" and not r.get("hard_negative")], key=lambda r: r["id"])[7]["id"]
    tiles = [("Clean page", orig)] + [(NICE[d], picks[d]) for d in ORDER]
    fig, axes = plt.subplots(3, 3, figsize=(15, 9.6), gridspec_kw={"hspace": 0.18, "wspace": 0.04})
    for ax, (lab, i) in zip(axes.ravel(), tiles):
        im = Image.open(EXP / "data/images" / f"{i}.png").convert("RGB")
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.set_title(lab, loc="left", fontsize=12.5, color=INK, fontweight="bold" if lab != "Clean page" else "normal")
    fig.suptitle("Eight defects injected into generated web pages", x=0.12, ha="left", fontsize=16, fontweight="bold", y=0.96)
    save(fig, "00_defect_gallery.png")
    print(json.dumps({"original": orig, **picks}))


def weights():
    info = json.loads((EXP / "results/runs/claude_local_02/edits/final_v1.json").read_text())["parts"]
    changed = {}
    for part in info.values():
        for d, v in part["neurons"].items():
            changed.setdefault(part["layer"], []).append((v["neuron"], d))
    fig, ax = plt.subplots(figsize=(13, 4.4))
    for L in range(24):
        ax.add_patch(plt.Rectangle((L - 0.32, 0), 0.64, 3584, fc="#f1f0ec", ec=GRID, lw=0.8))
        for n, d in changed.get(L, []):
            ax.plot([L - 0.32, L + 0.32], [n, n], color=EDIT, lw=3.2, solid_capstyle="butt")
            ax.text(L + 0.42, n, NICE[d], va="center", fontsize=10, color=INK)
    ax.set_xlim(-0.8, 24.6)
    ax.set_ylim(3584, 0)
    ax.set_xticks(range(24), [str(L) for L in range(24)], fontsize=9.5)
    ax.set_yticks([0, 1792, 3584], ["0", "1,792", "3,584"])
    ax.set_xlabel("decoder layer")
    ax.set_ylabel("MLP neuron")
    ax.tick_params(length=0)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.set_title("Where the edit lives: 4 of 86,016 MLP neurons", loc="left", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.125, -0.04, "Each repurposed neuron gets a new input row (gate), a new input row (up) and a new output column "
             "(down): 3 × 1,024 weights, 12,288 in total, out of 0.8B. Every value computed in closed form from forward passes.",
             fontsize=9.5, color=MUTED)
    save(fig, "03b_where_the_edit_lives.png")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        k, v = a.split("=", 1)
        PICK[k] = v
    gallery()
    weights()
