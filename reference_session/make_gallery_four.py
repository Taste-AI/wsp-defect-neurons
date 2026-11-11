"""Four-defect gallery (2026-11-10, after the session): the task's default version keeps popup, blank region, clashing
colours and unstyled. Same hand-picked practice pages as the eight-defect gallery (make_gallery_and_weights.py; picks
avoid real brands). Clean page on the left, the four defects in a 2x2 grid. Plotting only; no model is loaded.

  uv run python .../make_gallery_four.py   -> figures/00_defect_gallery_four.png (results/figures/00_defect_gallery.png in
  the repository; the eight-defect gallery is 00_defect_gallery_eight.png there)
"""
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import GRID, INK, NICE, plt, save  # noqa: E402

EXP = Path(__file__).resolve().parent.parent
PICKS = {"original": "076ff2b301621919", "popup": "15543e6b0ab040be", "blank_region": "39d6f983204535e7",
         "clashing_colors": "3436e087b60d25f9", "unstyled": "0b87a6a127a1163d"}
FOUR = ["popup", "blank_region", "clashing_colors", "unstyled"]


def tile(ax, label, image_id, bold=True, size=12.5):
    ax.imshow(Image.open(EXP / "data/images" / f"{image_id}.png").convert("RGB"))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.set_title(label, loc="left", fontsize=size, color=INK, fontweight="bold" if bold else "normal")


def main():
    fig = plt.figure(figsize=(15, 5.5))
    gs = fig.add_gridspec(2, 4, hspace=0.16, wspace=0.05)
    tile(fig.add_subplot(gs[:, :2]), "Clean page", PICKS["original"], bold=False, size=14)
    for k, d in enumerate(FOUR):
        tile(fig.add_subplot(gs[k // 2, 2 + k % 2]), NICE[d], PICKS[d])
    fig.suptitle("Four defects injected into generated web pages", x=0.125, ha="left", fontsize=16,
                 fontweight="bold", y=1.03)
    save(fig, "00_defect_gallery_four.png")


if __name__ == "__main__":
    main()
