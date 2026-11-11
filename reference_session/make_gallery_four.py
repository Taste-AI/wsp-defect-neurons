"""Four-defect gallery (2026-11-10, after the session): the task's default version keeps popup, blank region, clashing
colours and unstyled. One page, five renders: the clean Taskflow practice page (076ff2b301621919, also in the
eight-defect gallery) and the same page with each defect injected by the task's own HTML recipes (data/inject_html.py,
practice settings, fixed seeds) and rendered by the task's offline renderer (data/render.py, which reproduces the
stored clean render byte for byte). Practice pages each carry one defect, so these four renders are made for the
figure only; they are not task pages. Plotting and rendering only; no model is loaded.

  uv run python .../make_gallery_four.py   -> figures/00_defect_gallery_four.png (results/figures/00_defect_gallery.png in
  the repository; the eight-defect gallery is 00_defect_gallery_eight.png there)
"""
import json
import sys
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP / "data"))
from make_figures import GRID, INK, NICE, plt, save  # noqa: E402
from inject_html import inject  # noqa: E402
from render import render_one  # noqa: E402

CLEAN_HTML = EXP / "data/html/80c6a037ede4__original.html"   # image 076ff2b301621919
SEEDS = {"popup": 11, "blank_region": 12, "clashing_colors": 13, "unstyled": 14}
FOUR = list(SEEDS)


def renders(tmp: Path) -> dict:
    src = CLEAN_HTML.read_text()
    pages = {"original": src}
    for d, seed in SEEDS.items():
        html, params = inject(src, d, seed)
        assert params.get("applied", True), (d, params)
        pages[d] = html
    out = {}
    for name, html in pages.items():
        (tmp / f"{name}.html").write_text(html)
        meta = render_one(tmp / f"{name}.html", tmp / f"{name}.png")
        assert meta.get("ok"), (name, meta)
        out[name] = Image.open(tmp / f"{name}.png").convert("RGB")
    return out


def tile(ax, label, im, bold=True, size=12.5):
    ax.imshow(im)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.set_title(label, loc="left", fontsize=size, color=INK, fontweight="bold" if bold else "normal")


def main():
    with tempfile.TemporaryDirectory() as t:
        ims = renders(Path(t))
    fig = plt.figure(figsize=(15, 5.5))
    gs = fig.add_gridspec(2, 4, hspace=0.16, wspace=0.05)
    tile(fig.add_subplot(gs[:, :2]), "Clean page", ims["original"], bold=False, size=14)
    for k, d in enumerate(FOUR):
        tile(fig.add_subplot(gs[k // 2, 2 + k % 2]), NICE[d], ims[d])
    fig.suptitle("Four defects injected into one generated web page", x=0.125, ha="left", fontsize=16,
                 fontweight="bold", y=1.03)
    save(fig, "00_defect_gallery_four.png")
    print(json.dumps(SEEDS))


if __name__ == "__main__":
    main()
