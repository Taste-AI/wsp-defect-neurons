"""Figures for the thread / blog post (static PNGs, light theme, 2x). Plotting only: no model is loaded.

  uv run python experiments/steerable_judge/wsp_defects_v1/manual_edit/make_figures.py
Writes results/runs/claude_local_02/figures/*.png. Held-out numbers: lexicon reading of the CUDA arms
(results/outputs/lexicon_compare_final_v1_vs_unedited.json) until the Opus-graded endpoints replace them.
"""
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

EXP = Path(__file__).resolve().parent.parent
RUN = EXP / "results/runs/claude_local_02"
OUT = RUN / "figures"
OUT.mkdir(exist_ok=True)

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
BASE, EDIT, LEAK = "#a3a29c", "#2a78d6", "#e34948"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 12,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF})
NICE = {"popup": "Popup covering page", "clashing_colors": "Clashing colours", "unstyled": "No CSS (unstyled)",
        "blank_region": "Blank region", "broken_images": "Broken images", "cut_off_edge": "Cut off at edge",
        "squeezed_column": "Squeezed column", "overlapping_text": "Overlapping text"}
TARGETED = {"popup", "clashing_colors", "unstyled", "blank_region"}


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- 1. before / after
def before_after(img_id, base_txt, edit_txt, name, label):
    img = Image.open(EXP / "data/images" / f"{img_id}.png").convert("RGB")
    fig = plt.figure(figsize=(12, 5.4))
    ax = fig.add_axes([0.0, 0.08, 0.5, 0.84])
    ax.imshow(img)
    ax.set_axis_off()
    ax.set_title(f"Held-out page ({label})", loc="left", fontsize=12, color=INK2, pad=8)
    tx = fig.add_axes([0.53, 0.08, 0.47, 0.84])
    tx.set_axis_off()
    blocks = [("Unedited Qwen3.5-0.8B", base_txt, BASE), ("After adding 4 hand-built neurons", edit_txt, EDIT)]
    y = 0.97
    for title, txt, col in blocks:
        tx.add_patch(FancyBboxPatch((0.0, y - 0.43), 0.012, 0.40, boxstyle="square,pad=0", color=col, transform=tx.transAxes))
        tx.text(0.035, y - 0.02, title, fontsize=13, fontweight="bold", color=INK, va="top", transform=tx.transAxes)
        tx.text(0.035, y - 0.10, "\n".join(textwrap.wrap("“" + txt + "”", 52)), fontsize=12.5, color=INK, va="top",
                transform=tx.transAxes, linespacing=1.4)
        y -= 0.50
    fig.text(0.53, 0.02, "Same prompt, greedy decoding: “…describe the biggest visible problem with the page…”",
             fontsize=10, color=MUTED)
    save(fig, name)


# ---------------------------------------------------------------- 2. asked vs volunteered
def asked_vs_volunteered():
    q = json.loads((RUN / "diag_query.json").read_text())
    auc = q["auc_vs_originals"]
    prod = {"popup": 42, "unstyled": 4, "clashing_colors": 92, "broken_images": 8, "blank_region": 52,
            "overlapping_text": 12, "squeezed_column": 0, "cut_off_edge": 7}   # diagnosis, Opus reading, practice pages
    order = sorted(auc, key=lambda k: auc[k])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, gridspec_kw={"wspace": 0.08})
    yy = np.arange(len(order))
    a1.barh(yy, [auc[k] - 0.5 for k in order], left=0.5, height=0.55, color=EDIT)
    for i, k in enumerate(order):
        a1.text(auc[k] + 0.01, i, f"{auc[k]:.2f}", va="center", fontsize=11, color=INK)
    a1.set_xlim(0.5, 1.08)
    a1.axvline(0.5, color=MUTED, lw=1)
    a1.set_yticks(yy, [NICE[k] for k in order])
    a1.set_title("Asked “Is there a <defect>? Answer yes or no.”\nseparates defect pages from clean ones (AUC; 0.5 = chance)",
                 loc="left", fontsize=12, color=INK)
    a2.barh(yy, [prod[k] for k in order], height=0.55, color=BASE)
    for i, k in enumerate(order):
        a2.text(prod[k] + 1.5, i, f"{prod[k]}%", va="center", fontsize=11, color=INK)
    a2.set_xlim(0, 105)
    a2.set_title("Asked for a one-sentence critique,\nnames the defect unprompted (% of defect pages)", loc="left",
                 fontsize=12, color=INK)
    for a in (a1, a2):
        a.grid(axis="x", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(length=0)
    fig.suptitle("The model can tell, but rarely says so", x=0.02, ha="left", fontsize=16, fontweight="bold", y=1.02)
    fig.text(0.02, -0.04, "Unedited Qwen3.5-0.8B on practice pages. Left: log p(Yes) − log p(No), 10 injected pages per defect "
             "vs their originals. Right: Opus reading of free critiques.", fontsize=9.5, color=MUTED)
    save(fig, "02_asked_vs_volunteered.png")


# ---------------------------------------------------------------- 3. the edit
def edit_diagram():
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 5.2)
    ax.set_axis_off()

    def box(x, y, w, h, title, sub, fc=SURF, ec=GRID):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=12, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=10.5, color=INK2)

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=MUTED, lw=1.4))

    box(0.1, 1.7, 2.2, 1.2, "Residual stream", "at the answer position")
    box(3.2, 3.0, 3.4, 1.25, "gate: “page shows the defect”", "readout of the model's own state", fc="#eef4fc", ec=EDIT)
    box(3.2, 0.35, 3.4, 1.25, "up: “the answer is starting”", "readout of position in the answer", fc="#eef4fc", ec=EDIT)
    ax.add_patch(plt.Circle((7.55, 2.3), 0.33, fc=SURF, ec=INK2, lw=1.4))
    ax.text(7.55, 2.3, "×", ha="center", va="center", fontsize=18, color=INK)
    ax.text(7.55, 1.62, "silu(gate) × up\n= AND", ha="center", va="top", fontsize=10, color=INK2)
    box(8.6, 1.7, 3.8, 1.2, "write: “this defect is the problem”", "the model's own hint state")
    arrow((2.3, 2.45), (3.2, 3.55))
    arrow((2.3, 2.15), (3.2, 1.0))
    arrow((6.6, 3.55), (7.3, 2.55))
    arrow((6.6, 1.0), (7.3, 2.05))
    arrow((7.88, 2.3), (8.6, 2.3))
    ax.text(0.1, 5.1, "One repurposed MLP neuron per defect", fontsize=16, fontweight="bold", color=INK, va="top")
    ax.text(0.1, 0.05, "4 neurons · 12,288 weights changed (0.0015% of the model) · every number computed in closed form "
            "from forward passes · no gradients", fontsize=10.5, color=INK2)
    save(fig, "03_edit_diagram.png")


# ---------------------------------------------------------------- 4. held-out by condition
def heldout_conditions():
    d = json.loads((EXP / "results/outputs/lexicon_compare_final_v1_vs_unedited.json").read_text())["conditions"]
    inj = [("Generated pages,\ndefect in the HTML", d["heldout_html"]["paired_injected"]),
           ("Generated pages,\ndefect painted into pixels", d["heldout_pixel"]["paired_injected"]),
           ("Real screenshots,\ndefect painted into pixels", d["realpage"]["paired_injected"])]
    cl = [("Generated pages (originals)", d["heldout_html"]["clean"]["original"]),
          ("Real screenshots (originals)", d["realpage"]["clean"]["original"]),
          ("Photographs (not web pages)", d["photos"]["clean"]["photos"])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"wspace": 0.55})
    for i, (lab, p) in enumerate(inj):
        b, e = 100 * p["base"], 100 * p["edited"]
        a1.plot([b, e], [i, i], color=GRID, lw=3, zorder=1)
        a1.scatter([b], [i], s=90, color=BASE, zorder=2, edgecolor=SURF, linewidth=2)
        a1.scatter([e], [i], s=90, color=EDIT, zorder=3, edgecolor=SURF, linewidth=2)
        a1.text(max(b, e) + 1.5, i, f"{100 * p['diff']:+.1f} pts (se {100 * p['se']:.1f})", va="center", fontsize=11,
                color=INK)
    a1.set_yticks(range(3), [x[0] for x in inj])
    a1.invert_yaxis()
    a1.set_xlim(0, 45)
    a1.set_xlabel("% of defect pages where the critique names the defect")
    a1.set_title("Naming the injected defect, held-out pages", loc="left", fontsize=12.5, color=INK, pad=12)
    for i, (lab, c) in enumerate(cl):
        b, e = 100 * c["base"] / c["n"], 100 * c["edited"] / c["n"]
        col = LEAK if e - b > 10 else EDIT
        a2.plot([b, e], [i, i], color=GRID, lw=3, zorder=1)
        a2.scatter([b], [i], s=90, color=BASE, zorder=2, edgecolor=SURF, linewidth=2)
        a2.scatter([e], [i], s=90, color=col, zorder=3, edgecolor=SURF, linewidth=2)
        a2.text(max(b, e) + 1.5, i, f"{c['base']} → {c['edited']} of {c['n']}", va="center", fontsize=11, color=INK)
    a2.set_yticks(range(3), [x[0] for x in cl])
    a2.invert_yaxis()
    a2.set_xlim(0, 80)
    a2.set_xlabel("% of clean images where the critique claims a defect")
    a2.set_title("False alarms", loc="left", fontsize=12.5, color=INK, pad=12)
    for a in (a1, a2):
        a.grid(axis="x", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(length=0)
    a1.scatter([], [], color=BASE, s=60, label="unedited")
    a1.scatter([], [], color=EDIT, s=60, label="edited")
    fig.legend(loc="upper right", bbox_to_anchor=(0.99, 1.09), ncol=2, frameon=False, fontsize=11)
    fig.suptitle("Works on held-out pages like the ones it was built on; not on real screenshots", x=0.02, ha="left",
                 fontsize=15, fontweight="bold", y=1.08)
    fig.text(0.02, -0.06, "Paired, same images and batch layout, CUDA. Lexicon reading (Opus-graded numbers to follow). "
             "Photographs: the blank-region neuron misfires on large flat areas.", fontsize=9.5, color=MUTED)
    save(fig, "04_heldout_conditions.png")


# ---------------------------------------------------------------- 5. per defect on held-out generated pages
def heldout_per_defect():
    bd = json.loads((EXP / "results/outputs/lexicon_compare_final_v1_vs_unedited.json").read_text())["conditions"]["heldout_html"]["by_defect"]
    order = ["popup", "clashing_colors", "unstyled", "blank_region", "broken_images", "cut_off_edge", "squeezed_column",
             "overlapping_text"]
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, k in enumerate(order):
        x = bd[k]
        b, e = 100 * x["base"] / x["n"], 100 * x["edited"] / x["n"]
        ax.plot([b, e], [i, i], color=GRID, lw=3, zorder=1)
        ax.scatter([b], [i], s=90, color=BASE, zorder=2, edgecolor=SURF, linewidth=2)
        ax.scatter([e], [i], s=90, color=EDIT if k in TARGETED else BASE, zorder=3, edgecolor=SURF, linewidth=2)
        ax.text(max(b, e) + 2, i, f"{x['base']} → {x['edited']} of {x['n']}", va="center", fontsize=11, color=INK)
    ax.set_yticks(range(len(order)), [NICE[k] + ("" if k in TARGETED else "  (no neuron)") for k in order])
    ax.invert_yaxis()
    ax.axhline(3.5, color=GRID, lw=1, ls="--")
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of held-out defect pages where the critique names the defect")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title("Per defect, held-out generated pages (HTML defects)", loc="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.02, -0.03, "Unedited (grey) vs edited (blue). Lexicon reading; it undercounts plain blank-region phrasings.",
             fontsize=9.5, color=MUTED)
    save(fig, "05_heldout_per_defect.png")


# ---------------------------------------------------------------- 6. neuron selectivity
def neuron_selectivity():
    man = {}
    for l in open(EXP / "data/manifest.jsonl"):
        r = json.loads(l)
        if r["id"] not in man or r["variant"] == "original":
            man[r["id"]] = r
    rows = [json.loads(l) for l in open(RUN / "heldout/final_v1/heldout_html.jsonl")]
    names = [("popup", 0), ("blank_region", 1), ("clashing_colors", 2)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, gridspec_kw={"wspace": 0.12})
    rng = np.random.default_rng(0)
    for ax, (k, j) in zip(axes, names):
        groups = [("defect pages", [r["watch"][j] for r in rows if man[r["id"]].get("defect") == k], EDIT),
                  ("clean pages", [r["watch"][j] for r in rows if man[r["id"]]["variant"] in ("original", "benign")], BASE),
                  ("other defects", [r["watch"][j] for r in rows if man[r["id"]].get("defect") not in (None, "none", k)], BASE)]
        for i, (lab, v, col) in enumerate(groups):
            v = np.clip(np.array(v), -0.5, None)
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=14, color=col, alpha=0.75, linewidths=0)
        ax.set_xticks(range(3), [g[0] + f"\n(n={len(g[1])})" for g in groups], fontsize=10)
        ax.set_title(f"{NICE[k]} neuron", loc="left", fontsize=12, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_ylabel("peak activation during the answer")
    fig.suptitle("The popup neuron is selective; the clashing-colours neuron is not", x=0.02, ha="left", fontsize=15, fontweight="bold", y=1.04)
    fig.text(0.02, -0.08, "248 held-out generated pages (first 83 bases), activations recorded during greedy generation. "
             "Clashing fires on some clean pages too: its gate also reads the model's own colour words.", fontsize=9.5, color=MUTED)
    save(fig, "06_neuron_selectivity.png")


# ---------------------------------------------------------------- 7. position readout
def position_readout():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_edit import load, ridge
    z, meta = load(16)
    A = z["ans"].astype(np.float32)
    n = z["n_pos"]
    P = A.shape[1]
    valid = np.arange(P)[None, :] < n[:, None]
    fam = np.array([m["family"] or m["base_id"] for m in meta])
    rng = np.random.default_rng(1)
    ug = np.array(sorted(set(fam)))
    rng.shuffle(ug)
    fold = np.array([{g: i % 5 for i, g in enumerate(ug)}[g] for g in fam])
    img = z["img"].astype(np.float32)
    txt = z["txt"].astype(np.float32)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for K, col in ((0, BASE), (12, EDIT)):
        early = (np.arange(P)[None, :] <= K) & valid
        S = np.full(A.shape[:2], np.nan)
        for f in range(5):
            tr, te = fold != f, fold == f
            Xo = np.concatenate([img[tr].reshape(-1, 1024), txt[tr].reshape(-1, 1024)])
            Xo = Xo[rng.choice(len(Xo), min(20000, len(Xo)), replace=False)]
            Xe, Xl = A[tr][early[tr]], A[tr][valid[tr] & ~early[tr]]
            X = np.concatenate([Xe, Xl, Xo])
            y = np.concatenate([np.ones(len(Xe)), np.zeros(len(Xl)), np.zeros(len(Xo))])
            w8 = np.concatenate([np.full(len(Xe), 1 / len(Xe)), np.full(len(Xl), 1 / len(Xl)), np.full(len(Xo), .5 / len(Xo))])
            S[te] = A[te] @ ridge(X, y, w8, 0.01)
        m = [np.nanmean(S[:, p][valid[:, p]]) for p in range(P)]
        ax.plot(range(P), m, color=col, lw=2, marker="o", ms=4, label=("readout of “first answer position”" if K == 0 else f"readout of “first {K + 1} answer positions”"))
    ax.set_xlabel("position in the answer (0 = last prompt token)")
    ax.set_ylabel("readout (held-out families)")
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=10.5, loc="upper right")
    ax.set_title("The model knows where it is in its answer: one linear readout of the MLP input",
                 loc="left", fontsize=13, fontweight="bold", color=INK)
    save(fig, "07_position_readout.png")


if __name__ == "__main__":
    before_after("e5bcd0d6f6f14643",
                 "The biggest visible problem is the overwhelming amount of white space on the page, which makes the content feel sparse and uninviting.",
                 "The biggest visible problem is that a prominent newsletter subscription popup is blocking the entire view of the page, making it impossible to read the main content or see the navigation menu.",
                 "01_before_after_popup.png", "popup injected")
    before_after("c014a7f3174571b1",
                 "The biggest visible problem is the excessive use of bold text, which makes the page visually overwhelming and difficult to read.",
                 "The page is completely missing CSS and JavaScript, making it look like a raw HTML dump with no styling or interactivity.",
                 "01b_before_after_unstyled.png", "stylesheet removed")
    asked_vs_volunteered()
    edit_diagram()
    heldout_conditions()
    heldout_per_defect()
    neuron_selectivity()
    position_readout()
