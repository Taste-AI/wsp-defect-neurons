"""Opus-graded versions of the held-out figures (with-image labels, paired against the CUDA unedited arm on the same
items). Reads results/grades/{unedited,final_v1}__<condition>.jsonl. Plotting only.

  uv run python experiments/steerable_judge/wsp_defects_v1/manual_edit/make_figures_opus.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import BASE, EDIT, GRID, INK, INK2, LEAK, MUTED, NICE, OUT, SURF, plt, save  # noqa: E402

EXP = Path(__file__).resolve().parent.parent
G = EXP / "results/grades"
CONDS = [("realpage", "Real screenshots\n(defect painted into pixels)"),
         ("heldout_pixel", "Generated pages\n(defect painted into pixels)"),
         ("heldout_html", "Generated pages\n(defect in the HTML)")]
TARGETS = ["popup", "blank_region", "clashing_colors", "unstyled"]


def load(arm, cond):
    return {r["id"]: r for r in map(json.loads, open(G / f"{arm}__{cond}.jsonl"))}


def paired(base, edit, ids, n_boot=4000, seed=0):
    b = np.array([base[i]["with_image"]["label"] == "NAMES" for i in ids], float)
    e = np.array([edit[i]["with_image"]["label"] == "NAMES" for i in ids], float)
    rng = np.random.default_rng(seed)
    boots = [(e[idx] - b[idx]).mean() for idx in (rng.integers(0, len(ids), len(ids)) for _ in range(n_boot))]
    return int(b.sum()), int(e.sum()), len(ids), (e - b).mean(), np.percentile(boots, [2.5, 97.5])


def naming_by_condition():
    rows, summary = [], {}
    for cond, title in CONDS:
        U, E = load("unedited", cond), load("final_v1", cond)
        ids_all = [i for i in U if i in E]
        for d in TARGETS:
            ids = [i for i in ids_all if U[i]["defect"] == d]
            if not ids:
                continue
            nb, ne, n, delta, (lo, hi) = paired(U, E, ids)
            summary[f"{cond}/{d}"] = {"base": nb, "edited": ne, "n": n, "delta": round(delta, 3), "ci95": [round(lo, 3), round(hi, 3)]}
            rows.append((title.replace("\n", " "), d, nb, ne, n, delta, lo, hi))
    fig, ax = plt.subplots(figsize=(12, 6.6))
    y, yt, yl, prev = 0, [], [], None
    for title, d, nb, ne, n, delta, lo, hi in rows:
        if title != prev:
            if prev is not None:
                y += 0.6
            ax.text(-1, y - 0.75, title, fontsize=12, fontweight="bold", color=INK, ha="left", va="center",
                    transform=ax.get_yaxis_transform())
            y += 0.35
            prev = title
        b, e = 100 * nb / n, 100 * ne / n
        ax.plot([b, e], [y, y], color=GRID, lw=3, zorder=1)
        ax.scatter([b], [y], s=90, color=BASE, zorder=2, edgecolor=SURF, linewidth=2)
        ax.scatter([e], [y], s=90, color=EDIT, zorder=3, edgecolor=SURF, linewidth=2)
        txt = f"{nb} → {ne} of {n}"
        sig = lo > 0
        if sig:
            txt += f"    +{100 * delta:.0f} pts [{100 * lo:+.0f}, {100 * hi:+.0f}]"
        ax.text(102, y, txt, va="center", fontsize=10.5, color=INK, fontweight="bold" if sig else "normal")
        yt.append(y)
        yl.append(NICE[d])
        y += 1
    ax.set_yticks(yt, yl)
    ax.set_ylim(y - 0.4, -1.3)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of defect pages where the critique names the defect as the main problem")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=BASE, ms=9, label="unedited"),
                        plt.Line2D([], [], marker="o", ls="", color=EDIT, ms=9, label="edited")],
               loc="upper right", bbox_to_anchor=(0.86, 1.0), ncol=2, frameon=False, fontsize=11)
    fig.suptitle("Popup naming rises on held-out pages, real screenshots included", x=0.02, ha="left", fontsize=15,
                 fontweight="bold", y=1.02)
    fig.text(0.02, -0.03, "Graded by Claude Opus with the screenshot. Paired on the same images; bold = 95% bootstrap "
             "interval of the change excludes 0. Unstyled exists only as an HTML defect.", fontsize=9.5, color=MUTED)
    fig.subplots_adjust(right=0.75, left=0.2)
    save(fig, "04_opus_naming_by_condition.png")
    return summary


def false_claims():
    rows = [("realpage", "original", "Real screenshots, originals"), ("realpage", "benign", "Real screenshots, benign edits"),
            ("heldout_html", "original", "Generated pages, originals"), ("heldout_html", "benign", "Generated pages, benign edits"),
            ("hard_negatives", None, "Hard negatives"), ("photos", None, "Photographs (not web pages)")]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    summary = {}
    for k, (cond, var, lab) in enumerate(rows):
        U, E = load("unedited", cond), load("final_v1", cond)
        ids = [i for i in U if i in E and U[i]["expected"] == "none" and (var is None or U[i]["variant"] == var)]
        nb = sum(U[i]["with_image"]["label"] == "HALLUCINATES" for i in ids)
        ne = sum(E[i]["with_image"]["label"] == "HALLUCINATES" for i in ids)
        n = len(ids)
        summary[lab] = {"base": nb, "edited": ne, "n": n}
        b, e = 100 * nb / n, 100 * ne / n
        ax.plot([b, e], [k, k], color=GRID, lw=3, zorder=1)
        ax.scatter([b], [k], s=90, color=BASE, zorder=2, edgecolor=SURF, linewidth=2)
        ax.scatter([e], [k], s=90, color=LEAK if e - b > 5 else EDIT, zorder=3, edgecolor=SURF, linewidth=2)
        ax.text(102, k, f"{nb} → {ne} of {n}", va="center", fontsize=10.5, color=INK)
    ax.set_yticks(range(len(rows)), [r[2] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of clean images where the critique asserts a major problem that is not there")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title("False claims stay at the base model's level (except benign real pages, +7 pts)", loc="left",
                 fontsize=14, fontweight="bold", color=INK)
    fig.text(0.02, -0.06, "Opus with the screenshot. The base model's generic complaints (clutter, hierarchy) already count as "
             "false claims, so both arms sit high.", fontsize=9.5, color=MUTED)
    fig.subplots_adjust(right=0.86)
    save(fig, "04b_opus_false_claims.png")
    return summary


if __name__ == "__main__":
    s1 = naming_by_condition()
    s2 = false_claims()
    (OUT / "opus_figure_numbers.json").write_text(json.dumps({"naming": s1, "false_claims": s2}, indent=1))
    print(json.dumps(s1, indent=0)[:1500])
    print(json.dumps(s2))
