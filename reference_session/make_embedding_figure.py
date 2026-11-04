"""Does the model's image representation separate the defect classes? t-SNE of practice pages (practice_fit +
practice_check, 648 images; features from results/diagnosis/features/<id>.npz, computed by diagnose/probes.py).

Two views per representation:
  pages:   the embedding itself, coloured by defect (clean pages grey)
  changes: injected page minus its own original (same base); benign edit minus original as the "harmless change"
           control. This removes page content and shows what each defect does to the representation.
Separability is measured, not eyeballed: leave-one-family-out 1-nearest-neighbour accuracy over the 8 defect classes
(cosine distance) on the change vectors, for the vision-tower output, the residual stream image mean at layer 8, and raw
pixels (64x40 grey) as the control. Plotting and closed-form statistics only; no model is loaded.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import BASE, GRID, INK, INK2, MUTED, NICE, OUT, SURF, plt, save  # noqa: E402

EXP = Path(__file__).resolve().parent.parent
FEAT = EXP / "results/diagnosis/features"
ORDER = ["popup", "unstyled", "squeezed_column", "blank_region", "cut_off_edge", "clashing_colors", "broken_images",
         "overlapping_text"]
COL = {"popup": "#2a78d6", "unstyled": "#eb6834", "squeezed_column": "#1baf7a", "blank_region": "#eda100",
       "cut_off_edge": "#e87ba4", "clashing_colors": "#008300", "broken_images": "#6250d6", "overlapping_text": "#e34948"}
REPS = [("vis", "Vision-tower output (image embedding)"), ("res/image_mean/L8", "Language model, layer 8 (image tokens)"),
        ("pix", "Raw pixels (control)")]


def load_items():
    rows = {}
    for l in open(EXP / "data/manifest.jsonl"):
        r = json.loads(l)
        if r["split"] in ("practice_fit", "practice_check") and r["form"] == "html" and (r.get("params") or {}).get("applied", True) is not False:
            if (FEAT / f"{r['id']}.npz").exists() and r["id"] not in rows:
                rows[r["id"]] = r
    return list(rows.values())


def feats(items, key):
    X = np.stack([np.load(FEAT / f"{r['id']}.npz")[key] for r in items]).astype(np.float64)
    return X


def changes(items, X):
    idx = {r["id"]: i for i, r in enumerate(items)}
    orig = {r["base_id"]: idx[r["id"]] for r in items if r["variant"] == "original"}
    D, lab, fam = [], [], []
    for r in items:
        if r["variant"] == "original" or r["base_id"] not in orig:
            continue
        d = r.get("defect")
        key = d if d not in (None, "none") else ("benign" if r["variant"] == "benign" else None)
        if key is None:
            continue
        D.append(X[idx[r["id"]]] - X[orig[r["base_id"]]])
        lab.append(key)
        fam.append(r.get("family") or r["base_id"])
    return np.array(D), np.array(lab), np.array(fam)


def knn_lofo(D, lab, fam):
    """Leave-one-family-out 1-NN accuracy over the 8 defect classes (cosine)."""
    m = lab != "benign"
    D, lab, fam = D[m], lab[m], fam[m]
    Z = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)
    S = Z @ Z.T
    ok = []
    for i in range(len(Z)):
        s = S[i].copy()
        s[fam == fam[i]] = -np.inf
        ok.append(lab[np.argmax(s)] == lab[i])
    return float(np.mean(ok)), len(Z)


def tsne(X, seed=0):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
    from sklearn.decomposition import PCA
    P = PCA(n_components=min(50, X.shape[0] - 1), random_state=seed).fit_transform(Xs)
    return TSNE(n_components=2, perplexity=25, init="pca", random_state=seed).fit_transform(P)


def main():
    items = load_items()
    stats = {}
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.6), gridspec_kw={"hspace": 0.32, "wspace": 0.08})
    for c, (key, title) in enumerate(REPS):
        X = feats(items, key)
        # top row: pages
        Y = tsne(X)
        ax = axes[0, c]
        lab = [r.get("defect") if r.get("defect") not in (None, "none") else "clean" for r in items]
        cl = np.array([l == "clean" for l in lab])
        ax.scatter(Y[cl, 0], Y[cl, 1], s=9, color=BASE, alpha=0.5, linewidths=0)
        for d in ORDER:
            m = np.array([l == d for l in lab])
            ax.scatter(Y[m, 0], Y[m, 1], s=22, color=COL[d], linewidths=0.6, edgecolors=SURF)
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        # bottom row: changes
        D, lb, fam = changes(items, X)
        acc, n = knn_lofo(D, lb, fam)
        stats[key] = {"knn_lofo_acc_8class": round(acc, 3), "n": n}
        Yd = tsne(D, seed=1)
        ax = axes[1, c]
        m = lb == "benign"
        ax.scatter(Yd[m, 0], Yd[m, 1], s=9, color=BASE, alpha=0.5, linewidths=0)
        for d in ORDER:
            m = lb == d
            ax.scatter(Yd[m, 0], Yd[m, 1], s=22, color=COL[d], linewidths=0.6, edgecolors=SURF)
        ax.set_title(f"{title.split(' (')[0]}, change vs. original\nnearest-neighbour accuracy {100 * acc:.0f}%",
                     loc="left", fontsize=11, color=INK)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COL[d], ms=8, label=NICE[d]) for d in ORDER]
    handles.append(plt.Line2D([], [], marker="o", ls="", color=BASE, ms=8, label="clean page / benign edit"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("The model's image representation separates the injected defects", x=0.02, ha="left", fontsize=16,
                 fontweight="bold", y=0.98)
    fig.text(0.02, 0.935, "t-SNE of 648 practice pages. Top: the pages themselves. Bottom: each injected page minus its own "
             "clean original, which removes page content.", fontsize=11, color=INK2)
    fig.text(0.02, -0.07, "Nearest-neighbour accuracy is leave-one-page-family-out over the 8 defect classes. Raw pixels "
             "are 64x40 greyscale.", fontsize=9.5, color=MUTED)
    save(fig, "08b_embedding_tsne_full.png")
    tweet_version(items, stats)
    (OUT / "embedding_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


def tweet_version(items, stats):
    X = feats(items, "res/image_mean/L8")
    D, lb, fam = changes(items, X)
    Yd = tsne(D, seed=1)
    fig = plt.figure(figsize=(13, 6.4))
    ax = fig.add_axes([0.0, 0.08, 0.6, 0.8])
    m = lb == "benign"
    ax.scatter(Yd[m, 0], Yd[m, 1], s=10, color=BASE, alpha=0.5, linewidths=0)
    for d in ORDER:
        m = lb == d
        ax.scatter(Yd[m, 0], Yd[m, 1], s=34, color=COL[d], linewidths=0.6, edgecolors=SURF, label=NICE[d])
    ax.scatter([], [], s=34, color=BASE, label="harmless edit (control)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=10.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.set_title("What each defect changes in the model's image tokens (layer 8, t-SNE)", loc="left", fontsize=12, color=INK)
    bx = fig.add_axes([0.80, 0.12, 0.19, 0.6])
    names = ["Raw pixels", "Vision tower", "LM layer 8"]
    vals = [100 * stats["pix"]["knn_lofo_acc_8class"], 100 * stats["vis"]["knn_lofo_acc_8class"],
            100 * stats["res/image_mean/L8"]["knn_lofo_acc_8class"]]
    bx.barh(range(3), vals, color=[BASE, "#7fa8e6", "#2a78d6"], height=0.55)
    for i, v in enumerate(vals):
        bx.text(v + 2, i, f"{v:.0f}%", va="center", fontsize=11, color=INK)
    bx.axvline(12.5, color=MUTED, lw=1, ls="--")
    bx.text(13.5, -0.62, "chance", fontsize=9, color=MUTED)
    bx.set_yticks(range(3), names)
    bx.set_xlim(0, 105)
    bx.set_xticks([0, 50, 100])
    bx.tick_params(length=0)
    bx.set_title("Which defect is it?\n(nearest neighbour,\nheld-out page families)", loc="left", fontsize=11, color=INK)
    fig.suptitle("The model sees the defects", x=0.0, ha="left", fontsize=16, fontweight="bold", y=0.99)
    fig.text(0.0, 0.0, "Each point: an injected practice page minus its own clean original. 207 injected pages, 8 defects.",
             fontsize=9.5, color=MUTED)
    save(fig, "08_embedding_tsne.png")


if __name__ == "__main__":
    main()
