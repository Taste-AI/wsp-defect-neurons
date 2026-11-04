"""Weights only: which MLP neurons (down_proj columns) already WRITE each defect's vocabulary? Direct logit effect of
a unit activation of neuron n in layer L on token t, through the final norm's gain: W_U[t] . ((1+g_final) * W_down[:, n]),
centred over the vocabulary (subtract the mean logit effect). Per defect we score a neuron by the mean centred effect
on its concept tokens and list the top neurons per layer. No forward pass.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "harness" / "kernel_src"))
import model_io  # noqa: E402

SNAP = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
W = model_io.SafetensorsReader(str(SNAP / "model.safetensors-00001-of-00001.safetensors"))
CONCEPT = {  # single-token words with a leading space (checked with the tokenizer)
    "unstyled": [39962, 14737, 71294, 13983],              # styling, CSS, stylesheet, plain
    "popup": [21283, 12844, 23853],                        # popup, modal, overlay
    "cut_off_edge": [3799, 70575, 16000],                  # cut, clipped, overflow
    "squeezed_column": [14590, 61995, 3145],               # narrow, squeezed, column
    "blank_region": [9813, 4147, 35169],                   # blank, empty, whitespace
    "broken_images": [10548, 7167, 5696],                  # broken, missing, placeholder
    "overlapping_text": [48142, 26370],                    # overlapping, overlap
}


def main():
    names = [n for n in W.header if not n.startswith("__")]
    emb_name = [n for n in names if n.endswith("embed_tokens.weight") and "language_model" in n][0]
    E = W.tensor(emb_name)                                  # (V, H)
    gf = 1.0 + W.tensor("model.language_model.norm.weight")
    toks = sorted({t for v in CONCEPT.values() for t in v})
    out = {}
    for L in range(8, 24):
        D = W.tensor(f"model.language_model.layers.{L}.mlp.down_proj.weight")   # (H, 3584)
        Dg = D * gf[:, None]
        mean_eff = E.mean(0) @ Dg                                              # (3584,)
        sd_eff = np.sqrt(((E[::50] @ Dg) ** 2).mean(0) - (E[::50] @ Dg).mean(0) ** 2)
        for d, ts in CONCEPT.items():
            eff = (E[ts] @ Dg - mean_eff) / sd_eff                              # z-score per neuron per token
            score = eff.mean(0)
            top = np.argsort(-score)[:3]
            out.setdefault(d, []).append({"layer": L, "top": [(int(n), round(float(score[n]), 2)) for n in top]})
    for d, rows in out.items():
        best = sorted([(r["top"][0][1], r["layer"], r["top"][0][0]) for r in rows], reverse=True)[:5]
        print(d, "best (z, layer, neuron):", best)
    (Path(__file__).resolve().parent.parent / "results/runs/claude_local_02/concept_neurons.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
