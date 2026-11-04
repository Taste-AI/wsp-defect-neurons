"""Diagnostic 4: oracle-gated WRITE test. Add alpha * hint_vector[X][L, pos] to the residual at layer L (answer
positions only, forward hook, analysis only) while the model critiques injected-X pages under the PLAIN prompt.
Does it then name X in its own words? Also on clean originals (what a false-firing detector would do).
practice_fit pages only. Writes results/runs/<RUN>/steer_grid.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool import RUNDIR, Steer, Tool, generate_steered, manifest  # noqa: E402
from experiments.steerable_judge.wsp_defects_v1.harness import readouts  # noqa: E402


def main(defects=None, layers="8,12,16", alphas="1,2", n_inj=6, n_clean=0, pos=5, tag="", variant="raw", first_k=None, vecfile="hint_vectors.npz", vecs=None):
    rows = manifest()
    lex, _ = readouts.load_lexicon()
    V = np.load(RUNDIR / vecfile)
    defects = defects.split(",") if defects else [k for k in V.files if k != "base_norm"]
    vkeys = vecs.split(",") if vecs else defects   # vector key per defect (e.g. unstyled__b)
    layers = [int(x) for x in layers.split(",")]
    alphas = [float(x) for x in alphas.split(",")]
    T = Tool()
    out_path = RUNDIR / f"steer_grid{tag}.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    clean = sorted([r for r in rows if r["variant"] == "original"], key=lambda r: r["id"])[-int(n_clean):] if int(n_clean) else []
    for d, vk in zip(defects, vkeys):
        # pages NOT used to build the vectors (diag_hint used the first 6 injected by id for behaviour, first 12 mixed)
        inj = sorted([r for r in rows if r["variant"] == d], key=lambda r: r["id"])[-int(n_inj):]
        for L in layers:
            for a in alphas:
                allk = [k for k in V.files if k != "base_norm" and "__" not in k]
                vec = V[vk][L, int(pos)]
                if variant == "specific":     # remove the component shared by all eight hints
                    vec = vec - np.mean([V[k][L, int(pos)] for k in allk], axis=0)
                for name, its in (("inj", inj), ("clean", clean)):
                    if not its:
                        continue
                    texts = generate_steered(T, [r["id"] for r in its], [Steer(L, vec, a, first_k=int(first_k) if first_k else None)], batch_size=len(its))
                    named = [readouts.name_defect(t, lex) for t in texts]
                    key = f"{vk}|L{L}|a{a}|p{pos}|{variant}|k{first_k}|{name}"
                    out[key] = {"rate_self": float(np.mean([n == d for n in named])), "named": named, "texts": texts}
                    print(key, out[key]["rate_self"], "|", texts[0][:140].replace("\n", " "), flush=True)
                out_path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[1:])
    main(**kw)
