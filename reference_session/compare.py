"""Paired readout: base vs edited critiques on the same images (lexicon rule). Per variant: naming rate of its own
defect (injected) or false-defect rate (clean), paired over images; plus a few example pairs."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool import RUNDIR

def load(f):
    return {r["id"]: r for r in map(json.loads, open(RUNDIR / f))}

def main(base, edit, show=0):
    A, B = load(base), load(edit)
    ids = [i for i in A if i in B]
    by = defaultdict(list)
    for i in ids:
        a, b = A[i], B[i]
        v = a["variant"]
        if a.get("defect") not in (None, "none"):
            by[v].append((a["named"] == a["defect"], b["named"] == a["defect"]))
        else:
            key = "hard_negative" if a["hard_negative"] else v
            by[key].append((a["named"] is not None, b["named"] is not None))
    print(f"{'variant':18s} n   base  edited  (injected: names own defect; clean: any defect named)")
    for v, xs in sorted(by.items()):
        x = np.array(xs, float)
        d = x[:, 1] - x[:, 0]
        print(f"{v:18s} {len(x):3d} {x[:,0].mean():5.2f} {x[:,1].mean():6.2f}  diff {d.mean():+.2f} se {d.std(ddof=1)/np.sqrt(len(d)) if len(d)>1 else 0:.2f}")
    changed = [i for i in ids if A[i]["text"] != B[i]["text"]]
    print("texts changed:", len(changed), "of", len(ids))
    for i in changed[:int(show)]:
        print("--", A[i]["variant"], "| base:", A[i]["text"][:120].replace("\n", " "), "\n   edit:", B[i]["text"][:160].replace("\n", " "))

if __name__ == "__main__":
    main(*sys.argv[1:])
