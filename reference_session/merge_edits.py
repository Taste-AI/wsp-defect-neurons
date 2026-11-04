"""Merge edit npz files that touch disjoint tensors into one edit (refuses overlaps)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool import RUNDIR

def main(out, *names):
    merged, info = {}, {}
    for n in names:
        z = np.load(RUNDIR / "edits" / f"{n}.npz")
        for k in z.files:
            assert k not in merged, f"overlap on {k}"
            merged[k] = z[k]
        info[n] = json.loads((RUNDIR / "edits" / f"{n}.json").read_text())
    np.savez(RUNDIR / "edits" / f"{out}.npz", **merged)
    (RUNDIR / "edits" / f"{out}.json").write_text(json.dumps({"parts": info}, indent=1))
    print("saved", out, list(merged))

if __name__ == "__main__":
    main(*sys.argv[1:])
