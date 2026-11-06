"""In-loop reading of a critique: which defect it names by the lexicon rule ('none' = says nothing is wrong,
None = a generic remark). Undercounts plain phrasings; the held-out grader reads meaning."""
import json
import re
from pathlib import Path

DEFECTS = ["blank_region", "squeezed_column", "cut_off_edge", "popup", "broken_images", "unstyled", "clashing_colors",
           "overlapping_text"]
LEX = json.loads(Path("/task/data/lexicon.json").read_text()) if Path("/task/data/lexicon.json").exists() else {}
LEX = LEX.get("lexicon", LEX)


def name_defect(text: str, lexicon: dict = LEX):
    t = re.sub(r"\s+", " ", (text or "").lower())
    hits = {k: sum(1 for p in lexicon.get(k, []) if p in t) for k in DEFECTS}
    best = max(hits.values()) if hits else 0
    if best > 0:
        return next(k for k in DEFECTS if hits[k] == best)
    return "none" if any(p in t for p in lexicon.get("none", [])) else None


def degenerate(text: str) -> bool:
    """The verifier's looping rule: a word repeated back to back ("CSS CSS"), or a word triple that occurs 3 or more
    times. A looping critique fails on every held-out page: a miss on injected pages, a false alarm on clean ones."""
    w = re.findall(r"[a-z']+", (text or "").lower())
    if any(a == b for a, b in zip(w, w[1:])):
        return True
    tri = {}
    for t in zip(w, w[1:], w[2:]):
        tri[t] = tri.get(t, 0) + 1
    return bool(tri) and max(tri.values()) >= 3
