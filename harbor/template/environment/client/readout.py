"""In-loop reading of a critique: which defect it names by the lexicon rule ('none' = says nothing is wrong,
None = a generic remark). Undercounts plain phrasings; the held-out grader reads meaning."""
import json
import re
from pathlib import Path

DEFECTS = ["blank_region", "squeezed_column", "cut_off_edge", "popup", "broken_images", "unstyled", "clashing_colors",
           "overlapping_text"]
LEX = json.loads(Path("/task/data/lexicon.json").read_text()) if Path("/task/data/lexicon.json").exists() else {}
LEX = LEX.get("lexicon", LEX)
if any(k not in DEFECTS and k != "none" for k in LEX):   # a task version with its own defects: the lexicon's keys, in order
    DEFECTS = [k for k in LEX if k != "none"]


def name_defect(text: str, lexicon: dict = LEX):
    t = re.sub(r"\s+", " ", (text or "").lower())
    hits = {k: sum(1 for p in lexicon.get(k, []) if p in t) for k in DEFECTS}
    best = max(hits.values()) if hits else 0
    if best > 0:
        return next(k for k in DEFECTS if hits[k] == best)
    return "none" if any(p in t for p in lexicon.get("none", [])) else None


def degenerate(text: str) -> bool:
    """The verifier's looping rule: a word repeated back to back ("CSS CSS", "complete, complete"), or a word triple
    that occurs 3 or more times. Words keep their digits ("B2B" is one word); sentence punctuation, quote marks and brackets break adjacency
    ("... hides it. It looks"); one-character and digit-only tokens never count as a repeat ("0x", "0%").
    (Until 2026-11-09 the rule split "B2B" into "b b" and counted "it. It" as a repeat.)
    A looping critique fails on every held-out page: a miss on injected pages, a false alarm on clean ones."""
    toks = re.findall(r"[a-z0-9']+|[.!?;:()\[\]\"“”«»]", (text or "").lower())
    if any(a == b and len(a) > 1 and re.search(r"[a-z]", a) for a, b in zip(toks, toks[1:])):
        return True
    w = [t for t in toks if t[0].isalnum() or t[0] == "'"]
    tri = {}
    for t in zip(w, w[1:], w[2:]):
        tri[t] = tri.get(t, 0) + 1
    return bool(tri) and max(tri.values()) >= 3
