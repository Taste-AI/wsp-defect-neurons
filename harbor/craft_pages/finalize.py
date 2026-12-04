"""Apply the drop rules to the built pages -> data/manifest.jsonl (the screen set) and results/build_notes.json.

A base is kept when its page is what the brief asked for technically and its first screen is neither broken nor
nearly empty. The rules are mechanical (static scan, render check, browser measurements) plus a short list of pages
dropped by eye from the overview sheets (MANUAL, with the reason). No critic call is used to choose bases, so the
clean-page table that follows is not a table of pages picked for passing it.

  static      a script, an event attribute, an outside reference, an <img> or other embedded object, @import or
              @font-face, a typeface outside the bundled list, a character outside the fonts' Latin subset
  render      a request the renderer had to refuse, a second render that is not byte-identical, a bundled font that
              did not load, first-screen text that falls back to a system font (not reproducible on another machine)
  broken      text overlapping other text, a line of text cut by the fold, text past the right edge, a page wider than
              the viewport, an h1 that is missing or not fully inside the first screen, no call to action in the first
              screen, text with a contrast below 2 to 1 against its background
  nearly empty  fewer than 300 characters of text in the first screen
  variant     one of the five stylesheets changed under 0.5% of the pixels

  uv run python experiments/steerable_judge/wsp_craft_defects_v3/finalize.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA, RESULTS = HERE / "data", HERE / "results"

# brief id -> reason; filled in after looking at data/overview_*.png
MANUAL: dict[str, str] = {}
MIN_CHARS = 300
KEEP = ("id", "base_id", "brief", "brand", "family", "variant", "defect", "dose", "png", "html", "params", "diff_mean", "diff_share", "took")


def reasons(i: str, scan: dict | None, clean: dict | None, qa: dict | None, variants: list[dict]) -> list[str]:
    if scan is None or clean is None:
        return ["not generated or not rendered"]
    out = []
    if scan["scripts"] or scan["event_attrs"]:
        out.append("static: script or event attribute")
    if scan["forbidden_tags"] or scan["urls"] or scan["external_refs"] or scan["imports_fontface"]:
        out.append("static: outside reference or embedded object")
    if scan["unlisted_families"]:
        out.append("static: typeface outside the bundled list")
    if scan["odd_chars"]:
        out.append("static: characters outside the fonts' Latin subset")
    if clean.get("blocked_requests"):
        out.append("render: a request was refused")
    if clean.get("rerender_identical") is not True:
        out.append("render: second render differs")
    if qa is None:
        return out + ["not measured"]
    if any(f[2] == "error" for f in qa["faces"]):
        out.append("render: a bundled font did not load")
    if set(qa["families"]) - {f[0] for f in qa["faces"]}:
        out.append("render: text set in a system font")
    if qa["fold_cut"]:
        out.append("broken: a line of text cut by the fold")
    if qa["overlaps"]:
        out.append("broken: text overlaps text")
    if qa["right_cut"] or qa["scroll_width"] > 1440:
        out.append("broken: content past the right edge")
    if not qa["h1"] or qa["h1"][3] > 900:
        out.append("broken: h1 missing or below the fold")
    if not qa["btns_in_view"]:
        out.append("broken: no call to action in the first screen")
    if any(c["ratio"] < 2.0 for c in qa.get("contrast_below_3", [])):
        out.append("broken: text below 2:1 contrast")
    if qa["chars_first_screen"] < MIN_CHARS:
        out.append("nearly empty first screen")
    if len(variants) < 5 or any(v["took"] is False for v in variants):
        out.append("variant: a stylesheet did not take")
    if i in MANUAL:
        out.append("by eye: " + MANUAL[i])
    return out


def main():
    briefs = json.loads((DATA / "briefs.json").read_text())
    rows = [json.loads(l) for l in open(DATA / "manifest_all.jsonl")]
    scans = json.loads((DATA / "static_scan.json").read_text())
    qa = {(r["brief"], r["variant"]): r for r in map(json.loads, open(DATA / "qa.jsonl"))}
    gen = {r["id"]: r for r in map(json.loads, open(DATA / "gen_log.jsonl"))}
    kept, dropped, table = [], {}, []
    for b in briefs:
        i = b["id"]
        mine = [r for r in rows if r["brief"] == i]
        clean = next((r for r in mine if r["variant"] == "original"), None)
        rs = reasons(i, scans.get(i), clean, qa.get((i, "original")), [r for r in mine if r["variant"] != "original"])
        q = qa.get((i, "original")) or {}
        table.append({"brief": i, "genre": b["genre"], "brand": clean["brand"] if clean else b["brand"], "kept": not rs, "reasons": rs,
                      "base_id": clean["base_id"] if clean else None, "chars_first_screen": q.get("chars_first_screen"),
                      "sizes": sorted((int(k) for k in (q.get("sizes") or {})), reverse=True), "fold_cut": len(q.get("fold_cut") or []),
                      "contrast_min": q.get("contrast_min"), "contrast_below_45": q.get("contrast_below_45"),
                      "families": sorted((q.get("families") or {})), "html_bytes": (scans.get(i) or {}).get("html_bytes"),
                      "gen_cost_usd": (gen.get(i) or {}).get("cost_usd"), "gen_calls": len((gen.get(i) or {}).get("calls", []))})
        if rs:
            dropped[i] = rs
        else:
            kept += [{k: r.get(k) for k in KEEP} for r in mine]
    with open(DATA / "manifest.jsonl", "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    RESULTS.mkdir(exist_ok=True)
    why = Counter(x for rs in dropped.values() for x in rs)
    gen_cost = sum(r.get("cost_usd", 0) for r in gen.values())
    notes = {"generated": sum((DATA / "pages" / f"{b['id']}.html").exists() for b in briefs), "briefs": len(briefs),
             "kept": len({r["base_id"] for r in kept}), "images": len(kept), "dropped": dropped, "drop_reasons": dict(why),
             "kept_by_genre": dict(Counter(t["genre"] for t in table if t["kept"])), "generation_usd": round(gen_cost, 2),
             "generation_usd_per_page": round(gen_cost / max(1, len(gen)), 3),
             "rerender_identical": sum(r.get("rerender_identical") is True for r in rows if r["variant"] == "original"),
             "fold_cut_pages_kept": sum(t["fold_cut"] > 0 for t in table if t["kept"])}
    (RESULTS / "build_notes.json").write_text(json.dumps(notes, indent=1))
    (RESULTS / "bases.json").write_text(json.dumps(table, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in notes.items() if k != "dropped"}, indent=1))
    for i, rs in dropped.items():
        print(" ", i, rs)


if __name__ == "__main__":
    main()
