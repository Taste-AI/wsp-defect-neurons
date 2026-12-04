"""Build the v3 screen images from the generated pages.

For every page in data/pages/<brief>.html:
  1. a static scan of the source (scripts, outside references, typefaces outside the bundled list, characters outside
     the fonts' Latin subset);
  2. the built page: the source with its font files inlined (fonts.embed), then the five injected variants
     (inject_v3) -> data/html/<base>__<variant>.html;
  3. rendering with wsp_defects_v1's offline renderer (data/render.py -> render.cjs: 1440x900, no page JavaScript, no
     network), the clean page twice to check that a second render is byte-identical;
  4. the uniform final pass (PNG -> JPEG q92 -> PNG) and the image id (sha256 prefix) -> data/images/<id>.png;
  5. data/manifest_all.jsonl (one row per image), data/sheets/<brief>.png (clean + five variants) and
     data/overview_<n>.png (clean first screens, twelve to a sheet).

  uv run python experiments/steerable_judge/wsp_craft_defects_v3/build_pages.py [only=a1,b2] [workers=8]
finalize.py then applies the drop rules and writes data/manifest.jsonl.
"""
from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "wsp_defects_v1"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(V1 / "data"))
from common import final_reencode, sha256_bytes  # noqa: E402
from render import render_many  # noqa: E402
import fonts  # noqa: E402
import inject_v3 as iv  # noqa: E402

DATA = HERE / "data"
GENERIC = {"serif", "sans-serif", "monospace", "system-ui", "ui-sans-serif", "ui-serif", "ui-monospace", "cursive", "fantasy", "inherit",
           "initial", "unset"}


def in_latin(cp: int, ranges) -> bool:
    return any(a <= cp <= b for a, b in ranges)


def latin_ranges() -> list[tuple[int, int]]:
    out = []
    for part in fonts.catalog()[0]["unicode_range"].split(","):
        a, _, b = part.strip()[2:].partition("-")
        out.append((int(a, 16), int(b or a, 16)))
    return out


def static_scan(html: str) -> dict:
    body = re.sub(r"<style\b.*?</style>", " ", html, flags=re.S | re.I)
    css = " ".join(re.findall(r"<style\b[^>]*>(.*?)</style>", html, re.S | re.I))
    text = re.sub(r"<[^>]+>", " ", re.sub(r"<svg\b.*?</svg>", " ", body, flags=re.S | re.I))
    import html as htmllib
    text = htmllib.unescape(text)
    ranges = latin_ranges()
    odd = sorted({c for c in text if not c.isspace() and not in_latin(ord(c), ranges)})
    fams = set()
    for decl in re.findall(r"font-family\s*:\s*([^;}]+)", css) + re.findall(r"--[\w-]*(?:font|ff|family|display|serif|sans|mono|text|body)[\w-]*\s*:\s*([^;}]+)", css):
        for f in decl.split(","):
            f = f.strip().strip("\"'")
            if f and not f.startswith("var(") and f.lower() not in GENERIC and re.match(r"^[A-Za-z][A-Za-z0-9 ]+$", f):
                fams.add(f)
    known = {f["family"] for f in fonts.catalog()}
    ext = [u for u in re.findall(r"(?:https?:)?//[^\s\"')>]+", html) if "w3.org" not in u]
    return {"scripts": len(re.findall(r"<script\b", html, re.I)), "event_attrs": len(re.findall(r"\son[a-z]+\s*=", body, re.I)),
            "style_blocks": len(re.findall(r"<style\b", html, re.I)), "style_attrs": len(re.findall(r"<(?!svg|path|g|rect|circle|line|text|ellipse|polygon|polyline|tspan|stop|use|defs)[a-z0-9]+\b[^>]*\sstyle\s*=", re.sub(r"<svg\b.*?</svg>", " ", body, flags=re.S | re.I), re.I)),
            "forbidden_tags": len(re.findall(r"<(link|img|picture|video|iframe|canvas|object|embed)\b", html, re.I)),
            "imports_fontface": len(re.findall(r"@import|@font-face", css, re.I)),
            "urls": len([u for u in re.findall(r"url\(\s*[\"']?([^)\"']+)", html) if not u.startswith("#")]),
            "external_refs": ext[:5], "media_queries": len(re.findall(r"@media", css)), "animations": len(re.findall(r"animation|transition|@keyframes", css)),
            "fixed_sticky": len(re.findall(r"position\s*:\s*(fixed|sticky)", css)), "vh_heights": len(re.findall(r"height\s*:\s*[\d.]+vh", css)),
            "negative_margins": len(re.findall(r"margin[\w-]*\s*:[^;}]*(?<![\w-])-[\d.]", css)),
            "h1": len(re.findall(r"<h1\b", html, re.I)), "families": sorted(fams), "unlisted_families": sorted(fams - known),
            "odd_chars": odd, "html_bytes": len(html.encode())}


def diff(a: bytes, b: bytes) -> tuple[float, float]:
    import numpy as np
    from PIL import Image
    x = np.asarray(Image.open(io.BytesIO(a)).convert("L"), np.int16)
    y = np.asarray(Image.open(io.BytesIO(b)).convert("L"), np.int16)
    d = np.abs(x - y)
    return float(d.mean()), float((d > 16).mean())


def main(only=None, workers="8"):
    from PIL import Image, ImageDraw
    briefs = {b["id"]: b for b in json.loads((DATA / "briefs.json").read_text())}
    names = json.loads((DATA / "name_check.json").read_text())
    brand = {c["id"]: c["brand"] for c in names["checks"]}
    ids = [i for i in briefs if (DATA / "pages" / f"{i}.html").exists() and (not only or i in only.split(","))]
    for d in ("html", "raw", "images", "sheets"):
        (DATA / d).mkdir(exist_ok=True)
    jobs, plan, scans = [], [], {}
    for i in ids:
        src = (DATA / "pages" / f"{i}.html").read_text()
        base_id = sha256_bytes(src.encode())[:12]
        scans[i] = static_scan(src)
        built, used = fonts.embed(src)
        scans[i]["fonts_embedded"] = used
        seed = int(base_id[:8], 16)
        variants = [("original", "none", built, {})]
        for d in iv.DEFECTS:
            h, p = iv.inject(built, d, seed)
            variants.append((d, d, h, p))
        for name, d, h, p in variants:
            hp = DATA / "html" / f"{base_id}__{name}.html"
            hp.write_text(h)
            rp = DATA / "raw" / f"{base_id}__{name}.png"
            jobs.append((hp, rp))
            plan.append((i, base_id, name, d, p, hp, rp, False))
        jobs.append((DATA / "html" / f"{base_id}__original.html", DATA / "raw" / f"{base_id}__original.rerender.png"))
        plan.append((i, base_id, "original", "none", {}, None, DATA / "raw" / f"{base_id}__original.rerender.png", True))
    res = render_many(jobs, workers=int(workers))
    rows, clean_raw, rerender = [], {}, {}
    for (i, base_id, name, d, p, hp, rp, is_re), meta in zip(plan, res):
        if not meta.get("ok"):
            print("  render failed:", i, name, meta.get("error", "")[:200])
            continue
        raw = rp.read_bytes()
        if is_re:
            rerender[base_id] = raw == clean_raw.get(base_id)
            continue
        if name == "original":
            clean_raw[base_id] = raw
        final = final_reencode(raw)
        pid = sha256_bytes(final)[:16]
        (DATA / "images" / f"{pid}.png").write_bytes(final)
        dm, ds = diff(clean_raw[base_id], raw) if name != "original" and base_id in clean_raw else (0.0, 0.0)
        rows.append({"id": pid, "base_id": base_id, "brief": i, "brand": brand.get(i), "family": briefs[i]["genre"], "variant": name,
                     "defect": d, "dose": None if name == "original" else "strong", "png": f"images/{pid}.png", "html": f"html/{hp.name}",
                     "params": p, "diff_mean": round(dm, 2), "diff_share": round(ds, 4), "took": None if name == "original" else ds >= 0.005,
                     "blocked_requests": meta.get("blocked_request_count"), "scroll_width": meta.get("scroll_width"),
                     "scroll_height": meta.get("scroll_height"), "visible_text_characters": meta.get("visible_text_characters"),
                     "browser": meta.get("browser_version")})
    for r in rows:
        r["rerender_identical"] = rerender.get(r["base_id"]) if r["variant"] == "original" else None
    keep = []
    p_all = DATA / "manifest_all.jsonl"
    if only and p_all.exists():                       # a partial rebuild replaces only its own briefs
        keep = [r for r in map(json.loads, open(p_all)) if r["brief"] not in ids]
    with open(p_all, "w") as f:
        for r in keep + rows:
            f.write(json.dumps(r) + "\n")
    sc = json.loads((DATA / "static_scan.json").read_text()) if only and (DATA / "static_scan.json").exists() else {}
    sc.update(scans)
    (DATA / "static_scan.json").write_text(json.dumps(sc, indent=1, ensure_ascii=False))

    order = ["original"] + iv.DEFECTS
    w, h = 720, 450
    for i in ids:
        rr = sorted((r for r in rows if r["brief"] == i), key=lambda r: order.index(r["variant"]))
        if not rr:
            continue
        sheet = Image.new("RGB", (w * 3, (h + 26) * 2), "white")
        dr = ImageDraw.Draw(sheet)
        for k, r in enumerate(rr):
            im = Image.open(DATA / r["png"]).convert("RGB").resize((w, h), Image.LANCZOS)
            x, y = (k % 3) * w, (k // 3) * (h + 26)
            sheet.paste(im, (x, y + 26))
            dr.text((x + 8, y + 6), f"{i}  {r['variant']}  ({r['diff_share']:.1%} of pixels changed)", fill="black")
        sheet.save(DATA / "sheets" / f"{i}.png")
    allrows = keep + rows
    clean = sorted((r for r in allrows if r["variant"] == "original"), key=lambda r: r["brief"])
    w, h = 480, 300
    for n in range(0, len(clean), 12):
        sheet = Image.new("RGB", (w * 4, (h + 22) * 3), "white")
        dr = ImageDraw.Draw(sheet)
        for k, r in enumerate(clean[n:n + 12]):
            im = Image.open(DATA / r["png"]).convert("RGB").resize((w, h), Image.LANCZOS)
            x, y = (k % 4) * w, (k // 4) * (h + 22)
            sheet.paste(im, (x, y + 22))
            dr.text((x + 6, y + 4), f"{r['brief']}  {r['brand']}", fill="black")
        sheet.save(DATA / f"overview_{n // 12 + 1:02d}.png")
    n_same = sum(bool(r["rerender_identical"]) for r in rows if r["variant"] == "original")
    n_clean = sum(r["variant"] == "original" for r in rows)
    print(f"{n_clean} pages, {len(rows)} images; second render byte-identical on {n_same}/{n_clean}; "
          f"variants that did not take: {[(r['brief'], r['variant']) for r in rows if r['took'] is False]}")
    bad = {i: {k: v for k, v in s.items() if k in ("scripts", "event_attrs", "forbidden_tags", "imports_fontface", "urls", "external_refs", "unlisted_families", "odd_chars", "style_attrs", "vh_heights", "negative_margins", "fixed_sticky", "animations", "media_queries") and v}
           for i, s in scans.items()}
    for i, v in bad.items():
        if v:
            print("  scan", i, v)


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
