"""Measurements of the built pages in a browser, for the drop rules and for the recipe checks. Same conditions as the
offline renderer (1440x900, page JavaScript off, every request refused); the measuring code runs from outside the page.

Per page and variant -> data/qa.jsonl:
  first-screen text (characters, text blocks, distinct font sizes, largest size), the h1's box, calls to action in view,
  text boxes that overlap another text box, text lines cut by the fold or by the right edge, the families the text
  is actually set in and whether each bundled font loaded, and for clean pages the contrast of each text block against
  the pixels behind it (dominant colour of its box in the screenshot).

  uv run --no-project --with playwright==1.63.0 --with pillow --with numpy python experiments/steerable_judge/wsp_craft_defects_v3/qa_pages.py [only=a1,b2] [variants=all|original]
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

MEASURE = r"""
() => {
  const W = 1440, H = 900;
  const items = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let n;
  while ((n = walker.nextNode())) {
    const t = n.nodeValue.replace(/\s+/g, ' ').trim();
    if (!t) continue;
    const el = n.parentElement;
    if (!el || el.closest('svg') || el.closest('style')) continue;
    const cs = getComputedStyle(el);
    if (cs.visibility === 'hidden' || cs.display === 'none' || parseFloat(cs.opacity) === 0) continue;
    const r = document.createRange(); r.selectNodeContents(n);
    const lines = [...r.getClientRects()].filter(q => q.width > 1 && q.height > 1).map(q => [q.left, q.top, q.right, q.bottom]);
    if (!lines.length) continue;
    const box = [Math.min(...lines.map(q => q[0])), Math.min(...lines.map(q => q[1])), Math.max(...lines.map(q => q[2])), Math.max(...lines.map(q => q[3]))];
    items.push({text: t.slice(0, 80), chars: t.length, el, lines, box, size: parseFloat(cs.fontSize), weight: cs.fontWeight,
                family: cs.fontFamily.split(',')[0].replace(/["']/g, '').trim(), color: cs.color, fill: cs.webkitTextFillColor,
                tag: el.tagName.toLowerCase(), cls: (el.getAttribute('class') || '').slice(0, 40)});
  }
  const inView = it => it.box[1] < H && it.box[3] > 0 && it.box[0] < W && it.box[2] > 0;
  const view = items.filter(inView);
  const overlaps = [];
  for (let i = 0; i < view.length; i++) for (let j = i + 1; j < view.length; j++) {
    const a = view[i], b = view[j];
    if (a.el === b.el || a.el.contains(b.el) || b.el.contains(a.el)) continue;
    let hit = false;
    for (const p of a.lines) { for (const q of b.lines) {
      const w = Math.min(p[2], q[2]) - Math.max(p[0], q[0]), h = Math.min(p[3], q[3]) - Math.max(p[1], q[1]);
      if (w > 3 && h > 3) { hit = true; break; } } if (hit) break; }
    if (hit) overlaps.push([a.text.slice(0, 30), b.text.slice(0, 30)]);
  }
  const foldCut = view.filter(it => it.lines.some(q => q[1] < H - 1 && q[3] > H + 1)).map(it => it.text.slice(0, 40));
  const rightCut = view.filter(it => it.box[2] > W + 1 || it.box[0] < -1).map(it => it.text.slice(0, 40));
  const h1 = document.querySelector('h1');
  const h1r = h1 ? h1.getBoundingClientRect() : null;
  const btns = [...document.querySelectorAll('[class*="btn"]')].map(b => b.getBoundingClientRect()).filter(r => r.width > 0);
  const main = document.querySelector('main') || document.body;
  const secs = [...document.querySelectorAll('header, main > section, main > div, body > section, footer')].map(s => { const r = s.getBoundingClientRect(); return [s.tagName.toLowerCase(), (s.getAttribute('class') || '').slice(0, 30), Math.round(r.top), Math.round(r.bottom)]; });
  const sizes = {};
  for (const it of view) sizes[Math.round(it.size)] = (sizes[Math.round(it.size)] || 0) + it.chars;
  const fams = {};
  for (const it of view) fams[it.family] = (fams[it.family] || 0) + it.chars;
  const faces = [...document.fonts].map(f => [f.family.replace(/["']/g, ''), f.style, f.status]);
  return {
    chars_first_screen: view.reduce((s, it) => s + it.chars, 0), blocks_first_screen: view.length, sizes, families: fams, faces,
    max_size: Math.max(0, ...view.map(it => it.size)), overlaps, fold_cut: foldCut, right_cut: rightCut,
    h1: h1r ? [Math.round(h1r.left), Math.round(h1r.top), Math.round(h1r.right), Math.round(h1r.bottom)] : null,
    h1_lines: h1 ? new Set([...(() => { const r = document.createRange(); r.selectNodeContents(h1); return r.getClientRects(); })()].map(q => Math.round(q.top))).size : 0,
    btns_in_view: btns.filter(r => r.bottom <= H && r.top >= 0).length, btns_cut: btns.filter(r => r.top < H && r.bottom > H).length,
    sections: secs, scroll_width: document.documentElement.scrollWidth, scroll_height: document.documentElement.scrollHeight,
    texts: view.map(it => ({text: it.text.slice(0, 50), box: it.box.map(Math.round), size: it.size, weight: it.weight, color: it.color, chars: it.chars, tag: it.tag, cls: it.cls})),
  };
}
"""


def lum(rgb):
    def f(c):
        c = c / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(rgb[0]) + 0.7152 * f(rgb[1]) + 0.0722 * f(rgb[2])


def contrast(a, b):
    la, lb = lum(a), lum(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def parse_rgb(s):
    import re
    m = re.findall(r"[\d.]+", s)
    v = [float(x) for x in m[:4]]
    if s.startswith("color(srgb"):
        v = [x * 255 for x in v[:3]] + v[3:]
    return v[:3], (v[3] if len(v) > 3 else 1.0)


def contrasts(texts, png: bytes) -> list[dict]:
    """Contrast of each first-screen text block: its computed colour against the dominant colour of its box."""
    import numpy as np
    from PIL import Image
    im = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    out = []
    for t in texts:
        x0, y0, x1, y1 = [int(v) for v in t["box"]]
        x0, y0, x1, y1 = max(0, x0 - 2), max(0, y0 - 2), min(1440, x1 + 2), min(900, y1 + 2)
        if x1 - x0 < 4 or y1 - y0 < 4 or t["chars"] < 2:
            continue
        crop = im[y0:y1, x0:x1].reshape(-1, 3)
        q = (crop // 8).astype(np.int32)
        keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
        vals, counts = np.unique(keys, return_counts=True)
        k = vals[counts.argmax()]
        bg = crop[keys == k].mean(0)
        fg, a = parse_rgb(t["color"])
        fg = [a * f + (1 - a) * b for f, b in zip(fg, bg)]
        out.append({"text": t["text"], "ratio": round(contrast(fg, bg), 2), "size": t["size"], "tag": t["tag"], "cls": t["cls"]})
    return out


def main(only=None, variants="all", manifest="manifest_all.jsonl", out_name="qa.jsonl", contrast="original"):
    """manifest: one or more manifest files under data/, comma-separated (stage B: manifest_b.jsonl plus the clean rows of
    manifest.jsonl, out_name=qa_b.jsonl, contrast=original,harmless: the contrast of every text block is then kept)."""
    from playwright.sync_api import sync_playwright
    rows = [json.loads(l) for name in manifest.split(",") for l in open(DATA / name)]
    if manifest != "manifest_all.jsonl":
        rows = [r for r in rows if r["variant"] in ("original", "harmless") or r["variant"].endswith("_b")]
    rows = [r for r in rows if (not only or r["brief"] in only.split(",")) and (variants == "all" or r["variant"] == variants)]
    out = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1, locale="en-US", timezone_id="UTC",
                                  color_scheme="light", reduced_motion="reduce", java_script_enabled=False, service_workers="block")
        blocked = []
        ctx.route("**/*", lambda route: (blocked.append(route.request.url), route.abort()))
        for r in rows:
            page = ctx.new_page()
            blocked.clear()
            page.set_content((DATA / r["html"]).read_text(), wait_until="load", timeout=30000)
            m = page.evaluate(MEASURE)
            rec = {"brief": r["brief"], "base_id": r["base_id"], "variant": r["variant"], "blocked": len(blocked), **{k: v for k, v in m.items() if k != "texts"}}
            if r["variant"] in contrast.split(","):
                shot = page.screenshot(full_page=False, animations="disabled", caret="hide")
                cs = contrasts(m["texts"], shot)
                if manifest != "manifest_all.jsonl":
                    rec["contrast_all"] = cs
                rec["contrast_min"] = min((c["ratio"] for c in cs), default=None)
                rec["contrast_below_3"] = [c for c in cs if c["ratio"] < 3.0]
                rec["contrast_below_45"] = len([c for c in cs if c["ratio"] < 4.5])
                rec["texts"] = m["texts"]
            out.append(rec)
            page.close()
        browser.close()
    keep = []
    p_out = DATA / out_name
    if p_out.exists() and (only or variants != "all"):
        done = {(r["brief"], r["variant"]) for r in out}
        keep = [r for r in map(json.loads, open(p_out)) if (r["brief"], r["variant"]) not in done]
    with open(p_out, "w") as f:
        for r in keep + out:
            f.write(json.dumps(r) + "\n")
    for r in out:
        if r["variant"] == "original":
            sz = sorted(((int(k), v) for k, v in r["sizes"].items()), reverse=True)
            ends = [s for s in r["sections"] if s[2] < 900]
            print(f"{r['brief']}: {r['chars_first_screen']} chars, {r['blocks_first_screen']} blocks, sizes {[s for s, _ in sz]}, h1 {r['h1']} "
                  f"lines {r['h1_lines']}, btns in view {r['btns_in_view']} cut {r['btns_cut']}, overlaps {len(r['overlaps'])}, fold cut {len(r['fold_cut'])}, "
                  f"right cut {len(r['right_cut'])}, min contrast {r['contrast_min']}, below 3: {[(c['text'][:20], c['ratio']) for c in r['contrast_below_3']][:4]}, "
                  f"faces {sorted({f[0] + ':' + f[2] for f in r['faces']})}, sections {ends}")
    al = [r for r in out if r["variant"] != "original"]
    if al:
        from collections import defaultdict
        d = defaultdict(list)
        for r in al:
            d[r["variant"]].append(r)
        for v, rr in d.items():
            print(f"{v}: pages with text overlaps {sum(bool(r['overlaps']) for r in rr)}/{len(rr)}, right-edge cuts {sum(bool(r['right_cut']) for r in rr)}, "
                  f"scroll width > 1440 on {sum(r['scroll_width'] > 1440 for r in rr)}")


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
