"""Base pages for the v3 screen: one fictional site per brief, one page per call, by Claude Opus 5.5.

  names   one text-only call per brand: is this the name of a real, known company, product, publication or person?
          -> data/name_check.json (a flagged brand is renamed in RENAMES below and checked again)
  pages   one call per brief with the system prompt below -> data/pages/<id>.html, data/gen_log.jsonl
          (cost, tokens, seconds, finish reason per call; a page cut off by the token limit is asked again once with
          a larger limit)

  uv run python experiments/steerable_judge/wsp_craft_defects_v3/generate.py stage=names
  uv run python experiments/steerable_judge/wsp_craft_defects_v3/generate.py stage=pages [only=a1,b2] [workers=8]
  (OPENROUTER_API_KEY in the environment)

Calls go through wsp_defects_v1/grade/opus.py (OpenRouter, cached per request, every paid call logged with the tags
craft3_gen and craft3_namecheck). The page prompt is written for what the screen needs: a static page that v1's offline
renderer draws, a complete first screen at 1440x900 with a real type ladder, plain semantic markup that stylesheet
recipes can act on, SVG and CSS imagery, bundled OFL typefaces (fonts.py).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3_common as vc  # noqa: E402
from v3_common import opus  # noqa: E402
import fonts  # noqa: E402
from briefs import briefs  # noqa: E402

PAGES = vc.DATA / "pages"
EFFORT = "medium"
MAX_TOKENS = (14000, 22000)

# brand -> new brand, filled in after the name check flagged the first name (the brief keeps its id)
RENAMES: dict[str, str] = {"Overpass": "Viaduct & Verge", "Gable": "Lintel & Sill", "Oatfield": "Oatmorrow"}

SYSTEM = """You are a senior web designer who hand-codes. You are given a brief for the homepage of a fictional brand and you write the page as one static HTML file. The page will be shown to design leads as a screenshot of its first screen, so it has to be work you would sign off on: a clear idea, real typographic hierarchy, a consistent grid and spacing, careful colour, nothing sloppy.

Reply with the HTML document only: it starts with <!DOCTYPE html> and ends with </html>. No Markdown fence, no commentary.

TECHNICAL RULES (all of them are hard requirements)
1. One self-contained file with exactly one <style> element, in <head>. No style attributes on HTML elements (presentation attributes inside SVG are fine).
2. No JavaScript: no <script>, no event attributes. No <link>, no @import, no @font-face, no <img>, <picture>, <video>, <iframe>, <canvas> or <object>. No url(...) anywhere except url(#id) references inside an inline SVG. No data: URIs. The page must make no network request.
3. No animation, no transition, no position: fixed or sticky, no @media queries. The page is designed for a desktop viewport 1440px wide and nothing else.
4. Typefaces: use only families from the list below, by their exact names, each followed by a generic fallback (serif, sans-serif or monospace). The build adds the font files; you write only font-family. Use at most three families. Use italics only in a family that has one.
{fonts}
5. Characters: letters, digits and ordinary punctuation, Latin-1 accented letters, curly quotes, en and em dashes, the bullet, the middle dot, and the signs for copyright, multiplication, degree, euro, pound and dollar. No arrows, check marks, stars, emoji or other symbol characters as text: draw every icon as a small inline SVG.
6. Markup: semantic HTML with meaningful class names in a BEM-like style. No utility-class framework. Exactly one h1; headings are real h1 to h4 in order; body copy in p; lists in ul or ol with li; repeated items (cards, features, stories, rows) are li or article elements; navigation is header > nav > ul > li > a; every button or call to action is an a or button whose class contains "btn"; the wordmark is an a with class "logo". All copy is real HTML text; text inside an SVG is allowed only for small labels in a chart or drawing.
7. Layout: CSS grid and flexbox in normal document flow, on a centred container between 1160px and 1280px wide, with a spacing scale and a type scale defined as custom properties on :root. Do not set height or min-height on any section or on the hero (no 100vh): height comes from content and padding. No negative margins. No position: absolute or relative offsets for content; absolute positioning is allowed only for decorative shapes inside a visual's own box, and that box clips with overflow: hidden.
8. Nothing overlaps: no element sits on top of another, no floating cards layered over other cards or over a drawing, no decorative shape behind or across text. Text sits on flat or gently graded backgrounds only.

THE FIRST SCREEN (the top 900px at 1440px wide; this is what gets reviewed)
- A header no taller than 88px: wordmark, four to six navigation links, one call to action.
- A hero with a short kicker, the h1 (6 to 12 words, at most three lines at its size, normally 52px to 84px, line-height at least 1.02, letter-spacing no tighter than -0.03em, text-wrap: balance), a deck of 25 to 45 words at 18px to 22px, a primary and a secondary call to action, and the hero visual from the brief.
- Directly under the hero, a supporting band as the brief describes (features, numbers, a list, names), with small headings and one-sentence texts.
- Budget the height: header, hero and band together should end between 800px and 880px from the top, with every part of them fully visible. The hero's calls to action must sit well above the fold. Start the next section with at least 96px of top padding so that the fold falls in empty space and cuts through no text or component. If in doubt, make the first screen shorter, not taller.
- The frame must look finished and balanced: text column and visual of similar height, no large dead area, no stranded single word on a headline line, nothing touching the viewport edges.
- At least four clearly different levels in the type ladder (display, heading, body, small or caption), different in size and in weight.
- Follow the brief's layout, palette and typefaces; where this section and the brief differ in detail, keep the height budget and the no-overlap rule and otherwise follow the brief.

BELOW THE FOLD
Two more compact sections that suit the brand (for example a longer feature list, a quote, a pricing or schedule teaser), then a footer. Keep the whole file between 14 and 22 kilobytes.

CRAFT
- Contrast: every piece of text, including navigation, buttons, captions and muted text, has a contrast ratio of at least 4.5 to 1 against what is behind it. Set color and background explicitly on every button; start the stylesheet with a { color: inherit; text-decoration: none; } and never rely on default link colours.
- Alignment: every block shares a left edge, a centre line or a baseline with its neighbours; items in a row share their top edges and are spaced evenly.
- Imagery: inline SVG with a viewBox, sized by CSS, with every shape fully inside its frame, and CSS gradients and shapes. Draw simply and with confidence: flat geometric shapes, line drawings, diagrams, charts, patterns, interface panels built from rectangles and lines. Do not draw realistic people, faces, hands or animals. No hard seam where a gradient or a shape stops. A visual never looks like a placeholder.
- Copy: specific, plausible English written for this brand, no lorem ipsum. Everything is invented: no real company, product, publication or person is named; people's names, streets and figures are made up.
- Finish: consistent radii, borders and icon strokes; one accent colour used with intent; generous, regular spacing."""

USER = """Brief

Brand: {brand}
What it is: {what}
Tone: {tone}
Palette: {palette}
Typefaces: {type}
First screen layout: {layout}
Hero visual: {visual}
Supporting band: {band}

Write the homepage."""


def long_client():
    """The shared client gives up after 180 s; a page takes longer. Same endpoint and key, no extra headers."""
    from openai import OpenAI
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set")
    opus._client = OpenAI(base_url=opus.API_BASE, api_key=key, timeout=900.0, max_retries=1)


def current_briefs() -> list[dict]:
    out = []
    for b in briefs():
        b = dict(b)
        b["brand"] = RENAMES.get(b["brand"], b["brand"])
        out.append(b)
    return out


def extract_html(text: str) -> str | None:
    t = text.strip()
    t = re.sub(r"^```(?:html)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    i = t.lower().find("<!doctype html")
    j = t.lower().rfind("</html>")
    return t[i:j + 7] + "\n" if i >= 0 and j > i else None


def gen_one(b: dict) -> dict:
    msgs = [{"role": "user", "content": USER.format(**b)}]
    system = SYSTEM.replace("{fonts}", fonts.prompt_list())
    log = {"id": b["id"], "brand": b["brand"], "genre": b["genre"], "calls": [], "ok": False}
    for budget in MAX_TOKENS:
        try:
            r = opus.chat(msgs, system=system, max_tokens=budget, effort=EFFORT, tag="craft3_gen")
        except Exception as e:
            log["calls"].append({"error": repr(e)[:300], "max_tokens": budget})
            time.sleep(5)
            continue
        log["calls"].append({"max_tokens": budget, "cached": r["cached"], "cost_usd": r["cost_usd"], "usage": r["usage"],
                             "seconds": r.get("seconds"), "finish_reason": r.get("finish_reason"), "hash": r["hash"][:12]})
        html = extract_html(r["text"])
        if html and r.get("finish_reason") != "length":
            PAGES.mkdir(parents=True, exist_ok=True)
            (PAGES / f"{b['id']}.html").write_text(html)
            log.update(ok=True, html_bytes=len(html.encode()))
            break
    log["cost_usd"] = sum(c.get("cost_usd", 0) for c in log["calls"] if not c.get("cached"))
    print(f"  {b['id']} {b['brand']}: {'ok' if log['ok'] else 'FAILED'}, {log.get('html_bytes', 0) / 1024:.1f} KB, "
          f"${log['cost_usd']:.2f}, {sum((c.get('seconds') or 0) for c in log['calls']):.0f}s", flush=True)
    return log


def stage_pages(only=None, workers="8"):
    long_client()
    bs = [b for b in current_briefs() if not only or b["id"] in only.split(",")]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=int(workers)) as ex:
        logs = list(ex.map(gen_one, bs))
    p = vc.DATA / "gen_log.jsonl"
    old = {}
    if p.exists():
        for l in open(p):
            r = json.loads(l)
            old[r["id"]] = r
    for l in logs:                       # keep what earlier runs paid: a rerun is a cache hit and would show $0
        prev = old.get(l["id"])
        if prev and l["cost_usd"] == 0 and prev.get("cost_usd", 0) > 0:
            l["cost_usd"], l["paid_calls"] = prev["cost_usd"], prev.get("paid_calls", prev["calls"])
        old[l["id"]] = l
    with open(p, "w") as f:
        for r in old.values():
            f.write(json.dumps(r) + "\n")
    print(f"{sum(l['ok'] for l in logs)} of {len(logs)} pages written, new spend ${sum(l['cost_usd'] for l in logs):.2f}, {time.time() - t0:.0f}s")


NAME_SYSTEM = "You answer questions about names from your own knowledge. Answer with JSON only."
NAME_PROMPT = """A fictional brand for a design exercise needs a name that does not belong to a real business.

Name: "{brand}"
What the fictional brand is: {what}

To your knowledge, is "{brand}" (or the same name with trivially different spelling or spacing) the name of a real company, product, publication, organisation or well-known person? Count it as real only if you actually know of one, not because the name merely sounds plausible.
Reply with JSON: {{"real": true or false, "what": "<what the real one is, or empty>", "confidence": <0..1>}}"""


def stage_names():
    def one(b):
        r = vc._retry_chat([{"role": "user", "content": NAME_PROMPT.format(**b)}], NAME_SYSTEM, "craft3_namecheck", first=120)
        j = vc.parse_json_block(r["text"]) or {}
        return {"id": b["id"], "brand": b["brand"], "real": j.get("real"), "what": j.get("what"), "confidence": j.get("confidence"),
                "cost_usd": 0 if r["cached"] else r["cost_usd"]}
    with ThreadPoolExecutor(max_workers=8) as ex:
        out = list(ex.map(one, current_briefs()))
    (vc.DATA / "name_check.json").write_text(json.dumps({"renames": RENAMES, "checks": out}, indent=1, ensure_ascii=False))
    flagged = [r for r in out if r["real"] is not False]
    print(f"{len(out)} names checked, {len(flagged)} flagged, new spend ${sum(r['cost_usd'] for r in out):.2f}")
    for r in flagged:
        print(f"  {r['id']} {r['brand']}: {r['what']} (confidence {r['confidence']})")


def main(stage="pages", **kw):
    {"pages": stage_pages, "names": stage_names}[stage](**kw)


if __name__ == "__main__":
    main(**dict(a.split("=", 1) for a in sys.argv[1:]))
