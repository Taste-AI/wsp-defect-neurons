"""The five defect classes of the v3 screen, one strong dose each, as pure seeded functions on an HTML string that
append one final <style> block with !important (the contract of wsp_defects_v1/data/inject_html.py and
wsp_craft_defects_v1/inject_craft.py). CSS only: the offline renderer runs no page JavaScript and the base pages are
plain semantic markup, so no marking script is needed.

  low_contrast      wsp_craft_defects_v1's strong dose, unchanged
  no_whitespace     wsp_craft_defects_v1's strong dose, unchanged
  clashing_colors   wsp_defects_v1's recipe, unchanged (practice colour pairs)
  flat_hierarchy    NEW for v3. On an earlier page set the v1 rule (all text 16px, weight 400) left heroes that read as empty.
                    Here every piece of HTML text gets one size and one weight; text inside SVG drawings is left alone
                    so charts and diagrams keep their labels. The base pages set no heights on sections, so a hero
                    closes up around its flattened text instead of standing empty.
  broken_alignment  NEW for v3. On an earlier page set blocks were translated 64 to 120px and collided (32 of 52 pages read as
                    overlapping text). Here nothing is translated onto anything: blocks leave their grid through
                    properties that reflow (left indents on text blocks, uneven top offsets and indents on row items,
                    mixed text alignment), so neighbours make room and never overlap.
                    One revision after the contact sheets (v3a -> v3b): the indent of a text block is padding, not
                    margin. As a margin it replaced the auto margins of lists that are themselves the centred
                    container, which pushed two of 66 pages past the right edge of the viewport.

`inject(html, defect, seed) -> (html, params)`; `RECIPE` names the revision of each recipe that built the set.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1_DATA = HERE.parent / "wsp_defects_v1" / "data"
CRAFT1 = HERE.parent / "wsp_craft_defects_v1"
sys.path.insert(0, str(V1_DATA))
sys.path.insert(0, str(CRAFT1))
from common import rng_for  # noqa: E402
from inject_html import _append_css, inject_clashing_colors  # noqa: E402
import inject_craft as ic  # noqa: E402

DEFECTS = ["flat_hierarchy", "low_contrast", "no_whitespace", "broken_alignment", "clashing_colors"]
RECIPE = {"flat_hierarchy": "v3a", "low_contrast": "craft_v1 strong", "no_whitespace": "craft_v1 strong",
          "broken_alignment": "v3b", "clashing_colors": "wsp_defects_v1"}

FLAT_PX = 18
NOT_SVG = ":not(svg):not(svg *)"


def inject_flat_hierarchy(html: str, seed: int) -> tuple[str, dict]:
    reset = "font-style: normal !important; letter-spacing: normal !important; text-transform: none !important;"
    css = (f"body, body *{NOT_SVG} {{ font-size: {FLAT_PX}px !important; font-weight: 400 !important; line-height: 1.5 !important; {reset} }}")
    return _append_css(html, css), {"size_px": FLAT_PX, "weight": 400, "svg_text": "kept", "applied": True}


TEXT_BLOCKS = "h1, h2, h3, h4, h5, h6, p, ul, ol, dl, blockquote, table, form, figure"
ROW_ITEMS = 'li, article, [class*="card"], [class*="tile"], [class*="item"], [class*="stat"], [class*="feature"], [class*="col"]'
INDENT_PCT = [0, 12, 4, 17, 8, 20, 2]            # zigzag: neighbours in the sibling order differ by at least 6 points
ALIGN = ["left", None, "right", None, "center", None, "right"]
ITEM_TOP_PX = [0, 30, 12, 44]
ITEM_LEFT_PX = [0, 28, 10, 40]


def inject_broken_alignment(html: str, seed: int) -> tuple[str, dict]:
    rng = rng_for("broken_alignment_v3", seed)
    r7, r4 = rng.randrange(7), rng.randrange(4)
    scope = ":not(header *):not(nav *):not(svg *)"
    rules = []
    for k in range(7):                           # text blocks: each sibling class its own left indent (padding), some their own alignment
        j = (k + r7) % 7
        ta = f" text-align: {ALIGN[j]} !important;" if ALIGN[j] else ""
        rules.append(f"body :is({TEXT_BLOCKS}){scope}:nth-child(7n+{k}) {{ padding-left: {INDENT_PCT[j]}% !important;{ta} }}")
    for k in range(4):                           # row items: tops no longer level, columns no longer evenly placed
        j = (k + r4) % 4
        rules.append(f"body :is({ROW_ITEMS}):not(svg *):nth-child(4n+{k}) {{ margin-top: {ITEM_TOP_PX[j]}px !important; }}")
        rules.append(f"body :is({ROW_ITEMS}){scope}:nth-child(4n+{k}) {{ margin-left: {ITEM_LEFT_PX[j]}px !important; }}")
    rules.append('body [class*="btn"]:nth-child(2n) { position: relative !important; top: 14px !important; }')
    return _append_css(html, "\n".join(rules)), {"indent_pct": INDENT_PCT, "item_top_px": ITEM_TOP_PX, "item_left_px": ITEM_LEFT_PX,
                                                  "rotation": [r7, r4], "translated": False, "applied": True}


def inject(html: str, defect: str, seed: int) -> tuple[str, dict]:
    if defect == "flat_hierarchy":
        out, p = inject_flat_hierarchy(html, seed)
    elif defect == "broken_alignment":
        out, p = inject_broken_alignment(html, seed)
    elif defect == "clashing_colors":
        out, p = inject_clashing_colors(html, seed)
    else:
        out, p = ic.inject(html, defect, "strong", seed)
    return out, {**p, "recipe": RECIPE[defect]}
