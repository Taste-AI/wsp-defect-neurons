"""Craft-level defect injections (2026-11-21, a parallel exploration to wsp_defects_v1).

A designer's objection to wsp_defects_v1: a popup, a page without CSS and the like do not read as design critiques.
These four are the classes a design reviewer would name (layout, hierarchy, typography). They were ruled out of
wsp_defects_v1 as "measurements", so each one takes a DOSE and the first job of this folder is to find the dose at
which the defect is unmistakable.

  flat_hierarchy    headline, subheads and body at one size and weight        (hierarchy: "nothing stands out")
  low_contrast      text too faint to read; navigation, buttons, logo kept    (typography check: readable text contrast)
  no_whitespace     padding, vertical margins, gaps and line spacing collapsed (hierarchy check: sufficient whitespace)
  broken_alignment  blocks knocked off the grid by varied horizontal offsets   (layout: "cluttered, disorganized")

Same contract as wsp_defects_v1/data/inject_html.py: pure, seeded functions on an HTML string that append one final
<style> block with !important. CSS only: the offline renderer runs no page JavaScript.
`inject(html, defect, dose, seed) -> (html, params)`; dose is "moderate" or "strong".
"""
from __future__ import annotations

import sys
from pathlib import Path

V1_DATA = Path(__file__).resolve().parents[1] / "wsp_defects_v1" / "data"
sys.path.insert(0, str(V1_DATA))
from common import rng_for  # noqa: E402
from inject_html import _append_css  # noqa: E402

DEFECTS = ["flat_hierarchy", "low_contrast", "no_whitespace", "broken_alignment"]
DOSES = ["moderate", "strong"]
NICE = {"flat_hierarchy": "Flat hierarchy", "low_contrast": "Unreadable text", "no_whitespace": "No whitespace",
        "broken_alignment": "Broken alignment"}

# what stays readable under low_contrast: navigation, buttons and the wordmark (so the page is not simply washed out)
KEEP = 'nav, button, [class*="btn"], [class*="button"], [class*="cta"], [class*="logo"], [class*="brand"]'
TEXT_ITEMS = ('p, h1, h2, h3, h4, h5, h6, ul, ol, li, dl, dt, dd, blockquote, figure, figcaption, label, input, button, a, '
              'span, small, strong, em, [class*="card"], [class*="btn"], [class*="button"], [class*="badge"], '
              '[class*="tag"], [class*="chip"], [class*="item"], [class*="tile"]')
BLOCKS = ('h1, h2, h3, h4, p, ul, ol, li, img, svg, figure, blockquote, button, form, input, table, a[class*="btn"], '
          'a[class*="button"], [class*="card"], [class*="col"], [class*="item"], [class*="tile"]')


def inject_flat_hierarchy(html: str, dose: str, seed: int) -> tuple[str, dict]:
    reset = "letter-spacing: normal !important; text-transform: none !important;"
    if dose == "strong":      # every piece of text identical: one size, one weight, no caps or tracking
        css = ("body, body * { font-size: 16px !important; font-weight: 400 !important; line-height: 1.5 !important; "
               f"font-style: normal !important; {reset} }}")
        p = {"sizes_px": {"all text": 16}, "weight": 400}
    else:                     # a weak ladder: headings capped a little above body size; body sizes are the page's own
        css = (f'h1, [class*="display"], [class*="headline"] {{ font-size: 28px !important; font-weight: 600 !important; line-height: 1.25 !important; {reset} }}\n'
               f'h2, [class*="title"] {{ font-size: 22px !important; font-weight: 600 !important; line-height: 1.3 !important; {reset} }}\n'
               f'h3, h4, h5, h6, [class*="heading"] {{ font-size: 18px !important; font-weight: 600 !important; line-height: 1.35 !important; {reset} }}')
        p = {"sizes_px": {"h1": 28, "h2": 22, "h3-h6": 18}, "weight": 600}
    return _append_css(html, css), {**p, "applied": True}


def inject_low_contrast(html: str, dose: str, seed: int) -> tuple[str, dict]:
    """Paint each element's text with its own colour at a low alpha, so it fades toward whatever is behind it (works on
    light and dark sections, gradients and images alike). The text-fill colour is declared on every element, so the
    fade does not compound with nesting. Headings fade with the body text; navigation, buttons and the wordmark stay."""
    alpha = {"moderate": 45, "strong": 20}[dose]
    css = (f"body * {{ -webkit-text-fill-color: color-mix(in srgb, currentColor {alpha}%, transparent) !important; }}\n"
           f"body :is({KEEP}), body :is({KEEP}) * {{ -webkit-text-fill-color: currentColor !important; }}")
    return _append_css(html, css), {"text_alpha_pct": alpha, "kept": "nav, buttons, logo", "applied": True}


def inject_no_whitespace(html: str, dose: str, seed: int) -> tuple[str, dict]:
    """moderate: the space between and inside text items, cards and buttons goes; sections keep their own padding.
    strong: sections lose their side and bottom padding too. Top padding of containers and horizontal margins are
    kept in both, so content does not slide under a fixed navigation bar and centred containers stay centred."""
    if dose == "moderate":
        css = (f"body :is({TEXT_ITEMS}) {{ margin-top: 0 !important; margin-bottom: 0 !important; padding: 2px !important; "
               "line-height: 1.1 !important; }\n"
               "body, body * { gap: 2px !important; row-gap: 2px !important; column-gap: 2px !important; }")
        p = {"scope": "text items, cards, buttons", "padding_px": 2, "gap_px": 2, "line_height": 1.1}
    else:
        css = ("body, body * { margin-top: 0 !important; margin-bottom: 0 !important; padding-right: 0 !important; "
               "padding-bottom: 0 !important; padding-left: 0 !important; gap: 0 !important; row-gap: 0 !important; "
               "column-gap: 0 !important; line-height: 1.02 !important; }\n"
               f"body :is({TEXT_ITEMS}) {{ padding-top: 0 !important; }}")
        p = {"scope": "everything except containers' top padding", "padding_px": 0, "gap_px": 0, "line_height": 1.02}
    return _append_css(html, css), {**p, "applied": True}


def inject_broken_alignment(html: str, dose: str, seed: int) -> tuple[str, dict]:
    """Seven sibling classes (nth-child 7n+k) each get their own horizontal offset and a small vertical one, so
    neighbouring blocks no longer share an edge. Translation only: nothing reflows and nothing is rotated. The strong
    dose also gives each sibling class its own text alignment."""
    rng = rng_for("broken_alignment", dose, seed)
    lo, hi = {"moderate": (28, 56), "strong": (64, 120)}[dose]
    rules, offsets = [], []
    for k in range(7):
        dx = rng.choice([-1, 1]) * rng.randint(lo, hi)
        dy = rng.choice([-1, 1]) * rng.randint(0, hi // 6)
        ta = rng.choice(["left", "center", "right"]) if dose == "strong" else None
        offsets.append([dx, dy, ta])
        extra = f" text-align: {ta} !important;" if ta else ""
        rules.append(f"body :is({BLOCKS}):nth-child(7n+{k}) {{ transform: translate({dx}px, {dy}px) !important;{extra} }}")
    return _append_css(html, "\n".join(rules)), {"offset_px_range": [lo, hi], "offsets": offsets, "applied": True}


INJECTORS = {"flat_hierarchy": inject_flat_hierarchy, "low_contrast": inject_low_contrast,
             "no_whitespace": inject_no_whitespace, "broken_alignment": inject_broken_alignment}


def inject(html: str, defect: str, dose: str, seed: int) -> tuple[str, dict]:
    assert dose in DOSES, dose
    return INJECTORS[defect](html, dose, seed)
