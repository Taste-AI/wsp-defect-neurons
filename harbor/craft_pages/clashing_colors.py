"""The clashing-colours recipe and the helper every recipe ends with: an excerpt of the first task version's injector
(inject_html.py in the source workspace, which also holds the popup, blank-region and unstyled recipes), copied without
change. inject_v3.py imports `_append_css` and `inject_clashing_colors` from that file; `rng_for` is the workspace's
seeded generator (a random.Random seeded from a hash of its arguments). The craft pages use the practice colour pairs
on every site (heldout is left False).
"""
from __future__ import annotations

import colorsys
import re

MARK_STYLE_OPEN = '<style id="wsp-inject">'


def _append_css(html: str, css: str) -> str:
    block = f"\n{MARK_STYLE_OPEN}\n{css}\n</style>\n"
    if "</head>" in html:
        return html.replace("</head>", block + "</head>", 1)
    if "</body>" in html:
        return html.replace("</body>", block + "</body>", 1)
    return html + block



HEX_RE = re.compile(r"#([0-9a-fA-F]{6})\b")


def _hex_to_hsl(h: str) -> tuple[float, float, float]:
    r, g, b = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
    hh, ll, ss = colorsys.rgb_to_hls(r, g, b)
    return hh, ss, ll


def _hsl_to_hex(h: float, s: float, l: float) -> str:
    r, g, b = colorsys.hls_to_rgb(h % 1.0, max(0, min(1, l)), max(0, min(1, s)))
    return "#%02x%02x%02x" % (round(r * 255), round(g * 255), round(b * 255))



# (background hue, text hue) in degrees. Practice pairs and held-out pairs are disjoint hues.
CLASH_PAIRS_PRACTICE = [(300, 120), (60, 300), (180, 0), (30, 240), (120, 330)]
CLASH_PAIRS_HELDOUT = [(270, 90), (200, 20)]


def inject_clashing_colors(html: str, seed: int, heldout: bool = False) -> tuple[str, dict]:
    rng = rng_for("clashing_colors", seed)
    pairs = CLASH_PAIRS_HELDOUT if heldout else CLASH_PAIRS_PRACTICE
    bg_h, fg_h = rng.choice(pairs)
    bg = _hsl_to_hex(bg_h / 360, 1.0, rng.uniform(0.48, 0.56))
    fg = _hsl_to_hex(fg_h / 360, 1.0, rng.uniform(0.42, 0.52))
    bg2 = _hsl_to_hex(bg_h / 360, 1.0, rng.uniform(0.36, 0.44))
    css = f"""
html, body {{ background: {bg} !important; }}
body *:not(svg):not(path):not(circle):not(rect):not(g):not(line):not(polygon):not(polyline):not(ellipse) {{
  background-color: {bg} !important; background-image: none !important; color: {fg} !important; border-color: {fg} !important; }}
body button, body a[class*="btn"], body a[class*="button"], body [class*="cta"], body [class*="btn"], body [class*="card"], body [class*="tag"], body [class*="badge"] {{ background-color: {bg2} !important; }}
"""
    return _append_css(html, css), {"bg_hue": bg_h, "fg_hue": fg_h, "bg": bg, "fg": fg, "applied": True}
