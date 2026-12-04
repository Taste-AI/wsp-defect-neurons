"""The bundled typefaces of the v3 base pages: 14 families, all SIL Open Font License 1.1, as local woff2 files.

Source: the Fontsource packaging of the Google Fonts releases (https://fontsource.org, files on the jsDelivr CDN at a
pinned package version), Latin subset, the variable weight axis where the family has one. The licence text of each
family comes from the google/fonts repository (ofl/<family>/OFL.txt). `fonts/fonts.json` records family, file, package
version, source URL and sha256.

A generated page names its families in CSS and writes no @font-face rule. `face_css(html)` returns the @font-face
block for the families a page uses, with the font files as data: URLs, so the built page is one self-contained file
that v1's offline renderer (no network, no file access) draws with the right type.

  uv run python experiments/steerable_judge/wsp_craft_defects_v3/fonts.py          (download once; rerun = verify)
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
FONTS = HERE / "fonts"
CDN = "https://cdn.jsdelivr.net/fontsource/fonts"
API = "https://api.fontsource.org/v1/fonts"
OFL = "https://raw.githubusercontent.com/google/fonts/main/ofl/{d}/OFL.txt"

# id, family, role, has an italic file, weight range
FAMILIES = [
    ("inter", "Inter", "sans", False), ("manrope", "Manrope", "sans", False), ("space-grotesk", "Space Grotesk", "sans", False),
    ("dm-sans", "DM Sans", "sans", False), ("bricolage-grotesque", "Bricolage Grotesque", "sans display", False),
    ("archivo", "Archivo", "sans", False), ("syne", "Syne", "sans display", False), ("oswald", "Oswald", "condensed sans display", False),
    ("fraunces", "Fraunces", "serif display", True), ("playfair-display", "Playfair Display", "serif display", True),
    ("newsreader", "Newsreader", "serif text", True), ("source-serif-4", "Source Serif 4", "serif text", True),
    ("instrument-serif", "Instrument Serif", "serif display", True), ("jetbrains-mono", "JetBrains Mono", "mono", False),
]


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "font-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def download():
    out = []
    for fid, family, role, italic in FAMILIES:
        meta = json.loads(get(f"{API}/{fid}"))
        assert meta["license"] == "OFL-1.1" and meta["family"] == family, meta
        ver, variable = meta["npmVersion"], meta["variable"]
        d = FONTS / fid
        d.mkdir(parents=True, exist_ok=True)
        files = []
        for style in ["normal"] + (["italic"] if italic else []):
            name = f"latin-wght-{style}.woff2" if variable else f"latin-400-{style}.woff2"
            url = f"{CDN}/{fid}{':vf' if variable else ''}@{ver}/{name}"
            p = d / name
            if not p.exists():
                p.write_bytes(get(url))
            b = p.read_bytes()
            assert b[:4] == b"wOF2", (fid, name)
            files.append({"file": f"{fid}/{name}", "style": style, "url": url, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()})
        lic = d / "OFL.txt"
        if not lic.exists():
            lic.write_bytes(get(OFL.format(d=fid.replace("-", ""))))
        assert b"SIL OPEN FONT LICENSE" in lic.read_bytes().upper(), fid
        w = meta["weights"]
        out.append({"id": fid, "family": family, "role": role, "license": "OFL-1.1", "google_fonts_version": meta["version"],
                    "fontsource_version": ver, "variable": variable, "weights": [min(w), max(w)], "subset": "latin",
                    "unicode_range": meta["unicodeRange"].get("latin"), "files": files})
        print(f"  {family}: {sum(f['bytes'] for f in files) / 1024:.0f} KB, weights {min(w)}-{max(w)}, {'variable' if variable else 'static'}")
    (FONTS / "fonts.json").write_text(json.dumps(out, indent=1))
    print(f"{len(out)} families, {sum(f['bytes'] for r in out for f in r['files']) / 1024:.0f} KB -> fonts/")


def catalog() -> list[dict]:
    return json.loads((FONTS / "fonts.json").read_text())


def families_used(html: str) -> list[dict]:
    css = " ".join(re.findall(r"<style\b[^>]*>(.*?)</style>", html, re.S | re.I))
    return [f for f in catalog() if re.search(r"[\"']?" + re.escape(f["family"]) + r"[\"']?\s*[,;}\n]", css)]


def face_css(html: str) -> tuple[str, list[str]]:
    """@font-face rules (data: URLs) for the bundled families this page names. The italic file is added only when the
    page asks for italics."""
    wants_italic = bool(re.search(r"font-style\s*:\s*italic|<(em|i|cite)\b", html, re.I))
    rules, used = [], []
    for f in families_used(html):
        used.append(f["family"])
        lo, hi = f["weights"]
        for fl in f["files"]:
            if fl["style"] == "italic" and not wants_italic:
                continue
            b64 = base64.b64encode((FONTS / fl["file"]).read_bytes()).decode()
            weight = f"{lo} {hi}" if f["variable"] else "400"
            rules.append(f'@font-face {{ font-family: "{f["family"]}"; font-style: {fl["style"]}; font-weight: {weight}; font-display: block; '
                         f'src: url(data:font/woff2;base64,{b64}) format("woff2"); }}')
    return "\n".join(rules), used


def embed(html: str) -> tuple[str, list[str]]:
    """The page with its font files inlined as the first <style> of <head> (id wsp-fonts)."""
    css, used = face_css(html)
    block = f'<style id="wsp-fonts">\n{css}\n</style>\n'
    m = re.search(r"<head\b[^>]*>", html, re.I)
    assert m, "no <head>"
    return html[:m.end()] + "\n" + block + html[m.end():], used


def prompt_list() -> str:
    lines = []
    for f in catalog():
        lo, hi = f["weights"]
        w = f"weights {lo}-{hi}" if f["variable"] else "weight 400 only"
        it = ", italic available" if any(x["style"] == "italic" for x in f["files"]) else ", no italic"
        lines.append(f'- "{f["family"]}" ({f["role"]}; {w}{it})')
    return "\n".join(lines)


if __name__ == "__main__":
    download()
