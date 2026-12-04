# How the craft pages were built

The scripts that made the 60 sites of the craft version, as run in the source workspace on 2026-12-03. They are here
to show how the pages and the defects were made. They do not run in this repository: they import the workspace's
offline renderer, its OpenRouter client and shared helpers. Two internal notes were removed from their docstrings;
the code is unchanged.

**Pages are written by a model; defects are added by a script.** Claude Opus 5.5 writes each clean page from a brief.
Every defect is one stylesheet that a seeded function appends to the clean page's HTML. No model edits a page.

| Step | Script | What it does |
|---|---|---|
| 1 | `briefs.py` | Holds the 66 briefs: fictional brands in twelve genres, each with tone, palette, typefaces and first-screen layout |
| 2 | `generate.py` | Asks Claude Opus 5.5 for one static HTML page per brief (the system prompt is in the file); checks first that no brand names a real company |
| 3 | `fonts.py` | Bundles the 14 typefaces a page may name (all SIL Open Font License) so a page renders the same offline |
| 4 | `inject_v3.py`, `inject_craft.py`, `clashing_colors.py` | Append one stylesheet per defect: flat hierarchy and broken alignment (`inject_v3.py`), low contrast and no whitespace (the strong dose in `inject_craft.py`), clashing colours (`clashing_colors.py`, an excerpt of the first task version's injector) |
| 5 | `build_pages.py` | Renders each clean page and its five injected variants at 1440x900 with no page JavaScript and no network, and checks that a second render is byte-identical |
| 6 | `qa_pages.py` | Measures each rendered page in a browser: text overlap, text cut by the fold, loaded fonts, contrast |
| 7 | `finalize.py` | Applies the mechanical drop rules and writes the manifest; no critic call chooses a page |

Six of the 66 pages were dropped by rule (four with a line of text cut by the fold, one with overlapping text, one
with text set in a system font). The 60 kept sites give 360 images: per site the clean original and one page per
defect. Writing the 66 pages cost $17.04.

`harbor/export_bundle.py --defects craft` then splits the sites (32 practice_fit, 8 practice_check, 20 held out) and
writes the bundle the task is built from.
