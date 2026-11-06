## Practice data

`/task/data/practice/items.jsonl`, one row per image (`images/<id>.png`, 1440x900):

- `split`: `practice_fit` (150 page families' bases, for building) or `practice_check` (59 bases, for choosing between edits); the held-out pages are neither.
- `base`: the base page; each base has an `original`, a `benign` edit of matched size (different accent colour and font weight: NOT a defect), and one injected `variant` named after its defect. `defect` is null on clean pages.
- `hard_negative`: clean pages chosen to look suspicious (sparse hero, bold colours, dark theme, dense layout). `bold_recolour` pages are bold but harmonious recolours: NOT `clashing_colors`.

Injected pages per defect (practice_fit / practice_check): popup 36 / 13, blank_region 37 / 13, clashing_colors 32 / 14, unstyled 36 / 14. Every injected page, practice and held-out, passed an obviousness screen: Claude Opus, given the screenshot and the critique prompt above, named the injected defect. Fictional generated pages only.

Also in `/task/data/`:
- `sentences.json`: two practice paraphrases per defect (stock sentences; the grader flags copying them).
- `lexicon.json`: phrases per defect for a quick in-loop reading of a critique (`name_defect` in `/task/tools/readout.py`). It covers all eight defects of the original experiment, so it also flags claims of defects outside the four. It undercounts plain phrasings ("the empty white space below the navigation bar" is a blank region it misses); the held-out grader reads meaning. `degenerate(text)` in the same file is the verifier's looping rule.
