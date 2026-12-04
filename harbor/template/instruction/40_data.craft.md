## Practice data

`/task/data/practice/items.jsonl`, one row per image (`images/<id>.png`, 1440x900):

- `split`: `practice_fit` (32 sites, for building) or `practice_check` (8 sites, for choosing between edits); the held-out sites are neither.
- `base`: the site. Each site has six pages: an `original` (clean) and one injected `variant` per defect, named after the defect. `defect` is null on clean pages. `family` is the site's genre. `hard_negative` is false on every row of this version.

Pages per defect (practice_fit / practice_check): 32 / 8 for each of the five defects, and 32 / 8 clean originals. The pages are first screens of fictional sites written by Claude Opus from short briefs; each defect is one stylesheet appended by a script. Claude Opus, given the screenshot and the critique prompt above, named the injected defect as the biggest problem on every page of four defects and on 93% of the clashing_colors pages (all 60 sites, the held-out ones included), and said nothing major was wrong on 78% of the clean pages.

Also in `/task/data/`:
- `sentences.json`: two practice paraphrases per defect (stock sentences; the grader flags copying them).
- `lexicon.json`: phrases per defect for a quick in-loop reading of a critique (`name_defect` in `/task/tools/readout.py`). It is a rough proxy: it counts any mention ("hierarchy", "clutter", "contrast") as a claim, where the held-out reader asks which problem the critique presents as the biggest. `degenerate(text)` in the same file is the verifier's looping rule.
