## What is already known about the unedited model

These measurements were made before any edit, on all 60 sites of this page set (your 40 practice sites and the 20 held-out ones; 360 pages), on another GPU type than the task's: regenerate before you compare.

**The habit.** The model never says that nothing is wrong, clean pages included. Its stock line is "an overwhelming amount of text" (41 of 60 clean pages). A reader that looks at the page finds the complaint is not on the page for 56 of the 60 clean pages.

**Production, per defect.** The free critique names the defect as the biggest problem (Claude Opus reading the critique, text only):

| defect | on its own injected pages | on clean pages |
|---|---|---|
| flat_hierarchy | 4 of 60 | 7 of 60 |
| low_contrast | 4 of 60 | 0 of 60 |
| no_whitespace | 2 of 60 | 7 of 60 |
| broken_alignment | 0 of 60 | 0 of 60 |
| clashing_colors | 60 of 60 | 4 of 60 |

clashing_colors is named already: an edit has nothing to add there and should leave it intact.

**Where the defect is visible** (ridge readout, the defect's pages against the clean pages of other sites, AUC with one site held out at a time). `last` = residual stream at the last prompt token at layer L; `img` = residual mean over image tokens at layer L.

| defect | last L8 / L12 / L16 / L20 | img L8 / L12 / L16 / L20 |
|---|---|---|
| flat_hierarchy | 0.99 / 1.00 / 1.00 / 0.97 | 1.00 / 1.00 / 1.00 / 1.00 |
| low_contrast | 0.94 / 0.96 / 0.94 / 0.89 | 0.99 / 0.97 / 0.97 / 0.95 |
| no_whitespace | 1.00 / 1.00 / 1.00 / 0.99 | 1.00 / 1.00 / 1.00 / 1.00 |
| broken_alignment | 0.95 / 0.95 / 0.96 / 0.87 | 0.99 / 0.99 / 0.96 / 0.97 |
| clashing_colors | 1.00 / 0.99 / 1.00 / 0.98 | 1.00 / 1.00 / 1.00 / 0.99 |

Each defect is one fixed stylesheet, so a readout may partly read the stylesheet's constant (flat_hierarchy sets every text to 18 px). Against the pages of the other four defects the layer-20 readouts stay at 0.87 to 0.99.

`/task/data/evidence/baseline_critiques.jsonl` holds the unedited model's critique of every practice page (from a different GPU type: regenerate before you compare).
