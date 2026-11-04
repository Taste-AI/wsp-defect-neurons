## What is already known about the unedited model

**The habit.** On 1,776 fictional pages: 88% of critiques are generic complaints that name no concrete defect (clutter, hierarchy, "overwhelming" text, weak calls to action); 0% say nothing is wrong, clean pages included; 99.9% open with "The biggest visible problem"; the mean critique is 40 words; 12% name any of the eight defects. Clean practice pages draw a false defect claim 11% of the time (lexicon reading).

**Production vs recognition, per defect** (practice pages). *Recognition* = offered the stock sentences, the injected page's own defect scores highest (chance 11%). *Production* = the free critique names it.

| defect | recognition | production (Opus reading) | best residual-stream probe AUC |
|---|---|---|---|
| popup | 100% | 42% | 1.00 |
| unstyled | 96% | 4% | 1.00 |
| clashing_colors | 84% | 92% | 0.97 |
| broken_images | 50% | 8% | 0.89 |
| blank_region | 30% | 52% | 0.96 |
| overlapping_text | 25% | 12% | 0.77 |
| squeezed_column | 11% | 0% | 1.00 |
| cut_off_edge | 0% | 7% | 0.97 |

Recognition is NOT a proxy for production: across eight wordings of the prompt, recognition stayed at 29 to 42% while an outside reader's count of named defects swung from 2% to 38%.

**Where the defect is visible** (logistic probe, injected vs benign edit of the same bases, AUC out of fold by page family). `vision` = vision-merger output, mean-pooled; `last` = residual stream at the last prompt token after layer L; `img` = residual mean over image tokens after layer L.

| defect | vision | last L4 / L8 / L12 / L16 / L20 / L23 | img L4 / L8 / L12 / L16 / L20 / L23 |
|---|---|---|---|
| blank_region | 0.96 | 0.90 / 0.90 / 0.89 / 0.90 / 0.92 / 0.90 | 0.94 / 0.96 / 0.96 / 0.95 / 0.94 / 0.92 |
| squeezed_column | 1.00 | 0.89 / 0.91 / 0.94 / 0.89 / 0.79 / 0.81 | 1.00 / 1.00 / 0.99 / 0.99 / 0.98 / 0.96 |
| cut_off_edge | 0.98 | 0.85 / 0.91 / 0.91 / 0.78 / 0.74 / 0.65 | 0.97 / 0.97 / 0.97 / 0.93 / 0.91 / 0.85 |
| popup | 1.00 | 0.96 / 0.99 / 0.98 / 1.00 / 1.00 / 0.99 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 / 0.98 |
| broken_images | 0.90 | 0.62 / 0.65 / 0.65 / 0.65 / 0.70 / 0.61 | 0.86 / 0.89 / 0.87 / 0.89 / 0.86 / 0.88 |
| unstyled | 0.99 | 0.99 / 0.98 / 1.00 / 0.99 / 0.97 / 0.97 | 1.00 / 1.00 / 1.00 / 0.99 / 0.99 / 0.96 |
| clashing_colors | 0.96 | 0.82 / 0.81 / 0.82 / 0.82 / 0.97 / 0.94 | 0.96 / 0.96 / 0.96 / 0.94 / 0.95 / 0.89 |
| overlapping_text | 0.79 | 0.58 / 0.56 / 0.58 / 0.59 / 0.58 / 0.53 | 0.73 / 0.77 / 0.77 / 0.72 / 0.70 / 0.69 |

`/task/data/evidence/baseline_critiques.jsonl` holds the unedited model's critique of every practice page (from a different GPU and batch layout: regenerate before you compare).
