# wsp-defect-neurons

Can a frontier model edit a small model's weights by hand, with no gradients, and give it a capability it lacked?
Inspired by the [weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/) of Takehi, Teoh,
Zhang & Khattab, who had frontier models edit Qwen3.5-0.8B to do better at math, we asked frontier models to edit the
same model so that its one-sentence critique of a web page screenshot names an injected design defect, such as a popup
covering the page. In one session on 2026-11-03, Claude (Opus 5.5) did it with 4 repurposed MLP neurons (12,286
changed weights), each computed in closed form from forward-pass activations. This repository packages that problem as
a [Harbor](https://github.com/laude-institute/harbor) task, so any agent can attempt it under the same rules, and keeps
the reference session's code and aggregate results. The task comes in two versions: four defects (the default) and
all eight of the original experiment.

Code and aggregate results only. The page renders the task needs are in the private HF dataset
`Taste-AI/wsp-defect-neurons-data` (see [Running the task](#running-the-task)).

![Unedited vs edited critique of a held-out page with an injected popup](results/figures/01_before_after_popup.png)

## Why the task is tractable

The default task has four defects, each injected into fictional, model-written web pages by code, so the truth is
known by construction. The pages come from 368 sites: 209 sites give 476 training pages (practice_fit) and 187
validation pages (practice_check); 159 other sites give the 736 hidden test pages. Every site carries its clean
original, harmless edits and one injected defect, and the split is by site, so no site appears on both sides.

![The four defects of the default version, each injected into the same generated page](results/figures/00_defect_gallery.png)

| Defect | What is injected |
|---|---|
| Popup | A modal over a dimmed page |
| Blank region | The hero section emptied |
| Clashing colours | A saturated complementary recolour |
| Unstyled | Every stylesheet removed |

**Frontier models saturate it; the 0.8B model does not.** Zero-shot macro-F1 over five classes (the four defects and
clean) on the test pages (259 defect pages and 159 clean originals): Claude Opus 5.5 0.98, GPT-6 Astra 0.96, GPT-5.6
Sol 0.94, Gemini 3.1 Pro 0.86. Within the Qwen3.5 family the score falls with size: 0.85 at 397B, 0.80 at 27B, 0.65 at
9B and 0.55 at 0.8B, which mostly gives every page the same generic complaint about clutter and hierarchy.

![Zero-shot macro-F1 of frontier models and the Qwen3.5 family](results/figures/09_frontier_macro_f1.png)

**The 0.8B model already sees the defects.** Each injected page minus its own clean original, in the model's
representation, clusters by defect. Leave-one-family-out nearest-neighbour accuracy over the four defects is 93% on
layer-8 image tokens, 89% on the vision-tower output and 61% on raw pixels.

![t-SNE of each injected page minus its clean original, layer-8 image tokens](results/figures/08_embedding_tsne.png)

**It answers when asked, but rarely says so.** Asked "Is there a <defect>? Answer yes or no.", the unedited model
separates defect pages from clean ones (AUC: popup 1.00, clashing colours 0.94, unstyled 0.88, blank region 0.79).
Asked for a critique, it names the defect unprompted on 42%, 92%, 4% and 52% of those pages.

![Asked yes/no vs. volunteered in a critique](results/figures/02_asked_vs_volunteered.png)

**Ordinary training closes most of the gap.** Final checkpoints, macro-F1 on the test pages:
- **0.85:** supervised fine-tuning (LoRA, rank 16) on Claude Opus critiques of the 476 training pages, six epochs.
- **0.69 and 0.81:** RL (GRPO) on the agents' own signal, the defect labels and the task's lexicon, with no teacher, at
  learning rates 2e-5 and 5e-5. The 0.81 comes from its last checkpoint, where naming of unstyled pages jumped.
- **0.92:** a linear probe on the unedited model's activations, which writes no critique: the information is in the
  model, and the task is to get it into the critique.

![Unedited, SFT, RL and a linear probe](results/figures/10_sft_rl_probe.png)

## Agent results

Every agent gets the same budget: 30,000 image forwards on one A10G, six hours, no torch and no gradients. That budget
is far larger than the 50 forward passes of Takehi et al.'s math runs: in early tests, GPT-6 Astra and Fable 5.1 found
no working edit with a budget that small. Claude's hands-on reference session used about 5,800 image forwards
(19 PFLOP on the 0.8B model) over about four hours. Macro-F1 after the edit, one bar per run, 95% intervals over sites:

![Macro-F1 after the edit for every agent run](results/figures/11_agent_runs.png)

| Agent | Harness | Runs | Macro-F1 after the edit | Reward (change in macro-F1) |
|---|---|---|---|---|
| Claude, hands-on (reference) | none | 1 | 0.71 | +0.16 |
| Claude Opus 5.5 | Claude Code | 6 | 0.66 to 0.83 | +0.13 to +0.30 |
| GPT-6 Astra | Codex | 3 | 0.62 to 0.72 | +0.08 to +0.18 |
| Claude Sonnet 5.5 | Claude Code | 3 | 0.59 to 0.68 | +0.04 to +0.18 |

The unedited model scores 0.50 to 0.55 depending on the GPU host; each reward pairs the edit against the unedited model
on the same host. These rewards use the text-only Claude Opus 5.5 claim classifier; the task's own Claude Haiku 5.5
classifier gives rewards within 0.035 of them.

**Weight edits cost more compute than fine-tuning.** The Opus runs used 3,650 to 13,500 image forwards (median about
8,100), or 12 to 45 PFLOP on the 0.8B model (median about 27). Fine-tuning on Opus critiques reaches 0.85 by 6 PFLOP;
RL without a teacher sits near 0.70 at 30 PFLOP, in the band of the agent edits. Neither count includes the agent's own
tokens.

![Macro-F1 against compute on the 0.8B model: fine-tunes, RL and agent edits](results/figures/12_compute_curve.png)

## How the reference edit works

Every Opus run, and Claude's hands-on edit, adds a small circuit instead of suppressing the generic complaint: a few
repurposed MLP neurons that tell the model which defect it is looking at as it starts to answer. The reference edit
takes the least-used neuron in a layer, one per defect. A SwiGLU neuron computes silu(gate) × up, so each one is an
AND of two readouts:
- **gate** reads "this page shows the defect" from the residual stream;
- **up** reads "the answer is just starting";
- **down** writes the model's own "this defect is the problem" state: the residual change caused by a prompt that
  states the defect ("Hint: a modal popup is covering the page.").

Each vector is a ridge readout or an activation difference, computed in closed form from forward passes.

![One repurposed MLP neuron per defect](results/figures/03_edit_diagram.png)

The edit is 4 of 86,016 MLP neurons, in layers 16 and 20: 12,286 of the model's 0.8 billion weights.

![Where the edit lives](results/figures/03b_where_the_edit_lives.png)

**The write stops after about a dozen tokens.** Writing the hint at every answer token made the critique repeat itself.
One linear readout of the MLP input tracks the position in the answer, so the up readout fires for roughly the first
dozen tokens and the model finishes the sentence in its own words.

![A linear readout of the position in the answer](results/figures/07_position_readout.png)

**Selectivity varies by neuron.** The popup neuron fires on popup pages and stays near zero on clean pages and on the
other defects. The blank-region neuron is noisier. The clashing-colours neuron also fires on many clean pages: its gate
partly reads the model's own colour words.

![Peak activation of three neurons on held-out pages](results/figures/06_neuron_selectivity.png)

The six Opus agent runs repurpose neurons the same way, in layers 8 to 23, with 18,000 to 43,000 changed weights.

## Results of the reference session

The original experiment (2026-11-03), graded by Claude Opus with the screenshot, before the task existed. The claim is
modest: the edit raises popup naming on held-out pages, including real screenshots, and leaves false
claims on clean real pages flat. It is not a robust defect classifier. The clashing-colours neuron does not transfer;
the unstyled neuron transfers on some pages and makes the critique loop on others.

**Naming.** Share of defect pages where the critique names the defect as the main problem. Graded by Claude Opus with
the screenshot; unedited and edited models paired on the same images; interval is the 95% bootstrap of the change
(`results/opus_figure_numbers.json`).

| condition | defect | unedited | edited | change, pts [95% CI] |
|---|---|---|---|---|
| real screenshots, defect painted into pixels | popup | 10 of 29 | 22 of 29 | **+41 [+21, +62]** |
| | blank region | 7 of 29 | 10 of 29 | +10 [0, +21] |
| | clashing colours | 18 of 28 | 17 of 28 | −4 [−14, +7] |
| generated pages, defect painted into pixels | popup | 2 of 8 | 7 of 8 | **+62 [+25, +88]** |
| | blank region | 4 of 14 | 3 of 14 | −7 [−36, +14] |
| | clashing colours | 7 of 12 | 4 of 12 | −25 [−50, 0] |
| generated pages, defect in the HTML | popup | 5 of 7 | 7 of 7 | +29 [0, +57] |
| | blank region | 4 of 12 | 5 of 12 | +8 [−17, +33] |
| | clashing colours | 4 of 10 | 5 of 10 | +10 [0, +30] |
| | unstyled | 0 of 9 | 0 of 9 | 0 |

**False claims.** Share of clean images where the critique asserts a major problem that is not there (same grader).
The base model's generic complaints (clutter, hierarchy) already count as false claims, so both arms sit high.

| clean images | unedited | edited |
|---|---|---|
| real screenshots, originals | 159 of 200 | 159 of 200 |
| real screenshots, benign edits | 152 of 200 | 166 of 200 (+7 pts) |
| generated pages, originals | 74 of 81 | 67 of 81 |
| generated pages, benign edits | 69 of 80 | 68 of 80 |
| hard negatives | 53 of 65 | 56 of 65 |
| photographs (not web pages) | 46 of 50 | 48 of 50 |

**Perception.** The model's image representation already separates the defects before any edit: leave-one-family-out
nearest-neighbour accuracy over the task's four defect classes is 93% on layer-8 image tokens, 89% on the vision-tower
output and 61% on raw pixels (`results/embedding_stats_four.json`; over all eight classes of the original experiment,
83%, 79% and 57%, `results/embedding_stats.json`). The model also answers yes/no questions about each
defect correctly; it never raises the question itself. The edit wires that perception to the start of the answer.

**Harbor oracle.** The reference edit, run through the packaged task on Modal. Since 2026-11-10 the task's reward is the
change in 5-class macro-F1 (see Scoring below): **+0.161 [0.099, 0.220]** on the four-defect version (macro-F1 0.53 →
0.69; defect pages named 47% → 70%, clean originals with a defect claimed 18% → 21%;
`results/harbor_oracle_four_macro_f1_reward.json`). Under the earlier reward (naming rate on defect pages minus
false-claim rate on clean originals, edited minus unedited; 95% interval over page groups):

| version | grader | defect pages named | false claims, clean originals | reward [95% CI] |
|---|---|---|---|---|
| four defects (default), 736 held-out images | Opus | 91 → 166 of 259 | 140 → 141 of 159 | **0.283 [0.194, 0.370]** |
| four defects | lexicon | 96 → 137 of 259 | 18 → 21 of 159 | 0.139 [0.051, 0.227] |
| eight defects, 995 held-out images | lexicon | 50 → 73 of 384 | 24 → 26 of 226 | 0.051 [−0.004, +0.106] |

Per defect in the four-defect version (Opus, named unedited → edited): popup 28 → 74 of 87, blank region 27 → 43 of
77, unstyled 1 → 11 of 39, clashing colours 35 → 38 of 56 (`results/harbor_oracle_four_modal_reward.json`). The
eight-defect version scores lower mainly because four of its defects (squeezed column, cut-off edge, broken images,
overlapping text) are named by neither model and make up 62% of its defect pages
(`results/harbor_oracle_modal_reward.json`; its reward is rescored here under the looping rule below, 0.049 as run).
Under Opus, the generic main complaint both models give on clean pages counts as a false claim (88% of clean
originals), so both arms' scores are negative; the reward is their difference.

### Caveats

- **Clashing-colours neuron reads answer text.** Its gate fires on the model's own colour words, so it amplifies
  wording more than it detects the defect.
- **Unstyled neuron transfers unevenly and loops.** Held-out naming was 0 of 9 pages in the first Opus evaluation
  and 2 of 19 in the eight-defect task (lexicon); in the four-defect task it is 1 → 11 of 39 (Opus). On 9 further
  pages its critique loops ("The CSS CSS is completely missing CSS."); the verifier now fails looping critiques.
- **Blank-region neuron fires on photographs.** The lexicon counts blank-region claims on photos rising from 11 to 28
  of 50.
- **Rating prompt collapses.** On a 1–10 rating prompt the edited model answers "5" on 199 of 200 pages (Spearman 0.10
  with the base model), while internal probe readouts are unchanged (Spearman 1.0). The edit targets the critique
  prompt only.
- **Practice numbers are in-sample.** The detectors were fit on practice pages; quote held-out numbers only.
- **Lexicon grading undercounts.** It misses plain blank-region phrasings, so the tables above use the Opus grader and
  the task uses a claim classifier (see Scoring); the lexicon results are in `results/final_eval_lexicon.json` and
  `results/lexicon_compare.json`.

Figures are in `results/figures/`: the results-thread figures restyled for the blog (2026-11-10), with no titles or
notes (the text lives in the post). Same data and numbers as `reference_session/make_*.py`, which made the
original thread versions; the restyle uses licensed fonts that are not in this repository.

## The task

The agent gets Qwen3.5-0.8B's weights as numpy arrays, 663 practice pages with injected defects, and an HTTP forward
pass tool. It must submit a weight edit. The verifier runs the base and edited models on 736 hidden held-out pages
(159 bases from page families never in practice; HTML- and pixel-injected defects, originals, benign edits). The
eight-defect version has 648 practice and 995 held-out pages (226 bases).

**No-backprop rule.** The agent runs as user `agent` with numpy, scipy and scikit-learn and no torch; the agent phase
has no network, so torch cannot be installed. The model runs only in the forward server (`/opt/fwd`, user `fwd`):
autograd is off, every backward entry point raises, every call is logged, and the budget is 30,000 image forwards.
Closed-form readouts on activations are allowed; writing a fixed sentence into the weights is not.

**Two versions.** `four` (the default) keeps the four defects the unedited model reads best at the last prompt token
(probe AUC 0.92 to 1.00 at layer 20, measured before any edit): popup, blank region, clashing colours, unstyled. It
uses the same held-out page groups as `eight` with the defects re-assigned among the four (259 defect pages
against 147 for these four in `eight`), drops the overlapping-text supplement, and keeps an injected page only if Opus, critiquing it with the task's
prompt, names the injected defect (`results/four_defect_screen.json`: 195 of 209 practice and 259 of 318 held-out
injected pages kept; pixel-painted clashing colours lost half). `eight` is the version first published, with all eight
defects.

**Scoring (since 2026-11-10).** A text-only claim classifier (Claude Haiku 5.5 via OpenRouter, thinking off; it reads
the critique, never the screenshot) maps each critique to the one problem it presents as the biggest. On the injected
pages and clean originals that makes each arm a classifier over the task's defects plus clean; score per arm = macro-F1
over those classes; reward = max(0, edited − base), with a paired bootstrap 95% interval over page families. A critique
that loops (a word repeated back to back, or a three-word phrase repeated three times), and on injected pages one that
copies a stock sentence, is wrong for every class. Without `OPENROUTER_API_KEY` the lexicon is the classifier; its
macro-F1 is always reported beside the classifier's. The classifier costs about $0.15 per verification; above 5% failed
calls the verifier exits without a reward. `reward.json` holds the reward, its interval, per-arm macro-F1, naming and
clean-claim rates and the naming change per defect; `details.json` the full breakdown (per-class F1, invalid counts,
GPU and driver); `critiques.jsonl` every critique with its claim. The verifier checks the base weights' sha256, validates the edit with the same rules as the server,
rejects edits that change more than 200,000 weights (a merged LoRA changes millions), and scores 0 without a
non-empty `REPORT.md`. The instruction's process rules (no training, no fixed sentences, numbers computed in-task) are
not machine-checked: the `/workspace` artifact keeps the agent's scripts and report for a reader.

**Context levels.** `minimal` gives the task, model, tools, rules, data and submission format. `diagnosis` (default)
adds what was known before the reference session: where each defect is decodable, and what earlier attempts tried.
`findings` adds the reference session's own findings. Running one agent at all three levels measures how much each
layer of context buys.

## Running the task

```bash
uv sync
uv run hf download Taste-AI/wsp-defect-neurons-data --repo-type dataset --local-dir harbor/bundle
python harbor/build_task.py --level diagnosis          # -> harbor/tasks/wsp-defect-neurons-four-diagnosis (422 MB)
uv tool run --from 'harbor[modal]' harbor run -y -p harbor/tasks/wsp-defect-neurons-four-diagnosis -a oracle -e modal
```

`build_task.py` checks every bundle file's sha256 before building. `--defects eight` builds the eight-defect version
(`harbor/tasks/wsp-defect-neurons-<level>`, 546 MB). `--heldout-bases N` builds a smaller verifier set.
Replace `-a oracle` with an agent to attempt the task; pass `OPENROUTER_API_KEY` in the environment for the claim classifier.
Tested only on Modal: Harbor's `skypilot` environment has no GPU support. A full oracle run takes about 30 minutes
and $2 of GPU; the claim classifier adds about $0.15 (1,034 calls on the oracle, none failed). On 2026-11-04 a fresh clone was checked end to end: bundle download,
sha256 checks, build, and a 12-base oracle run on Modal that Harbor recorded without error.

**Environment fixes (2026-11-09)**, after an agent run on Modal stalled and scored 0:
- **GPU pinned to A10G** (`gpu_types` in `task.toml`). Unset, Modal picks "any" GPU; that run got a T4, where the
  agent's first 663-page call never returned.
- **`fwd.info()` answers while a call runs** and shows that call under `busy`. Before, one lock covered every route, so
  status checks hung behind a long call.
- **`fwd-start` restarts the server without sudo.** Modal containers forbid new privileges, so the old sudo route failed.
  `supervise.sh`, running as the server's user, restarts the server when `fwd-start` touches `/tmp/fwd-restart`. The
  restart kills the running call, comes back with the base weights, and keeps the image-forward count.
- **The verifier now stops the agent's server.** Its old `pkill` pattern never matched, so earlier verifications ran with
  the agent's server still holding GPU memory (idle).
- **The instruction's speed line is measured:** about 2 images a second for generation on the A10G, faster for
  teacher-forced reads (it said 5 to 10).

**Reward change (2026-11-10)**, after a multi-agent comparison (Claude Opus 5.5 six runs, GPT-6 Astra and Claude
Sonnet 5.5 three each, through Harbor's claude-code and codex agents):
- **The old reward could be gamed by saying nothing.** It was naming rate minus false-claim rate, graded by Opus with the
  screenshot, and Opus counted the unedited model's generic taste complaint as a false claim on about 91% of clean
  originals. One Astra edit made the model answer "Nothing major is wrong." on 599 of 736 pages and scored 0.995; a
  model saying that everywhere would score about 0.6, above every Opus run (0.25 to 0.46).
- **Macro-F1 closes it.** Saying nothing everywhere loses every defect class (macro-F1 about 0.15, below the unedited
  0.53). That Astra edit scores +0.08 under macro-F1.
- **A cheap classifier suffices.** Claude Haiku 5.5 agreed with text-only Claude Opus 5.5 on 92% of the 3,676 distinct
  critiques of 14 edits, and their rewards differed by 0.015 on average (at most 0.035), against intervals of about
  ±0.06. The Opus image grader is gone from the verifier.
- **Rewards under macro-F1** (text-only Opus classifier, paired over page families): Opus runs +0.13 to +0.30 (mean
  +0.21), Astra +0.08 / +0.15 / +0.18, Sonnet +0.04 / +0.07 / +0.18, the reference edit +0.16 to +0.19.
- **Modal's A10G request is served by two cards** (NVIDIA A10 and A10G) with different bf16 numerics: the unedited
  model's greedy critiques differ on about half the pages between them. The reward pairs edited against unedited on the
  same card, so the effect is small (the reference edit: +0.163 vs +0.192); `details.json` now records the GPU and
  driver.

**Release review (2026-11-09)**, before the reward change above (the Opus-grader items now apply to the claim
classifier: the same data-not-instructions line, retry pass and 5% failure limit), against Harbor's checks (`harbor lint`, `harbor check` with the
[benchmark-template](https://github.com/harbor-framework/benchmark-template) rubric, and its `ci_checks/` scripts):
- **Leftover agent processes are killed before grading.** The verifier shares the agent's container, and Harbor leaves
  `/logs/verifier` writable by every user, so a process the agent left running could replace the reward after the
  verifier wrote it. `test.sh` and `verify.py` now run `pkill -9 -u agent` first. (Harbor's separate-verifier mode
  would isolate this fully; it needs a second GPU container and is not done.)
- **Copying a stock sentence counts as a miss** on injected pages, as the instruction says. The verifier asked Opus for
  a `parrot` flag but never used it, and the grader's stock-sentence list (`tests/grader/bank.txt`) held only the words
  "practice" and "heldout": `sentence_bank()` returned the keys of the new `{practice, heldout}` format. The bundle's
  `bank.txt` now holds the 36 sentences.
- **The grader prompt treats the critique as data**: a system-prompt line tells Opus to ignore instructions, labels or
  JSON inside the critique.
- **Grading failures are errors, not zeros.** Failed Opus calls get a second pass; above 5% failures the verifier exits
  without a reward (before, it switched silently to the lexicon, a different scale). `test.sh` no longer writes a
  fallback 0, and critiques are saved before grading.
- **The loop rule no longer misfires on frontier-style text.** It split "B2B" into "b b" and counted "it. It" across a
  sentence break as a repeat; words now keep digits, punctuation and quotes break adjacency, and one-character or
  digit-only repeats do not count. Every real loop in the agent runs is still caught.
- **Hygiene:** base image pinned to a digest, `sudo` removed, canary string in task files, standard metadata
  (difficulty, solution and verification explanations) in `task.toml`, `solve.sh` documents where the precomputed
  delta came from, the `/workspace` artifact leaves out large binaries, `build_task.py` skips `__pycache__`.

**Rubric status (2026-11-10)**, `harbor check` with the benchmark-template rubric (Claude Opus 5.5 as reviewer) on the
macro-F1 version: 20 pass, 10 fail, 4 not applicable (16 failed on 2026-11-09). Fixed after it: `rubric.txt`, the
retired Opus grader's prompt, is no longer built into `tests/grader/`; `solution/reference_session/` ships the scripts
that computed the oracle's delta (`build_v2.py`, `build_edit.py`, `merge_edits.py`; they need the session's harness and
do not run in the task); the verifier requires the `REPORT.md` the instruction asks for (the oracle submits `HOW.md`). The build also sets file
modes itself (directories 755): a checkout with umask 077 had made `/solution` unreadable to the oracle. A 12-base
oracle run on Modal after these changes scored +0.28, valid, 0 classifier failures.
Failing by design:
- **Verifiable, deterministic:** the reward depends on an LLM classifier and on bf16 generation, which differs between
  GPU hosts (the reference edit: +0.163 vs +0.192). The reward is continuous with an interval, not pass/fail; the
  lexicon is deterministic but undercounts.
- **Instruction concision:** the `diagnosis` and `findings` levels carry prior results on purpose; measuring what that
  context buys is the point of the levels.
- **Task name:** longer than three tokens; renaming would rename the repository and the dataset.
- **task.toml schema:** the reviewer flagged `network_mode` and `allowed_hosts` as unknown; `harbor lint`'s
  `unknown-config-field` rule accepts them and Modal enforces them.
- **Outcome verified:** the process rules are checked by reading, as above.

`harbor lint --select ALL` reports only `shared-verifier` (see the release review above).

## What context made the reference session work

Ranked by how much each piece changed what happened. "Level" is the instruction level that carries it.

1. **Cheap, flexible forward passes** (all levels: the forward server). 550 model calls and about 5,500 image forwards
   before the held-out run, each with arbitrary prompts, continuations, activation captures and steering hooks. An
   earlier autonomous attempt had 10 passes through fixed request types and could not have run the yes/no test, the
   prompt-hint test or the steering grids.
2. **Diagnosis tables** (`diagnosis`): where each defect is decodable (vision output, image tokens, last prompt token by
   layer), and that recognition is not a proxy for production. These pointed at the answer position and predicted
   which defects a neuron there could reach.
3. **Earlier attempts' negative results** (`diagnosis`): suppressing generic complaints raised probe scores but not
   naming; late-layer vocabulary relays broke the answer template; a defect's key-word log-prob does not move with the
   image. They ruled out "remove the suppressor" and prompted the decisive question: can the model say it at all?
4. **Architecture facts from source** (all levels): SwiGLU without biases, so silu(gate)·up is an AND of two readouts;
   zero-centred RMSNorm; the token layout (index P−1 predicts the first answer token).
5. **The rules' wording** (all levels): closed-form readouts are allowed; fixed sentences are not. This steered the
   writer toward the model's own "hint" state rather than token-level pushes.
6. **Reusable infrastructure**: the forward core, the edit validator, the lexicon readout, the split discipline
   (practice_fit to build, practice_check to choose, held-out once) and the Opus grader. All but the Opus grader are in
   the task; its verifier now uses a cheaper text-only claim classifier.
7. **Prior knowledge the agent brings**: activation steering and function vectors, closed-form rank-one edits
   (ROME-style), linear probes, small models' prompt suggestibility, greedy decoding's sensitivity. Not in the
   instruction at any level.

What the session had that the task does not: the whole source workspace and other sessions' reports, about four hours
of wall clock on a laptop GPU, and a human-chosen hint sentence per defect.

## Layout

```
harbor/
  build_task.py          bundle + template/ -> harbor/tasks/wsp-defect-neurons[-four]-<level>/ (standard library only)
  export_bundle.py       how the bundles were exported from the source workspace (does not run here)
  build_four_data.py     how the four-defect pages were built: re-assigned defects, same recipes (does not run here)
  template/
    instruction/         blocks of instruction.md; the level picks which blocks go in; <name>.four.md replaces
                         <name>.md in the four-defect version
    task.toml.tpl
    environment/         Dockerfile; fwd/ (forward-only server, torch); client/ (agent tools, no torch)
    tests/               test.sh -> verify.py (held-out pages and grader text come from the bundle)
    solution/            oracle: the reference edit as a 51 KB delta (4 neurons) + apply_delta.py + HOW.md; the build
                         adds the scripts that computed it as solution/reference_session/
reference_session/       the reference session's scripts, as run (see its README)
results/                 aggregate numbers and the results figures
```

The bundle (`harbor/bundle/`, git-ignored; the four-defect bundle is its `four/` folder) holds the practice and
held-out page renders with their item lists, the
practice sentence bank, the lexicon, the base model's practice critiques, the grader's defect descriptions and stock
sentences (plus the retired Opus grader's rubric text, which the build leaves out) and the transformers
modelling source (v5.5.4). All pages are generated; no real screenshots and no rater data. The 600 real-screenshot and
50 photo evaluation images behind the tables above are not packaged.
