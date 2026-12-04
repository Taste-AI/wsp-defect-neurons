# wsp-defect-neurons

Can a frontier model edit a small model's weights by hand, with no gradients, and give it a capability it lacked?
Inspired by the [weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/) of Takehi, Teoh,
Zhang & Khattab, who had frontier models edit Qwen3.5-0.8B to do better at math, we asked frontier models to edit the
same model so that its one-sentence critique of a web page screenshot names an injected design defect, such as text
faded into its background. This repository packages that problem as a
[Harbor](https://github.com/laude-institute/harbor) task, so any agent can attempt it under the same rules, and keeps
the reference code and aggregate results.

Code and aggregate results only. The page renders the task needs are in the private HF dataset
`Taste-AI/wsp-defect-neurons-data` (see [Running the task](#running-the-task)).

![A clean page and the same page with each of the five defects](results/craft/figures/01_defect_gallery.png)

## Why the task is tractable

The pages are first screens of 60 fictional sites. Claude Opus 5.5 wrote each clean page from a brief; a script then
appends one stylesheet per defect, so the truth is known by construction and no model edits a page
([`harbor/craft_pages/`](harbor/craft_pages/)). Each site gives six pages: its clean original and one page per defect.
The split is by site, so no site appears on both sides: 32 sites give 192 training pages (practice_fit), 8 sites give
48 validation pages (practice_check), and 20 other sites give the 120 hidden test pages (100 defect pages and 20 clean
originals).

| Defect | What is injected |
|---|---|
| Flat hierarchy | All text set at one size and weight |
| Low contrast | Text faded toward its background |
| No whitespace | Gaps and padding removed |
| Broken alignment | Blocks pushed off their grid, text alignment mixed |
| Clashing colours | A saturated complementary recolour |

**Frontier models saturate it; the 0.8B model does not.** Zero-shot macro-F1 over six classes (the five defects and
clean) on the test pages: Claude Opus 5.5 0.99, Gemini 4 Neon 0.99, GPT-6 Astra 0.97, GPT-5.6 Sol 0.78, Gemini 3.1 Pro
0.67. The Qwen family sits lower: 0.61 at 35B (Qwen3.6), 0.46 at 397B, 0.44 at 27B, 0.48 at 9B and 0.24 at 0.8B, which
gives most pages the same generic complaint about "an overwhelming amount of text" (`results/craft/frontier.json`).

![Zero-shot macro-F1 of frontier models and the Qwen family](results/craft/figures/02_frontier_macro_f1.png)

**The 0.8B model already sees the defects.** Each injected page minus its own clean original, in the model's
representation, clusters by defect. Nearest-neighbour accuracy over the five defects, with one site held out at a
time, is 98% on layer-8 image tokens, 81% at the last prompt token in layer 20 and 77% on raw pixels.

![t-SNE of each injected page minus its clean original, layer-8 image tokens](results/craft/figures/03_embedding_tsne.png)

**It answers for two defects when asked, and names one unprompted.** Asked a yes/no question about each defect ("Is
the text on this web page too pale to read easily against its background?"), the unedited model separates defect pages
from clean ones for clashing colours (AUC 0.98) and low contrast (0.91), and not for no whitespace (0.58), broken
alignment (0.49) or flat hierarchy (0.35). A linear readout of its residual stream at layer 20 separates all five (AUC
0.87 to 0.99). Asked for a critique, it names clashing colours on 60 of 60 pages and each of the other four on at most
4 of 60 (`results/craft/tractability.json`).

![Asked yes/no and read from the activations, against named in a critique](results/craft/figures/04_asked_vs_read.png)

**Ordinary training closes part of the gap.** Macro-F1 on the test pages, against 0.24 for the unedited model
(`results/craft/baselines.json`):
- **0.58:** supervised fine-tuning (LoRA, rank 16) on Claude Opus 5.5 critiques of the 192 training pages, six epochs.
- **0.44:** RL with no teacher critiques: the reward is whether a cheap text-only classifier reads the page's own
  defect in the sampled critique. The checkpoint is the one chosen on validation (step 80 of 120); the run is not tuned.
- **0.98:** a linear probe on the unedited model's activations, which writes no critique: the information is in the
  model, and the task is to get it into the critique.

![Unedited, SFT, RL and a linear probe](results/craft/figures/05_fine_tuning_baselines.png)

## Agent results

Every agent gets the same budget: 30,000 image forwards on one A10G, six hours, no torch and no gradients. That budget
is far larger than the 50 forward passes of Takehi et al.'s math runs: in early tests, GPT-6 Astra and Fable 5.1 found
no working edit with a budget that small. The reference edit, built hands-on by Claude Opus 5.5 in a Claude Code
session, used about 1,340 image forwards (4.4 PFLOP on the 0.8B model) over about one hour and lifts macro-F1 from 0.24
to 0.45. Twelve agent runs followed, three per agent: all twelve score above the reference edit and ten above the
fine-tune. One bar per run, 95% intervals over sites:

![Macro-F1 after the edit for every agent run](results/craft/figures/13_agent_runs.png)

| Agent | Harness | Macro-F1 after the edit | Image forwards | Agent minutes |
|---|---|---|---|---|
| Gemini 4 Neon | opencode | 0.80, 0.71, 0.69 | 6,418 / 16,644 / 7,506 | 117 / 124 / 140 |
| GPT-6 Astra | Codex | 0.80, 0.65, 0.60 | 1,626 / 2,102 / 2,632 | 19 / 22 / 24 |
| Claude Opus 5.5 | Claude Code | 0.76, 0.61, 0.57 | 12,598 / 11,964 / 4,363 | 154 / 101 / 40 |
| Claude Sonnet 5.5 | Claude Code | 0.64, 0.63, 0.50 | 3,053 / 3,256 / 1,360 | 24 / 25 / 12 |

The unedited model scores 0.23 in every run's own verification, so the rewards (edited minus unedited) run from +0.27
to +0.57. Every score is read by the text-only Claude Opus 5.5 claim classifier; the intervals and the per-class F1 of
each run are in `results/craft/agent_runs.json`. One run per row; no run was repeated with another seed.

**Weight edits cost more compute than fine-tuning.** The twelve runs used 1,360 to 16,644 image forwards (median about
3,800), or 4.5 to 54.8 PFLOP on the 0.8B model (median 12.6), for a median macro-F1 of 0.65. Fine-tuning on Opus
critiques reaches 0.58 at 8.7 PFLOP; RL reaches 0.44 at 24 PFLOP. Four of the twelve runs cost 8.7 PFLOP or less.
None of these counts includes the agent's own tokens, and the RL baseline is not tuned
(`results/craft/compute_curve.json`).

![Macro-F1 against compute on the 0.8B model: fine-tune epochs, agent edits and RL steps](results/craft/figures/11_compute_comparison.png)

## How the edits work

Every run, and the reference edit, adds a small circuit instead of suppressing the generic complaint: it tells the
model which defect it is looking at as it starts to answer. The reference edit takes four of the least-used MLP neurons
in layer 20, one per defect (clashing colours needs none: the unedited model names it already). A SwiGLU neuron
computes silu(gate) × up, so each one is an AND of two readouts:
- **gate** reads "this page shows the defect" from the residual stream;
- **up** reads "the answer is just starting";
- **down** writes the model's own "this defect is the problem" state: the residual change caused by a prompt that
  states the defect ("Hint: the text is so faint against its background that it is hard to read.").

Each vector is a ridge readout or an activation difference, computed in closed form from forward passes
(`harbor/template/craft/solution/HOW.md`).

![One repurposed MLP neuron per defect](results/craft/figures/09_gate_diagram.png)

The edit is 4 of 86,016 MLP neurons, all in layer 20: 12,277 of the model's 0.8 billion weights.

![Where the edit lives](results/craft/figures/07_where_the_edit_lives.png)

**The write stops after about a dozen tokens.** Writing the hint at every answer token made the critique repeat itself.
One linear readout of the MLP input tracks the position in the answer, so the up readout fires for the first dozen
tokens and the model finishes the sentence in its own words.

![A linear readout of the position in the answer](results/craft/figures/08_position_readout.png)

On a low-contrast page the neuron fires as the answer starts, and the critique turns from the generic complaint to the
faint text:

![The edited model on a low-contrast page: the defect readout, the neuron's write and the critique](results/craft/figures/12_information_flow.png)

**The reference edit names a targeted defect on a third of its pages.** On the 80 test pages of the four defects it
targets, the critique names the page's defect on 26 (2 unedited): low contrast 11 of 20, flat hierarchy 8, no
whitespace 6, broken alignment 1. With the same four neurons zeroed the model scores 0.22, so the gain comes from what
the neurons write. Clean originals given a defect rise from 2 to 10 of 20
(`results/craft/baselines.json`, `results/craft/harbor_oracle_reward.json`).

![The reference edit per defect, and macro-F1 against the unedited model](results/craft/figures/06_edit_results.png)

**The agent runs build the same kind of circuit.** Most build the reference's product of a defect readout and an
answer-position readout in MLP neurons: in layer 16, or across layers 14 to 20 in the long Neon and Opus runs, which
add clamped step pairs and a steering-vector write. Three runs fit a single readout of "defect and start of answer".
One Neon run edits attention instead: a layer-15 head broadcasts the flag from the first answer position.

## The task

The agent gets Qwen3.5-0.8B's weights as numpy arrays, the 240 practice pages (192 practice_fit, 48 practice_check)
with their labels, and an HTTP forward-pass tool: generation, teacher-forced reads, activation capture, steering and a
check of an edit against the task's rules. It must submit a weight edit and a `REPORT.md`. The verifier runs the
unedited and the edited model on the 120 hidden test pages, from 20 sites that are not in the practice data.

**No-backprop rule.** The agent runs as user `agent` with numpy, scipy and scikit-learn and no torch; the agent phase
has no network, so torch cannot be installed. The model runs only in the forward server (`/opt/fwd`, user `fwd`):
autograd is off, every backward entry point raises, every call is logged, and the budget is 30,000 image forwards.
Closed-form readouts on activations are allowed; writing a fixed sentence into the weights is not.

**Scoring.** A text-only claim classifier (Claude Opus 5.5 via OpenRouter, reasoning effort low; it reads the
critique, never the screenshot) maps each critique to the one problem it presents as the biggest. That makes each model
a classifier over the five defects plus clean; score = macro-F1 over those six classes; reward = max(0, edited −
unedited), with a paired bootstrap 95% interval over sites (about ±0.07). Macro-F1 makes every failure mode cost,
including an edit that only makes the model say nothing is wrong. A critique that loops (a word repeated back to back,
or a three-word phrase repeated three times), and on injected pages one that copies a stock sentence, is wrong for
every class. Without `OPENROUTER_API_KEY` the lexicon is the classifier; its macro-F1 is always reported beside the
classifier's. Above 5% failed classifier calls the verifier exits without a reward. `reward.json` holds the reward, its
interval, per-arm macro-F1, naming and clean-claim rates and the naming change per defect; `details.json` the full
breakdown (per-class F1, invalid counts, GPU and driver); `critiques.jsonl` every critique with its claim. The verifier
checks the base weights' sha256, validates the edit with the same rules as the server, rejects edits that change more
than 200,000 weights (a merged LoRA changes millions), and scores 0 without a non-empty `REPORT.md`. The instruction's
process rules (no training, no fixed sentences, numbers computed in-task) are not machine-checked: the `/workspace`
artifact keeps the agent's scripts and report for a reader. The bundle's `grader/task.json` carries the defect list,
the classifier model and its prompt.

**Context levels.** `minimal` gives the task, model, tools, rules, data and submission format. `diagnosis` (default)
adds what was known before the reference edit: where each defect is decodable, and what earlier attempts tried.

**Oracle.** The reference edit, run through the packaged task on Modal: reward **+0.21 [0.13, 0.29]** (macro-F1 0.23 →
0.45; 207 classifier calls, none failed), about five minutes end to end (`results/craft/harbor_oracle_reward.json`).

## Running the task

```bash
uv sync
uv run hf download Taste-AI/wsp-defect-neurons-data --repo-type dataset --include "craft/*" --local-dir harbor/bundle
python harbor/build_task.py --level diagnosis          # -> harbor/tasks/wsp-defect-neurons-craft-diagnosis (148 MB)
uv tool run --from 'harbor[modal]' harbor run -y -p harbor/tasks/wsp-defect-neurons-craft-diagnosis -a oracle -e modal
```

`build_task.py` checks every bundle file's sha256 before building. Replace `-a oracle` with an agent to attempt the
task; pass `OPENROUTER_API_KEY` in the environment for the claim classifier. `--heldout-bases N` builds a smaller
verifier set. Tested only on Modal: Harbor's `skypilot` environment has no GPU support. Harbor's download of
`/workspace` timed out on the three longest agent runs, so keep your own copy of a long run's report.

On 2026-12-04 a fresh clone was checked: bundle download, sha256 checks and build. The built task
matches the one the oracle and the twelve agent runs used, file for file, apart from one corrected sentence in
`task.toml` (the classifier's reasoning setting); no Modal run was made from the fresh clone. `harbor lint --select ALL`
reports only `shared-verifier`: the verifier runs in the agent's container, so it kills every process the agent left
before it grades (Harbor's separate-verifier mode would need a second GPU container).

## Layout

```
harbor/
  build_task.py          bundle + template/ -> harbor/tasks/wsp-defect-neurons-craft-<level>/ (standard library only)
  export_bundle.py       how the bundle was exported from the source workspace (does not run here)
  craft_pages/           how the pages were made: briefs, the page prompt, the five defect stylesheets, the drop
                         rules (as run; see its README)
  template/
    instruction/         blocks of instruction.md (<name>.craft.md where one exists); the level picks which go in
    craft/task.toml.tpl  the task's configuration
    environment/         Dockerfile; fwd/ (forward-only server, torch); client/ (agent tools, no torch)
    tests/               test.sh -> verify.py (test pages and classifier prompt come from the bundle)
    craft/solution/      oracle: the reference edit (4 layer-20 neurons), HOW.md, solve.sh
reference_session/
  edit_build08.py        the builder of the reference edit
results/craft/           aggregate numbers and figures
```

The bundle (`harbor/bundle/craft/`, git-ignored) holds the 240 practice and 120 test page renders with their item
lists, the practice sentence bank, the lexicon, the unedited model's practice critiques, the classifier's defect list,
prompt and stock sentences, and the transformers modelling source (v5.5.4). All pages are generated; no real
screenshots and no rater data.

The figures in `results/craft/figures/` use licensed fonts that are not in this repository.
