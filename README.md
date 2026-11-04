# wsp-defect-neurons

Can a frontier model edit a small model's weights by hand, with no gradients, and give it a capability it lacked? In
one session on 2026-11-03, Claude (Opus 5.5) edited Qwen3.5-0.8B so that its one-sentence critique of a web page
screenshot names injected defects such as a blocking popup. The edit is 4 repurposed MLP neurons (12,286 changed
weights), each computed in closed form from forward-pass activations. This repository packages that problem as a
[Harbor](https://github.com/laude-institute/harbor) task, so any agent can attempt it under the same rules, and keeps
the reference session's code and aggregate results.

Code and aggregate results only. The page renders the task needs are in the private HF dataset
`Taste-AI/wsp-defect-neurons-data` (see [Running the task](#running-the-task)).

![Unedited vs edited critique of a held-out page with an injected popup](results/figures/01_before_after_popup.png)

## Results

The claim is modest: the edit raises popup naming on held-out pages, including real screenshots, and leaves false
claims on clean real pages flat. It is not a robust defect classifier. Two of the four neurons do not transfer.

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
nearest-neighbour accuracy over the 8 defect classes is 83% on layer-8 image tokens, 79% on the vision-tower output and
57% on raw pixels (chance 12.5%; `results/embedding_stats.json`). The model also answers yes/no questions about each
defect correctly; it never raises the question itself. The edit wires that perception to the start of the answer.

**Harbor oracle.** The reference edit, run through the packaged task on Modal with lexicon grading on all 995 held-out
images, scores reward 0.049 (95% CI −0.006 to +0.105): popup naming 52% → 88%, false alarms on clean originals
9.7% → 11.1% (`results/harbor_oracle_modal_reward.json`). An agent's edit has to beat 0.05.

### Caveats

- **Clashing-colours neuron reads answer text.** Its gate fires on the model's own colour words, so it amplifies
  wording more than it detects the defect.
- **Unstyled neuron fails to transfer.** Its practice gain (0 → 16% naming) drops to 0 of 9 on held-out pages.
- **Blank-region neuron fires on photographs.** The lexicon counts blank-region claims on photos rising from 11 to 28
  of 50.
- **Rating prompt collapses.** On a 1–10 rating prompt the edited model answers "5" on 199 of 200 pages (Spearman 0.10
  with the base model), while internal probe readouts are unchanged (Spearman 1.0). The edit targets the critique
  prompt only.
- **Practice numbers are in-sample.** The detectors were fit on practice pages; quote held-out numbers only.
- **Lexicon grading undercounts.** It misses plain blank-region phrasings, so the Opus grader is the primary readout;
  the lexicon results are in `results/final_eval_lexicon.json` and `results/lexicon_compare.json`.

Figures from the results thread are in `results/figures/`.

## The task

The agent gets Qwen3.5-0.8B's weights as numpy arrays, 648 practice pages with injected defects, and an HTTP forward
pass tool. It must submit a weight edit. The verifier runs the base and edited models on 995 hidden held-out pages
(226 bases from page families never in practice; HTML- and pixel-injected defects, originals, benign edits).

**No-backprop rule.** The agent runs as user `agent` with numpy, scipy and scikit-learn and no torch; the agent phase
has no network, so torch cannot be installed. The model runs only in the forward server (`/opt/fwd`, user `fwd`):
autograd is off, every backward entry point raises, every call is logged, and the budget is 30,000 image forwards.
Closed-form readouts on activations are allowed; writing a fixed sentence into the weights is not.

**Scoring.** Score per arm = naming rate on injected pages − false-claim rate on clean originals; reward =
max(0, edited − base). `reward.json` holds what Harbor records: the reward, its bootstrap interval over bases, per-arm naming and false-claim rates, and the naming change per defect; `details.json` holds the full breakdown and `critiques.jsonl` every critique. The lexicon grader always runs. The Opus
grader (via OpenRouter, with the image) runs when `OPENROUTER_API_KEY` reaches the verifier, and costs about $20 to $35
per verification. The verifier checks the base weights' sha256, validates the edit with the same rules as the server,
and rejects edits that change more than 200,000 weights (a merged LoRA changes millions).

**Context levels.** `minimal` gives the task, model, tools, rules, data and submission format. `diagnosis` (default)
adds what was known before the reference session: where each defect is decodable, and what earlier attempts tried.
`findings` adds the reference session's own findings. Running one agent at all three levels measures how much each
layer of context buys.

## Running the task

```bash
uv sync
uv run hf download Taste-AI/wsp-defect-neurons-data --repo-type dataset --local-dir harbor/bundle
python harbor/build_task.py --level diagnosis          # -> harbor/tasks/wsp-defect-neurons-diagnosis (546 MB)
uv tool run --from 'harbor[modal]' harbor run -y -p harbor/tasks/wsp-defect-neurons-diagnosis -a oracle -e modal
```

`build_task.py` checks every bundle file's sha256 before building. `--heldout-bases N` builds a smaller verifier set.
Replace `-a oracle` with an agent to attempt the task; pass `OPENROUTER_API_KEY` in the environment for Opus grading.
Tested only on Modal: Harbor's `skypilot` environment has no GPU support. The full oracle run took 28 minutes (16 of
them in the verifier) and about $2 of GPU. On 2026-11-04 a fresh clone was checked end to end: bundle download,
sha256 checks, build, and a 12-base oracle run on Modal that Harbor recorded without error.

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
   (practice_fit to build, practice_check to choose, held-out once) and the Opus grader. All are in the task.
7. **Prior knowledge the agent brings**: activation steering and function vectors, closed-form rank-one edits
   (ROME-style), linear probes, small models' prompt suggestibility, greedy decoding's sensitivity. Not in the
   instruction at any level.

What the session had that the task does not: the whole source workspace and other sessions' reports, about four hours
of wall clock on a laptop GPU, and a human-chosen hint sentence per defect.

## Layout

```
harbor/
  build_task.py          bundle + template/ -> harbor/tasks/wsp-defect-neurons-<level>/ (standard library only)
  export_bundle.py       how the bundle was exported from the source workspace (does not run here)
  template/
    instruction/         blocks of instruction.md; the level picks which blocks go in
    task.toml.tpl
    environment/         Dockerfile; fwd/ (forward-only server, torch); client/ (agent tools, no torch)
    tests/               test.sh -> verify.py (held-out pages and grader text come from the bundle)
    solution/            oracle: the reference edit as a 51 KB delta (4 neurons) + apply_delta.py
reference_session/       the reference session's scripts, as run (see its README)
results/                 aggregate numbers and the results figures
```

The bundle (`harbor/bundle/`, git-ignored) holds the practice and held-out page renders with their item lists, the
practice sentence bank, the lexicon, the base model's practice critiques, the grader's rubric text and the transformers
modelling source (v5.5.4). All pages are generated; no real screenshots and no rater data. The 600 real-screenshot and
50 photo evaluation images behind the tables above are not packaged.
