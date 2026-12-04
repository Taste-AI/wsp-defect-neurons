# Reference session code

The scripts Claude (Opus 5.5) wrote and ran on 2026-11-03 to diagnose the model and build the reference edit, kept as
run. They expect the source experiment's layout (its `data/`, `harness/`, `grade/` and `results/` directories), so they
do not run from this repository as-is; read them as the record of what was done. The task in `../harbor/` re-packages
the parts an agent needs. Every model call in the session went through `tool.py`, which switches autograd off and
makes every backward entry point raise.

## Order of work

| step | scripts | question |
|---|---|---|
| 1 | `diag_query.py` | Can the model name each defect when asked a yes/no question? (yes for 7 of 8: AUC 0.79 to 1.00) |
| 2 | `diag_acts.py`, `analyze_acts.py` | Where can each defect be read at the answer positions? |
| 3 | `diag_hint.py`, `diag_hint2.py`, `diag_query_hint.py` | If the prompt states the defect, does the model say it, and which residual change carries that? (hint vectors) |
| 4 | `diag_steer.py` | Does adding the hint vector at the answer start make the model name the defect, and at what strength? |
| 5 | `capture_mlpx.py`, `pos_gate_check.py`, `up_gate_check.py`, `concept_neurons.py` | What can one MLP neuron read and write at the answer start? |
| 6 | `build_edit.py`, `build_v2.py`, `merge_edits.py` | Build the closed-form AND neurons and merge them into one edit |
| 7 | `gen.py`, `compare.py` | Paired base-vs-edited critiques on practice pages |
| 8 | `heldout.py`, `eval_heldout.py` | Held-out evaluation, once per frozen edit |
| 9 | `make_figures.py`, `make_figures_opus.py`, `make_embedding_figure.py`, `make_gallery_and_weights.py`, `make_gallery_four.py` (added 2026-11-10) | Figures in `../results/figures/` |

## The reference edit (final_v1)

```bash
python build_v2.py layer=16 K=12 defects=popup,blank_region,clashing_colors alpha=1.5 thetas=clashing_colors:0.6 vec_pos=5 out=f_L16
python build_v2.py layer=20 K=12 defects=unstyled alpha=2.0 vecs=unstyled:unstyled__c vec_pos=5 out=f_L20
python merge_edits.py final_v1 f_L16 f_L20
```

Each repurposed neuron (the least-used one in its layer) computes `silu(gate·x) * (up·x) * down`:

- **gate**: a ridge readout of the defect on the post-norm MLP input, minus θ times a direction that is constant at
  answer positions (the bias SwiGLU lacks);
- **up**: a ridge readout of "answer token index ≤ 12", so the neuron writes only at the start of the answer;
- **down**: α times the hint vector (the residual change when the prompt states the defect), scaled so the neuron's
  output at full firing equals α times the hint vector.

Neurons: layer 16 #706 (blank region), #3368 (clashing colours), #3528 (popup); layer 20 #1352 (unstyled). The delta is
`../harbor/template/solution/final_v1_delta.npz`.

## The craft reference edit (f20, 2026-12-03)

`edit_build08.py` builds the reference edit of the craft version of the task. It is the same construction on the craft
pages: the readouts and the simulation are the functions of `build_v2.py` and `build_edit.py`, imported.

```bash
python edit_build08.py build out=f20 layer=20 first=1 dense=48      # defaults: K=12 alpha=1.5 beta=8 theta=0.5 vec_pos=5 lam=0.01
```

Neurons: layer 20 #1352 (flat hierarchy), #457 (low contrast), #222 (no whitespace), #2634 (broken alignment).
Clashing colours has no neuron: the unedited model names it already. The delta is
`../harbor/template/craft/solution/craft_f20_delta.npz`; `../harbor/template/craft/solution/HOW.md` gives the
construction and its held-out score.
