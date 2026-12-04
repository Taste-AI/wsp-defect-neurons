## Your tools

You work in a Linux shell as the user `agent`, in `/workspace`, with Python 3.12, numpy, scipy, scikit-learn, pandas, safetensors and pillow. There is no torch and no network. `PYTHONPATH` already includes `/task/tools`.

**1. The forward-pass server** (the only way to run the model). It runs on the GPU under another user and serves one call at a time. `fwd.info()` answers even while a call runs and shows that call under `busy`. If the server stops answering, or a call runs far longer than you expect, run `fwd-start`: it kills the running call and restarts the server with the base weights (re-apply your edit; the budget carries over). Client: `/task/tools/fwd.py` (read its docstring).

| call | what it does |
|---|---|
| `fwd.generate(images, prompt=None, max_new_tokens=96, steer=())` | greedy critiques with the evaluation protocol (or your own prompt text in place of the critique prompt) |
| `fwd.forced(images, continuations, resid=[...], mlp_in=[...], mlp_act=[...], attn_out=[...], image_sample=0, prompt_sample=0, topk=0, steer=())` | one teacher-forced pass over prompt + your continuation text; returns numpy arrays over the answer span (index 0 = last prompt token, then one row per continuation token): residual stream after a layer (`resid`), the MLP input after its norm (`mlp_in`, what a neuron's gate and up rows read), the 3,584 neuron activations (`mlp_act`), the attention-output-projection input (`attn_out`), the same at sampled image tokens and prompt-text tokens, the image-token mean of the residual, and the top-k next-token log-probs |
| `fwd.score(images, candidates)` | summed log-prob of each candidate sentence as the whole answer |
| `fwd.tokenize(texts=[...], ids=[...])` | token ids and pieces; decode id lists |
| `fwd.apply_edit(path)` / `fwd.reset()` | load your edit into the server (validated exactly as the verifier will) / restore the base weights |
| `steer=[{"layer": L, "vector": v, "alpha": a, "first_k": k}]` | analysis only: add `a * v` to the residual stream after layer L at the answer positions (all of them, or the first k) during that call |

Images are practice ids from `/task/data/practice/items.jsonl`, or your own PNG bytes via `fwd.png(bytes)`. Budget: 30,000 image-forwards in total (one image in one call = one). Generation runs at about 2 images a second on the task's A10G GPU (all 240 practice pages take about 2 minutes); a teacher-forced read is faster.

**2. The weights as numpy:** `from weights import W, NAMES, save_edit, tokenizer` (`/task/tools/weights.py`). `W.tensor(name)` returns a float32 array; `NAMES` lists every tensor; `/task/model/` has `config.json` and `tokenizer.json`.

**3. The edit rules as code:** `/task/tools/rules.py` (`validate_edit`), the same checks the server and the verifier run.
