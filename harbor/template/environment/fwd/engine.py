"""Forward-only engine for Qwen3.5-0.8B (runs as the `fwd` user; the agent never imports torch).

No backprop: autograd is switched off for the whole process and every backward entry point raises. Edits are full
replacement tensors (float32 safetensors) validated by rules.validate_edit plus a changed-scalar budget, applied by
copying into the live parameters; reset() restores the base weights.

Positions (per image): P = prefix length; the prefix ends with the empty think block and '\\n\\n', so index P-1 is
the last prompt token (its logits predict the first answer token). A teacher-forced continuation occupies P..P+C-1.
"Answer span" = P-1 .. P+C-1 (C+1 positions; index 0 of the span is the last prompt token).
"""
from __future__ import annotations

import base64
import io
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

torch.set_grad_enabled(False)


def _forbid(what):
    def f(*a, **k):
        raise RuntimeError(f"{what} is forbidden in this task (no backprop)")
    return f


import torch._dynamo  # noqa: E402,F401
torch.Tensor.backward = _forbid("Tensor.backward")
torch.autograd.backward = _forbid("autograd.backward")
torch.autograd.grad = _forbid("autograd.grad")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from forward_core import ForwardCore  # noqa: E402
import rules  # noqa: E402  (copy of client/rules.py)

MODEL_DIR = os.environ.get("FWD_MODEL_DIR", "/opt/fwd/model")
DATA_DIR = os.environ.get("FWD_DATA_DIR", "/task/data/practice")   # images/<id>.png
MAX_CHANGED = int(os.environ.get("EDIT_MAX_CHANGED_SCALARS", "200000"))


def decode_images(images, data_dir=DATA_DIR):
    """images: list of practice ids (str) or {"png_b64": ...} -> list of PNG bytes."""
    out = []
    for im in images:
        if isinstance(im, dict) and "png_b64" in im:
            out.append(base64.b64decode(im["png_b64"]))
        else:
            p = Path(data_dir) / "images" / f"{im}.png"
            if not p.exists():
                raise FileNotFoundError(f"unknown image id {im!r} (practice ids only, or send png_b64)")
            out.append(p.read_bytes())
    return out


class Steer:
    """Forward-time addition of alpha * vec to the residual output of `layer` at answer positions.
    Analysis tool only: it is not part of any submitted edit."""

    def __init__(self, layer, vector, alpha=1.0, first_k=None):
        self.layer, self.vec, self.alpha = int(layer), np.asarray(vector, np.float32), float(alpha)
        self.first_k = None if first_k is None else int(first_k)

    def attach(self, eng, batch=None):
        v = torch.as_tensor(self.vec * self.alpha, device=eng.dev, dtype=eng.core.dtype)
        if batch is not None:
            n, L = batch["input_ids"].shape
            mask = torch.zeros(n, L, 1, device=eng.dev, dtype=eng.core.dtype)
            for b in range(n):
                P, C = batch["prefix_len"][b], batch["cand_len"][b]
                hi = P + C if self.first_k is None else min(P + C, P - 1 + self.first_k)
                mask[b, P - 1:hi] = 1

            def hook(mod, args, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h + mask * v
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        else:
            state = {"step": 0}
            k = self.first_k

            def hook(mod, args, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] > 1:
                    state["step"] = 0
                if k is not None and state["step"] >= k:
                    state["step"] += 1
                    return out
                state["step"] += 1
                h = h.clone()
                h[:, -1] += v
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return [eng.layers[self.layer].register_forward_hook(hook)]


class Engine:
    def __init__(self, model_dir=MODEL_DIR, device=None, dtype=torch.bfloat16, data_dir=DATA_DIR):
        self.core = ForwardCore(model_dir, device=device, dtype=dtype, data_dir=None)
        self.m, self.lm, self.tok = self.core.model, self.core.lm, self.core.tok
        self.dev, self.layers = self.core.device, self.core.layers
        self.params = dict(self.m.named_parameters())
        self.base: dict[str, torch.Tensor] = {}
        self.edit_name = "base"
        self.data_dir = data_dir
        self.image_forwards = 0
        self.budget = int(os.environ.get("FWD_IMAGE_BUDGET", "30000"))

    # ---------------------------------------------------------------- bookkeeping
    def charge(self, n):
        if self.image_forwards + n > self.budget:
            raise RuntimeError(f"image-forward budget exhausted ({self.image_forwards}/{self.budget})")
        self.image_forwards += n

    def info(self):
        cfg = self.m.config.text_config
        return {"edit": self.edit_name, "image_forwards_used": self.image_forwards, "image_forward_budget": self.budget,
                "device": str(self.dev), "n_layers": cfg.num_hidden_layers, "hidden": cfg.hidden_size,
                "mlp_width": cfg.intermediate_size, "layer_types": list(cfg.layer_types),
                "prompt": self.core.prompt_facts, "max_changed_scalars": MAX_CHANGED}

    # ---------------------------------------------------------------- edits
    def apply(self, name, tensors: dict[str, np.ndarray]):
        self.reset()
        stats, changed = {}, 0
        for k, arr in tensors.items():
            if k not in self.params:
                raise ValueError(f"unknown tensor {k}")
            orig = self.params[k].detach().float().cpu().numpy()
            ok, why, st = rules.validate_edit(k, arr, orig, max_rel_change=1.0)
            if not ok:
                raise ValueError(f"{k}: {why}")
            new_bf = torch.as_tensor(arr, dtype=self.params[k].dtype).float().numpy()
            changed += int((new_bf != orig).sum())
            stats[k] = st
        if changed > MAX_CHANGED:
            raise ValueError(f"edit changes {changed} scalars; the budget is {MAX_CHANGED}")
        for k, arr in tensors.items():
            p = self.params[k]
            self.base[k] = p.detach().clone()
            p.data.copy_(torch.as_tensor(arr, dtype=p.dtype, device=p.device))
        self.edit_name = name
        return {"edit": name, "changed_scalars": changed, "tensors": stats}

    def reset(self):
        for k, t in self.base.items():
            self.params[k].data.copy_(t)
        self.base = {}
        self.edit_name = "base"
        return {"edit": "base"}

    # ---------------------------------------------------------------- generate
    def generate(self, images, prompt=None, max_new_tokens=96, steer=(), batch_size=8):
        pngs = decode_images(images, self.data_dir)
        self.charge(len(pngs))
        handles = []
        for s in steer:
            handles += Steer(**s).attach(self, None)
        try:
            out = self.core.generate(pngs, prompt=prompt, max_new_tokens=int(max_new_tokens), batch_size=int(batch_size))
        finally:
            for h in handles:
                h.remove()
        return {"texts": [t[0] for t in out["texts"]], "n_tokens": [n[0] for n in out["n_tokens"]], "edit": self.edit_name}

    # ---------------------------------------------------------------- teacher-forced reads
    def forced(self, images, continuations=None, prompt=None, resid=(), mlp_act=(), mlp_in=(), attn_out=(),
               image_sample=0, prompt_sample=0, topk=0, steer=(), batch_images=4, seed=0):
        """Arrays (float16 unless noted), N = images, T = max answer span (C+1), padded with NaN:
          resid_L{k}   (N, T, H)    residual stream after decoder layer k
          mlp_in_L{k}  (N, T, H)    MLP input after post_attention_layernorm (what a neuron's gate/up rows read)
          mlp_act_L{k} (N, T, 3584) down_proj input (each neuron's activation silu(gate)*up)
          attn_out_L{k}(N, T, D)    input of the attention output projection (o_proj or the linear-attn out_proj)
          img_<name>_L{k} (N, S, .) the same at S sampled image-token positions; txt_<name>_L{k} at prompt-text positions
          img_mean_resid_L{k} (N, H) residual mean over all image tokens
          n_pos (N,) int, cont_ids (N, T-1) int (-1 pad), topk_ids / topk_logp (N, T, K) at each span position"""
        core = self.core
        pngs = decode_images(images, self.data_dir)
        self.charge(len(pngs))
        from PIL import Image
        pils = [Image.open(io.BytesIO(b)).convert("RGB") for b in pngs]
        txt = core.prompt_text(prompt, think=False)
        conts = list(continuations) if continuations else [""] * len(pils)
        caps = {"resid": [int(x) for x in resid], "mlp_act": [int(x) for x in mlp_act],
                "mlp_in": [int(x) for x in mlp_in], "attn_out": [int(x) for x in attn_out]}
        rows = []
        for s in range(0, len(pils), int(batch_images)):
            packs = core._encode(pils[s:s + int(batch_images)], txt)
            cands = [[self.tok(c, add_special_tokens=False)["input_ids"] if c else []] for c in conts[s:s + int(batch_images)]]
            batch = core._build(packs, cands)
            store = defaultdict(dict)
            handles = []

            def fwd_hook(kind, k):
                def h(mod, args, out):
                    store[kind][k] = out[0] if isinstance(out, tuple) else out
                return h

            def pre_hook(kind, k):
                def h(mod, args):
                    store[kind][k] = args[0]
                return h

            for k in caps["resid"]:
                handles.append(self.layers[k].register_forward_hook(fwd_hook("resid", k)))
            for k in caps["mlp_act"]:
                handles.append(self.layers[k].mlp.down_proj.register_forward_pre_hook(pre_hook("mlp_act", k)))
            for k in caps["mlp_in"]:
                handles.append(self.layers[k].mlp.register_forward_pre_hook(pre_hook("mlp_in", k)))
            for k in caps["attn_out"]:
                blk = self.layers[k]
                mod = blk.self_attn.o_proj if getattr(blk, "self_attn", None) is not None else blk.linear_attn.out_proj
                handles.append(mod.register_forward_pre_hook(pre_hook("attn_out", k)))
            for st in steer:
                handles += Steer(**st).attach(self, batch)
            try:
                out = self.lm(inputs_embeds=batch["inputs_embeds"], attention_mask=batch["attention_mask"],
                              position_ids=batch["position_ids"], use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            hid = out.last_hidden_state
            img_mask = batch["image_mask"]
            g = torch.Generator().manual_seed(int(seed))
            for b in range(batch["input_ids"].shape[0]):
                P, C = batch["prefix_len"][b], batch["cand_len"][b]
                sl = slice(P - 1, P + C)
                r = {"n": C + 1, "cont": batch["input_ids"][b, P:P + C].tolist()}
                for kind, d in store.items():
                    for k, v in d.items():
                        r[f"{kind}_L{k}"] = v[b, sl].float().cpu().numpy()
                        if image_sample:
                            pos = torch.nonzero(img_mask[b]).squeeze(1)
                            pick = pos[torch.randperm(len(pos), generator=g)[:int(image_sample)].to(pos.device)]
                            r[f"img_{kind}_L{k}"] = v[b, pick].float().cpu().numpy()
                        if prompt_sample:
                            tpos = torch.arange(P - 41, P - 1, 5, device=v.device)
                            r[f"txt_{kind}_L{k}"] = v[b, tpos].float().cpu().numpy()
                for k in caps["resid"]:
                    m = img_mask[b].unsqueeze(-1).float()
                    r[f"img_mean_resid_L{k}"] = ((store["resid"][k][b].float() * m).sum(0) / m.sum()).cpu().numpy()
                if topk:
                    lp = torch.log_softmax(self.m.lm_head(hid[b, sl]).float(), -1)
                    v_, i_ = lp.topk(int(topk), -1)
                    r["topk_logp"], r["topk_ids"] = v_.cpu().numpy(), i_.cpu().numpy()
                rows.append(r)
        N, T = len(rows), max(r["n"] for r in rows)
        arrays = {"n_pos": np.array([r["n"] for r in rows], np.int64)}
        cont = np.full((N, max(T - 1, 1)), -1, np.int64)
        for i, r in enumerate(rows):
            cont[i, :len(r["cont"])] = r["cont"]
        arrays["cont_ids"] = cont
        keys = [k for k in rows[0] if k not in ("n", "cont")]
        for key in keys:
            first = rows[0][key]
            if key.startswith(("img_", "txt_")) or key.startswith("img_mean"):
                arrays[key] = np.stack([r[key] for r in rows]).astype(np.float16 if "logp" not in key else np.float32)
                continue
            shape = (N, T) + first.shape[1:]
            arr = np.full(shape, np.nan if key != "topk_ids" else -1, dtype=np.float32 if key != "topk_ids" else np.int64)
            for i, r in enumerate(rows):
                arr[i, :r["n"]] = r[key]
            arrays[key] = arr.astype(np.float16) if key not in ("topk_ids", "topk_logp") else arr
        return arrays

    # ---------------------------------------------------------------- tokenizer
    def tokenize(self, texts=(), ids=()):
        return {"ids": [self.tok(t, add_special_tokens=False)["input_ids"] for t in texts],
                "pieces": [self.tok.convert_ids_to_tokens(self.tok(t, add_special_tokens=False)["input_ids"]) for t in texts],
                "decoded": [self.tok.decode(list(x)) for x in ids]}

    # ---------------------------------------------------------------- candidate scoring
    def score(self, images, candidates, prompt=None):
        pngs = decode_images(images, self.data_dir)
        self.charge(len(pngs))
        res = self.core.score_candidates(pngs, prompt=prompt, candidates=list(candidates))
        return {"scores": res["scores"], "token_logprobs": res.get("token_logprobs"), "n_tokens": res["n_tokens"]}
