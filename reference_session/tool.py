"""Local forward-only tool for hand-computed weight edits (Claude session as the editor, 2026-11-03).

The rule for this line of work: forward passes on a GPU are fine, backprop is the only cheating. This module
enforces it: autograd is switched off globally and every backward entry point raises. Edits are numpy arrays
validated by harness/kernel_src/rules.py and applied by copying into the live tensors; `reset()` restores the base.

Every model call is appended to results/runs/<RUN>/calls.jsonl (kind, n_images, edit name, seconds).
Practice data: practice_fit rows only during development (practice_check for selection, held-out once at the end).
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch

# ---------------------------------------------------------------- no-backprop guard
torch.set_grad_enabled(False)


def _make_forbidden(what):
    def _forbidden(*a, **k):
        raise RuntimeError(f"{what} is forbidden in this experiment (no backprop)")
    return _forbidden


import torch._dynamo  # noqa: E402,F401  (import before patching so its rule map sees the real functions)

torch.Tensor.backward = _make_forbidden("Tensor.backward")
torch.autograd.backward = _make_forbidden("autograd.backward")
torch.autograd.grad = _make_forbidden("autograd.grad")

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[2]
sys.path.insert(0, str(EXP / "service"))
sys.path.insert(0, str(ROOT))
from forward_core import EOS, IM_END, IMAGE_TOKEN, PAD, ForwardCore  # noqa: E402
from experiments.steerable_judge.wsp_defects_v1.harness.kernel_src import rules  # noqa: E402

DATA = EXP / "data"
IMAGES = DATA / "images"
MANIFEST = DATA / "manifest.jsonl"
RUN = os.environ.get("WSP_RUN", "claude_local_02")
RUNDIR = EXP / "results" / "runs" / RUN
RUNDIR.mkdir(parents=True, exist_ok=True)
SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*"))[0]


def log(rec: dict):
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}
    with open(RUNDIR / "calls.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def manifest(splits=("practice_fit",)) -> list[dict]:
    out = []
    for l in open(MANIFEST):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("split") not in splits:
            continue
        if (r.get("params") or {}).get("applied", True) is False:
            continue
        out.append(r)
    return out


class Tool:
    def __init__(self, dtype=torch.bfloat16, device=None):
        t0 = time.time()
        self.core = ForwardCore(SNAP, device=device, dtype=dtype, data_dir=str(DATA))
        self.m = self.core.model
        self.lm = self.core.lm
        self.tok = self.core.tok
        self.dev = self.core.device
        self.layers = self.core.layers
        self.edit_name = "base"
        self.base: dict[str, torch.Tensor] = {}
        self.params = dict(self.m.named_parameters())
        print(f"loaded on {self.dev} in {time.time()-t0:.1f}s")

    # ------------------------------------------------------------ edits
    def W(self, name) -> np.ndarray:
        """Current (possibly edited) tensor as float32 numpy."""
        return self.params[name].detach().float().cpu().numpy()

    def W0(self, name) -> np.ndarray:
        """Original tensor."""
        if name in self.base:
            return self.base[name].float().cpu().numpy()
        return self.W(name)

    def apply(self, edit_name: str, tensors: dict[str, np.ndarray], max_rel_change=1.0):
        self.reset(quiet=True)
        stats = {}
        for name, arr in tensors.items():
            orig = self.W0(name)
            ok, why, st = rules.validate_edit(name, arr, orig, max_rel_change=max_rel_change)
            if not ok:
                raise ValueError(f"{name}: {why}")
            stats[name] = st
        for name, arr in tensors.items():
            p = self.params[name]
            self.base[name] = p.detach().clone()
            p.data.copy_(torch.as_tensor(arr, dtype=p.dtype, device=p.device))
        self.edit_name = edit_name
        log({"event": "apply", "edit": edit_name, "tensors": list(tensors), "stats": stats})
        return stats

    def reset(self, quiet=False):
        for name, t in self.base.items():
            self.params[name].data.copy_(t)
        self.base = {}
        self.edit_name = "base"
        if not quiet:
            log({"event": "reset"})

    # ------------------------------------------------------------ calls
    def generate(self, ids: list[str], max_new_tokens=96, batch_size=8, prompt=None) -> list[str]:
        t0 = time.time()
        out = self.core.generate(list(ids), max_new_tokens=max_new_tokens, batch_size=batch_size, prompt=prompt)
        texts = [t[0] for t in out["texts"]]
        log({"event": "generate", "edit": self.edit_name, "n_images": len(ids), "seconds": round(time.time() - t0, 1)})
        return texts

    def forced(self, ids: list[str], conts: list[str] | None, layers=(), mlp_layers=(), keep_image_mean=True,
               batch_images=4, prompt=None, attn_out_layers=(), logits=True, mlpx_layers=(), img_sample=0,
               steer=None):
        """Teacher-forced forward of prefix + continuation (one per image; "" = prefix only).
        Returns per image a dict: P (prefix len), cont ids, resid {L: (T+1, H)} at positions P-1..P-1+T
        (P-1 = last prompt token, then each continuation position), mlp {L: (T+1, 3584)}, img_mean {L: (H,)},
        logp (T+1, V) log-softmax at those positions (top only kept by caller), attn_o {L: (T+1, H)} (o_proj input)."""
        t0 = time.time()
        core = self.core
        pils, _ = core.load_images(list(ids))
        txt = core.prompt_text(prompt, think=False)
        conts = conts if conts is not None else [""] * len(ids)
        results = []
        for s in range(0, len(pils), batch_images):
            packs = core._encode(pils[s:s + batch_images], txt)
            cands = [[self.tok(c, add_special_tokens=False)["input_ids"] if c else []] for c in conts[s:s + batch_images]]
            batch = core._build(packs, cands)
            n = batch["input_ids"].shape[0]
            store = defaultdict(dict)
            img_mask = batch["image_mask"]
            handles = []

            def mk_res(k):
                def hook(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    store["resid"][k] = h
                return hook

            def mk_mlp(k):
                def hook(mod, args):
                    store["mlp"][k] = args[0]
                return hook

            def mk_attn(k):
                def hook(mod, args):
                    store["attn_o"][k] = args[0]
                return hook

            def mk_mlpx(k):
                def hook(mod, args):
                    store["mlpx"][k] = args[0]
                return hook

            for k in layers:
                handles.append(self.layers[k].register_forward_hook(mk_res(k)))
            for k in mlp_layers:
                handles.append(self.layers[k].mlp.down_proj.register_forward_pre_hook(mk_mlp(k)))
            for k in mlpx_layers:
                handles.append(self.layers[k].mlp.register_forward_pre_hook(mk_mlpx(k)))
            if steer is not None:
                handles += steer.attach(self, batch)
            for k in attn_out_layers:
                blk = self.layers[k]
                mod = blk.self_attn.o_proj if hasattr(blk, "self_attn") and blk.self_attn is not None else blk.linear_attn.out_proj
                handles.append(mod.register_forward_pre_hook(mk_attn(k)))
            try:
                out = self.lm(inputs_embeds=batch["inputs_embeds"], attention_mask=batch["attention_mask"],
                              position_ids=batch["position_ids"], use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            hid = out.last_hidden_state
            for b in range(n):
                P, C = batch["prefix_len"][b], batch["cand_len"][b]
                sl = slice(P - 1, P + C)
                r = {"id": ids[s + b], "P": P, "cont_ids": batch["input_ids"][b, P:P + C].tolist()}
                r["resid"] = {k: v[b, sl].float().cpu().numpy() for k, v in store["resid"].items()}
                r["mlp"] = {k: v[b, sl].float().cpu().numpy() for k, v in store["mlp"].items()}
                r["attn_o"] = {k: v[b, sl].float().cpu().numpy() for k, v in store["attn_o"].items()}
                r["mlpx"] = {k: v[b, sl].float().cpu().numpy() for k, v in store["mlpx"].items()}
                if img_sample:
                    pos = torch.nonzero(img_mask[b]).squeeze(1)
                    g = torch.Generator().manual_seed(0)
                    pick = pos[torch.randperm(len(pos), generator=g)[:img_sample].to(pos.device)]
                    tpos = torch.arange(P - 41, P - 1, 5, device=pos.device)  # 8 prompt-text tokens before the answer
                    r["img_resid"] = {k: v[b, pick].float().cpu().numpy() for k, v in store["resid"].items()}
                    r["txt_resid"] = {k: v[b, tpos].float().cpu().numpy() for k, v in store["resid"].items()}
                    r["img_mlpx"] = {k: v[b, pick].float().cpu().numpy() for k, v in store["mlpx"].items()}
                    r["txt_mlpx"] = {k: v[b, tpos].float().cpu().numpy() for k, v in store["mlpx"].items()}
                if keep_image_mean:
                    m = img_mask[b].unsqueeze(-1).to(torch.float32)
                    r["img_mean"] = {k: ((v[b].float() * m).sum(0) / m.sum()).cpu().numpy()
                                     for k, v in store["resid"].items()}
                if logits:
                    r["logp"] = torch.log_softmax(self.m.lm_head(hid[b, sl]).float(), -1).cpu()
                r["final"] = hid[b, sl].float().cpu().numpy()
                results.append(r)
        log({"event": "forced", "edit": self.edit_name, "n_images": len(ids), "layers": list(layers),
             "mlp_layers": list(mlp_layers), "seconds": round(time.time() - t0, 1)})
        return results


class Steer:
    """Forward-time activation addition (analysis only, never part of a submitted edit): adds alpha * vec to the
    residual stream output of `layer` at the answer positions (the last prompt token and every generated / teacher-
    forced continuation token). Used to test a candidate WRITE direction with an oracle gate before it is baked
    into weights."""

    def __init__(self, layer: int, vec: np.ndarray, alpha: float = 1.0, prefill_last_only: bool = True, first_k=None):
        self.layer, self.vec, self.alpha = layer, np.asarray(vec, dtype=np.float32), float(alpha)
        self.first_k = first_k   # generation only: steer just the first k answer positions (P-1 is position 0)

    def attach(self, tool, batch=None):
        v = torch.as_tensor(self.vec * self.alpha, device=tool.dev, dtype=tool.core.dtype)
        if batch is not None:   # teacher-forced, right padded: positions P-1 .. P-1+C per row
            n, L = batch["input_ids"].shape
            mask = torch.zeros(n, L, 1, device=tool.dev, dtype=tool.core.dtype)
            for b in range(n):
                P, C = batch["prefix_len"][b], batch["cand_len"][b]
                mask[b, P - 1:P + C] = 1

            def hook(mod, args, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h + mask * v
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        else:                   # generation, left padded: prefill -> last position only; decode steps -> every row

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
        return [tool.layers[self.layer].register_forward_hook(hook)]


def generate_steered(tool: "Tool", ids, steers: list, **kw):
    handles = []
    for s in steers:
        handles += s.attach(tool, None)
    try:
        return tool.generate(ids, **kw)
    finally:
        for h in handles:
            h.remove()
