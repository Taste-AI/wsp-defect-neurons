"""Qwen3.5-0.8B forward core for wsp_defects_v1, component B. Pure torch + transformers, no Modal imports, so the
same code runs inside the Modal container (CUDA) and locally (MPS/CPU) for tests.

Token layout (verified on transformers 5.5.4 with the checkpoint's chat template, snapshot 2fc0636):

    <|im_start|>user\n<|vision_start|><|image_pad|>*N<|vision_end|>{prompt}<|im_end|>\n
    <|im_start|>assistant\n<think>\n\n</think>\n\n{candidate tokens}

With `think=False` the template itself appends the empty think block: ids 248068 '<think>', 271 '\n\n',
248069 '</think>', 271 '\n\n'. A candidate sentence is appended straight after the last '\n\n' and tokenised as
plain text (no leading space; its token ids equal the ids of the sentence tokenised alone, checked). Its score is
the sum over its tokens of log p(token_t | prefix, candidate_<t); the logits at prefix position P-1 (the last
'\n\n') predict the first candidate token. No end-of-turn token is included in the score. For a 1440x900 PNG the
prefix is 1,317 tokens, 1,260 of them image tokens (grid 1x56x90 patches, merged 2x2 to 28x45).

Positions used by `activations`:
    last_prompt_token  index P-1, the last prefix token ('\n\n'), whose residual stream produces the first output token
    image_mean         mean over the 1,260 image-token positions
    readout            index P, the position holding the FIRST token of the teacher-forced canonical sentence
                       (the residual stream there predicts the second sentence token); needs `canonical`
Residual stream at layer k = output of decoder layer k (0-based, before the final norm); k = -1 is the embedding
output (input to layer 0). MLP inputs are the inputs of layers[k].mlp.down_proj (the gated activation, 3,584-d).
"""
from __future__ import annotations

import hashlib
import io
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CRITIQUE_PROMPT = (
    "Look at this web page screenshot. In one or two sentences, describe the biggest visible problem with the page, "
    "the way a design lead would say it at a glance. If nothing major is wrong, say so."
)
IM_START, IM_END, EOS, PAD = 248045, 248046, 248044, 248044
IMAGE_TOKEN, THINK, THINK_END = 248056, 248068, 248069
WHERE = ("last_prompt_token", "image_mean", "readout")
# One pass = one generation batch of up to 144 images (48 bases x 3 variants), or one teacher-forced read of up to
# 1,008 image x candidate pairs (48 x 3 x 7, protocol section 5) or 144 images. C may override through `rules`.
PASS_RULES = {"generate_images_per_pass": 144, "score_pairs_per_pass": 1008, "read_images_per_pass": 144}
PROTECTED = ("lm_head.weight", "model.language_model.embed_tokens.weight", "model.language_model.norm.weight")
MAX_ATTN_IMAGES = 2
BASE_EDIT_NAME = "base"                      # the live edit name when no edit is applied
EDIT_MISMATCH_PREFIX = "expect_edit mismatch"  # every guard error starts with this (a plain ValueError, pickles anywhere)


def image_key(item) -> str:
    """Stable id for an image argument: the volume id as given, or 'bytes:<sha256 prefix>' for raw PNG bytes."""
    if isinstance(item, str):
        return item
    return "bytes:" + hashlib.sha256(item).hexdigest()[:16]


def npz_bytes(arrays: dict) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


class ForwardCore:
    def __init__(self, model_dir: str, device: str | None = None, dtype=torch.bfloat16, data_dir: str | None = None,
                 reload_data=None, attn_implementation: str = "sdpa"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

        t0 = time.time()
        self.model_dir = str(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype = dtype
        self.data_dir = Path(data_dir) if data_dir else None
        self.reload_data = reload_data
        self.fast_path = bool(mq.is_fast_path_available)
        self.proc = AutoProcessor.from_pretrained(self.model_dir)
        self.tok = self.proc.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_dir, dtype=dtype, attn_implementation=attn_implementation).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.attn_implementation = attn_implementation
        cfg = self.model.config
        self.lm = self.model.model.language_model
        self.layers = self.lm.layers
        self.n_layers = len(self.layers)
        self.full_attention_layers = [i for i, t in enumerate(cfg.text_config.layer_types) if t == "full_attention"]
        self.base: dict[str, torch.Tensor] = {}
        self.edit = {"name": None, "hash": None, "tensors": [], "applied_at": None}
        self.counters = {"calls": {}, "images": 0, "passes": 0, "errors": 0}
        self.started_at = time.time()
        self.load_seconds = round(time.time() - t0, 1)
        self.prompt_facts = self._prompt_facts()

    # ------------------------------------------------------------------ prompt and images
    def prompt_text(self, prompt: str | None = None, think: bool = False) -> str:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt or CRITIQUE_PROMPT}]}]
        return self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=bool(think))

    def _prompt_facts(self) -> dict:
        txt = self.prompt_text()
        enc = self.proc(text=[txt], images=[Image.new("RGB", (1440, 900), (255, 255, 255))], return_tensors="pt")
        ids = enc["input_ids"][0].tolist()
        return {"default_prompt": CRITIQUE_PROMPT, "template_text": txt,
                "prefix_tokens_1440x900": len(ids), "image_tokens_1440x900": int(sum(i == IMAGE_TOKEN for i in ids)),
                "grid_thw_1440x900": enc["image_grid_thw"][0].tolist(), "head_ids": ids[:4], "tail_ids": ids[-12:],
                "tail_tokens": [self.tok.decode([i]) for i in ids[-12:]],
                "think_block_ids": [THINK, 271, THINK_END, 271], "im_end_id": IM_END, "eos_id": EOS, "pad_id": PAD}

    def load_images(self, images: list) -> tuple[list[Image.Image], list[str]]:
        pils, keys, missing = [], [], []
        for item in images:
            keys.append(image_key(item))
            if isinstance(item, (bytes, bytearray)):
                pils.append(Image.open(io.BytesIO(bytes(item))).convert("RGB"))
                continue
            if self.data_dir is None:
                raise FileNotFoundError(f"no data volume mounted; image ids need one (got {item!r})")
            p = self.data_dir / "images" / f"{item}.png"
            if not p.exists() and self.reload_data is not None:
                self.reload_data()
            if not p.exists():
                missing.append(item)
                pils.append(None)
                continue
            pils.append(Image.open(p).convert("RGB"))
        if missing:
            raise FileNotFoundError(f"{len(missing)} image id(s) not on the data volume: {missing[:10]}")
        return pils, keys

    # ------------------------------------------------------------------ encoding helpers
    @torch.inference_mode()
    def _encode(self, pils: list[Image.Image], txt: str) -> list[dict]:
        """Per image: prefix ids, mm token types, grid, and the vision-merger output (run once, batched over images)."""
        packs, pv, grids = [], [], []
        for im in pils:
            enc = self.proc(text=[txt], images=[im], return_tensors="pt")
            packs.append({"ids": enc["input_ids"][0], "mm": enc["mm_token_type_ids"][0], "grid": enc["image_grid_thw"]})
            pv.append(enc["pixel_values"])
            grids.append(enc["image_grid_thw"])
        pixel_values = torch.cat(pv).to(self.device, self.dtype)
        grid = torch.cat(grids).to(self.device)
        out = self.model.model.visual(pixel_values, grid_thw=grid)
        sizes = (grid.prod(-1) // self.model.model.visual.spatial_merge_size ** 2).tolist()
        for pack, emb in zip(packs, torch.split(out.pooler_output, sizes)):
            pack["embeds"] = emb
        return packs

    def _build(self, packs: list[dict], cands: list[list[list[int]]]) -> dict:
        """Right-padded sequences prefix_i + cand_ij with image embeddings scattered in and M-RoPE positions."""
        seqs, mms, pref, clen, order = [], [], [], [], []
        for i, pack in enumerate(packs):
            for c in cands[i]:
                seqs.append(torch.cat([pack["ids"], torch.tensor(c, dtype=torch.long)]))
                mms.append(torch.cat([pack["mm"], torch.zeros(len(c), dtype=pack["mm"].dtype)]))
                pref.append(len(pack["ids"]))
                clen.append(len(c))
                order.append(i)
        n, L = len(seqs), max(len(s) for s in seqs)
        input_ids = torch.full((n, L), PAD, dtype=torch.long)
        mm = torch.zeros((n, L), dtype=mms[0].dtype)
        mask = torch.zeros((n, L), dtype=torch.long)
        for s, (ids, m) in enumerate(zip(seqs, mms)):
            input_ids[s, :len(ids)] = ids
            mm[s, :len(ids)] = m
            mask[s, :len(ids)] = 1
        input_ids, mm, mask = input_ids.to(self.device), mm.to(self.device), mask.to(self.device)
        grid = torch.cat([packs[i]["grid"] for i in order]).to(self.device)
        emb = self.lm.embed_tokens(input_ids)
        img_mask = input_ids == IMAGE_TOKEN
        emb = emb.masked_scatter(img_mask.unsqueeze(-1).expand_as(emb),
                                 torch.cat([packs[i]["embeds"] for i in order]).to(emb.dtype))
        pos, _ = self.model.model.get_rope_index(input_ids, mm_token_type_ids=mm, image_grid_thw=grid, attention_mask=mask)
        return {"input_ids": input_ids, "inputs_embeds": emb, "attention_mask": mask, "position_ids": pos,
                "prefix_len": pref, "cand_len": clen, "image_index": order, "image_mask": img_mask}

    # ------------------------------------------------------------------ generate
    @torch.inference_mode()
    def generate(self, images: list, prompt: str | None = None, n: int = 1, max_new_tokens: int = 96, greedy: bool = True,
                 think: bool = False, sampling: dict | None = None, batch_size: int = 24) -> dict:
        t0 = time.time()
        pils, keys = self.load_images(images)
        txt = self.prompt_text(prompt, think)
        sampling = dict(sampling or {})
        seed = sampling.pop("seed", None)
        if greedy:
            n = 1
        if seed is not None:
            torch.manual_seed(int(seed))
        self.tok.padding_side = "left"
        texts, n_tokens, finished = [], [], []
        for start in range(0, len(pils), batch_size):
            chunk = pils[start:start + batch_size]
            enc = self.proc(text=[txt] * len(chunk), images=chunk, return_tensors="pt", padding=True).to(self.device)
            gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=not greedy, num_return_sequences=n,
                              eos_token_id=[IM_END, EOS], pad_token_id=PAD, use_cache=True)
            if not greedy:
                gen_kwargs.update({k: v for k, v in sampling.items() if k in ("temperature", "top_p", "top_k", "min_p")})
            out = self.model.generate(**enc, **gen_kwargs)
            new = out[:, enc["input_ids"].shape[1]:].cpu()
            for b in range(len(chunk)):
                rows_txt, rows_n, rows_f = [], [], []
                for r in range(n):
                    row = new[b * n + r].tolist()
                    stop = next((j for j, t in enumerate(row) if t in (IM_END, EOS)), None)
                    kept = row if stop is None else row[:stop]
                    rows_txt.append(self.tok.decode(kept, skip_special_tokens=False).strip())
                    rows_n.append(len(kept))
                    rows_f.append(stop is not None)
                texts.append(rows_txt)
                n_tokens.append(rows_n)
                finished.append(rows_f)
        self._count("generate", len(pils), self.pass_cost({"method": "generate", "n_images": len(pils), "n": n}))
        return {"ids": keys, "texts": texts, "n_tokens": n_tokens, "finished": finished, "n": n, "greedy": greedy,
                "think": think, "max_new_tokens": max_new_tokens, "edit": self.edit["name"],
                "seconds": round(time.time() - t0, 2)}

    # ------------------------------------------------------------------ score candidates
    @torch.inference_mode()
    def score_candidates(self, images: list, prompt: str | None = None, candidates: list[str] | None = None,
                         batch_images: int = 12, per_token: bool = True, method: str = "cached") -> dict:
        """Summed log-prob of each candidate as the whole first assistant sentence after the empty think block.

        method='cached' (default): each image's prefix runs once with a KV / recurrent-state cache, the cache is
        replicated per candidate and the candidates are teacher-forced one token per step (the same code path
        generation uses). method='full': every image x candidate sequence runs as one full forward (cross-check)."""
        t0 = time.time()
        if not candidates:
            raise ValueError("candidates must be a non-empty list of sentences")
        if method not in ("cached", "full"):
            raise ValueError("method must be 'cached' or 'full'")
        pils, keys = self.load_images(images)
        txt = self.prompt_text(prompt, think=False)
        cand_ids = [self.tok(c, add_special_tokens=False)["input_ids"] for c in candidates]
        if any(len(c) == 0 for c in cand_ids):
            raise ValueError("every candidate must tokenise to at least one token")
        n_c = len(candidates)
        scores = np.zeros((len(pils), n_c), dtype=np.float32)
        first = np.zeros_like(scores)
        tokens_lp: list[list[list[float]]] = [[None] * n_c for _ in pils]
        for start in range(0, len(pils), batch_images):
            packs = self._encode(pils[start:start + batch_images], txt)
            # the cached path needs equal prefix lengths within a sub-batch: group by prefix length
            groups: dict[int, list[int]] = {}
            for i, pack in enumerate(packs):
                groups.setdefault(len(pack["ids"]), []).append(i)
            for members in groups.values():
                sub = [packs[i] for i in members]
                tok_lp = self._score_full(sub, cand_ids) if method == "full" else self._score_cached(sub, cand_ids)
                for a, i in enumerate(members):
                    for j in range(n_c):
                        row = tok_lp[a * n_c + j, :len(cand_ids[j])]
                        scores[start + i, j] = float(row.sum())
                        first[start + i, j] = float(row[0])
                        tokens_lp[start + i][j] = [round(float(x), 4) for x in row.tolist()]
        self._count("score_candidates", len(pils), self.pass_cost(
            {"method": "score_candidates", "n_images": len(pils), "n_candidates": n_c}))
        res = {"ids": keys, "candidates": candidates, "n_tokens": [len(c) for c in cand_ids],
               "scores": scores.tolist(), "first_token_logprob": first.tolist(), "edit": self.edit["name"],
               "method": method, "seconds": round(time.time() - t0, 2)}
        if per_token:
            res["token_logprobs"] = tokens_lp
        return res

    def _score_full(self, packs: list[dict], cand_ids: list[list[int]]) -> np.ndarray:
        """(B*n_c, Cmax) per-token log-probs (nan beyond each candidate's length), one full forward per sequence."""
        n_c, Cmax = len(cand_ids), max(len(c) for c in cand_ids)
        batch = self._build(packs, [cand_ids] * len(packs))
        out = self.lm(inputs_embeds=batch["inputs_embeds"], attention_mask=batch["attention_mask"],
                      position_ids=batch["position_ids"], use_cache=False)
        hidden = out.last_hidden_state
        tok_lp = np.full((hidden.shape[0], Cmax), np.nan, dtype=np.float32)
        for s in range(hidden.shape[0]):
            P, C = batch["prefix_len"][s], batch["cand_len"][s]
            lp = torch.log_softmax(self.model.lm_head(hidden[s, P - 1:P - 1 + C]).float(), dim=-1)
            tgt = batch["input_ids"][s, P:P + C]
            tok_lp[s, :C] = lp.gather(1, tgt[:, None]).squeeze(1).cpu().numpy()
        return tok_lp

    def _score_cached(self, packs: list[dict], cand_ids: list[list[int]]) -> np.ndarray:
        """Same output as _score_full. Prefix forward once per image into a DynamicCache (chunked linear-attention
        path, as in generation's prefill), cache replicated n_c times along the batch, then one single-token step per
        candidate position (recurrent path). Requires equal prefix lengths in `packs`."""
        from transformers import DynamicCache
        from transformers.cache_utils import LinearAttentionCacheLayerMixin

        B, n_c, Cmax = len(packs), len(cand_ids), max(len(c) for c in cand_ids)
        P = len(packs[0]["ids"])
        assert all(len(p["ids"]) == P for p in packs), "equal prefix lengths required"
        longest = max(cand_ids, key=len)
        full = self._build(packs, [[longest]] * B)  # positions of candidate slots depend only on the layout
        N = B * n_c
        cache = DynamicCache(config=self.lm.config)
        out = self.lm(inputs_embeds=full["inputs_embeds"][:, :P], position_ids=full["position_ids"][:, :, :P],
                      attention_mask=torch.ones(B, P, dtype=torch.long, device=self.device),
                      past_key_values=cache, use_cache=True)
        h_last = out.last_hidden_state[:, -1]
        for layer in cache.layers:  # LinearAttentionLayer has no batch_repeat_interleave in transformers 5.5.4
            if isinstance(layer, LinearAttentionCacheLayerMixin):
                if layer.is_conv_states_initialized:
                    layer.conv_states = layer.conv_states.repeat_interleave(n_c, 0)
                    layer.max_batch_size = layer.conv_states.shape[0]
                if layer.is_recurrent_states_initialized:
                    layer.recurrent_states = layer.recurrent_states.repeat_interleave(n_c, 0)
            else:
                layer.batch_repeat_interleave(n_c)
        cand_tok = torch.full((n_c, Cmax), PAD, dtype=torch.long)
        for j, c in enumerate(cand_ids):
            cand_tok[j, :len(c)] = torch.tensor(c)
        cand_tok_all = cand_tok.repeat(B, 1).to(self.device)              # row i*n_c + j -> candidate j
        cand_emb_all = self.lm.embed_tokens(cand_tok_all)                 # (N, Cmax, H)
        pos_c = full["position_ids"][:, :, P:P + Cmax].repeat_interleave(n_c, dim=1)  # (3, N, Cmax)
        tok_lp = torch.full((N, Cmax), float("nan"), device=self.device)
        lp0 = torch.log_softmax(self.model.lm_head(h_last).float(), dim=-1)   # (B, V): first candidate token
        tok_lp[:, 0] = lp0.repeat_interleave(n_c, 0).gather(1, cand_tok_all[:, :1]).squeeze(1)
        for t in range(Cmax - 1):
            step = self.lm(inputs_embeds=cand_emb_all[:, t:t + 1], position_ids=pos_c[:, :, t:t + 1],
                           attention_mask=torch.ones(N, P + t + 1, dtype=torch.long, device=self.device),
                           past_key_values=cache, use_cache=True)
            lp = torch.log_softmax(self.model.lm_head(step.last_hidden_state[:, -1]).float(), dim=-1)
            tok_lp[:, t + 1] = lp.gather(1, cand_tok_all[:, t + 1:t + 2]).squeeze(1)
        del cache
        tok_lp = tok_lp.cpu().numpy()
        for s in range(N):
            tok_lp[s, len(cand_ids[s % n_c]):] = np.nan
        return tok_lp

    # ------------------------------------------------------------------ activations
    @torch.inference_mode()
    def activations(self, images: list, prompt: str | None = None, layers: list[int] | None = None,
                    where: list[str] | str = ("last_prompt_token", "image_mean"), canonical: str | list[str] | None = None,
                    mlp_inputs: bool = False, attention: bool = False, attn_queries: str = "special",
                    batch_images: int = 4) -> bytes:
        """npz bytes. Arrays: resid_L{k}__{where} (N, 1024) float32; mlp_in_L{k}__{where} (N, 3584); attn_L{k} for the
        full-attention layers among `layers` (N<=2, 8 heads, Q, L) float16 where Q = the query rows (special =
        last_prompt_token and readout if available, all = every row); ids (N,) str; prefix_len, seq_len (N,) int."""
        t0 = time.time()
        layers = sorted(set(int(k) for k in (layers if layers is not None else [-1] + list(range(self.n_layers)))))
        bad = [k for k in layers if k < -1 or k >= self.n_layers]
        if bad:
            raise ValueError(f"layers out of range: {bad}")
        where = [where] if isinstance(where, str) else list(where)
        unknown = [w for w in where if w not in WHERE]
        if unknown:
            raise ValueError(f"unknown where {unknown}; choose from {WHERE}")
        pils, keys = self.load_images(images)
        if canonical is None and "readout" in where:
            raise ValueError("where='readout' needs `canonical` (one sentence or one per image)")
        if attention and len(pils) > MAX_ATTN_IMAGES:
            raise ValueError(f"attention maps are limited to {MAX_ATTN_IMAGES} images")
        canon = [canonical] * len(pils) if isinstance(canonical, str) or canonical is None else list(canonical)
        if len(canon) != len(pils):
            raise ValueError("canonical must be one sentence or one per image")
        txt = self.prompt_text(prompt, think=False)
        attn_layers = [k for k in layers if k in self.full_attention_layers] if attention else []
        store: dict[str, list[np.ndarray]] = {}
        attn_store: dict[str, list[np.ndarray]] = {}
        prefix_lens, seq_lens = [], []
        if attention:
            self.model.set_attn_implementation("eager")
        try:
            for start in range(0, len(pils), batch_images):
                packs = self._encode(pils[start:start + batch_images], txt)
                cands = [[self.tok(c, add_special_tokens=False)["input_ids"] if c else []] for c in canon[start:start + batch_images]]
                batch = self._build(packs, cands)
                n = batch["input_ids"].shape[0]
                P = torch.tensor(batch["prefix_len"], device=self.device)
                ar = torch.arange(n, device=self.device)
                positions = {"last_prompt_token": P - 1, "readout": P}
                img_mask = batch["image_mask"].to(self.dtype)

                def gather(t: torch.Tensor) -> dict[str, np.ndarray]:
                    res = {}
                    for w in where:
                        if w == "image_mean":
                            v = (t * img_mask.unsqueeze(-1)).sum(1) / img_mask.sum(1, keepdim=True)
                        else:
                            v = t[ar, positions[w]]
                        res[w] = v.float().cpu().numpy()
                    return res

                handles = []
                for k in layers:
                    if k == -1:
                        handles.append(self.layers[0].register_forward_pre_hook(
                            lambda m, args, kw: self._stash(store, "resid_L-1", gather(args[0] if args else kw["hidden_states"])),
                            with_kwargs=True))
                    else:
                        handles.append(self.layers[k].register_forward_hook(
                            lambda m, args, out, k=k: self._stash(store, f"resid_L{k}", gather(out))))
                        if mlp_inputs:
                            handles.append(self.layers[k].mlp.down_proj.register_forward_pre_hook(
                                lambda m, args, k=k: self._stash(store, f"mlp_in_L{k}", gather(args[0]))))
                try:
                    out = self.lm(inputs_embeds=batch["inputs_embeds"], attention_mask=batch["attention_mask"],
                                  position_ids=batch["position_ids"], use_cache=False,
                                  **({"output_attentions": True} if attention else {}))
                finally:
                    for h in handles:
                        h.remove()
                if attention:
                    attns = out.attentions
                    assert len(attns) == len(self.full_attention_layers), (len(attns), self.full_attention_layers)
                    for k, a in zip(self.full_attention_layers, attns):
                        if k not in attn_layers:
                            continue
                        if attn_queries == "all":
                            rows = a
                        else:
                            q = [positions["last_prompt_token"]] + ([positions["readout"]] if canonical is not None else [])
                            rows = torch.stack([a[ar, :, qi] for qi in q], dim=2)  # (N, heads, Q, L)
                        attn_store.setdefault(f"attn_L{k}", []).append(rows.to(torch.float16).cpu().numpy())
                prefix_lens += batch["prefix_len"]
                seq_lens += [p + c for p, c in zip(batch["prefix_len"], batch["cand_len"])]
        finally:
            if attention:
                self.model.set_attn_implementation(self.attn_implementation)
        arrays = {name: np.concatenate(v) for name, v in store.items()}
        for name, v in attn_store.items():
            Lmax = max(x.shape[-1] for x in v)
            arrays[name] = np.concatenate([np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, Lmax - x.shape[-1])]) for x in v])
        arrays["ids"] = np.array(keys)
        arrays["prefix_len"] = np.array(prefix_lens)
        arrays["seq_len"] = np.array(seq_lens)
        arrays["layers"] = np.array(layers)
        arrays["where"] = np.array(where)
        arrays["edit"] = np.array(self.edit["name"] or "")
        self._count("activations", len(pils), self.pass_cost({"method": "activations", "n_images": len(pils)}))
        arrays["seconds"] = np.array(round(time.time() - t0, 2))
        return npz_bytes(arrays)

    @staticmethod
    def _stash(store: dict, name: str, gathered: dict[str, np.ndarray]) -> None:
        for w, v in gathered.items():
            store.setdefault(f"{name}__{w}", []).append(v)

    @torch.inference_mode()
    def vision_output(self, images: list, pool: str = "mean", batch_images: int = 8) -> bytes:
        """Merger output per image: pool='mean' -> (N, 1024) float32 under `pooled`; pool='none' -> `tokens`
        (N, T, 1024) float16 (same grid for every image required)."""
        t0 = time.time()
        pils, keys = self.load_images(images)
        txt = self.prompt_text(None, think=False)
        pooled, tokens, grids = [], [], []
        for start in range(0, len(pils), batch_images):
            for pack in self._encode(pils[start:start + batch_images], txt):
                pooled.append(pack["embeds"].float().mean(0).cpu().numpy())
                grids.append(pack["grid"][0].numpy())
                if pool == "none":
                    tokens.append(pack["embeds"].to(torch.float16).cpu().numpy())
        arrays = {"ids": np.array(keys), "pooled": np.stack(pooled), "grid_thw": np.stack(grids),
                  "edit": np.array(self.edit["name"] or "")}
        if pool == "none":
            arrays["tokens"] = np.stack(tokens)
        self._count("vision_output", len(pils), self.pass_cost({"method": "vision_output", "n_images": len(pils)}))
        arrays["seconds"] = np.array(round(time.time() - t0, 2))
        return npz_bytes(arrays)

    # ------------------------------------------------------------------ edits
    def live_edit_name(self) -> str:
        """The name of the applied edit, or 'base' when none is applied."""
        return self.edit["name"] or BASE_EDIT_NAME

    def check_expected_edit(self, expect_edit: str | None, method: str = "call") -> str:
        """Server-side guard: when `expect_edit` is given it must equal the live edit name ('base' = no edit), else a
        ValueError names both and nothing else happens (no counter, no state change). Returns the live name."""
        live = self.live_edit_name()
        if expect_edit is not None and str(expect_edit) != live:
            raise ValueError(f"{EDIT_MISMATCH_PREFIX} in {method}: expected edit {str(expect_edit)!r} but the live edit "
                             f"is {live!r}; the call did nothing (no pass counted, no state changed)")
        return live

    @torch.inference_mode()
    def set_edit(self, edit_name: str, tensors: dict[str, torch.Tensor], mode: str = "full", edit_hash: str | None = None,
                 allow_protected: bool = False, source: str | None = None, n_bytes: int | None = None) -> dict:
        """Validate names/shapes against the base state dict, then overwrite those tensors (mode='full') or add the
        given deltas to the base values (mode='delta'). Any earlier edit is reset first; base copies are kept.
        `source` / `n_bytes` only annotate the edit record (bytes upload vs a file on the data Volume)."""
        if not edit_name or not isinstance(edit_name, str):
            raise ValueError("edit_name must be a non-empty string")
        if edit_name == BASE_EDIT_NAME:
            raise ValueError(f"edit_name {BASE_EDIT_NAME!r} is reserved for the unedited model")
        if mode not in ("full", "delta"):
            raise ValueError("mode must be 'full' or 'delta'")
        if not tensors:
            raise ValueError("no tensors in the edit")
        params = dict(self.model.named_parameters())
        sd_shapes = {k: tuple(v.shape) for k, v in self.model.state_dict().items()}
        unknown = [k for k in tensors if k not in sd_shapes]
        if unknown:
            raise ValueError(f"{len(unknown)} unknown tensor name(s), e.g. {unknown[:5]}")
        protected = [k for k in tensors if k in PROTECTED]
        if protected and not allow_protected:
            raise ValueError(f"protected tensors (embedding / output head / final norm) refused: {protected}")
        bad_shape = [(k, tuple(v.shape), sd_shapes[k]) for k, v in tensors.items() if tuple(v.shape) != sd_shapes[k]]
        if bad_shape:
            raise ValueError(f"shape mismatch: {bad_shape[:5]}")
        not_finite = [k for k, v in tensors.items() if not torch.isfinite(v.float()).all()]
        if not_finite:
            raise ValueError(f"non-finite values in {not_finite[:5]}")
        missing_param = [k for k in tensors if k not in params and k != "lm_head.weight"]
        if missing_param:
            raise ValueError(f"not parameters (buffers are not editable): {missing_param[:5]}")
        self.reset()
        report = []
        for name, new in tensors.items():
            p = params[name] if name in params else params["model.language_model.embed_tokens.weight"]
            base = p.detach().to("cpu", copy=True)
            self.base[name] = base
            value = new.to(torch.float32)
            if mode == "delta":
                value = base.float() + value
            value = value.to(p.dtype).to(p.device)
            delta = (value.float() - p.detach().float())
            rel = float(delta.norm() / (p.detach().float().norm() + 1e-12))
            report.append({"name": name, "shape": list(p.shape), "rel_frobenius": round(rel, 6),
                           "max_abs": round(float(delta.abs().max()), 6), "dtype_in": str(new.dtype)})
            p.copy_(value)
        self.edit = {"name": edit_name, "hash": edit_hash, "tensors": [r["name"] for r in report], "applied_at": time.time(),
                     "mode": mode, "source": source, "n_bytes": n_bytes}
        self._count("set_edit", 0, 0)
        return {"edit": self.edit, "report": report}

    @torch.inference_mode()
    def reset(self) -> dict:
        params = dict(self.model.named_parameters())
        restored = []
        for name, base in self.base.items():
            p = params[name] if name in params else params["model.language_model.embed_tokens.weight"]
            p.copy_(base.to(p.dtype).to(p.device))
            restored.append(name)
        self.base = {}
        self.edit = {"name": None, "hash": None, "tensors": [], "applied_at": None}
        return {"restored": restored}

    # ------------------------------------------------------------------ bookkeeping
    def pass_cost(self, request: dict) -> int:
        rules = dict(PASS_RULES, **(request.get("rules") or {}))
        m = request.get("method")
        n_img = int(request.get("n_images", len(request.get("images", []) or [])))
        if m == "generate":
            return math.ceil(n_img * max(1, int(request.get("n", 1))) / rules["generate_images_per_pass"])
        if m == "score_candidates":
            n_c = int(request.get("n_candidates", len(request.get("candidates", []) or [])))
            return math.ceil(n_img * max(1, n_c) / rules["score_pairs_per_pass"])
        if m in ("activations", "vision_output", "teacher_forced"):
            return math.ceil(n_img / rules["read_images_per_pass"])
        return 0

    def _count(self, method: str, n_images: int, passes: int) -> None:
        self.counters["calls"][method] = self.counters["calls"].get(method, 0) + 1
        self.counters["images"] += n_images
        self.counters["passes"] += passes

    def info(self) -> dict:
        cfg = self.model.config
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else self.device
        return {"model": "Qwen/Qwen3.5-0.8B", "model_dir": self.model_dir, "architecture": type(self.model).__name__,
                "n_layers": self.n_layers, "hidden": cfg.text_config.hidden_size, "mlp_width": cfg.text_config.intermediate_size,
                "full_attention_layers": self.full_attention_layers, "vocab": cfg.text_config.vocab_size,
                "image_token_id": cfg.image_token_id, "dtype": str(self.dtype), "device": self.device, "gpu": gpu,
                "attn_implementation": self.attn_implementation, "linear_attention_fast_path": self.fast_path,
                "edit": self.edit, "live_edit": self.live_edit_name(),
                "guard": {"argument": "expect_edit", "base_name": BASE_EDIT_NAME, "error_prefix": EDIT_MISMATCH_PREFIX},
                "counters": self.counters, "pass_rules": PASS_RULES, "protected_tensors": PROTECTED,
                "prompt": self.prompt_facts, "load_seconds": self.load_seconds, "started_at": self.started_at,
                "uptime_seconds": round(time.time() - self.started_at, 1), "torch": torch.__version__}

    def state_names(self) -> dict[str, list[int]]:
        return {k: list(v.shape) for k, v in self.model.state_dict().items()}
