"""Client for the forward-pass server (the only way to run the model in this task). Standard library + numpy.

    import sys; sys.path.insert(0, "/task/tools")
    import fwd
    fwd.info()
    texts = fwd.generate(["<practice id>", ...])                       # greedy critiques, evaluation protocol
    texts = fwd.generate(ids, prompt="Is there a popup? Answer yes or no.", max_new_tokens=4)
    A = fwd.forced(ids, continuations=["The biggest visible problem is"] * len(ids),
                   resid=[12, 16], mlp_in=[16], mlp_act=[16], image_sample=16, prompt_sample=8, topk=20)
    A["resid_L16"].shape  -> (N, T, 1024), float16, NaN-padded; A["n_pos"] answer-span lengths
    s = fwd.score(ids, ["candidate sentence 1", "candidate sentence 2"])
    fwd.apply_edit("/workspace/submission/edit.safetensors")   # validated; later calls use the edited model
    fwd.reset()                                                # back to the base weights
    steer = [{"layer": 16, "vector": v.tolist(), "alpha": 1.5, "first_k": 12}]   # forward-time addition (analysis)
    fwd.generate(ids, steer=steer)

Images: practice ids from /task/data/practice/items.jsonl, or PNG bytes you made yourself: fwd.png(bytes_).
Each image in a call counts against the image-forward budget (fwd.info()["image_forward_budget"]).
"""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.request

import numpy as np

URL = os.environ.get("FWD_URL", "http://127.0.0.1:8765")


def _post(route, payload, raw=False, timeout=3600):
    req = urllib.request.Request(f"{URL}/{route}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(json.loads(e.read() or b"{}").get("error", str(e))) from None
    return body if raw else json.loads(body)


def png(data: bytes) -> dict:
    """Wrap your own PNG bytes (e.g. a page you drew with PIL) as an image argument."""
    return {"png_b64": base64.b64encode(data).decode()}


def info() -> dict:
    return _post("info", {})


def generate(images, prompt=None, max_new_tokens=96, steer=(), batch_size=8) -> list[str]:
    return _post("generate", {"images": list(images), "prompt": prompt, "max_new_tokens": max_new_tokens,
                              "steer": list(steer), "batch_size": batch_size})["texts"]


def forced(images, continuations=None, prompt=None, resid=(), mlp_in=(), mlp_act=(), attn_out=(), image_sample=0,
           prompt_sample=0, topk=0, steer=(), batch_images=4) -> dict[str, np.ndarray]:
    body = _post("forced", {"images": list(images), "continuations": continuations, "prompt": prompt,
                            "resid": list(resid), "mlp_in": list(mlp_in), "mlp_act": list(mlp_act),
                            "attn_out": list(attn_out), "image_sample": image_sample, "prompt_sample": prompt_sample,
                            "topk": topk, "steer": list(steer), "batch_images": batch_images}, raw=True)
    z = np.load(io.BytesIO(body))
    return {k: z[k] for k in z.files}


def score(images, candidates, prompt=None) -> dict:
    return _post("score", {"images": list(images), "candidates": list(candidates), "prompt": prompt})


def tokenize(texts=(), ids=()) -> dict:
    """{"ids": token ids per text, "pieces": token strings per text, "decoded": text per id list}."""
    return _post("tokenize", {"texts": list(texts), "ids": [list(map(int, x)) for x in ids]})


def apply_edit(path: str) -> dict:
    """Send the edit file's bytes (the server does not share your filesystem view) and load it."""
    from pathlib import Path
    data = Path(path).read_bytes()
    return _post("apply_edit", {"name": Path(path).stem, "suffix": Path(path).suffix,
                                "b64": base64.b64encode(data).decode()})


def reset() -> dict:
    return _post("reset", {})


if __name__ == "__main__":
    print(json.dumps(info(), indent=1)[:3000])
