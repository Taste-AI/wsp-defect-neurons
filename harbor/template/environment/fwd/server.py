"""HTTP front for the forward-only engine. Standard library only; one model call at a time.

  POST /info | /generate | /forced | /score | /apply_edit | /reset      (JSON body)
/forced returns an .npz (application/octet-stream); everything else returns JSON. Every call is appended to
$FWD_LOG (default /opt/fwd/logs/calls.jsonl) for the audit.

/info does not wait for the model lock: it answers while another call runs and reports that call under "busy".
The image-forward count is saved next to the log, so a restart (fwd-start, via supervise.sh) keeps the budget.
"""
from __future__ import annotations

import io
import json
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from engine import Engine

LOG = Path(os.environ.get("FWD_LOG", "/opt/fwd/logs/calls.jsonl"))
LOG.parent.mkdir(parents=True, exist_ok=True)
USED = LOG.parent / "image_forwards_used.txt"
LOCK = threading.Lock()
BUSY: dict = {}
ENG: Engine | None = None


def log(rec):
    with open(LOG, "a") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}) + "\n")


def load_edit_file(path: str | None = None, b64: str | None = None, suffix: str = ".safetensors") -> dict[str, np.ndarray]:
    """Edit tensors from a path the server can read, or from base64 bytes sent by the client."""
    import base64
    data = base64.b64decode(b64) if b64 is not None else Path(path).read_bytes()
    if (suffix if b64 is not None else Path(path).suffix) == ".npz":
        z = np.load(io.BytesIO(data))
        return {k: z[k] for k in z.files}
    from safetensors.numpy import load
    return load(data)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        t0 = time.time()
        route = self.path.strip("/")
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
            if route == "info":  # no lock: answers while a long call runs
                b = dict(BUSY)
                busy = {"route": b["route"], "n_images": b["n_images"], "seconds": round(t0 - b["t0"], 1)} if b else None
                return self._send(200, json.dumps({**ENG.info(), "busy": busy}).encode())
            with LOCK:
                BUSY.update(route=route, n_images=len(req.get("images", [])), t0=t0)
                try:
                    if route == "generate":
                        out = ENG.generate(**req)
                    elif route == "forced":
                        arrays = ENG.forced(**req)
                        buf = io.BytesIO()
                        np.savez(buf, **arrays)
                        body = buf.getvalue()
                        log({"route": route, "n_images": len(req.get("images", [])), "edit": ENG.edit_name,
                             "seconds": round(time.time() - t0, 2)})
                        return self._send(200, body, "application/octet-stream")
                    elif route == "tokenize":
                        out = ENG.tokenize(**req)
                    elif route == "score":
                        out = ENG.score(**req)
                    elif route == "apply_edit":
                        name = req.get("name") or Path(req.get("path", "edit")).stem
                        out = ENG.apply(name, load_edit_file(req.get("path"), req.get("b64"), req.get("suffix", ".safetensors")))
                    elif route == "reset":
                        out = ENG.reset()
                    else:
                        return self._send(404, json.dumps({"error": f"unknown route {route}"}).encode())
                finally:
                    BUSY.clear()
            log({"route": route, "n_images": len(req.get("images", [])), "edit": ENG.edit_name,
                 "seconds": round(time.time() - t0, 2)})
            self._send(200, json.dumps(out).encode())
        except Exception as e:  # noqa: BLE001
            log({"route": route, "error": repr(e)[:500]})
            self._send(400, json.dumps({"error": repr(e), "trace": traceback.format_exc()[-2000:]}).encode())


def main():
    global ENG
    ENG = Engine()
    if USED.exists():  # restarted: keep the budget already spent
        ENG.image_forwards = int(USED.read_text().strip() or 0)
    charge = ENG.charge

    def charge_and_save(n):
        charge(n)
        USED.write_text(str(ENG.image_forwards))

    ENG.charge = charge_and_save
    port = int(os.environ.get("FWD_PORT", "8765"))
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)  # HTTPServer sets SO_REUSEADDR, so a restart rebinds at once
    log({"route": "start", "device": str(ENG.dev), "image_forwards_used": ENG.image_forwards})
    print(f"forward server on 127.0.0.1:{port} ({ENG.dev})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
