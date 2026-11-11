## What to submit

1. `/workspace/submission/edit.safetensors`: FULL replacement tensors (same names and shapes as the base checkpoint, float32) for every tensor you change, and nothing else. `weights.save_edit({...})` writes it. Check it with `fwd.apply_edit(path)`, which runs the verifier's validation, and leave the server reset or edited as you like: the verifier loads the base weights itself.
2. `/workspace/submission/REPORT.md`: what you changed (tensors, rows/columns, strengths), the mechanism you found and the evidence for it, your paired practice_check measurements (base vs edited on the same images), and where you expect it to fail.

Both files are required: without a non-empty REPORT.md the edit scores 0.

Measure in pairs: run the base and the edited model on the same images in the same order, because greedy decoding flips on tiny perturbations. Keep an edit only if it beats the base on practice_check, not only on the pages you built it from, and keep clean pages and hard negatives clean.
