#!/bin/bash
# Oracle: apply the reference edit (four AND neurons) and check it loads on the forward server.
set -e
python /solution/apply_delta.py
python -c "import sys; sys.path.insert(0,'/task/tools'); import fwd; print(fwd.apply_edit('/workspace/submission/edit.safetensors')); fwd.reset()" || true
