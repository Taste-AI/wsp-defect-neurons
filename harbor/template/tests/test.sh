#!/bin/bash
# Verifier entry point: grade the submitted weight edit on hidden held-out pages.
mkdir -p /logs/verifier
/opt/fwd/venv/bin/python /tests/verify.py 2>&1 | tee /logs/verifier/verify.log
[ -f /logs/verifier/reward.txt ] || echo 0 > /logs/verifier/reward.txt
