#!/bin/sh
# Start the forward server once (idempotent). Runs as the fwd user; safe to call repeatedly.
if curl -sf -X POST -d '{}' http://127.0.0.1:${FWD_PORT:-8765}/info >/dev/null 2>&1; then exit 0; fi
if [ "$(id -un)" != "fwd" ]; then exec su fwd -s /bin/sh -c "$0"; fi
cd /opt/fwd && nohup /opt/fwd/venv/bin/python server.py >> /opt/fwd/logs/server.out 2>&1 &
for i in $(seq 1 120); do
  curl -sf -X POST -d '{}' http://127.0.0.1:${FWD_PORT:-8765}/info >/dev/null 2>&1 && exit 0
  sleep 2
done
echo "forward server did not come up; see /opt/fwd/logs/server.out" >&2; exit 1
