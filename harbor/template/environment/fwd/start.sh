#!/bin/sh
# Start the forward server once (idempotent): supervise.sh, running as the fwd user, keeps one server alive and
# restarts it on request (fwd-start). Run as root (the healthcheck) or as fwd; safe to call repeatedly.
PORT=${FWD_PORT:-8765}
if curl -sf -m 10 -X POST -d '{}' http://127.0.0.1:$PORT/info >/dev/null 2>&1; then exit 0; fi
if [ "$(id -un)" != "fwd" ]; then exec su fwd -s /bin/sh -c "$0"; fi
if ! pgrep -f /opt/fwd/supervise.sh >/dev/null; then
  nohup /opt/fwd/supervise.sh >/dev/null 2>&1 &
fi
for i in $(seq 1 120); do
  curl -sf -m 10 -X POST -d '{}' http://127.0.0.1:$PORT/info >/dev/null 2>&1 && exit 0
  sleep 2
done
echo "forward server did not come up; see /opt/fwd/logs/server.out" >&2; exit 1
