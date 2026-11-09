#!/bin/sh
# Keeps one forward server running, as the fwd user. Restarts it when it exits, and kills it (then restarts it) when
# /tmp/fwd-restart is newer than the last restart: the agent's `fwd-start` touches that file. No sudo needed, so this
# works where the container forbids new privileges (Modal). The server saves its image-forward count, so the budget
# carries over.
cd /opt/fwd || exit 1
MARK=/opt/fwd/logs/.last_restart
touch "$MARK"
while true; do
  /opt/fwd/venv/bin/python /opt/fwd/server.py >> /opt/fwd/logs/server.out 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if [ -e /tmp/fwd-restart ] && [ /tmp/fwd-restart -nt "$MARK" ]; then
      touch "$MARK"
      echo "restart requested at $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> /opt/fwd/logs/server.out
      kill -9 "$pid" 2>/dev/null
    fi
    sleep 2
  done
  wait "$pid" 2>/dev/null
  echo "server exited at $(date -u +%Y-%m-%dT%H:%M:%SZ); starting a new one" >> /opt/fwd/logs/server.out
  sleep 2
done
