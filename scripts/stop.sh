#!/usr/bin/env bash
# Ends the server that scripts/start.sh started. It finishes open answers for up to 30 seconds and then frees the cards.
source "$(dirname "$0")/env.sh"
p=$(server_pid)
[[ -n "$p" ]] || { echo 'No server of this checkout runs.'; exit 0; }
kill -TERM "$p"
for _ in $(seq 180); do
    # Ended: no entry, or a dead one without threads that nobody has cleared away (a container without an init process).
    state=$(awk '/^State/ {s = $2} /^Threads/ {n = $2} END {print s n}' "/proc/$p/status" 2>/dev/null) || state=
    [[ -n "$state" && "$state" != Z1 ]] || { rm -f "$RUN_DIR/pid"; echo 'Stopped.'; exit 0; }
    sleep 1
done
echo "Process $p is still there after three minutes. Look at $RUN_DIR/server.log." >&2
exit 1
