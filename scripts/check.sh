#!/usr/bin/env bash
# check.sh --hardware : are the four cards, the links between them, the disks, the memory and the port what this build needs? Changes nothing.
# check.sh            : names the way between the cards and asks the running server questions with known answers: a sum, a tool call, a picture
#                       (not with LAYOUT=layers, which takes text only) and a name before a long text.
source "$(dirname "$0")/env.sh"
case "${1:-}" in
    --hardware) set_layout; exec python3 -I tools/hardware.py ;;
    "") [[ -z "$(server_pid)" ]] || route
        words=()
        [[ "$(running_layout)" == tensor ]] || words=(--no-picture)
        exec python3 -I tools/smoke.py "$URL" "${words[@]}" ;;
    *) echo "Usage: scripts/check.sh [--hardware]" >&2; exit 2 ;;
esac
