#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
p=$(server_pid)
[[ -n "$p" ]] || { echo 'Not running.'; exit 1; }
echo "Running, process $p, $URL, log $(readlink "$RUN_DIR/server.log")"
echo "Computer's memory: $(awk '/^VmRSS/ {printf "%.1f", $2 / 1048576}' "/proc/$p/status") GiB. Cards, MiB: $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd' ')"
route
curl -sf -m 5 "$URL/ready" || echo 'It does not answer yet.'
echo
