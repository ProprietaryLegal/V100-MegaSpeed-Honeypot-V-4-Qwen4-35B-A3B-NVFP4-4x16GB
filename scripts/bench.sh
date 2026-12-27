#!/usr/bin/env bash
# The measurements of README.md, on the running server. Use a machine that does nothing else. More words go to tools/bench.py; they win.
source "$(dirname "$0")/env.sh"
out="$QWEN4_HOME/results/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
python3 -I tools/bench.py run --url "$URL" --out "$out" --smi "nvidia-smi -i $CUDA_VISIBLE_DEVICES" \
    --reads 7000,30000,115000 --contexts 1000,60000 --turn-context 60000 --quotes 1200,80000,153000,225000 "$@"
echo "Figures: $out/results.json and $out/SUMMARY.md"
