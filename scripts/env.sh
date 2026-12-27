#!/usr/bin/env bash
# Every step sources this file: the same folders, tools and port for all of them.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$ROOT"
export QWEN4_HOME="${QWEN4_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/v100-qwen4}"
if [[ "$QWEN4_HOME" != /* || "$(realpath -m "$QWEN4_HOME")/" == "$ROOT/"* ]]; then
    echo 'Set QWEN4_HOME to an absolute folder outside this checkout.' >&2
    exit 2
fi
export MODEL_DIR="${MODEL_DIR:-$QWEN4_HOME/model}" DRAFTER_DIR="${DRAFTER_DIR:-$QWEN4_HOME/drafter}"
export BUILD_DIR="${BUILD_DIR:-$QWEN4_HOME/build}" RUN_DIR="$QWEN4_HOME/run"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}" PORT="${PORT:-18049}" JOBS="${JOBS:-$(nproc)}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
ONECAT="$BUILD_DIR/cargo/release/onecat"
URL="http://127.0.0.1:$PORT"

set_layout() {
    # tensor: all four cards work on every layer. layers: each card holds 8 to 11 of the 40 layers, for cards without NVLink, text only.
    # What you set in LAYOUT wins; otherwise the links between the cards decide. Each layout has its own pack.
    LAYOUT=${LAYOUT:-$(python3 -I tools/hardware.py --layout)}
    case "$LAYOUT" in
        tensor) PACK_DIR=${PACK_DIR:-$QWEN4_HOME/pack} ;;
        layers) PACK_DIR=${PACK_DIR:-$QWEN4_HOME/pack-layers} ;;
        *) echo "LAYOUT is tensor or layers, not $LAYOUT." >&2; exit 2 ;;
    esac
    export LAYOUT PACK_DIR
}

running_layout() { cat "$RUN_DIR/layout" 2>/dev/null || echo tensor; }  # of the server that scripts/start.sh started last

route() {  # the way between the cards, in the words of the engine's own log
    local words
    if [[ "$(running_layout)" == layers ]]; then
        echo "Way between the cards: LAYOUT=layers, each card holds a run of the layers and hands on through the computer's memory. Text only."
        return
    fi
    words=$(sed -nE 's/^.*(\[1cat-comm\] TP=[0-9]+ route: .*)$/\1/p' "$RUN_DIR/server.log" 2>/dev/null | tail -n 1)
    echo "Way between the cards: ${words:-not named in $RUN_DIR/server.log}"
}

server_pid() {  # prints the process of the server that scripts/start.sh started, nothing when there is none
    local p
    [[ -s "$RUN_DIR/pid" ]] || return 0
    p=$(<"$RUN_DIR/pid")
    [[ -e "/proc/$p" && "$(readlink "/proc/$p/exe" 2>/dev/null)" == "$(realpath -m "$ONECAT")"* ]] && echo "$p" || true
}
