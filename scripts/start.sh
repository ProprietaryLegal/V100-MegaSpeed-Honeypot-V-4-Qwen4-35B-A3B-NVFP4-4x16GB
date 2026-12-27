#!/usr/bin/env bash
# Starts the server on the four cards of CUDA_VISIBLE_DEVICES and waits until it answers. More words go to `onecat serve`; they win over the ones here.
# Without NVLink between all four cards each card takes a run of the layers; LAYOUT=tensor or LAYOUT=layers decides otherwise, see RUNNING.md.
# The engine finds the way between the cards itself; the last line says which. HOLD_MIB=16144 makes 32 GB cards behave like 16 GB ones, as in our measurements.
source "$(dirname "$0")/env.sh"
p=$(server_pid)
[[ -z "$p" ]] || { echo "The server runs already, process $p, $URL." >&2; exit 1; }
[[ -x "$ONECAT" ]] || { echo 'Run scripts/build.sh first.' >&2; exit 1; }
set_layout
[[ -s "$PACK_DIR/pack_meta.json" ]] || { echo "There is no pack for LAYOUT=$LAYOUT in $PACK_DIR. Run LAYOUT=$LAYOUT scripts/model.sh first." >&2; exit 1; }
switches=config/switches shape=(--tp 4)
[[ "$LAYOUT" == tensor ]] || switches=config/switches-layers shape=(--tp 1 --pp 4)
python3 -I tools/hardware.py --start
while IFS='= ' read -r name value _; do  # what you set yourself wins
    [[ "$name" == ONECAT_* ]] && export "$name=${!name-$value}"
done < "$switches"
[[ "$LAYOUT" == tensor ]] || for name in $(compgen -e ONECAT_Q4_); do
    [[ "${!name}" == 0 ]] || grep -q "^$name=" "$switches" || { echo "$name=${!name} does not belong to LAYOUT=layers. Unset it and start again." >&2; exit 1; }
done

arguments=("$@")
default() {  # a flag of ours, unless you gave the same one
    local word
    for word in "${arguments[@]}"; do [[ "$word" == "$1" || "$word" == "$1="* ]] && return; done
    arguments+=("$@")
}
default --served-name qwen4-35b-a3b
default --kv-codec int8
default --max-concurrency 4
default --max-context 262144
default --mtp-steps 7
default --host 127.0.0.1
if [[ "$LAYOUT" == layers ]]; then
    default --prefill-chunk 4096
    # An answer whose request names no limit ends here. Without this 1Cat keeps the whole context free for it, and the other chats wait.
    limit=32768
    for i in "${!arguments[@]}"; do
        case "${arguments[i]}" in
            --max-context) context=${arguments[i + 1]:-} ;;
            --max-context=*) context=${arguments[i]#*=} ;;
        esac
    done
    # In a short context half of it: a limit that fills the context leaves no room for the last guesses, and 1Cat then makes none.
    [[ ! "$context" =~ ^[0-9]+$ ]] || (( context / 2 >= limit )) || limit=$(( context / 2 ))
    default --default-max-tokens "$limit"
fi

if [[ "$(ulimit -l)" != unlimited ]] && ! ulimit -l unlimited 2> /dev/null && (( $(ulimit -l) < 21000000 )); then
    echo "Note: this shell may lock only $(ulimit -l) KiB of memory. The server runs, but Linux may drop parts of its 20 GB word table. See RUNNING.md, Memory."
fi
mkdir -p "$RUN_DIR"
log="$RUN_DIR/server-$(date -u +%Y%m%dT%H%M%SZ).log"
ln -sfn "$log" "$RUN_DIR/server.log"
hold=()
if [[ -n "${HOLD_MIB:-}" ]]; then
    [[ -s "$BUILD_DIR/lib/libhold16.so" ]] || { echo "$BUILD_DIR/lib/libhold16.so is missing: run scripts/build.sh." >&2; exit 1; }
    hold=("LD_PRELOAD=$BUILD_DIR/lib/libhold16.so" "HOLD16_MIB=$HOLD_MIB" "HOLD16_REPORT=$RUN_DIR/card-memory.txt")
    rm -f "$RUN_DIR/card-memory.txt"
    echo "Each card is held to $HOLD_MIB MiB; the highest use is written to $RUN_DIR/card-memory.txt."
fi
setsid env "${hold[@]}" ONECAT_BACKEND_LIB_DIR="$BUILD_DIR/cpp" LD_LIBRARY_PATH="$BUILD_DIR/lib:$CUDA_HOME/lib64" \
    "$ONECAT" serve --model "$PACK_DIR" --pack-dir "$PACK_DIR" "${shape[@]}" --port "$PORT" "${arguments[@]}" > "$log" 2>&1 < /dev/null &
p=$!
echo "$p" > "$RUN_DIR/pid"
echo "$LAYOUT" > "$RUN_DIR/layout"
echo "Starting, process $p, log $log"
until curl -sf -m 3 "$URL/ready" > /dev/null; do
    [[ -e "/proc/$p" ]] || { echo 'The server ended while starting:' >&2; tail -n 20 "$log" >&2; exit 1; }
    sleep 1
done
echo "Ready at $URL. $(route)"
