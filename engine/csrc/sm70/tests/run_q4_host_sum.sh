#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# Run from the board test root with this script alongside the packaged test.
set -euo pipefail
inconclusive() {
  echo "INCONCLUSIVE: $*" >&2
  exit 2
}
run_limited() {
  local rc=0
  timeout 55 "$@" || rc=$?
  if ((rc == 124)); then
    echo "INCONCLUSIVE: $mode ran out of time (55 seconds)" >&2
  fi
  return "$rc"
}
here=$(cd "$(dirname "$0")" && pwd)
exe=$here/test_q4_host_sum
input=$here/host_sum.fp16
mode=${1-} tiles=0
if [[ $mode == tiles-* ]]; then
  tiles=1
  mode=${mode#tiles-}
  exe=$here/test_hc_tiles_card
  input=$here/hc_tiles.fp16
fi
export LD_LIBRARY_PATH="$here/../lib"
if [[ $# != 3 && ( $# != 1 || $mode != inputs ) ]]; then
  echo "usage: $0 [tiles-]inputs | $0 [tiles-]timed|split|[tiles-]memcheck|[tiles-]synccheck|tiles-racecheck CARDS LOCK_DIRECTORY" >&2
  exit 2
fi
[[ -f $exe && -x $exe ]] || inconclusive "missing executable $exe"
[[ -f $input && -r $input && -s $input ]] || inconclusive "missing, unreadable or empty $input"
[[ -r $here/../lib/lib1cat_sm70.so ]] || inconclusive "missing $here/../lib/lib1cat_sm70.so"
if [[ $# == 1 ]]; then
  exec env CUDA_VISIBLE_DEVICES= "$exe" "$input" --inputs
fi
cards=$2 locks=$3 needed=4
case "$tiles-$mode" in
  0-timed|0-split|1-timed) [[ -r bin/libhold16.so ]] || inconclusive "missing $PWD/bin/libhold16.so" ;;
  0-memcheck|0-synccheck|1-memcheck|1-synccheck|1-racecheck)
    command -v compute-sanitizer >/dev/null || inconclusive "missing compute-sanitizer"
    if ((tiles)); then needed=1; fi ;;
  *) inconclusive "unknown mode $1" ;;
esac
[[ -d $locks ]] || inconclusive "missing lock directory $locks"
if ((needed == 1)); then
  [[ $cards =~ ^[0-9]+$ ]] || inconclusive "need one card index, got '$cards'"
else
  [[ $cards =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ ]] || inconclusive "need four card indices, got '$cards'"
fi
for tool in flock timeout nvidia-smi; do
  command -v "$tool" >/dev/null || inconclusive "missing $tool"
done
for i in $(tr , '\n' <<< "$cards" | sort -n); do
  exec {lock}>>"$locks/card$i" || inconclusive "cannot open lock $locks/card$i"
  flock -n "$lock" || inconclusive "card $i is held"
done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$cards" ONECAT_DISABLE_NVLINK=1
used=$(nvidia-smi -i "$cards" --query-gpu=memory.used --format=csv,noheader,nounits) ||
  inconclusive "cannot read card memory for $cards"
if ! awk -v n="$needed" 'NF != 1 || $1 !~ /^0$/ { bad=1 } END { exit bad || NR != n }' <<< "$used"; then
  inconclusive "need $needed empty cards, memory readings are $used"
fi
nvidia-smi -i "$cards" --query-gpu=index,name,power.limit,clocks.sm,clocks.mem --format=csv
if [[ $mode == timed || $mode == split ]]; then
  options=()
  if [[ $mode == split ]]; then options+=(--split); fi
  if ((tiles)); then options+=(--timed); fi
  report=$(mktemp)
  echo "hold16 report $report"
  run_limited env LD_PRELOAD="$PWD/bin/libhold16.so" HOLD16_MIB=16144 HOLD16_REPORT="$report" \
    "$exe" "$input" "${options[@]}"
  tail -1 "$report"
  if grep -Eq 'OVER|REFUSED' "$report"; then
    echo "FAIL: memory limit breached in $report" >&2
    exit 1
  fi
  grep -q ' within' "$report" || inconclusive "missing hold16 memory reading in $report"
else
  check=(--tool "$mode" --error-exitcode 9)
  if [[ $mode == memcheck ]]; then check+=(--padding 32); fi
  if ((tiles)); then
    run_limited compute-sanitizer "${check[@]}" --kernel-name kns=hc_tiles_ "$exe" "$input" --check
  else
    run_limited compute-sanitizer "${check[@]}" --kernel-name kns=host_sum_rows_kernel "$exe" "$input" --quick
  fi
fi
