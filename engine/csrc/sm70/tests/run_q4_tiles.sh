#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# The query tiles against the old attention on one empty V100, from this package:
#   run_q4_tiles.sh inspect                          descriptors only, no card
#   run_q4_tiles.sh check|racecheck CARD LOCK_DIR    the comparison, plain or under the race checker
# Exit 0: right. 1: other bytes. 9: a race. 2: not decided.
set -euo pipefail
inconclusive() { echo "INCONCLUSIVE: $*" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
exe=$here/test_q4_tiles mode=${1-}
export LD_LIBRARY_PATH="$here/../lib"
[[ -x $exe && -r $here/../lib/lib1cat_sm70.so ]] || inconclusive "missing $exe or its library"
if [[ $mode == inspect && $# == 1 ]]; then exec env CUDA_VISIBLE_DEVICES= "$exe"; fi
[[ ( $mode == check || $mode == racecheck ) && $# == 3 && $2 =~ ^[0-9]+$ ]] ||
  inconclusive "usage: $0 inspect | check|racecheck CARD LOCK_DIR"
card=$2 locks=$3 checker=()
if [[ $mode == racecheck ]]; then
  command -v compute-sanitizer >/dev/null || inconclusive "missing compute-sanitizer on PATH"
  checker=(compute-sanitizer --tool racecheck --error-exitcode 9 --kernel-name kns=dcp_query_tiles)
fi
[[ -d $locks ]] || inconclusive "missing lock directory $locks"
exec {lock}>>"$locks/card$card"
flock -n "$lock" || inconclusive "card $card is held"
used=$(nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits) ||
  inconclusive "cannot read the memory of card $card"
[[ $used == 0 ]] || inconclusive "card $card is not empty: $used"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$card
out=$(mktemp)
if [[ $mode == racecheck ]]; then  # a clean result counts only if the same command reports a known race
  rc=0; timeout 12 "${checker[@]}" "$exe" --known-race > "$out" 2>&1 || rc=$?
  grep -q '^KNOWN RACE RAN$' "$out" && [[ $rc == 9 ]] && grep 'RACECHECK SUMMARY: [1-9]' "$out" ||
    { cat "$out"; inconclusive "the race checker did not report the known race, exit $rc"; }
  echo "the checker sees a known race"
fi
rc=0; timeout 40 "${checker[@]}" "$exe" --check 2>&1 | tee "$out" || rc=$?
[[ $rc != 124 ]] || inconclusive "$mode ran out of time (40 seconds)"
[[ $rc == 0 ]] || { echo "FAILED: $mode exit $rc"; exit "$rc"; }
grep -q '^TILES PASS 17 cases .* 1928 rows of numbers$' "$out" || inconclusive "the comparison did not finish"
[[ $mode == check ]] ||
  grep -q 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' "$out" ||
  inconclusive "no clean summary of the race checker"
echo "TILES $mode right"
