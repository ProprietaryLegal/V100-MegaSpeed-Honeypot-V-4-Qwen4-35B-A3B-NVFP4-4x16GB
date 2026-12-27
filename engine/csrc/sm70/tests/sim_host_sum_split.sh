#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# Run from the source root. Argument is the directory of the four real embedding slices.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
core=$here/../../core
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
sed -n '/^struct HostRelay;/p;/^struct AgreeingBarrier {/,/^};/p;/^struct CopyPath {/,/^};/p' \
  "$core/comm/nvlink_comm_common.cuh" > "$work/copy_path.inc"
# Reuse the scatter simulator's asynchronous streams. Stamp actual execution on
# those streams, never the earlier instant the test queued an event.
sed '/^#undef OnecatComm/q; /bool set = false;/a\  int64_t stamp = 0;
     /set = true;/i\    stamp = onecat::comm::host_sum::timing::now();
     /using cudaStream_t = Stream\*;/a\struct OnecatStreamImpl { Stream* value; }; namespace onecat::detail { Stream* unwrap_stream(OnecatStream s) { return s->value; } }
' "$here/sim_copy_scatter.cpp" > "$work/streams.inc"
cu=$core/comm/nvlink_copy_allreduce.cu
{
  sed -n '/^struct CallStatus {/,/^size_t chunk_bytes_of/p' "$cu" | sed '$d'
  echo 'inline bool rs_ag_vectorised(const void* a, const void* b) { return (reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) % 16 == 0; }'
  sed -n '/^template <bool Timed>/,/^OnecatStatus host_sum_bulk(/p' "$cu" | sed '$d'
} > "$work/exchange.inc"
flags=(-std=c++20 -O2 -Wall -Wextra -Werror -pthread -fsanitize=address,undefined -fno-sanitize-recover=all
       -I"$core" -I"$core/include" -I"$here" -I"$work")
g++ "${flags[@]}" -c "$core/comm/host_sum.cpp" -o "$work/host.o"
build_split_check() { g++ "${flags[@]}" "$1" "$work/host.o" -o "$work/sim"; }
build_split_check "$here/sim_host_sum_split.cpp"
timeout 30 "$work/sim" "$1" > "$work/good"
[[ $(grep -c '^GPU [0-3] ' "$work/good") == 32 ]]
[[ $(grep -c '^STRIPE [0-3] ' "$work/good") == 64 ]]
grep '^PASS ' "$work/good"
for fault in 'm.answer = 0;:missing or reversed row stamp' \
             'run.log.stripe[4].added = 0;:disordered stripe' \
             'run.clock.last.tick = 0;:clock offset or rate disagreement'; do
  case $fault in
    m.*) site='m.end = now();' ;;
    run.log*) site='run.projected = now();' ;;
    run.clock*) site='run.clock.last = {last, last, last};' ;;
  esac
  sed "/$site/a\            ${fault%%:*}" "$here/sim_host_sum_split.cpp" > "$work/broken.cpp"
  build_split_check "$work/broken.cpp"
  rc=0
  timeout 30 "$work/sim" "$1" > "$work/out" 2>"$work/err" || rc=$?
  cat "$work/err"
  [[ $rc == 2 ]] && grep -Fq "INCONCLUSIVE: ${fault#*:}" "$work/err" ||
    { echo "FAIL: did not reject $fault (rc=$rc)" >&2; exit 1; }
done
echo "PASS three damaged builds rejected for the expected clock and data faults"
