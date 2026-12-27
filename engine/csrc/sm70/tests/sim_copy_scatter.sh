#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# Runs scatter_exchange (nvlink_copy_allreduce.cu) on the processor, without a card: the function is
# cut out of the source as it stands and linked with a small stand-in for CUDA's streams and events
# (sim_copy_scatter.cpp), buffers of the exact size, random delays, AddressSanitizer.
#   sim_copy_scatter.sh [SED EXPRESSION]   the expression breaks the function on purpose
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); core=$here/../../core; work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
cu=$core/comm/nvlink_copy_allreduce.cu cuh=$core/comm/nvlink_comm_common.cuh
{
  sed -n '/^struct HostRelay;/p;/^struct AgreeingBarrier {/,/^};/p;/^struct CopyPath {/,/^};/p' "$cuh"
} > "$work/copy_path.inc"
{
  sed -n '/^struct CallStatus {/,/^size_t chunk_bytes_of/p' "$cu" | sed '$d'
  sed -n '/^struct ScatterCall {/,/^bool aligned16/p' "$cu" | sed '$d'
} > "$work/exchange.inc"
if [ $# -gt 0 ]; then
  cp "$work/exchange.inc" "$work/before"; sed -i -E "$1" "$work/exchange.inc"
  ! cmp -s "$work/before" "$work/exchange.inc" || { echo "the expression changes nothing"; exit 2; }
fi
g++ -std=c++20 -O1 -g -Wall -fsanitize=address,undefined -fno-sanitize-recover=all \
  -I"$work" -I"$core/include" -I"$here" "$here/sim_copy_scatter.cpp" -o "$work/sim" -pthread
timeout 100 "$work/sim"
