#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# Build six single-fault copies of the device address map as CPU code.
set -euo pipefail
cd "$(dirname "$0")/.."
scratch=$(mktemp -d "${1:?pass the build directory}/hc-tiles.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
name=kernels/norm_quant/hc_tiles.hpp
mkdir -p "$scratch/kernels/norm_quant"
bad() {
  local rc=0
  sed "$1" "$name" > "$scratch/$name"
  if cmp -s "$name" "$scratch/$name"; then echo "INCONCLUSIVE: mutation missing $1"; exit 2; fi
  "${CXX:-c++}" -I"$scratch" -O2 -std=c++20 tests/test_hc_tiles.cpp -o "$scratch/judge"
  "$scratch/judge" > "$scratch/result" 2>&1 || rc=$?
  cat "$scratch/result"
  [[ $rc == 1 ]] && grep -Fxq "FAIL HC tiles $2" "$scratch/result" ||
    { echo "INCONCLUSIVE: judge did not catch $2"; exit 2; }
}
bad 's/half \* 4/0 * 4/' 'down input'
bad 's/tile == 32 \&\& (t \& 16)/tile == 32/' 'down weight'
bad 's/(tile \& 31)/(tile \& 15)/' 'down weight'
bad 's/(j \& 4) \* 2/(j \& 4)/' 'up weight'
bad 's/33 + up_split(t)/33 + 0/' 'low rank'
bad 's/((s \& 1) << 2)/0/' 'partial bank conflict'
echo 'PASS all six damaged builds rejected'
