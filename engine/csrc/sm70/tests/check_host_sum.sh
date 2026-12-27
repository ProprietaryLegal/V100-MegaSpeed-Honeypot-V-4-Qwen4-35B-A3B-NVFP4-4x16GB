#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# Run from the source root. Optional argument is a directory of words{0..3}.fp16.
set -euo pipefail
out=$(mktemp -d)
trap 'rm -r "$out"' EXIT
src=csrc/core/comm/host_sum.cpp
flags=(-std=c++20 -O2 -Wall -Wextra -Werror -pthread -Icsrc/core -Icsrc/core/include)
g++ "${flags[@]}" -c csrc/sm70/tests/test_host_sum_cpu.cpp -o "$out/check.o"
g++ "${flags[@]}" "$src" "$out/check.o" -o "$out/good"
timeout 30 "$out/good" --idle "$@"
for damage in 's/(x, z)/(x, y)/' 's/(x, y), z/(x, z), y/' 's/(y, w)/(y, y)/' \
              's/_MM_FROUND_TO_NEAREST_INT/_MM_FROUND_TO_ZERO/' 's/j = 0/j = 8/' \
              's/(x, y), z), w/(x, y), z), z/'; do
  sed "$damage" "$src" > "$out/bad.cpp"
  g++ "${flags[@]}" "$out/bad.cpp" "$out/check.o" -o "$out/bad"
  rc=0
  timeout 30 "$out/bad" "$@" > "$out/result" || rc=$?
  cat "$out/result"
  if [[ $rc != 1 ]] || ! grep -Eq 'nonzero [1-9][0-9]* wrong [1-9][0-9]*$' "$out/result"; then
    echo "INCONCLUSIVE: expected a word mismatch from $damage, exit $rc" >&2
    exit 1
  fi
done
echo 'PASSED: six damaged builds rejected by word comparisons'
