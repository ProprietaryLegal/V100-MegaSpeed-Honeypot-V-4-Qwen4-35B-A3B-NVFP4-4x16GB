#!/usr/bin/env bash
# run.sh CARD CARD CARD CARD   Four V100s with 16 or 32 GB and an NVLink between each pair, as nvidia-smi numbers them.
# run.sh CARD                  One V100 with 32 GB.
# run.sh --prepare [1]         Builds, downloads and packs for four cards, or for one, and opens no card.
# Fetches the V100 Megaspeed Honeypot engine in the version that ENGINE names, then builds, packs and starts it.
# The settings are the engine's: WEIGHTS, PICTURES, PORT, OPTIONS, CUDA, HONEYPOT_HOME (engine/scripts/qwen4.sh).
set -euo pipefail
cd "$(dirname "$0")"
[[ $# == 1 || $# == 4 || "$*" == "--prepare 1" ]] || { echo "Give four cards with NVLink, for example: ./run.sh 0 1 2 3, or one card with 32 GB: ./run.sh 0" >&2; exit 1; }
version=$(cat ENGINE)
if [[ ! -d engine ]]; then
  git clone --branch "$version" --depth 1 https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine.git engine
elif [[ $(git -C engine describe --tags --exact-match 2> /dev/null) != "$version" ]]; then # after a git pull of this repository
  git -C engine fetch --depth 1 origin "refs/tags/$version:refs/tags/$version"
  git -C engine checkout -q "$version"
fi
exec engine/scripts/qwen4.sh "$@"
