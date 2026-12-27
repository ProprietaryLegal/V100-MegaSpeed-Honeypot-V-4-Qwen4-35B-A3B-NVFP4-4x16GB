#!/usr/bin/env bash
# Everything, once: check the machine, build, get the model, start, ask it questions with known answers.
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/check.sh --hardware
scripts/build.sh
scripts/model.sh
scripts/start.sh
scripts/check.sh
