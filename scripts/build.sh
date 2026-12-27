#!/usr/bin/env bash
# Builds the kernel library and the server from engine/ into $BUILD_DIR. Touches no card.
source "$(dirname "$0")/env.sh"
missing=()
"$CUDA_HOME/bin/nvcc" --version 2>/dev/null | grep -qF 'release 12.8,' || missing+=("CUDA toolkit 12.8 (set CUDA_HOME)")
for program in cmake ninja g++ cargo; do command -v "$program" > /dev/null || missing+=("$program"); done
if (( ${#missing[@]} )); then
    printf 'Missing: %s\n' "${missing[@]}" >&2
    exit 1
fi
export CUDACXX="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
mkdir -p "$BUILD_DIR/lib"
cmake -S engine/csrc/sm70 -B "$BUILD_DIR/cpp" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DCUDAToolkit_ROOT="$CUDA_HOME"
cmake --build "$BUILD_DIR/cpp" --target 1cat_sm70 test_abi_layout -j "$JOBS"
ctest --test-dir "$BUILD_DIR/cpp" -R test_abi_layout --output-on-failure
export ONECAT_SM70_LIB_DIR="$BUILD_DIR/cpp" ONECAT_RELEASE_BUILD=1 CARGO_TARGET_DIR="$BUILD_DIR/cargo"
(cd engine && cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat -j "$JOBS")
g++ -std=c++17 -O2 -shared -fPIC -I"$CUDA_HOME/include" tools/hold16.cpp -o "$BUILD_DIR/lib/libhold16.so" -ldl -pthread
ln -sfn ../cpp/lib1cat_sm70.so "$BUILD_DIR/lib/lib1cat_sm70.so"
echo "Built $ONECAT and $BUILD_DIR/cpp/lib1cat_sm70.so."
