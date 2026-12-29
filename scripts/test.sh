#!/usr/bin/env bash
# The engine's own tests without a card (Rust, and C++ on the processor), then, with --cards, the kernel tests that need cards and no model.
source "$(dirname "$0")/env.sh"
export ONECAT_SM70_LIB_DIR="$BUILD_DIR/cpp" CARGO_TARGET_DIR="$BUILD_DIR/cargo-test" LD_LIBRARY_PATH="$BUILD_DIR/lib:$CUDA_HOME/lib64"
export CUDACXX="$CUDA_HOME/bin/nvcc" PATH="$CUDA_HOME/bin:$PATH"
build() { cmake --build "$BUILD_DIR/cpp" --target "$@" -j "$JOBS"; }
if [[ "${1:-}" == --cards ]]; then
    [[ -z "$(server_pid)" ]] || { echo 'Stop the server first.' >&2; exit 1; }
    one=(test_rope_step_rows test_qsa_fused_prep_index test_qsa_index_shard test_q4_hc_in_place test_q4_layer_programs test_q4_split_topk)
    build "${one[@]}" test_q4_tiles test_q4_links
    for t in "${one[@]}"; do echo "== $t, one card"; CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} "$BUILD_DIR/cpp/$t"; done
    echo "== test_q4_tiles, one card"
    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} "$BUILD_DIR/cpp/test_q4_tiles" --check
    echo "== test_q4_links, four cards through the computer's memory"
    ONECAT_DISABLE_NVLINK=1 "$BUILD_DIR/cpp/test_q4_links"
else
    python3 -I -B tools/test_model.py
    export CUDA_VISIBLE_DEVICES='' ONECAT_BACKEND_LIB_DIR="$BUILD_DIR/cpp"
    processor=(test_hc_m8_weights test_hc_tiles test_host_sum_cpu test_q4_dcp_layout test_qsa_page_order)
    build "${processor[@]}"
    for t in "${processor[@]}"; do echo "== $t"; "$BUILD_DIR/cpp/$t"; done
    cargo test --manifest-path engine/crates/Cargo.toml --locked --workspace -j "$JOBS"
fi
