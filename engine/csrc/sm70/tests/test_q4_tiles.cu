// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The query tiles of an eight-row round alone, on one V100: no weights, no second card. The old
// attention and the tiles must write the same bytes for each length and page layout. The whole
// layer on four cards is test_q4_layer_programs --attention; run_q4_tiles.sh puts this program
// under the race checker, which cannot follow the exchanges between cards there.
//   test_q4_tiles           descriptors only, no card
//   test_q4_tiles --check   the comparison, one visible V100
//   test_q4_tiles --known-race   one small program with a race, to show that the checker sees one
#include "moe_nvfp4_fixture.cuh"

#include "onecat/ops_attention.h"
#include "onecat/ops_dcp_tiles.h"
#include "runtime/launch_checks.hpp"

#include <cstring>
#include <vector>

using namespace moe_fixture;

namespace {
constexpr int kRows = 8, kHeads = 4, kDim = 256, kPages = 128, kCacheRows = 65 * 16;
constexpr size_t kSlice = kRows * kHeads * kDim * 2;      // FP16 output of one peer
constexpr size_t kSlot = kSlice + kRows * kHeads * 4;     // and its LSE
constexpr size_t kSplits = kRows * 8 * 16 * 257 * 4;

enum class Pages { Full, OneTile, TwoTiles, Uneven, Dummy };
struct Case {
  int length;
  Pages pages;
  const char* name;
};
// The lengths where the number of pages or splits changes, and every page layout of the replay.
constexpr Case kCases[] = {
    {8, Pages::Full, "full"},       {9, Pages::Full, "full"},
    {16, Pages::Full, "full"},      {17, Pages::Full, "full"},
    {255, Pages::Full, "full"},     {256, Pages::Full, "full"},
    {257, Pages::Full, "full"},     {512, Pages::Full, "full"},
    {513, Pages::Full, "full"},     {1500, Pages::Full, "full"},
    {2041, Pages::Full, "full"},    {2048, Pages::Full, "full"},
    {1024, Pages::OneTile, "one"},  {1024, Pages::TwoTiles, "two"},
    {1024, Pages::Dummy, "dummy"},  {1500, Pages::Uneven, "uneven"},
    {2048, Pages::Uneven, "uneven"}};

// As Step::reset in q4_round_attention.cuh.
int page(Pages pages, int i) {
  switch (pages) {
    case Pages::Full: return i;
    case Pages::OneTile: return i % 16 < 12 ? -1 : i;
    case Pages::TwoTiles: return i % 16 < 8 ? -1 : i;
    case Pages::Uneven: return 2 * (i % 64) + i / 64;
    case Pages::Dummy: return i < 60 && i % 5 == 1 ? kPages : i;
  }
  std::abort();
}

// Row `token` of the last eight looks at the keys before it, on the pages its card holds.
bool sees_a_key(const Case& c, int rank, int token) {
  for (int i = 0; i * 16 < c.length - kRows + token + 1; ++i) {
    const int b = page(c.pages, i);
    if (b == kPages || (b >= 0 && b % 2 == rank)) return true;
  }
  return false;
}

struct Memory {
  void *q, *k, *v, *ks, *vs, *blocks, *length, *starts, *positions, *local, *splits;
};

// As Attention::forward in q4_round_attention.cuh.
OnecatDcpPagedLseDesc describe(const Memory& m, int rank) {
  OnecatDcpPagedLseDesc d{};
  d.q = m.q;
  d.k_cache = m.k;
  d.v_cache = m.v;
  d.k_scales = static_cast<float*>(m.ks);
  d.v_scales = static_cast<float*>(m.vs);
  d.block_table = static_cast<int*>(m.blocks);
  d.seq_lens = static_cast<int*>(m.length);
  d.query_start_loc = static_cast<int*>(m.starts);
  d.query_positions = static_cast<int*>(m.positions);
  d.out_local = m.local;
  d.lse_local = reinterpret_cast<float*>(static_cast<uint8_t*>(m.local) + kSlice);
  d.workspace = m.splits;
  d.workspace_bytes = kSplits;
  d.peer_stride_bytes = kSlot;
  d.num_seqs = d.num_kv_heads = 1;
  d.num_tokens = d.max_q_len = kRows;
  d.max_kv_len = 2048;
  d.max_blocks_per_seq = kPages;
  d.dcp_size = 2;
  d.dcp_rank = rank;
  d.virtual_dummy_block = kPages;
  d.phys_dummy_block = kPages / 2;
  d.local_q_heads = kHeads;
  d.head_dim = kDim;
  d.block_size = 16;
  d.softmax_scale = 1.f / 16;
  d.kv_codec = ONECAT_KV_INT8_PER_TOKEN_HEAD;
  d.is_causal = true;
  return d;
}

int inspect() {
  alignas(16) char mem[16];
  const Memory m{mem, mem, mem, mem, mem, mem, mem, mem, mem, mem, mem};
  for (int rank : {0, 1}) {
    const auto d = describe(m, rank);
    CHECK_OK(onecat::preflight::dense(&d));
    CHECK_OK(onecat::preflight::tiles(&d));
  }
  int rows = 0;
  for (const Case& c : kCases)
    for (int row = 0; row < 2 * 2 * kRows * kHeads; ++row)
      rows += sees_a_key(c, row % 2, row / 2 / kHeads % kRows);
  std::printf("TILES INSPECT PASS, no card used, %d rows of numbers to come\n", rows);
  return 0;
}

// Every thread writes the same word and reads it without a barrier. The name begins like the real
// program's, so that the checker's filter by name takes both.
__global__ void dcp_query_tiles_known_race(int* out) {
  __shared__ volatile int word;
  word = threadIdx.x;
  out[threadIdx.x] = word;
}

int known_race() {
  int* out = nullptr;
  CHECK_CU(cudaMalloc(&out, 256 * sizeof(int)));
  dcp_query_tiles_known_race<<<1, 256>>>(out);
  CHECK_CU(cudaGetLastError());
  CHECK_CU(cudaDeviceSynchronize());
  CHECK_CU(cudaFree(out));
  std::puts("KNOWN RACE RAN");
  return 0;
}

int check() {
  int cards = 0;
  CHECK_CU(cudaGetDeviceCount(&cards));
  OnecatDeviceInfo info{};
  CHECK_OK(onecat_device_query(0, &info));
  if (cards != 1 || info.sm_major != 7 || info.sm_minor != 0) {
    std::fprintf(stderr, "[FAIL] one visible V100 is needed\n");
    return 1;
  }
  CHECK_CU(cudaSetDevice(0));
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  int wrong = 0, rows = 0;
  {
    DevBuf q(sess, 2 * kSlice), k(sess, kCacheRows * kDim), v(sess, kCacheRows * kDim),
        ks(sess, kCacheRows * 4), vs(sess, kCacheRows * 4), blocks(sess, kPages * 4),
        length(sess, 4), starts(sess, 8), positions(sess, kRows * 4), local(sess, 2 * kSlot),
        splits(sess, kSplits);
    const Memory m{q.ptr,      k.ptr,      v.ptr,         ks.ptr,    vs.ptr,    blocks.ptr,
                   length.ptr, starts.ptr, positions.ptr, local.ptr, splits.ptr};
    fill_uniform<__half>(q.ptr, q.bytes / 2, -1.f, 1.f);
    fill_bytes(k.ptr, k.bytes);
    fill_bytes(v.ptr, v.bytes);
    fill_uniform<float>(ks.ptr, kCacheRows, .004f, .02f);
    fill_uniform<float>(vs.ptr, kCacheRows, .004f, .02f);
    const int first[2] = {0, kRows};
    CHECK_CU(cudaMemcpy(starts.ptr, first, sizeof first, cudaMemcpyHostToDevice));
    CHECK_CU(cudaDeviceSynchronize());
    std::vector<uint8_t> out[2] = {std::vector<uint8_t>(local.bytes), std::vector<uint8_t>(local.bytes)};
    for (const Case& c : kCases) {
      int table[kPages], place[kRows];
      for (int i = 0; i < kPages; ++i) table[i] = page(c.pages, i);
      for (int i = 0; i < kRows; ++i) place[i] = c.length - kRows + i;
      CHECK_CU(cudaMemcpy(blocks.ptr, table, sizeof table, cudaMemcpyHostToDevice));
      CHECK_CU(cudaMemcpy(positions.ptr, place, sizeof place, cudaMemcpyHostToDevice));
      CHECK_CU(cudaMemcpy(length.ptr, &c.length, 4, cudaMemcpyHostToDevice));
      for (int rank : {0, 1}) {
        const auto d = describe(m, rank);
        for (int tiles : {0, 1}) {
          // Another fill for each program: a byte that one of them leaves alone differs.
          fill_device(local.ptr, tiles ? 0xa5 : 0x5a, local.bytes);
          fill_device(splits.ptr, tiles ? 0xa5 : 0x5a, splits.bytes);
          CHECK_OK(tiles ? onecat_attn_dcp_paged_lse_tiles(sess, &d, stream)
                         : onecat_attn_dcp_paged_lse(sess, &d, stream));
          CHECK_CU(cudaDeviceSynchronize());
          CHECK_CU(cudaMemcpy(out[tiles].data(), local.ptr, local.bytes, cudaMemcpyDeviceToHost));
        }
        size_t bad = 0;
        for (size_t i = 0; i < local.bytes; ++i) bad += out[0][i] != out[1][i];
        // Zeros and NaN would be equal too: each row that sees a key must hold real numbers.
        for (int row = 0; row < 2 * kRows * kHeads; ++row) {
          if (!sees_a_key(c, rank, row / kHeads % kRows)) continue;
          uint16_t half[kDim];
          const size_t peer = row / (kRows * kHeads), place_in_peer = row % (kRows * kHeads);
          std::memcpy(half, out[1].data() + peer * kSlot + place_in_peer * sizeof half, sizeof half);
          if (!output_is_comparable(half, kDim)) {
            std::fprintf(stderr, "[FAIL] kv=%d pages=%s rank=%d row=%d: zeros or no numbers\n",
                         c.length, c.name, rank, row);
            ++wrong;
          }
          ++rows;
        }
        if (bad) {
          std::fprintf(stderr, "[FAIL] kv=%d pages=%s rank=%d: %zu bytes differ\n", c.length,
                       c.name, rank, bad);
          ++wrong;
        }
      }
    }
  }
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  if (wrong) return 1;
  std::printf("TILES PASS %zu cases on both ranks of a pair, same bytes as the old attention, "
              "%d rows of numbers\n", sizeof kCases / sizeof *kCases, rows);
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 1) return inspect();
  if (argc == 2 && !std::strcmp(argv[1], "--check")) return check();
  if (argc == 2 && !std::strcmp(argv[1], "--known-race")) return known_race();
  std::fprintf(stderr, "usage: test_q4_tiles [--check|--known-race]\n");
  return 2;
}
