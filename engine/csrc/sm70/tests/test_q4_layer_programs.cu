// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The small programs of a Qwen4 decode layer (small_program = 1 of the
// hyper-connection step, the experts' gate and up step and the GDN verify step)
// against the programs they replace: same bytes out, and the time of a layer.
//
// Default and --time use one card and emulate peers. --four and --attention
// run complete three-layer graphs with the real four-way exchanges.
//
//   test_q4_layer_programs [--time | --spoil hc|w13|gdn] [--device N]
//   --four | --attention | --join PACK INDEX  four-card replay
//   --inspect[-attention|-join] PACK INDEX  check pack and dispatch without CUDA

#include "moe_nvfp4_fixture.cuh"
#include "q4_route.h"
#include "runtime/launch_checks.hpp"

#include "kernels/moe/skinny_moe_nvfp4_split.cuh"
#include "kernels/norm_quant/hc_common.cuh"
#include "runtime/internal.hpp"

#include "onecat/comm.h"
#include "onecat/ops_dcp_tiles.h"
#include "onecat/ops_step_rows.h"
#include "runtime/graph_timing.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace moe_fixture;
#include "q4_round_buffers.cuh"
namespace check = onecat::preflight;
using onecat::sm70::hc_detail::Hcx1HopArgs;
using onecat::sm70::hc_detail::launch_hcx_1hop_m8;

// config.json of Qwen4-35B-A3B, and its four-card share
constexpr int kH = 2048, kHyper = 4 * kH;
constexpr int kExperts = 256, kTopK = 8, kInter = 512 / 4;
constexpr int kKHeads = 16 / 4, kVHeads = 32 / 4;
constexpr int kQkv = 2 * kKHeads * 128 + kVHeads * 128, kZ = kVHeads * 128;
constexpr int kRows = 8;
constexpr float kEps = 1e-6f;

// Rings of 8-row steps (nvlink_p2p_ll.cu: kArM8Bytes, kLoraM8Bytes, kHbM8Bytes).
constexpr size_t kArBytes = 655360, kLoraBytes = 65536, kHbBytes = 163840;
constexpr int kBlocks = 64;

// The choice of program, settled when this file compiles: off never takes the
// small one; on takes it for the shapes of one chat's round and for no other.
constexpr bool hc_choice_is_right() {
  using onecat::sm70::hc_detail::hcx_1hop_takes_small_program;
  for (int mode : {0, 1, 3, 4}) {
    for (int rows : {1, 8, 9, 64}) {
      if (hcx_1hop_takes_small_program(0, mode, rows)) return false;
      using onecat::sm70::hc_detail::hcx_1hop_takes_overlap;
      for (int program : {0, 1, 2, 3}) {
        const bool overlap = program == 2 && rows == 8 && (mode == 1 || mode == 3);
        if (hcx_1hop_takes_overlap(program, mode, rows) != overlap) return false;
      }
      const bool every_layer = (mode == 1 || mode == 3);
      if (hcx_1hop_takes_small_program(1, mode, rows) !=
          (every_layer && rows <= 8))
        return false;
    }
  }
  return true;
}
static_assert(hc_choice_is_right());
constexpr bool w13_choice_is_right() {
  using onecat::sm70::nvfp4_moe_detail::w13_takes_small_program;
  return !w13_takes_small_program(0, 1) && !w13_takes_small_program(0, 8) &&
         w13_takes_small_program(1, 1) && w13_takes_small_program(1, 8) &&
         !w13_takes_small_program(1, 9) && !w13_takes_small_program(1, 512);
}
static_assert(w13_choice_is_right());

struct Small {
  int hc, w13, gdn;
};

// Values of the three peers for the step that comes next, in its ring page.
__global__ void other_cards_kernel(uint4* ar, uint4* lora, uint4* hb,
                                   const uint32_t* seq, int rank,
                                   uint32_t seed) {
  constexpr int kArU4 = 3 * kBlocks * 32, kHbU4 = 3 * kBlocks * 8;
  constexpr int kLoraU4 = 3 * 8 * 8, kInjU4 = 3;
  const int id = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const uint32_t page = (*seq + 1u) & 3u;
  uint4* dst = nullptr;
  int k = id;
  if (k < kArU4) {
    const int src = rank ^ (k / (kBlocks * 32) + 1);
    dst = ar + page * (4u * kBlocks * 32u) + src * kBlocks * 32 +
          k % (kBlocks * 32);
  } else if ((k -= kArU4) < kHbU4) {
    const int src = rank ^ (k / (kBlocks * 8) + 1);
    dst = hb + page * (4u * kBlocks * 8u) + src * kBlocks * 8 +
          k % (kBlocks * 8);
  } else if ((k -= kHbU4) < kLoraU4) {
    const int src = rank ^ (k / 64 + 1);
    dst = lora + page * 512u +
          onecat::sm70::hc_detail::hcx_lora_off_u4((k >> 3) & 7,
                                                   src * 8 + (k & 7));
  } else if ((k -= kLoraU4) < kInjU4) {
    dst = lora + page * 512u +
          onecat::sm70::hc_detail::hcx_inj_off_u4(rank ^ (k + 1));
  } else {
    return;
  }
  // FP16 of magnitude 0.0078 .. 0.125: never the "not here yet" word 0x7f7f
  uint4 v;
  uint32_t* const w = &v.x;
  for (int j = 0; j < 4; ++j) {
    const uint32_t r = static_cast<uint32_t>(
        mix64((static_cast<uint64_t>(seed) << 34) + id * 4 + j));
    w[j] = 0x20002000u + (r & 0x8fff8fffu);
  }
  *dst = v;
}

#include "q4_layer_core.cuh"

struct Layer : LayerCore {
  // hyper-connection
  DevBuf ar, lora, hb, peer_ar, peer_lora, peer_hb, sq, dpart, bar, seq;
  DevBuf res, res_out, inj, inj_out, blk, partial, ox, nw;
  DevBuf wd[2], wi[2], wu[2], ocodes, oscales;
  static constexpr size_t kPackU4 = 64u * 8 * 4 * 32 * 16;  // 1 MiB
  explicit Layer(OnecatSession s, OnecatStream st, bool from_pack = false,
                 size_t panels = 1)
      : LayerCore(s, st, panels),
        ar(s, kArBytes), lora(s, kLoraBytes), hb(s, kHbBytes),
        peer_ar(s, 3 * kArBytes), peer_lora(s, 3 * kLoraBytes),
        peer_hb(s, 3 * kHbBytes), sq(s, 65536), dpart(s, 1u << 20), bar(s, 64),
        seq(s, 16), res(s, kRows * kHyper * 2), res_out(s, kRows * kHyper * 2),
        inj(s, kRows * 4 * 2), inj_out(s, kRows * 4 * 2), blk(s, kRows * kH * 2),
        partial(s, kRows * kH * 2), ox(s, kRows * kZ * 2), nw(s, kHyper * 2),
        wd{{s, kPackU4}, {s, kPackU4}}, wi{{s, 16384}, {s, 16384}},
        wu{{s, kPackU4}, {s, kPackU4}}, ocodes(s, 64u * 64 * 32 * 16),
        oscales(s, 8u * kH * 2) {
    if (!s) return;
    if (from_pack) {
      fill_device(router_scratch.ptr, 0, router_scratch.bytes);
      fill_device(counters.ptr, 0, counters.bytes);
      const int32_t one = 1;
      CHECK_CU(cudaMemcpy(state_slot.ptr, &one, 4, cudaMemcpyHostToDevice));
      return;
    }
    const auto half_uniform = [](DevBuf& d, float lo, float hi) {
      fill_uniform<__half>(d.ptr, d.bytes / 2, lo, hi);
    };
    half_uniform(res, -1.f, 1.f);
    half_uniform(inj, -1.f, 1.f);
    half_uniform(blk, -1.f, 1.f);
    half_uniform(partial, -.25f, .25f);
    half_uniform(ox, -.3f, .3f);
    half_uniform(nw, -.25f, .25f);
    for (int i = 0; i < 2; ++i) {
      half_uniform(wd[i], -.15f, .15f);
      half_uniform(wi[i], -.1f, .1f);
      half_uniform(wu[i], -.15f, .15f);
    }
    fill_bytes(ocodes.ptr, ocodes.bytes);
    half_uniform(oscales, -.002f, .002f);
    half_uniform(rw, -.1f, .1f);
    half_uniform(sw, -.05f, .05f);
    half_uniform(down_w, -.05f, .05f);
    half_uniform(gate_w, -.05f, .05f);
    fill_bytes(w13.ptr, w13.bytes);
    fill_scale_bytes(s13.ptr, s13.bytes);
    fill_uniform<float>(g13.ptr, kExperts, .002f, .015f);
    fill_bytes(w2.ptr, w2.bytes);
    fill_scale_bytes(s2.ptr, s2.bytes);
    fill_uniform<float>(g2.ptr, kExperts, .002f, .015f);
    fill_bytes(in_codes.ptr, in_codes.bytes);
    half_uniform(in_scales, .0001f, .0004f);
    half_uniform(ba_w, -.05f, .05f);
    half_uniform(qkv, -.6f, .6f);
    half_uniform(z, -.6f, .6f);
    half_uniform(b, -.6f, .6f);
    half_uniform(a, -.6f, .6f);
    half_uniform(cw, -.24f, .24f);
    half_uniform(cb, -.03f, .03f);
    half_uniform(norm, .85f, 1.15f);
    fill_uniform<float>(alog.ptr, kVHeads, -1.9f, -1.1f);
    fill_uniform<float>(dtb.ptr, kVHeads, -.2f, .2f);
    CHECK_CU(cudaDeviceSynchronize());
    fill_device(router_scratch.ptr, 0, router_scratch.bytes);
    fill_device(counters.ptr, 0, counters.bytes);
    const int32_t one = 1;
    CHECK_CU(cudaMemcpy(state_slot.ptr, &one, 4, cudaMemcpyHostToDevice));
  }


  // ---- hyper-connection -----------------------------------------------------
  std::vector<Watched> hc_watched() {
    return {{"residual", res_out.ptr, res_out.bytes},
            {"block input", blk.ptr, blk.bytes},
            {"injection", inj_out.ptr, inj_out.bytes},
            {"own sum ring", ar.ptr, ar.bytes},
            {"own low-rank ring", lora.ptr, lora.bytes},
            {"own output ring", hb.ptr, hb.bytes},
            {"sums pushed to the peers", peer_ar.ptr, peer_ar.bytes},
            {"low-rank pushed to the peers", peer_lora.ptr, peer_lora.bytes},
            {"output pushed to the peers", peer_hb.ptr, peer_hb.bytes},
            {"squares", sq.ptr, sq.bytes},
            {"low-rank parts", dpart.ptr, dpart.bytes},
            {"barrier words", bar.ptr, bar.bytes},
            {"epoch", seq.ptr, seq.bytes}};
  }
  void hc_reset() {
    for (DevBuf* d : {&ar, &lora, &hb, &peer_ar, &peer_lora, &peer_hb})
      fill_device(d->ptr, 0x7f, d->bytes);
    for (DevBuf* d : {&sq, &dpart, &bar, &seq, &res_out, &blk, &inj_out})
      fill_device(d->ptr, 0, d->bytes);
  }
  Hcx1HopArgs hc_args(int mode, int rows, int rank, bool nw_full,
                      const void* p0) {
    Hcx1HopArgs h{};
    const int w = (mode == 1) ? 0 : 1;
    h.p0 = static_cast<const half*>(p0);
    h.res = static_cast<const half*>(res.ptr);
    h.inj = static_cast<const half*>(inj.ptr);
    h.nw = static_cast<const half*>(nw.ptr);
    h.nw_full = nw_full ? 1 : 0;
    h.eps = kEps;
    h.wd_fp16 = static_cast<const uint4*>(wd[w].ptr);
    h.inj_w = static_cast<const half*>(wi[w].ptr);
    h.wu_fp16 = static_cast<const uint4*>(wu[w].ptr);
    h.res_out = static_cast<half*>(res_out.ptr);
    h.blk_out = static_cast<half*>(blk.ptr);
    h.inj_out = static_cast<half*>(inj_out.ptr);
    h.sq = static_cast<float*>(sq.ptr);
    h.dpart = static_cast<float*>(dpart.ptr);
    h.bar = static_cast<uint32_t*>(bar.ptr);
    h.seq = static_cast<uint32_t*>(seq.ptr);
    for (int q = 0; q < 4; ++q) {
      const auto ring = [&](DevBuf& own, DevBuf& peers) {
        return reinterpret_cast<uint4*>(
            q == 0 ? static_cast<uint8_t*>(own.ptr)
                   : static_cast<uint8_t*>(peers.ptr) + (q - 1) * own.bytes);
      };
      h.ar[rank ^ q] = ring(ar, peer_ar);
      h.lora[rank ^ q] = ring(lora, peer_lora);
      h.hb[rank ^ q] = ring(hb, peer_hb);
    }
    h.rank = rank;
    h.M = rows;
    h.oproj_codes = static_cast<const uint4*>(ocodes.ptr);
    h.oproj_scales = static_cast<const half*>(oscales.ptr);
    return h;
  }
  void other_cards(int rank, uint32_t seed) {
    other_cards_kernel<<<32, 256, 0, cs>>>(
        static_cast<uint4*>(ar.ptr), static_cast<uint4*>(lora.ptr),
        static_cast<uint4*>(hb.ptr), static_cast<const uint32_t*>(seq.ptr),
        rank, seed);
    CHECK_CU(cudaGetLastError());
  }


  // One GDN layer of a writing round, in the order of layers.rs.
  void layer(int rank, Small s, uint32_t seed) {
    in_proj(kRows, blk.ptr);
    verify(kRows, true, s.gdn);
    other_cards(rank, seed);
    CHECK_OK(launch_hcx_1hop_m8(hc_args(1, kRows, rank, true, gdn_out.ptr), 1,
                                s.hc, cs));
    router(kRows, blk.ptr);
    gate_up(kRows, blk.ptr, s.w13);
    down(kRows, blk.ptr);
    other_cards(rank, seed + 1);
    CHECK_OK(launch_hcx_1hop_m8(hc_args(3, kRows, rank, true, moe_out.ptr), 3,
                                s.hc, cs));
  }
};

#include "q4_round_weights.cuh"
#include "q4_round_attention.cuh"
#include "q4_round_replay.cuh"

size_t compare_hc(Layer& l, bool spoil) {
  size_t bad = 0, cases = 0;
  const std::vector<Watched> w = l.hc_watched();
  for (int mode : {1, 3}) {
    for (int rank = 0; rank < 4; ++rank) {
      for (int rows = 1; rows <= kRows; ++rows) {
        const bool nw_full = (rows + rank) % 3 != 0;
        std::vector<std::vector<uint8_t>> out[2];
        for (int small = 0; small < 2; ++small) {
          l.hc_reset();
          if (spoil && small == 1) flip_bit(l.wd[mode == 1 ? 0 : 1].ptr, 1001);
          // five steps: every page of the rings, and one a second time
          for (uint32_t step = 0; step < 5; ++step) {
            l.other_cards(rank, 100 * step + 1);
            CHECK_OK(launch_hcx_1hop_m8(
                l.hc_args(mode, rows, rank, nw_full,
                          mode == 1 ? l.ox.ptr : l.partial.ptr),
                mode, small, l.cs));
          }
          l.sync();
          out[small] = read_all(w);
          if (spoil && small == 1) flip_bit(l.wd[mode == 1 ? 0 : 1].ptr, 1001);
        }
        std::vector<uint8_t> used(out[0][1].begin(),
                                  out[0][1].begin() + rows * kH * 2);
        require_comparable(used, "hyper-connection output");
        char what[96];
        std::snprintf(what, sizeof what, "hc mode %d rank %d rows %d", mode,
                      rank, rows);
        bad += count_differences(w, out[0], out[1], what);
        ++cases;
      }
    }
  }
  std::printf("hc: %zu cases of 5 steps, %zu bytes differ\n", cases, bad);
  return bad;
}

size_t compare_w13(Layer& l, bool spoil) {
  size_t bad = 0, cases = 0;
  DevBuf x(l.sess, kRows * kH * 2);
  for (int round = 0; round < 4; ++round) {
    for (int rows = 1; rows <= kRows; ++rows) {
      g_seed = 9000 + round * 10 + rows;
      fill_uniform<__half>(x.ptr, kRows * kH, -1.f, 1.f);
      CHECK_CU(cudaDeviceSynchronize());
      l.router(rows, x.ptr);
      l.sync();
      const std::vector<Watched> w = {
          {"expert activations", l.slots.ptr, l.slots.bytes}};
      std::vector<std::vector<uint8_t>> out[2];
      for (int small = 0; small < 2; ++small) {
        fill_device(l.slots.ptr, 0xff, l.slots.bytes);
        int32_t first_expert = 0;
        CHECK_CU(cudaMemcpy(&first_expert, l.gids.ptr, 4,
                            cudaMemcpyDeviceToHost));
        const size_t at = static_cast<size_t>(first_expert) *
                              (Layer::kW13 / kExperts) + 77;
        if (spoil && small == 1) flip_bit(l.w13.ptr, at);
        l.gate_up(rows, x.ptr, small);
        l.sync();
        out[small] = read_all(w);
        if (spoil && small == 1) flip_bit(l.w13.ptr, at);
      }
      std::vector<uint8_t> used(
          out[0][0].begin(), out[0][0].begin() + rows * kTopK * kInter * 2);
      require_comparable(used, "expert activations");
      char what[64];
      std::snprintf(what, sizeof what, "w13 routing %d rows %d", round, rows);
      bad += count_differences(w, out[0], out[1], what);
      ++cases;
    }
  }
  std::printf("w13: %zu cases, %zu bytes differ\n", cases, bad);
  return bad;
}

// The reference commits the first eight into its one live state only
// when the prefix reaches the second panel. Compare every output as well
// as the state and next round after committing exactly 1..16 inputs.
size_t compare_wide(Layer& l, bool spoil) {
  size_t bad = 0;
  const std::vector<Watched> w = {{"output", l.gdn_out.ptr, l.gdn_out.bytes},
      {"conv", l.cstate.ptr, l.cstate.bytes}, {"state", l.sstate.ptr, l.sstate.bytes}};
  for (int n = 1; n <= 16; ++n) {
    auto run = [&](int prior, int rows, int side, int program, int start) {
      l.gdn_round(prior, rows, side);
      l.verify(rows, true, program, true, start);
      l.sync();
    };
    l.gdn_reset();
    run(0, 8, 0, 0, 0);
    run(8, 8, 1, 0, 8);
    const auto outputs = read_all(w);
    require_comparable(outputs[0], "two normal verifies");
    if (n <= 8) {
      l.gdn_reset();
      run(0, 8, 0, 0, 0);
    }
    run(n > 8 ? n - 8 : n, 0, n > 8 ? 0 : 1, 0, 0);
    const auto states = read_all(w);
    run(0, 8, 0, 0, 0);
    const auto next = read_all(w);
    l.gdn_reset();
    run(0, 16, 0, 2, 0);
    auto wide = read_all(w);
    if (spoil && n == 16) wide[0].back() ^= 1;
    const std::string tag = "prefix " + std::to_string(n);
    bad += count_differences({w[0]}, {outputs[0]}, {wide[0]}, tag);
    run(n, 8, 1, 2, 0);
    const auto committed = read_all(w);
    bad += count_differences({w[1], w[2]}, {states[1], states[2]},
                             {committed[1], committed[2]}, tag);
    auto first = w[0];
    first.bytes /= 2;
    bad += count_differences({first}, {next[0]}, {committed[0]}, tag);
    l.gdn_reset();
    run(0, 16, 0, 2, 0);
    run(n, 0, 1, 2, 0);
    const auto flushed = read_all(w);
    bad += count_differences({w[1], w[2]}, {states[1], states[2]},
                             {flushed[1], flushed[2]}, tag + " flush");
  }
  std::printf("wide: 16 prefixes, %zu bytes differ\n", bad);
  return bad;
}

size_t compare_gdn(Layer& l, bool spoil) {
  size_t bad = 0, cases = 0;
  // accepted rows of the round before, new rows: every count of both
  std::vector<std::pair<int, int>> rounds = {{0, 8}};
  for (int accepted = 1; accepted <= 8; ++accepted)
    rounds.push_back({std::min(accepted, rounds.back().second), 9 - accepted});
  for (int accepted = 1; accepted <= 8; ++accepted) {
    rounds.push_back({1, 8});
    rounds.push_back({accepted, 8});
  }
  const std::vector<Watched> w = l.gdn_watched();
  for (bool sigmoid_gate : {true, false}) {
    std::vector<std::vector<std::vector<uint8_t>>> out[2];
    for (int small = 0; small < 2; ++small) {
      l.gdn_reset();
      if (spoil && small == 1) flip_bit(l.cw.ptr, 4 * kQkv + 33);
      for (size_t r = 0; r < rounds.size(); ++r) {
        g_seed = 5000 + static_cast<uint32_t>(r) * 10;
        for (DevBuf* d : {&l.qkv, &l.z, &l.b, &l.a})
          fill_uniform<__half>(d->ptr, d->bytes / 2, -.6f, .6f);
        CHECK_CU(cudaDeviceSynchronize());
        l.gdn_round(rounds[r].first, rounds[r].second, static_cast<int>(r & 1));
        l.verify(rounds[r].second, sigmoid_gate, small);
        l.sync();
        out[small].push_back(read_all(w));
      }
      if (spoil && small == 1) flip_bit(l.cw.ptr, 4 * kQkv + 33);
    }
    for (size_t r = 0; r < rounds.size(); ++r) {
      std::vector<uint8_t> used(
          out[0][r][0].begin(),
          out[0][r][0].begin() + rounds[r].second * kZ * 2);
      require_comparable(used, "GDN output");
      char what[96];
      std::snprintf(what, sizeof what,
                    "gdn %s gate, round %zu (%d accepted, %d rows)",
                    sigmoid_gate ? "sigmoid" : "silu", r, rounds[r].first,
                    rounds[r].second);
      bad += count_differences(w, out[0][r], out[1][r], what);
      ++cases;
    }
  }
  std::printf("gdn: %zu rounds, %zu bytes differ\n", cases, bad);
  return bad;
}

// Four layers in one graph (one per ring page), so that a layer starts with the
// instruction cache its predecessor left behind, as in a round.
void time_layers(Layer& l) {
  constexpr int kLayers = 4, kLaunches = 60, kLaps = 7;
  struct Arm {
    const char* name;
    Small s;
    OnecatGraphCache cache;
    std::vector<double> us;
  };
  Arm arms[] = {{"today", {0, 0, 0}, nullptr, {}},
                {"hc", {1, 0, 0}, nullptr, {}},
                {"hc + w13", {1, 1, 0}, nullptr, {}},
                {"hc + w13 + gdn", {1, 1, 1}, nullptr, {}},
                {"w13 only", {0, 1, 0}, nullptr, {}},
                {"gdn only", {0, 0, 1}, nullptr, {}}};
  l.gdn_reset();
  l.hc_reset();
  l.gdn_round(5, kRows, 0);
  OnecatEvent ev_a = nullptr, ev_b = nullptr;
  CHECK_OK(onecat_event_create(l.sess, true, &ev_a));
  CHECK_OK(onecat_event_create(l.sess, true, &ev_b));
  for (Arm& arm : arms) {
    const auto launch = [&] {
      for (uint32_t i = 0; i < kLayers; ++i) l.layer(0, arm.s, 10 * i);
    };
    launch();
    CHECK_OK(onecat_stream_sync(l.stream));
    CHECK_OK(onecat_graph_cache_create(l.sess, &arm.cache));
    CHECK_OK(onecat_graph_begin_capture(arm.cache, l.stream));
    launch();
    CHECK_OK(onecat_graph_end_capture(arm.cache, 1, l.stream));
  }
  const auto median_us = [&](Arm& arm) {
    std::vector<double> us;
    for (int i = 0; i < kLaunches; ++i) {
      CHECK_OK(onecat_event_record(ev_a, l.stream));
      CHECK_OK(onecat_graph_launch(arm.cache, 1, l.stream));
      CHECK_OK(onecat_event_record(ev_b, l.stream));
      CHECK_OK(onecat_event_sync(ev_b));
      float t = 0;
      CHECK_OK(onecat_event_elapsed_us(ev_a, ev_b, &t));
      us.push_back(t / kLayers);
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
  };
  constexpr int kArms = sizeof arms / sizeof arms[0];
  for (int lap = 0; lap < kLaps; ++lap) {
    for (int i = 0; i < kArms; ++i) {  // there and back
      Arm& arm = arms[lap % 2 == 0 ? i : kArms - 1 - i];
      arm.us.push_back(median_us(arm));
    }
  }
  std::printf("us a layer, median of %d graphs of %d layers, %d laps\n",
              kLaunches, kLayers, kLaps);
  for (Arm& arm : arms) {
    std::printf("%-16s", arm.name);
    for (double u : arm.us) std::printf(" %7.2f", u);
    const auto against = [&](const Arm& other, const char* name) {
      int shorter = 0;
      double sum = 0;
      for (int lap = 0; lap < kLaps; ++lap) {
        sum += arm.us[lap] - other.us[lap];
        shorter += arm.us[lap] < other.us[lap];
      }
      std::printf("  | against %s %+6.2f, shorter in %d of %d laps",
                  name, sum / kLaps, shorter, kLaps);
    };
    against(arms[0], "today");
    if (&arm == &arms[2] || &arm == &arms[3]) against((&arm)[-1], "the row above");
    std::printf("\n");
    onecat_graph_cache_destroy(arm.cache);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 4) {
    using namespace round_replay;
    const std::string cmd = argv[1];
    if (cmd == "--inspect") return inspect(argv[2], argv[3], Trial::Hc);
    if (cmd == "--inspect-attention") return inspect(argv[2], argv[3], Trial::Tiles);
    if (cmd == "--inspect-join") return inspect(argv[2], argv[3], Trial::Join);
    if (cmd == "--four") return run_four(argv[2], argv[3]);
    if (cmd == "--attention") return run_attention(argv[2], argv[3], Trial::Tiles);
    if (cmd == "--join") return run_attention(argv[2], argv[3], Trial::Join);
  }
  std::string spoil;
  bool timing = false, wide = false;
  int device = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--spoil" && i + 1 < argc) spoil = argv[++i];
    else if (arg == "--wide") wide = true;
    else if (arg == "--time") timing = true;
    else if (arg == "--device" && i + 1 < argc) device = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
      return 2;
    }
  }
  if (!spoil.empty() && spoil != "hc" && spoil != "w13" && spoil != "gdn") {
    std::fprintf(stderr, "--spoil takes hc, w13 or gdn\n");
    return 2;
  }
  OnecatDeviceInfo info{};
  int found = 0;
  if (cudaGetDeviceCount(&found) != cudaSuccess || device >= found) {
    std::printf("SKIPPED: no card %d\n", device);
    return 77;
  }
  CHECK_OK(onecat_device_query(device, &info));
  if (info.sm_major != 7 || info.sm_minor != 0) {
    std::printf("SKIPPED: card %d is not a V100\n", device);
    return 77;
  }
  CHECK_CU(cudaSetDevice(device));
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(device, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  size_t bad = 0;
  {
    Layer l(sess, stream, false, wide ? 2 : 1);
    if (wide) {
      bad = compare_wide(l, spoil == "gdn");
      std::printf("%s\n", bad == 0 ? "PASSED" : "FAILED");
    } else if (timing) {
      time_layers(l);
    } else {
      if (spoil.empty() || spoil == "hc") bad += compare_hc(l, spoil == "hc");
      if (spoil.empty() || spoil == "w13")
        bad += compare_w13(l, spoil == "w13");
      if (spoil.empty() || spoil == "gdn")
        bad += compare_gdn(l, spoil == "gdn");
      std::printf("%s\n", bad == 0 ? "PASSED" : "FAILED");
    }
  }
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  return bad == 0 ? 0 : 1;
}
