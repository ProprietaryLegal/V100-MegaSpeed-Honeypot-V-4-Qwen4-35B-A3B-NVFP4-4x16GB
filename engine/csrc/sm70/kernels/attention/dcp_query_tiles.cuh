// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Query-parallel version of dcp_hmma_d256_kernel<INT8,true>. Each CTA
// computes eight heads of one query in one original split. Never regroup
// pages across splits or change the order of the online softmax.
#pragma once

#include "dcp_hmma_common.cuh"
#include "dcp_tile_layout.cuh"
#include "onecat/ops_dcp_tiles.h"

namespace onecat::dcp_tiles {
using namespace onecat::dcp_detail;

struct __align__(16) Scratch {
  uint32_t v[128][64];
  uint2 q[8][64];
  MmaTile8x32 score[4][32];
  __half p[8][8][36];
  float ks[128], vs[128];
  int lp[16], pb[16], count;
};
static_assert(sizeof(Scratch) <= 48 * 1024);

__device__ __forceinline__ uint2 unpack(uint32_t raw) {
  return DcpKvPrefillBuf<ONECAT_KV_INT8_PER_TOKEN_HEAD>::unpack_word(raw ^ 0x80808080u);
}

// Four warps compute up to four independent score tiles. Each lane
// holds a complete K row, consumed in increasing groups of four.
__device__ __forceinline__ void scores(Scratch& s, const OnecatDcpPagedLseDesc& d,
                                      int tile, int batch, int hi) {
  const int lane = threadIdx.x & 31;
  const int row = (lane & 3) | ((lane & 16) >> 2);
  const int k = ((lane >> 2) & 3) * 8 + row;
  const int b = batch + tile * 2 + k / 16;
  const bool live = b < s.count && s.lp[b] * 16 + k % 16 < hi;
  const int64_t slot = live ? int64_t(s.pb[b]) * 16 + k % 16 : 0;
  const int ix = tile * 32 + k;
  s.ks[ix] = live ? __ldg(d.k_scales + slot) * (d.softmax_scale * kDcpLog2E) : 0.f;
  s.vs[ix] = live ? __ldg(d.v_scales + slot) * 128.f : 1.f;
  MmaTile8x32 a;
  a.zero();
#pragma unroll 4
  for (int vec = 0; vec < 16; ++vec) {
    const uint4 kv = live ? __ldg(static_cast<const uint4*>(d.k_cache) + slot * 16 + vec)
                          : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      const uint2 q = s.q[row][swizzle_c4(row, vec * 4 + part)];
      const uint2 key = unpack(dcp_pick_u4_word(kv, part));
      a.mma_rc(q.x, q.y, key.x, key.y);
    }
  }
  s.score[tile][lane] = a;
}

// One warp per V tile, two rows per iteration. The words in a 16 B
// transaction stay together under value_word.
__device__ __forceinline__ void values(Scratch& s, const uint4* v,
                                      int tile, int batch, int hi) {
  const int lane = threadIdx.x & 31;
  const int c = lane & 15;
#pragma unroll 4
  for (int i = 0; i < 16; ++i) {
    const int k = 2 * i + lane / 16;
    const int b = batch + tile * 2 + k / 16;
    const bool live = b < s.count && s.lp[b] * 16 + k % 16 < hi;
    const int64_t slot = live ? int64_t(s.pb[b]) * 16 + k % 16 : 0;
    const int r = tile * 32 + k;
    *reinterpret_cast<uint4*>(&s.v[r][value_word(r, c * 4)]) =
        live ? __ldg(v + slot * 16 + c) : make_uint4(0, 0, 0, 0);
  }
}

// Duplicate the eight-row recurrence in each output warp so the PV
// updates never need a cross-warp barrier inside the tile loop.
__device__ __forceinline__ float update(
    const Scratch& s, int tile, int batch, int hi, int c,
    float a0, float a1, float a4, float a5, float& m, float& l, __half* dst) {
  const int b = batch + tile * 2 + c / 16;
  const int left = b < s.count ? hi - s.lp[b] * 16 - (c & 15) : 0;
  const int j = tile * 32 + c;
  const float s0 = left > 0 ? a0 * s.ks[j] : -FLT_MAX;
  const float s1 = left > 1 ? a1 * s.ks[j + 1] : -FLT_MAX;
  const float s4 = left > 4 ? a4 * s.ks[j + 4] : -FLT_MAX;
  const float s5 = left > 5 ? a5 * s.ks[j + 5] : -FLT_MAX;
  const float peak = row_reduce_max_8(fmaxf(fmaxf(s0, s1), fmaxf(s4, s5)));
  const bool has = peak > -1e30f;
  const float next = has ? fmaxf(m, peak) : m;
  const float alpha = has ? (l > 0.f ? fast_exp2(m - next) : 0.f) : 1.f;
  const float p0 = has && left > 0 ? fast_exp2(s0 - next) : 0.f;
  const float p1 = has && left > 1 ? fast_exp2(s1 - next) : 0.f;
  const float p4 = has && left > 4 ? fast_exp2(s4 - next) : 0.f;
  const float p5 = has && left > 5 ? fast_exp2(s5 - next) : 0.f;
  const float sum = row_reduce_sum_8((p0 + p1) + (p4 + p5));
  if (has) {
    l = fmaf(l, alpha, sum);
    m = next;
  }
  *reinterpret_cast<half2*>(dst + c) = __floats2half2_rn(p0 * s.vs[j], p1 * s.vs[j + 1]);
  *reinterpret_cast<half2*>(dst + c + 4) =
      __floats2half2_rn(p4 * s.vs[j + 4], p5 * s.vs[j + 5]);
  return alpha;
}

__global__ __launch_bounds__(256, 2) void dcp_query_tiles_kernel(
    OnecatDcpPagedLseDesc d, float* split_o, float* split_lse) {
  __shared__ Scratch s;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tok = blockIdx.x, sp = blockIdx.y;
  const int q0 = __ldg(d.query_start_loc);
  const int q1 = __ldg(d.query_start_loc + 1);
  const int kv = __ldg(d.seq_lens);
  const Span span = split(kv, sp);
  if (sp >= span.groups || tok < q0 || tok >= q1) return;
  const int hi = kv - q1 + tok + 1;

  // Compact in logical order, even for non-alternating pages and holes.
  if (warp == 0) {
    const int lp = span.first + lane;
    const int vb = lp < span.end && lp < d.max_blocks_per_seq
        ? __ldg(d.block_table + lp) : -1;
    const int pb = dcp_filter_block(vb, 1, 1, d.dcp_rank, d.virtual_dummy_block,
                                    d.phys_dummy_block);
    const unsigned mask = __ballot_sync(0xffffffffu, pb >= 0);
    if (pb >= 0) {
      const int i = compact_index(mask, lane);
      s.lp[i] = lp;
      s.pb[i] = pb;
    }
    if (lane == 0) s.count = __popc(mask);
  }
  const int qr = (warp / 4 * 8 + tok) * 4 + warp % 4;
  const uint4 q = __ldg(static_cast<const uint4*>(d.q) + qr * 32 + lane);
  s.q[warp][swizzle_c4(warp, 2 * lane)] = make_uint2(q.x, q.y);
  s.q[warp][swizzle_c4(warp, 2 * lane + 1)] = make_uint2(q.z, q.w);
  __syncthreads();

  const int row = (lane & 3) | ((lane & 16) >> 2);
  const int e = ((lane & 16) >> 2) + (lane & 1);
  const int quad = (lane >> 2) & 3;
  const int c = quad * 8 + (lane & 2);
  const int v_col = warp * 8 + quad * 2 + (lane >> 4);
  float me = -FLT_MAX, mo = -FLT_MAX, le = 0.f, lo = 0.f;
  MmaTile8x32 out;
  out.zero();

  for (int batch = 0; batch < s.count; batch += 8) {
    const int n = min(4, (s.count - batch + 1) / 2);
    // Preserve even the operands of zero-probability products.
    // As in the control, only the softmax uses the earlier causal limit.
    if (warp < n) scores(s, d, warp, batch, kv);
    if (warp >= 4 && warp - 4 < n) {
      values(s, static_cast<const uint4*>(d.v_cache), warp - 4, batch, kv);
    }
    __syncthreads();
#pragma unroll 1
    for (int tile = 0; tile < n; ++tile) {
      const MmaTile8x32 a = s.score[tile][lane];
      const float ae = update(s, tile, batch, hi, c, a.v0, a.v1, a.v4, a.v5, me, le, s.p[warp][e]);
      const float ao = update(s, tile, batch, hi, c, a.v2, a.v3, a.v6, a.v7, mo, lo, s.p[warp][e + 2]);
      out.scale_rows(ae, ao);
      __syncwarp();
#pragma unroll
      for (int k = 0; k < 32; k += 4) {
        const uint2 p = *reinterpret_cast<const uint2*>(&s.p[warp][row][k]);
        const int r = tile * 32 + k + (lane & 3);
        const uint2 v = unpack(s.v[r][value_word(r, v_col)]);
        out.mma_rr(p.x, p.y, v.x, v.y);
      }
      __syncwarp();
    }
    __syncthreads();
  }

  const float ie = le > 0.f ? 1.f / (le * 128.f) : 0.f;
  const float io = lo > 0.f ? 1.f / (lo * 128.f) : 0.f;
  const int idx = (tok * 8 + e) * 16 + sp;
  const int col = warp * 32 + c;
  // Both rows owned by this lane belong to the same peer.
  const int peer = e / 4;
  const int local = tok * 4 + e % 4;
  const int64_t offset = peer * d.peer_stride_bytes;
  if (span.groups == 1) {
    auto* dst = reinterpret_cast<__half*>(static_cast<uint8_t*>(d.out_local) + offset);
    out.store_half_smem(dst, 256, local, local + 2, col, ie, io);
  } else {
    out.store_fp32_global(split_o + idx * 256, split_o + (idx + 32) * 256,
                          true, true, col, ie, io);
  }
  if (warp == 0 && (lane & 14) == 0) {
    const float lse_e = le > 0.f ? (me + __log2f(le)) * kDcpLn2 : -INFINITY;
    const float lse_o = lo > 0.f ? (mo + __log2f(lo)) * kDcpLn2 : -INFINITY;
    if (span.groups == 1) {
      auto* dst = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d.lse_local) + offset);
      dst[local] = lse_e;
      dst[local + 2] = lse_o;
      split_lse[idx] = split_lse[idx + 32] = INFINITY;
    } else {
      split_lse[idx] = lse_e;
      split_lse[idx + 32] = lse_o;
      if (sp == 0) {
        split_lse[idx + span.groups] = split_lse[idx + 32 + span.groups] = INFINITY;
      }
    }
  }
}
}  // namespace onecat::dcp_tiles
