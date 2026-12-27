// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Modified by 1CatAI, and by PLI Labs in 2026. Incorporated vLLM portions retain Apache-2.0. See NOTICE.
// 1Cat-vLLM 2.0.0 — L2 1-Hop TP4 fused HyperConnection for M<=8, one small program (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
//
// hcx_h2048_m8_1hop_w16_kernel<1> and <3> (hc_1hop_tp4.cu) run in every layer and
// share stages 1b to 5; with their unrolled warp sums they take 91 KB of the
// 128 KB instruction cache of an SM. This kernel is both of them in one program:
// the out-projection is a branch, the warp sums are loops. Same operations in the
// same order, so the outputs and the pushes to the peers are the same bytes.
// A change to a stage there has to be made here too (test_q4_layer_programs
// compares them).

#include "hc_common.cuh"

namespace {

using onecat::sm70::hc_detail::Hcx1HopArgs;
using onecat::sm70::hc_detail::HcxTp4LlBufs;
using onecat::sm70::hc_detail::hcx_dp_swz_np;
using onecat::sm70::hc_detail::hcx_escape_sentinel_u16;
using onecat::sm70::hc_detail::hcx_fast_rcpf;
using onecat::sm70::hc_detail::hcx_fast_rsqrtf;
using onecat::sm70::hc_detail::hcx_has_sentinel_u4;
using onecat::sm70::hc_detail::hcx_inj_off_u4;
using onecat::sm70::hc_detail::hcx_int8x8_to_half2x4;
using onecat::sm70::hc_detail::hcx_ld_local_u32;
using onecat::sm70::hc_detail::hcx_ldcg2;
using onecat::sm70::hc_detail::hcx_ldcsv;
using onecat::sm70::hc_detail::hcx_lora_off_u4;
using onecat::sm70::hc_detail::hcx_mma;
using onecat::sm70::hc_detail::hcx_sigm;
using onecat::sm70::hc_detail::hcx_st_cg4;
using onecat::sm70::hc_detail::hcx_st_cg_f4;
using onecat::sm70::hc_detail::hcx_st_cg_u2;
using onecat::sm70::hc_detail::hcx_st_vol4;

// Fast-path NVLink volatile u4 poll: avoids clock64() setup when data has
// already landed (e.g. prepushed MoE W2 / fast peer), keeping 4B-cycle trap.
template <bool Backoff = false>
__device__ __forceinline__ uint4 hcx_poll_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  if (__builtin_expect(hcx_has_sentinel_u4(v), 0)) {
    const long long start = clock64();
    uint32_t iter = 0u;
    do {
      if constexpr (Backoff) {
        if (iter >= 4u) {
          asm volatile("nanosleep.u32 32;");
        }
      }
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                   : "l"(p));
      if (((++iter & 0x3ffu) == 0u) && (clock64() - start > 45000000000LL)) {
        __trap();
      }
    } while (hcx_has_sentinel_u4(v));
  }
  return v;
}

__device__ __forceinline__ void hcx_load_w4_straight(uint4 (&wreg)[4],
                                                     const uint4* wp) {
  wreg[0] = hcx_ldcsv(wp + 0);
  wreg[1] = hcx_ldcsv(wp + 32);
  wreg[2] = hcx_ldcsv(wp + 64);
  wreg[3] = hcx_ldcsv(wp + 96);
}

// The launcher hands the ring pointers over by peer number: p[q] is the ring of
// card rank ^ q, p[0] the own one, so the own ring needs no choice at run time.
__device__ __forceinline__ uint4* hcx_peer_ptr(uint4* const (&p)[4], int idx) {
  return (idx == 0) ? p[0] : ((idx == 1) ? p[1] : ((idx == 2) ? p[2] : p[3]));
}

template <bool Overlap>
__global__ __launch_bounds__(512, 1) void hcx_h2048_m8_1hop_slim_kernel(
    Hcx1HopArgs a, bool fuse_oproj) {
  constexpr int HD_T = 2048;
  constexpr int KD_T = 8192;
  constexpr int NC_T = 64;
  constexpr int LORA_T = 256;
  constexpr int inj_cta = NC_T - 1;
  constexpr size_t AR_PAGE_U4 = 4u * NC_T * 32u;
  constexpr size_t LORA_PAGE_U4 = 512u;
  constexpr size_t HB_PAGE_U4 = 4u * NC_T * 8u;
  constexpr int RED_LD = 36;

  const int i = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const int warp = t >> 5;
  const int lane = t & 31;
  const int M = Overlap ? 8 : a.M;
  const int rk = a.rank;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int quad = (lane >> 2) & 3;
  const int row = warp;
  const int col = 32 * i + lane;
  const bool act = (warp < M);
  const int n_ar4 = M * 4;

  // Issue seq & bar[3] into registers at cycle 0 so cold L2 misses hide behind
  // Stage 0 oproj / Stage 1b weight & residual loads with zero serial stall.
  // Warps 0..2 push and poll the sum pages: each keeps the epoch in registers.
  uint32_t base = 0u;
  uint32_t ar_ep_w = 0u;
  if (warp < 3 && lane == 0) {
    ar_ep_w = hcx_ld_local_u32(a.seq);
    if (warp == 0) {
      base = hcx_ld_local_u32(a.bar + 3);
    }
  }
  uint4 wreg[4];

  __shared__ __align__(16) half xs[8][128 + 8];
  __shared__ __align__(16) uint16_t s_ar[8][32];
  __shared__ __align__(16) uint16_t s_peer[3][8][32];
  __shared__ union {
    __align__(16) float o_part[16][8][RED_LD];
    struct {
      __align__(16) half2 dp_h2[4][8][32];
      __align__(16) half dp_inj[8][4];
    } st3;
    struct {
      __align__(16) half ls[8][LORA_T + 8];
      __align__(16) float red[8][8][RED_LD];
      __align__(16) uint16_t s_hb[8][8];
    } st5;
  } sh;
  __shared__ __align__(16) float st4_red4[8][4][8];
  __shared__ float rr[8][4];
  __shared__ float s_oscale_f[8][32];
  __shared__ __align__(16) uint16_t s_inj_h[8];
  __shared__ __align__(16) uint16_t s_inj_all[4][8];
  __shared__ uint32_t s_ep;

  // ---- Stage 0 & 1a: Optional fused Stage-0 QPN8 out_proj + 3-warp coalesced AR push ----
  half p0_h = __float2half_rn(0.0f);
  if (fuse_oproj) {
    const int kb = warp >> 1;
    const int kh_o = warp & 1;
    const int g_base = warp * 4;
    const uint4* const code_ptr =
        a.oproj_codes + static_cast<size_t>(i) * 64 * 32 + lane;
    half my_oscale = __float2half_rn(0.0f);
    if (kh_o == 0) {
      my_oscale = __ldg(a.oproj_scales + static_cast<size_t>(kb) * HD_T + col);
    }
    const int safe_r8 = (r8 < M) ? r8 : (M - 1);
    const half* const ox_row = a.p0 + static_cast<size_t>(safe_r8) * 1024;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int s_rot = (i + (warp >> 2)) & 3;
    const int st0 = s_rot;
    const int st1 = (s_rot + 1) & 3;
    const int st2 = (s_rot + 2) & 3;
    const int st3 = (s_rot + 3) & 3;
    // Issue all 4 oproj_codes loads + pipelined ox_row loads upfront (4-way MLP).
    const uint4 pc0 = __ldcs(code_ptr + static_cast<size_t>(g_base + st0) * 32);
    const uint4 pc1 = __ldcs(code_ptr + static_cast<size_t>(g_base + st1) * 32);
    const uint4 pc2 = __ldcs(code_ptr + static_cast<size_t>(g_base + st2) * 32);
    const uint4 pc3 = __ldcs(code_ptr + static_cast<size_t>(g_base + st3) * 32);
    const uint4 a01_0 =
        __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st0) * 16));
    const uint4 a23_0 =
        __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st0) * 16 + 8));
    const uint4 a01_1 =
        __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st1) * 16));
    const uint4 a23_1 =
        __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st1) * 16 + 8));
    auto mma_oproj = [&](uint4 pcur, uint4 a01, uint4 a23) {
      half2 bw[8];
      hcx_int8x8_to_half2x4(make_uint2(pcur.x, pcur.y), bw + 0);
      hcx_int8x8_to_half2x4(make_uint2(pcur.z, pcur.w), bw + 4);
      const uint32_t* const B = reinterpret_cast<const uint32_t*>(bw);
      hcx_mma(acc, a01.x, a01.y, B[0], B[1]);
      hcx_mma(acc, a01.z, a01.w, B[2], B[3]);
      hcx_mma(acc, a23.x, a23.y, B[4], B[5]);
      hcx_mma(acc, a23.z, a23.w, B[6], B[7]);
    };
    const uint4 a01_2 =
        __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st2) * 16));
    const uint4 a23_2 =
        __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st2) * 16 + 8));
    mma_oproj(pc0, a01_0, a23_0);
    const uint4 a01_3 =
        __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st3) * 16));
    const uint4 a23_3 =
        __ldg(reinterpret_cast<const uint4*>(ox_row + (g_base + st3) * 16 + 8));
    mma_oproj(pc1, a01_1, a23_1);
    mma_oproj(pc2, a01_2, a23_2);
    mma_oproj(pc3, a01_3, a23_3);
    if (kh_o == 0) {
      s_oscale_f[kb][lane] = __half2float(my_oscale);
    }
    {
      const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int rw_od = rw_ev | 2;
      const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
      *reinterpret_cast<float2*>(&sh.o_part[warp][rw_ev][c_lo]) =
          make_float2(acc[0], acc[1]);
      *reinterpret_cast<float2*>(&sh.o_part[warp][rw_od][c_lo]) =
          make_float2(acc[2], acc[3]);
      *reinterpret_cast<float2*>(&sh.o_part[warp][rw_ev][c_lo + 4]) =
          make_float2(acc[4], acc[5]);
      *reinterpret_cast<float2*>(&sh.o_part[warp][rw_od][c_lo + 4]) =
          make_float2(acc[6], acc[7]);
    }
    __syncthreads();

    if (warp < 8) {
      uint16_t loc_bits = 0u;
      if (act) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float sv = s_oscale_f[k][lane];
          const float pk =
              sh.o_part[k * 2][row][lane] + sh.o_part[k * 2 + 1][row][lane];
          sum = fmaf(pk, sv, sum);
        }
        const half loc_h =
            __float2half_rn(fminf(fmaxf(sum, -65504.0f), 65504.0f));
        p0_h = loc_h;
        loc_bits = hcx_escape_sentinel_u16(__half_as_ushort(loc_h));
      }
      s_ar[row][lane] = loc_bits;
      asm volatile("bar.sync 3, 256;" ::: "memory");
      if (warp < 3) {
        const uint32_t ep_w = __shfl_sync(0xffffffffu, ar_ep_w, 0);
        if (lane < n_ar4) {
          const size_t ar_poff0 = static_cast<size_t>((ep_w + 1u) & 3u) * AR_PAGE_U4;
          const uint4 av = reinterpret_cast<const uint4*>(&s_ar[0][0])[lane];
          hcx_st_vol4(hcx_peer_ptr(a.ar, warp + 1) + ar_poff0 + (rk * NC_T + i) * 32 + lane,
                      av);
        }
      }
    }
  }
  // Overlap 1 MiB wd_fp16 load with warps 0..7 (AR reduction, residual loads)
  // & NVLink RTT.
  if (warp >= 8) {
    const int dw = warp - 8;
    const uint4* const wp =
        a.wd_fp16 + static_cast<size_t>(i * 8 + dw) * 4 * 32 + lane;
    hcx_load_w4_straight(wreg, wp);
  }

  // ---- Stage 1b: Overlap local L2-cached res/nw/inj/inj_w with NVLink flight ----
  half resv[4], nwv[4];
  uint2 inj_raw = make_uint2(0u, 0u);
  half iw_h = __float2half_rn(0.0f);
  if (warp < 8) {
    iw_h = __ldg(a.inj_w + static_cast<size_t>(i * 4 + (warp & 3)) * 32 + lane);
    if (act) {
      if (!fuse_oproj) {
        p0_h = __ldg(a.p0 + row * HD_T + col);
      }
      inj_raw = __ldg(reinterpret_cast<const uint2*>(a.inj + row * 4));
      // Neighbouring (block, row) pairs walk the branches in another order.
      const int odd = (i + row) & 1;
      const half* const res_c = a.res + row * KD_T + col;
      const half* const nw_c = a.nw + col;
      const int nw_ld = a.nw_full ? HD_T : 0;
      const half re0 = res_c[(0 ^ odd) * HD_T];
      const half re1 = res_c[(2 ^ odd) * HD_T];
      const half re2 = res_c[(1 ^ odd) * HD_T];
      const half re3 = res_c[(3 ^ odd) * HD_T];
      const half nw0 = __ldg(nw_c + 0 * nw_ld);
      const half nw1 = __ldg(nw_c + 1 * nw_ld);
      const half nw2 = __ldg(nw_c + 2 * nw_ld);
      const half nw3 = __ldg(nw_c + 3 * nw_ld);
      resv[0] = odd ? re2 : re0;
      resv[1] = odd ? re0 : re2;
      resv[2] = odd ? re3 : re1;
      resv[3] = odd ? re1 : re3;
      nwv[0] = nw0;
      nwv[1] = nw1;
      nwv[2] = nw2;
      nwv[3] = nw3;
    }
  }
  if (warp < 3) {
    if (t == 0) {
      s_ep = ar_ep_w;
    }
    ar_ep_w = __shfl_sync(0xffffffffu, ar_ep_w, 0);
  }

  if (warp < 3 && lane < n_ar4) {
    const uint32_t ar_pg = (ar_ep_w + 1u) & 3u;
    const int src_p = rk ^ (warp + 1);
    const uint4* const src =
        a.ar[0] + static_cast<size_t>(ar_pg) * AR_PAGE_U4 +
        (src_p * NC_T + i) * 32;
    reinterpret_cast<uint4*>(&s_peer[warp][0][0])[lane] =
        hcx_poll_u4(src + lane);
  }
  if (warp < 8) {
    asm volatile("bar.sync 3, 256;" ::: "memory");
  }

  // ---- Stage 2: Combine + sq4 + locally-scaled xs ----
  float4* const sq4 = reinterpret_cast<float4*>(a.sq);
  half2 o_h2[2] = {__float2half2_rn(0.0f), __float2half2_rn(0.0f)};
  if (warp < 8) {
    float v = 0.0f;
    float ob[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sums[4];
    {
      float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (act) {
        float g_lane = 0.0f;
        if (lane < 4) {
          const uint32_t iw = (lane & 2) ? inj_raw.y : inj_raw.x;
          const uint16_t ih =
              static_cast<uint16_t>((lane & 1) ? (iw >> 16) : (iw & 0xffffu));
          g_lane = 2.0f * hcx_sigm(__half2float(__ushort_as_half(ih)) * 0.25f);
        }
        g[0] = __shfl_sync(0xffffffffu, g_lane, 0);
        g[1] = __shfl_sync(0xffffffffu, g_lane, 1);
        g[2] = __shfl_sync(0xffffffffu, g_lane, 2);
        g[3] = __shfl_sync(0xffffffffu, g_lane, 3);

        v = __half2float(p0_h);
        const float x1 = __half2float(__ushort_as_half(s_peer[0][row][lane]));
        const float x2 = __half2float(__ushort_as_half(s_peer[1][row][lane]));
        const float x3 = __half2float(__ushort_as_half(s_peer[2][row][lane]));
        const float near = (rk & 1) ? x1 + v : v + x1;
        const float far = (rk & 1) ? x3 + x2 : x2 + x3;
        v = (rk & 2) ? far + near : near + far;
      }

      const float B =
          __half2float(__float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f)));
      half oh[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float h_f =
            fminf(fmaxf(__half2float(resv[b]) + B * g[b], -65504.0f), 65504.0f);
        oh[b] = __float2half_rn(h_f);
        ob[b] = __half2float(oh[b]);
        sums[b] = act ? ob[b] * ob[b] : 0.0f;
      }
      o_h2[0] = __halves2half2(oh[0], oh[1]);
      o_h2[1] = __halves2half2(oh[2], oh[3]);
    }
#pragma unroll 1
    for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
      }
    }
    if (lane == 0 && act) {
      hcx_st_cg_f4(sq4 + row * NC_T + i,
                   make_float4(sums[0], sums[1], sums[2], sums[3]));
    }
    const float my_sum =
        (lane == 0) ? sums[0]
                    : ((lane == 1) ? sums[1] : ((lane == 2) ? sums[2] : sums[3]));
    float inv_lane = 0.0f;
    if (lane < 4) {
      inv_lane = hcx_fast_rsqrtf(my_sum * (1.0f / 32.0f) + a.eps);
      rr[row][lane] = act ? hcx_fast_rcpf(inv_lane) : 0.0f;
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float inv_lsc = __shfl_sync(0xffffffffu, inv_lane, b);
      const float o_scaled = ob[b] * inv_lsc;
      const float xs_f = fminf(
          fmaxf(o_scaled + o_scaled * __half2float(nwv[b]), -65504.0f), 65504.0f);
      xs[row][b * 32 + lane] =
          act ? __float2half_rn(xs_f) : __float2half_rn(0.0f);
    }
  }
  __syncthreads();

  // ---- Stage 3: 8-warp FP16 wd MMA + 8-warp 4-way interleaved inj ----
  if (warp >= 8) {
    const int dw = warp - 8;
    const int tile_d = dw >> 2;
    const int kh_d = (dw >> 1) & 1;
    const int shalf = dw & 1;
    const int b_out = 2 * kh_d + shalf;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int k = (kh_d * 4 + shalf * 2 + s) * 16;
      const uint4 x0 = *reinterpret_cast<const uint4*>(&xs[r8][k]);
      const uint4 x1 = *reinterpret_cast<const uint4*>(&xs[r8][k + 8]);
      const uint4 w0 = wreg[s * 2 + 0];
      const uint4 w1 = wreg[s * 2 + 1];
      hcx_mma(acc, x0.x, x0.y, w0.x, w0.y);
      hcx_mma(acc, x0.z, x0.w, w0.z, w0.w);
      hcx_mma(acc, x1.x, x1.y, w1.x, w1.y);
      hcx_mma(acc, x1.z, x1.w, w1.z, w1.w);
    }
    const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int rw_od = rw_ev | 2;
    const int np_lo = tile_d * 16 + quad * 4 + ((lane >> 1) & 1);
    const int np_hi = np_lo + 2;
    if (rw_ev < M) {
      const float r_ev = rr[rw_ev][b_out];
      sh.st3.dp_h2[b_out][rw_ev][hcx_dp_swz_np(np_lo, rw_ev, b_out)] =
          __floats2half2_rn(acc[0] * r_ev, acc[1] * r_ev);
      sh.st3.dp_h2[b_out][rw_ev][hcx_dp_swz_np(np_hi, rw_ev, b_out)] =
          __floats2half2_rn(acc[4] * r_ev, acc[5] * r_ev);
    }
    if (rw_od < M) {
      const float r_od = rr[rw_od][b_out];
      sh.st3.dp_h2[b_out][rw_od][hcx_dp_swz_np(np_lo, rw_od, b_out)] =
          __floats2half2_rn(acc[2] * r_od, acc[3] * r_od);
      sh.st3.dp_h2[b_out][rw_od][hcx_dp_swz_np(np_hi, rw_od, b_out)] =
          __floats2half2_rn(acc[6] * r_od, acc[7] * r_od);
    }
  } else {
    const int b = warp & 3;
    const int rh = warp >> 2;
    const float iw = __half2float(iw_h);
    const int rw_beg = rh * 4;
    float a0 =
        (rw_beg + 0 < M) ? (__half2float(xs[rw_beg + 0][b * 32 + lane]) * iw) : 0.0f;
    float a1 =
        (rw_beg + 1 < M) ? (__half2float(xs[rw_beg + 1][b * 32 + lane]) * iw) : 0.0f;
    float a2 =
        (rw_beg + 2 < M) ? (__half2float(xs[rw_beg + 2][b * 32 + lane]) * iw) : 0.0f;
    float a3 =
        (rw_beg + 3 < M) ? (__half2float(xs[rw_beg + 3][b * 32 + lane]) * iw) : 0.0f;
#pragma unroll 1
    for (int s = 16; s > 0; s >>= 1) {
      a0 += __shfl_xor_sync(0xffffffffu, a0, s);
      a1 += __shfl_xor_sync(0xffffffffu, a1, s);
      a2 += __shfl_xor_sync(0xffffffffu, a2, s);
      a3 += __shfl_xor_sync(0xffffffffu, a3, s);
    }
    if (lane == 0) {
      if (rw_beg + 0 < M) {
        sh.st3.dp_inj[rw_beg + 0][b] = __float2half_rn(a0 * rr[rw_beg + 0][b]);
      }
      if (rw_beg + 1 < M) {
        sh.st3.dp_inj[rw_beg + 1][b] = __float2half_rn(a1 * rr[rw_beg + 1][b]);
      }
      if (rw_beg + 2 < M) {
        sh.st3.dp_inj[rw_beg + 2][b] = __float2half_rn(a2 * rr[rw_beg + 2][b]);
      }
      if (rw_beg + 3 < M) {
        sh.st3.dp_inj[rw_beg + 3][b] = __float2half_rn(a3 * rr[rw_beg + 3][b]);
      }
    }
  }
  __syncthreads();

  const uint32_t ep = s_ep;
  const uint32_t tag = ep + 1u;
  const uint32_t page4 = tag & 3u;
  const uint32_t clr_page4 = (tag + 2u) & 3u;
  const size_t lora_poff = static_cast<size_t>(page4) * LORA_PAGE_U4;
  uint4* const lora_rk = a.lora[0] + lora_poff;

  // Flush dpart directly to L2 (.cg) + epoch grid barrier (keep HBM2 uncontested
  // before Stage 4 so LoRA NVLink push starts as early as possible).
  if (warp < 8) {
    const int rw_d = t >> 5;
    if (rw_d < M) {
      const int blk8_d = (t >> 2) & 7;
      const int v_i = t & 3;
      const int blk8_swz = blk8_d ^ (rw_d & 4) ^ ((v_i << 1) & 7);
      uint4 val = reinterpret_cast<const uint4*>(
          &sh.st3.dp_h2[v_i][rw_d][blk8_swz * 4])[0];
      if (rw_d & 1) {
        val = make_uint4(val.z, val.w, val.x, val.y);
      }
      const int slot = rw_d * 8 + blk8_d;
      const int cta_pos = i ^ slot;
      hcx_st_cg4(reinterpret_cast<uint4*>(a.dpart) + (slot * NC_T + cta_pos) * 4 + v_i,
                 val);
    }
    if (t < M) {
      hcx_st_cg_u2(reinterpret_cast<uint2*>(a.dpart) + 32768 + t * NC_T + i,
                   reinterpret_cast<const uint2*>(&sh.st3.dp_inj[t][0])[0]);
    }
    __threadfence();
    asm volatile("bar.sync 3, 256;" ::: "memory");
    if (t == 0) {
      const uint32_t target = base + NC_T;
      uint32_t value;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                   : "=r"(value)
                   : "l"(a.bar + 2)
                   : "memory");
      if (static_cast<int32_t>((value + 1u) - target) < 0) {
        const long long start = clock64();
        uint32_t iter = 0u;
        do {
          if (iter >= 8u) {
            asm volatile("nanosleep.u32 32;");
          }
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                       : "=r"(value)
                       : "l"(a.bar + 2)
                       : "memory");
          if (((++iter & 0xffffu) == 0u) && (clock64() - start > 45000000000LL)) {
            __trap();
          }
        } while (static_cast<int32_t>(value - target) < 0);
      }
    }
  }
  __syncthreads();

  // ---- Stage 4: Reduce dpart + 32-lane SiLU(/4) + 1-hop LoRA push (zero gpu fence!) ----
  const int rw4 = i >> 3;
  const int blk8 = i & 7;
  const bool has4 = (rw4 < M);

  if (warp < 8 && has4) {
    const uint4 dpack = __ldcg(reinterpret_cast<const uint4*>(a.dpart) +
                               (rw4 * 8 + blk8) * NC_T * 4 + t);
    const float2 f0a =
        __half22float2(*reinterpret_cast<const half2*>(&dpack.x));
    const float2 f0b =
        __half22float2(*reinterpret_cast<const half2*>(&dpack.y));
    const float2 f1a =
        __half22float2(*reinterpret_cast<const half2*>(&dpack.z));
    const float2 f1b =
        __half22float2(*reinterpret_cast<const half2*>(&dpack.w));
    float p[8] = {f0a.x, f0a.y, f0b.x, f0b.y, f1a.x, f1a.y, f1b.x, f1b.y};
#pragma unroll 1
    for (int s = 4; s <= 16; s <<= 1) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        p[k] += __shfl_xor_sync(0xffffffffu, p[k], s);
      }
    }
    if (lane < 4) {
      *reinterpret_cast<float4*>(&st4_red4[warp][lane][0]) =
          make_float4(p[0], p[1], p[2], p[3]);
      *reinterpret_cast<float4*>(&st4_red4[warp][lane][4]) =
          make_float4(p[4], p[5], p[6], p[7]);
    }
  } else if (warp == 8 && has4) {
    const float4 q0 = __ldcg(sq4 + rw4 * NC_T + lane);
    const float4 q1 = __ldcg(sq4 + rw4 * NC_T + 32 + lane);
    float s0 = q0.x + q1.x, s1 = q0.y + q1.y, s2 = q0.z + q1.z, s3 = q0.w + q1.w;
#pragma unroll 1
    for (int s = 16; s > 0; s >>= 1) {
      s0 += __shfl_xor_sync(0xffffffffu, s0, s);
      s1 += __shfl_xor_sync(0xffffffffu, s1, s);
      s2 += __shfl_xor_sync(0xffffffffu, s2, s);
      s3 += __shfl_xor_sync(0xffffffffu, s3, s);
    }
    const float my_sum =
        (lane == 0) ? s0 : ((lane == 1) ? s1 : ((lane == 2) ? s2 : s3));
    if (lane < 4) {
      rr[rw4][lane] = rsqrtf(my_sum * (1.0f / 2048.0f) + a.eps);
    }
  }

  if (warp < 9) {
    asm volatile("bar.sync 1, 288;" ::: "memory");
  }
  if (has4 && warp == 0) {
    // 32-lane parallel branch reduction (4x fewer SMEM reads, bit-exact FP32 order).
    const int b_l = lane >> 3;
    const int c_l = lane & 7;
    const float pb =
        ((st4_red4[0 ^ rw4][b_l][c_l] + st4_red4[1 ^ rw4][b_l][c_l]) +
         (st4_red4[2 ^ rw4][b_l][c_l] + st4_red4[3 ^ rw4][b_l][c_l])) +
        ((st4_red4[4 ^ rw4][b_l][c_l] + st4_red4[5 ^ rw4][b_l][c_l]) +
         (st4_red4[6 ^ rw4][b_l][c_l] + st4_red4[7 ^ rw4][b_l][c_l]));
    const float r_b = rr[rw4][b_l];
    const float pb1 = __shfl_down_sync(0xffffffffu, pb, 8);
    const float pb2 = __shfl_down_sync(0xffffffffu, pb, 16);
    const float pb3 = __shfl_down_sync(0xffffffffu, pb, 24);
    const float r1 = __shfl_down_sync(0xffffffffu, r_b, 8);
    const float r2 = __shfl_down_sync(0xffffffffu, r_b, 16);
    const float r3 = __shfl_down_sync(0xffffffffu, r_b, 24);
    uint32_t h_lane = 0u;
    if (lane < 8) {
      float q = fmaf(r_b, pb, 0.0f);
      q = fmaf(r1, pb1, q);
      q = fmaf(r2, pb2, q);
      q = fmaf(r3, pb3, q);
      const float xx = q * 0.25f;
      const half hv = __float2half_rn(xx * hcx_sigm(xx));
      h_lane = hcx_escape_sentinel_u16(__half_as_ushort(hv));
    }
    const uint32_t p_lo =
        h_lane | (__shfl_down_sync(0xffffffffu, h_lane, 1) << 16);
    const uint4 pv = make_uint4(
        __shfl_sync(0xffffffffu, p_lo, 0), __shfl_sync(0xffffffffu, p_lo, 2),
        __shfl_sync(0xffffffffu, p_lo, 4), __shfl_sync(0xffffffffu, p_lo, 6));
    if (lane < 4) {
      const int l_u4_off = hcx_lora_off_u4(rw4, rk * 8 + blk8);
      hcx_st_vol4(hcx_peer_ptr(a.lora, (lane + 1) & 3) + lora_poff + l_u4_off, pv);
    }
  }

  // Stage 5a. The eight-row variant lets the upper warps issue WU and
  // collect the arriving LoRA rows together. The lower warps can use
  // the entire flight for normalization. Only the MMA needs the replies.
  float xv_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (warp >= 8) {
    const int wu_idx = warp - 8;
    const uint4* const up =
        a.wu_fp16 + static_cast<size_t>(i * 8 + wu_idx) * 4 * 32 + lane;
    hcx_load_w4_straight(wreg, up);
    if constexpr (Overlap) {
      const int r = (warp + i) & 7;
      const int c = (lane + (i << 3)) & 31;
      *reinterpret_cast<uint4*>(&sh.st5.ls[r][c * 8]) =
          hcx_poll_u4<true>(lora_rk + hcx_lora_off_u4(r, c));
    }
  } else {
    float row_sq[4];
    if (i == inj_cta) {
      if (act) {
        const uint2* const dph_inj =
            reinterpret_cast<const uint2*>(a.dpart) + 32768;
        const uint2 ih0 = hcx_ldcg2(dph_inj + row * NC_T + lane);
        const uint2 ih1 = hcx_ldcg2(dph_inj + row * NC_T + 32 + lane);
        const float4 q0 = __ldcg(sq4 + row * NC_T + lane);
        const float4 q1 = __ldcg(sq4 + row * NC_T + 32 + lane);
        const float2 g0a =
            __half22float2(*reinterpret_cast<const half2*>(&ih0.x));
        const float2 g0b =
            __half22float2(*reinterpret_cast<const half2*>(&ih0.y));
        const float2 g1a =
            __half22float2(*reinterpret_cast<const half2*>(&ih1.x));
        const float2 g1b =
            __half22float2(*reinterpret_cast<const half2*>(&ih1.y));
        float sums[4] = {q0.x + q1.x, q0.y + q1.y, q0.z + q1.z, q0.w + q1.w};
        float ipb[4] = {g0a.x + g1a.x, g0a.y + g1a.y, g0b.x + g1b.x,
                        g0b.y + g1b.y};
#pragma unroll 1
        for (int s = 16; s > 0; s >>= 1) {
          for (int b = 0; b < 4; ++b) {
            sums[b] += __shfl_xor_sync(0xffffffffu, sums[b], s);
            ipb[b] += __shfl_xor_sync(0xffffffffu, ipb[b], s);
          }
        }
        // CTA 63 has the identical four square sums for injection.
        if constexpr (Overlap) {
#pragma unroll
          for (int b = 0; b < 4; ++b) row_sq[b] = sums[b];
        }
        const float my_sum =
            (lane == 0)
                ? sums[0]
                : ((lane == 1) ? sums[1] : ((lane == 2) ? sums[2] : sums[3]));
        const float rrms_lane =
            (lane < 4) ? rsqrtf(my_sum * (1.0f / 2048.0f) + a.eps) : 0.0f;
        const float r0 = __shfl_sync(0xffffffffu, rrms_lane, 0);
        const float r1 = __shfl_sync(0xffffffffu, rrms_lane, 1);
        const float r2 = __shfl_sync(0xffffffffu, rrms_lane, 2);
        const float r3 = __shfl_sync(0xffffffffu, rrms_lane, 3);
        float iq = fmaf(r0, ipb[0], 0.0f);
        iq = fmaf(r1, ipb[1], iq);
        iq = fmaf(r2, ipb[2], iq);
        iq = fmaf(r3, ipb[3], iq);
        if (lane == 0) {
          s_inj_h[row] =
              hcx_escape_sentinel_u16(__half_as_ushort(__float2half_rn(iq)));
        }
      } else if (lane == 0) {
        s_inj_h[row] = 0u;
      }
      asm volatile("bar.sync 3, 256;" ::: "memory");
      if (warp == 0 && lane < 4) {
        const uint4 iv_out = *reinterpret_cast<const uint4*>(&s_inj_h[0]);
        const int ioff = hcx_inj_off_u4(rk);
        hcx_st_vol4(hcx_peer_ptr(a.lora, (lane + 1) & 3) + lora_poff + ioff, iv_out);
      }
    } else if constexpr (Overlap) {
      const float4 q0 = __ldcg(sq4 + row * NC_T + lane);
      const float4 q1 = __ldcg(sq4 + row * NC_T + 32 + lane);
      row_sq[0] = q0.x + q1.x;
      row_sq[1] = q0.y + q1.y;
      row_sq[2] = q0.z + q1.z;
      row_sq[3] = q0.w + q1.w;
#pragma unroll 1
      for (int s = 16; s > 0; s >>= 1) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          row_sq[b] += __shfl_xor_sync(0xffffffffu, row_sq[b], s);
        }
      }
    }
    if constexpr (Overlap) {
      if ((lane >> 3) == rk) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float2 pair = __half22float2(o_h2[b >> 1]);
          const float v = (b & 1) ? pair.y : pair.x;
          float y = v * rsqrtf(row_sq[b] * (1.0f / 2048.0f) + a.eps);
          y += y * __half2float(nwv[b]);
          xv_reg[b] = __half2float(__float2half_rn(y));
        }
      }
    } else {
      // Direct staggered poll on all 64 CTAs (eliminates a.bar+4 CTA-0 relay tax).
      const int r_ld = (warp + i) & 7;
      const int c_ld = (lane + (i << 3)) & 31;
      uint4 lv = make_uint4(0u, 0u, 0u, 0u);
      if (r_ld < M) {
        lv = hcx_poll_u4<true>(lora_rk + hcx_lora_off_u4(r_ld, c_ld));
      }
      *reinterpret_cast<uint4*>(&sh.st5.ls[r_ld][c_ld * 8]) = lv;
    }
  }
  __syncthreads();

  // Stage 5b. In the overlap program the residuals are ready to store
  // during the MMA. All in-place input reads finished before stage 3.
  if (warp >= 8) {
    const int wu_idx = warp - 8;
    const int uw = wu_idx >> 1;
    const int uh = wu_idx & 1;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int k = (uw * 4 + uh * 2 + s) * 16;
      const uint4 x0 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k]);
      const uint4 x1 = *reinterpret_cast<const uint4*>(&sh.st5.ls[r8][k + 8]);
      const uint4 w0 = wreg[s * 2 + 0];
      const uint4 w1 = wreg[s * 2 + 1];
      hcx_mma(acc, x0.x, x0.y, w0.x, w0.y);
      hcx_mma(acc, x0.z, x0.w, w0.z, w0.w);
      hcx_mma(acc, x1.x, x1.y, w1.x, w1.y);
      hcx_mma(acc, x1.z, x1.w, w1.z, w1.w);
    }
    const int rw_ev = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int rw_od = rw_ev | 2;
    const int c_lo = quad * 8 + ((lane >> 1) & 1) * 2;
    *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_ev][c_lo]) =
        make_float2(acc[0], acc[1]);
    *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_od][c_lo]) =
        make_float2(acc[2], acc[3]);
    *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_ev][c_lo + 4]) =
        make_float2(acc[4], acc[5]);
    *reinterpret_cast<float2*>(&sh.st5.red[wu_idx][rw_od][c_lo + 4]) =
        make_float2(acc[6], acc[7]);
  } else if constexpr (Overlap) {
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      a.res_out[row * KD_T + b * HD_T + col] =
          (b & 1) ? __high2half(o_h2[b >> 1]) : __low2half(o_h2[b >> 1]);
    }
  } else if (act) {
    const float4 q0 = __ldcg(sq4 + row * NC_T + lane);
    const float4 q1 = __ldcg(sq4 + row * NC_T + 32 + lane);
    float s0 = q0.x + q1.x, s1 = q0.y + q1.y, s2 = q0.z + q1.z, s3 = q0.w + q1.w;
#pragma unroll 1
    for (int s = 16; s > 0; s >>= 1) {
      s0 += __shfl_xor_sync(0xffffffffu, s0, s);
      s1 += __shfl_xor_sync(0xffffffffu, s1, s);
      s2 += __shfl_xor_sync(0xffffffffu, s2, s);
      s3 += __shfl_xor_sync(0xffffffffu, s3, s);
    }
    if ((lane >> 3) == rk) {
      const float2 f01 = __half22float2(o_h2[0]);
      const float2 f23 = __half22float2(o_h2[1]);
      float y0 = f01.x * rsqrtf(s0 * (1.0f / 2048.0f) + a.eps);
      y0 += y0 * __half2float(nwv[0]);
      xv_reg[0] = __half2float(__float2half_rn(y0));
      float y1 = f01.y * rsqrtf(s1 * (1.0f / 2048.0f) + a.eps);
      y1 += y1 * __half2float(nwv[1]);
      xv_reg[1] = __half2float(__float2half_rn(y1));
      float y2 = f23.x * rsqrtf(s2 * (1.0f / 2048.0f) + a.eps);
      y2 += y2 * __half2float(nwv[2]);
      xv_reg[2] = __half2float(__float2half_rn(y2));
      float y3 = f23.y * rsqrtf(s3 * (1.0f / 2048.0f) + a.eps);
      y3 += y3 * __half2float(nwv[3]);
      xv_reg[3] = __half2float(__float2half_rn(y3));
    }
  }
  __syncthreads();

  // ---- Stage 5c: Gate-mix + 128B 3-warp hb push/poll + hidden ring clears ----
  half out_h = __float2half_rn(0.0f);
  if (act) {
    const float u_lane = (sh.st5.red[0][row][lane] + sh.st5.red[1][row][lane]) +
                         (sh.st5.red[2][row][lane] + sh.st5.red[3][row][lane]) +
                         (sh.st5.red[4][row][lane] + sh.st5.red[5][row][lane]) +
                         (sh.st5.red[6][row][lane] + sh.st5.red[7][row][lane]);
    const float sg_lane = hcx_sigm(__half2float(__float2half_rn(u_lane)));
    const int h8 = lane & 7;
    float mixed = 0.0f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float sg = __shfl_sync(0xffffffffu, sg_lane, b * 8 + h8);
      if ((lane >> 3) == rk) {
        mixed = fmaf(sg, xv_reg[b], mixed);
      }
    }
    if ((lane >> 3) == rk) {
      out_h = __float2half_rn(mixed * 0.25f);
      sh.st5.s_hb[row][h8] = hcx_escape_sentinel_u16(__half_as_ushort(out_h));
    }
  }
  if (warp < 8) {
    asm volatile("bar.sync 3, 256;" ::: "memory");
  }
  const size_t hb_poff = static_cast<size_t>(page4) * HB_PAGE_U4;
  if (warp < 3 && lane < M) {
    uint4* const dst =
        hcx_peer_ptr(a.hb, warp + 1) + hb_poff + (rk * NC_T + i) * 8;
    hcx_st_vol4(dst + lane,
                reinterpret_cast<const uint4*>(&sh.st5.s_hb[0][0])[lane]);
  }
  // Overlap local blk_out / L2-cached res_out stores + ring sentinel clears + inj poll with hb RTT.
  if (act && (lane >> 3) == rk) {
    a.blk_out[row * HD_T + col] = out_h;
  }
  if (!Overlap && act) {
    {
      a.res_out[row * KD_T + 0 * HD_T + col] = __low2half(o_h2[0]);
      a.res_out[row * KD_T + 1 * HD_T + col] = __high2half(o_h2[0]);
      a.res_out[row * KD_T + 2 * HD_T + col] = __low2half(o_h2[1]);
      a.res_out[row * KD_T + 3 * HD_T + col] = __high2half(o_h2[1]);
    }
  }
  if (warp >= 8) {
    const uint4 sent =
        make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
    if (warp < 11 && lane < n_ar4) {
      {
        const int src_p = rk ^ (warp - 7);
        uint4* const src = a.ar[0] +
                           static_cast<size_t>(page4) * AR_PAGE_U4 +
                           (src_p * NC_T + i) * 32;
        hcx_st_vol4(src + lane, sent);
      }
    } else if (warp >= 11 && warp < 14 && lane < 8) {
      const size_t hb_clr_off = static_cast<size_t>(clr_page4) * HB_PAGE_U4;
      const int clr_p = rk ^ (warp - 10);
      hcx_st_vol4(a.hb[0] + hb_clr_off + (clr_p * NC_T + i) * 8 +
                      lane,
                  sent);
    } else if (warp == 15) {
      uint4* const lora_clr =
          a.lora[0] + static_cast<size_t>(clr_page4) * LORA_PAGE_U4;
      const int idx4 = i * 4 + lane;
      if (lane < 4) {
        hcx_st_vol4(lora_clr + hcx_lora_off_u4(idx4 >> 5, idx4 & 31), sent);
      }
      if (i < 4 && lane == 4) {
        hcx_st_vol4(lora_clr + hcx_inj_off_u4(i), sent);
      }
    }
  }
  if (i == inj_cta && warp == 14) {
    if (lane < 4) {
      const uint4 iv = hcx_poll_u4(lora_rk + hcx_inj_off_u4(lane));
      *reinterpret_cast<uint4*>(&s_inj_all[lane][0]) = iv;
    }
    __syncwarp();
    if (lane < M * 4) {
      const int r_i = lane >> 2;
      const int c_i = lane & 3;
      a.inj_out[r_i * 4 + c_i] = __ushort_as_half(s_inj_all[c_i][r_i]);
    }
  }
  if (warp < 3 && lane < M) {
    const int src_rk = rk ^ (warp + 1);
    const uint4* const src =
        a.hb[0] + hb_poff + (src_rk * NC_T + i) * 8;
    const uint4 pv = hcx_poll_u4(src + lane);
    *reinterpret_cast<uint4*>(a.blk_out + lane * HD_T + 32 * i + 8 * src_rk) =
        pv;
  }

  if (i == 0 && t == 0) {
    a.bar[3] = base + NC_T;
    a.seq[0] = tag;
  }
}

}  // namespace

namespace onecat::sm70::hc_detail {

OnecatStatus launch_hcx_1hop_slim(const Hcx1HopArgs& args, bool fuse_oproj,
                                  bool overlap, cudaStream_t stream) {
  Hcx1HopArgs by_peer = args;
  for (int q = 0; q < 4; ++q) {
    by_peer.ar[q] = args.ar[args.rank ^ q];
    by_peer.lora[q] = args.lora[args.rank ^ q];
    by_peer.hb[q] = args.hb[args.rank ^ q];
  }
  if (overlap) {
    hcx_h2048_m8_1hop_slim_kernel<true><<<64u, 512u, 0, stream>>>(by_peer, fuse_oproj);
  } else {
    hcx_h2048_m8_1hop_slim_kernel<false><<<64u, 512u, 0, stream>>>(by_peer, fuse_oproj);
  }
  return onecat::detail::check_cuda(cudaGetLastError(), "launch_hcx_1hop_slim");
}

}  // namespace onecat::sm70::hc_detail
