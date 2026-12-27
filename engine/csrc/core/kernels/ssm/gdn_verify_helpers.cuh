// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Modified by 1CatAI, and by PLI Labs in 2026. Incorporated vLLM portions retain Apache-2.0. See NOTICE.
// 1Cat-vLLM 2.0.0 — helpers of the fused GDN verify kernels (gdn_verify.cu).
#pragma once

#include "gdn_common.cuh"

namespace {

constexpr int32_t kGdnVerifyTMax = 8;

__device__ __forceinline__ void gdn_prefetch_l2(const void* addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("prefetch.global.L2 [%0];" ::"l"(addr));
#else
  (void)addr;
#endif
}

__device__ __forceinline__ void gdn_stcg_half2(__half* ptr, half2 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  const uint32_t bits = *reinterpret_cast<const uint32_t*>(&val);
  asm volatile("st.global.cg.u32 [%0], %1;" ::"l"(ptr), "r"(bits) : "memory");
#else
  *reinterpret_cast<half2*>(ptr) = val;
#endif
}

__device__ __forceinline__ void gdn_stcg_half(__half* ptr, __half val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  const uint16_t bits = __half_as_ushort(val);
  asm volatile("st.global.cg.u16 [%0], %1;" ::"l"(ptr), "h"(bits) : "memory");
#else
  *ptr = val;
#endif
}

__device__ __forceinline__ void gdn_stcg_f32(float* ptr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cg.f32 [%0], %1;" ::"l"(ptr), "f"(val) : "memory");
#else
  *ptr = val;
#endif
}

__device__ __forceinline__ void gdn_stcg_f2(float2* ptr, float2 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};" ::"l"(ptr), "f"(val.x),
               "f"(val.y)
               : "memory");
#else
  *ptr = val;
#endif
}

__device__ __forceinline__ void gdn_stcs_f4(float4* ptr, float4 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(ptr),
               "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w)
               : "memory");
#else
  *ptr = val;
#endif
}

__device__ __forceinline__ void gdn_stcs_f2(float2* ptr, float2 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" ::"l"(ptr), "f"(val.x),
               "f"(val.y)
               : "memory");
#else
  *ptr = val;
#endif
}

__device__ __forceinline__ unsigned gdn_atomic_add_acq_rel_gpu(unsigned* addr,
                                                               unsigned val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  unsigned prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev)
               : "l"(addr), "r"(val)
               : "memory");
  return prev;
#else
  return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ int64_t gdn_verify_rbuf_seq_floats(int32_t H,
                                                              int32_t HV) {
  return static_cast<int64_t>(kGdnVerifyTMax) * (H * 128 + HV * 128 + HV * 2);
}

struct GdnVerify2StepSmem {
  alignas(16) float q[kGdnVerifyTMax][128];
  alignas(16) float k[kGdnVerifyTMax][128];
  alignas(16) float rk[kGdnVerifyTMax][128];
  alignas(16) float v[kGdnVerifyTMax][16];
  alignas(16) float rv[kGdnVerifyTMax][16];
  alignas(16) __half vseq[3 + kGdnVerifyTMax][16];
  alignas(16) __half vw[4][16];
  float vb[16];
  float2 gb[kGdnVerifyTMax];
  float2 rgb[kGdnVerifyTMax];
  float kq[kGdnVerifyTMax];
  float* cur_rb;
  const float* prv_rb;
  __half* cur_ch;
  const __half* prv_ch;
  __half* cs_base;
};

template <int32_t Rows>
struct GdnVerify512Smem {
  alignas(16) float q[Rows][128];
  alignas(16) float k[Rows][128];
  alignas(16) float rk[Rows][128];
  alignas(16) float v[Rows][32];
  alignas(16) float rv[Rows][32];
  alignas(16) float o[Rows][32];
  float2 gb[Rows];
  float2 rgb[Rows];
  float kq[Rows];
  float rc10[Rows / 2];
  float* cur_rb;
};

__device__ __forceinline__ float gdn_dot8(float4 a0, float4 a1, float4 b0,
                                          float4 b1) {
  return fmaf(a0.x, b0.x,
              fmaf(a0.y, b0.y, fmaf(a0.z, b0.z, a0.w * b0.w))) +
         fmaf(a1.x, b1.x,
              fmaf(a1.y, b1.y, fmaf(a1.z, b1.z, a1.w * b1.w)));
}

// The warp sums of several values in one loop, each in the order of
// warp_reduce_sum: distance First first, then half of it, down to 1.
template <int First, typename... Floats>
__device__ __forceinline__ void gdn_warp_sums(Floats&... v) {
#pragma unroll 1
  for (int s = First; s > 0; s >>= 1) {
    ((v += __shfl_xor_sync(0xFFFFFFFFu, v, s)), ...);
  }
}

__device__ __forceinline__ void gdn_upd_f4_2step(float4& s, float g01, float w0,
                                                 float4 k0, float u1,
                                                 float4 k1) {
  s.x = fmaf(u1, k1.x, fmaf(w0, k0.x, g01 * s.x));
  s.y = fmaf(u1, k1.y, fmaf(w0, k0.y, g01 * s.y));
  s.z = fmaf(u1, k1.z, fmaf(w0, k0.z, g01 * s.z));
  s.w = fmaf(u1, k1.w, fmaf(w0, k0.w, g01 * s.w));
}

__device__ __forceinline__ void gdn_upd_f4_1step(float4& s, float g, float u,
                                                 float4 k) {
  s.x = fmaf(u, k.x, g * s.x);
  s.y = fmaf(u, k.y, g * s.y);
  s.z = fmaf(u, k.z, g * s.z);
  s.w = fmaf(u, k.w, g * s.w);
}

}  // namespace
