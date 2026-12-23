// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Shared Volta SM70 FlashAttention-2 Primitives.
// Ported natively to pure C++20/CUDA SM70 from focalcrest/flash-attention-sm70
// (sm70/main: convert_layout_C_to_A_v2 warp-shuffle P fragment, .cg L1-bypass
// global loads/stores, and branchless INT8/FP8 half2 dequantization).
// STRICT HYGIENE: Zero Torch / ATen / c10 / CUTLASS / Python / getenv.
// Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace onecat::sm70_fa2 {

// ============================================================================
// 1. L1-Bypassing (.cg) Global Loads & Stores (Volta L2 Streaming)
// ============================================================================
// Keeps hot Q / block-table / metadata resident in SM70 L1 while streaming K,
// V, and output tiles through L2 without evicting L1 lines.

static __device__ __forceinline__ uint4 ldg_cg_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

static __device__ __forceinline__ uint2 ldg_cg_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

static __device__ __forceinline__ void stg_cg_u4(uint4* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  *ptr = v;
#endif
}

static __device__ __forceinline__ void stg_cg_u2(uint2* ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.cg.v2.u32 [%0], {%1,%2};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y)
               : "memory");
#else
  *ptr = v;
#endif
}

static __device__ __forceinline__ uint4 load_half8_cg(const __half* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
    return ldg_cg_u4(reinterpret_cast<const uint4*>(ptr));
  }
  const half2 h01 = __halves2half2(__ldg(ptr + 0), __ldg(ptr + 1));
  const half2 h23 = __halves2half2(__ldg(ptr + 2), __ldg(ptr + 3));
  const half2 h45 = __halves2half2(__ldg(ptr + 4), __ldg(ptr + 5));
  const half2 h67 = __halves2half2(__ldg(ptr + 6), __ldg(ptr + 7));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23),
                    *reinterpret_cast<const uint32_t*>(&h45),
                    *reinterpret_cast<const uint32_t*>(&h67));
}

static __device__ __forceinline__ void store_half8_cg(__half* ptr, uint4 val) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
    stg_cg_u4(reinterpret_cast<uint4*>(ptr), val);
  } else {
    const __half* src = reinterpret_cast<const __half*>(&val);
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      ptr[j] = src[j];
    }
  }
}

// ============================================================================
// 2. Register-Only Volta m8n8k4 P Fragment (C -> A Warp-Shuffle Repack)
// ============================================================================
// Eliminates SMEM s_p round-trip (STS + __syncthreads + LDS) between QK^T
// (mma.m8n8k4.row.col) and PV (mma.m8n8k4.row.row).
//
// Input per lane from m8n8k4.row.col accumulator (8x32 tile across 4 quads):
//   row_e = ((lane & 16) >> 2) + (lane & 1),  row_o = row_e + 2
//   c0    = quad * 8 + (lane & 2),            quad  = (lane >> 2) & 3
//   pe01  = half2(P[row_e, c0 + 0], P[row_e, c0 + 1])
//   pe45  = half2(P[row_e, c0 + 4], P[row_e, c0 + 5])
//   po23  = half2(P[row_o, c0 + 0], P[row_o, c0 + 1])
//   po67  = half2(P[row_o, c0 + 4], P[row_o, c0 + 5])
//
// After two XOR-2 shuffles, each lane holds 8 contiguous halves of row
// in_quad = (lane & 3) | ((lane & 16) >> 2) for its own quad:
//   (b0_e, b1_e) = P[in_quad, quad*8 + 0..3]
//   (b0_o, b1_o) = P[in_quad, quad*8 + 4..7]
//
// For PV step kStep in 0..7 (kt = kStep * 4), broadcasting from
// src = (lane & 19) | ((kStep >> 1) << 2) delivers exact m8n8k4.row.row A
// operands (a0, a1) = P[in_quad, kt .. kt+3] in registers with zero SMEM.

struct RegP32 {
  uint32_t b0_e;
  uint32_t b1_e;
  uint32_t b0_o;
  uint32_t b1_o;

  __device__ __forceinline__ void pack_u32(uint32_t pe01, uint32_t pe45,
                                           uint32_t po23, uint32_t po67,
                                           int32_t lane) {
    const bool hi = (lane & 2) != 0;
    const uint32_t ex0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? pe01 : po23, 2);
    const uint32_t ex1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? pe45 : po67, 2);
    b0_e = hi ? ex0 : pe01;
    b1_e = hi ? po23 : ex0;
    b0_o = hi ? ex1 : pe45;
    b1_o = hi ? po67 : ex1;
  }

  __device__ __forceinline__ void pack_f32(float pe0, float pe1, float pe4,
                                           float pe5, float po2, float po3,
                                           float po6, float po7, int32_t lane) {
    const half2 h_e01 = __floats2half2_rn(pe0, pe1);
    const half2 h_e45 = __floats2half2_rn(pe4, pe5);
    const half2 h_o23 = __floats2half2_rn(po2, po3);
    const half2 h_o67 = __floats2half2_rn(po6, po7);
    pack_u32(*reinterpret_cast<const uint32_t*>(&h_e01),
             *reinterpret_cast<const uint32_t*>(&h_e45),
             *reinterpret_cast<const uint32_t*>(&h_o23),
             *reinterpret_cast<const uint32_t*>(&h_o67), lane);
  }

  template <int32_t kStep>
  __device__ __forceinline__ uint2 get(int32_t lane) const {
    static_assert(kStep >= 0 && kStep < 8, "RegP32::get kStep out of [0, 7]");
    const int32_t src = (lane & 19) | ((kStep >> 1) << 2);
    if constexpr ((kStep & 1) == 0) {
      return make_uint2(__shfl_sync(0xFFFFFFFFu, b0_e, src),
                        __shfl_sync(0xFFFFFFFFu, b1_e, src));
    } else {
      return make_uint2(__shfl_sync(0xFFFFFFFFu, b0_o, src),
                        __shfl_sync(0xFFFFFFFFu, b1_o, src));
    }
  }

  __device__ __forceinline__ uint2 get_dynamic(int32_t ks, int32_t lane) const {
    const int32_t src = (lane & 19) | ((ks >> 1) << 2);
    const bool odd = (ks & 1) != 0;
    return make_uint2(__shfl_sync(0xFFFFFFFFu, odd ? b0_o : b0_e, src),
                      __shfl_sync(0xFFFFFFFFu, odd ? b1_o : b1_e, src));
  }
};

// Specialization alias for KT = 16 kernels (kStep in 0..3, quads 0..1).
using RegP16 = RegP32;

// ============================================================================
// 3. Branchless SM70 INT8x8 & FP8 E4M3FNx8 -> Scaled FP16x8 Unpack
// ============================================================================
// Uses Volta FP16 half2 arithmetic to eliminate 32+ scalar I2F/FMUL/F2FP ops:
//   - INT8: 0x4C00|(i8^0x80) - 0x4C80 == i8/64.0 exact; * (scale * 64.0)
//     (scale*64 <= 33,010 <= 65,504 for any FP16-derived quantization scale).
//   - FP8 E4M3FN: bit-shift to FP16 / 256.0 exact (NaN -> 0); * (scale * 256.0)
//     (scale*256 <= 37,431 <= 65,504 for any FP16-derived quantization scale).

static __device__ __forceinline__ uint4 unpack_int8x8_scaled_f16u4(
    uint2 packed, float scale) {
  const uint32_t wx = packed.x ^ 0x80808080u;
  const uint32_t wy = packed.y ^ 0x80808080u;
  const uint32_t c_bits = 0x4C804C80u;
  const half2 hc = *reinterpret_cast<const half2*>(&c_bits);
  const half2 sc64 = __half2half2(__float2half_rn(scale * 64.0f));

  const uint32_t b0 = __byte_perm(wx, 0x4C4C4C4Cu, 0x4140u);
  const uint32_t b1 = __byte_perm(wx, 0x4C4C4C4Cu, 0x4342u);
  const uint32_t b2 = __byte_perm(wy, 0x4C4C4C4Cu, 0x4140u);
  const uint32_t b3 = __byte_perm(wy, 0x4C4C4C4Cu, 0x4342u);

  const half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&b0), hc), sc64);
  const half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&b1), hc), sc64);
  const half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&b2), hc), sc64);
  const half2 h3 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&b3), hc), sc64);

  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

static __device__ __forceinline__ uint32_t e4m3x2_to_h2_div256(uint32_t word,
                                                               uint32_t sel) {
  uint32_t x = __byte_perm(word, 0u, sel);
  if ((x & 0x0000007Fu) == 0x0000007Fu) x &= 0xFFFF0000u;
  if ((x & 0x007F0000u) == 0x007F0000u) x &= 0x0000FFFFu;
  return ((x << 8) & 0x80008000u) | ((x << 7) & 0x3F803F80u);
}

static __device__ __forceinline__ uint4 unpack_fp8x8_scaled_f16u4(
    uint2 packed, float scale) {
  const half2 sc256 = __half2half2(__float2half_rn(scale * 256.0f));
  const uint32_t b0 = e4m3x2_to_h2_div256(packed.x, 0x4140u);
  const uint32_t b1 = e4m3x2_to_h2_div256(packed.x, 0x4342u);
  const uint32_t b2 = e4m3x2_to_h2_div256(packed.y, 0x4140u);
  const uint32_t b3 = e4m3x2_to_h2_div256(packed.y, 0x4342u);

  const half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&b0), sc256);
  const half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&b1), sc256);
  const half2 h2 = __hmul2(*reinterpret_cast<const half2*>(&b2), sc256);
  const half2 h3 = __hmul2(*reinterpret_cast<const half2*>(&b3), sc256);

  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

}  // namespace onecat::sm70_fa2
