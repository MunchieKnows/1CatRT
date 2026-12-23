// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-SM70 Tensor Core Vision Varlen FlashAttention-2.
// Volta HMMA884 (mma.sync.aligned.m8n8k4) bidirectional multi-image SDPA for
// D in {64, 72, 80, 96, 128} (including Qwen4 ViT 27L H=16 D=72).
//   - BM=32, BN=32, 4 warps (128 threads), separate s_q / s_k / s_v
//   - Zero s_p SMEM via register-only RegP32 warp shuffle (C -> A)
//   - 2-barrier pipelined K/V prefetch with .cg L1-bypassing loads/stores
//   - Exact kHeadDim/4 QK^T steps (18 steps for D=72, zero wasted tail ops)
// STRICT HYGIENE: Zero Torch / CUTLASS / Python / getenv. regs <= 128, lmem == 0B.
#pragma once

#include "../attention/sm70_fa2_common.cuh"
#include "../common/sm70_common.cuh"

#include <atomic>
#include <cfloat>
#include <cstdint>

namespace onecat::vision_fa2 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
static __device__ __forceinline__ void mma_m8n8k4_rc(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void mma_m8n8k4_rr(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#else
static __device__ __forceinline__ void mma_m8n8k4_rc(float&, float&, float&,
                                                     float&, float&, float&,
                                                     float&, float&, uint32_t,
                                                     uint32_t, uint32_t,
                                                     uint32_t) {}
static __device__ __forceinline__ void mma_m8n8k4_rr(float&, float&, float&,
                                                     float&, float&, float&,
                                                     float&, float&, uint32_t,
                                                     uint32_t, uint32_t,
                                                     uint32_t) {}
#endif

static __device__ __forceinline__ float fast_exp2(float x) {
#if defined(__CUDA_ARCH__)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return exp2f(x);
#endif
}

static __device__ __forceinline__ float row_reduce_max_8(float val) {
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 4));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 8));
  return val;
}

static __device__ __forceinline__ float row_reduce_sum_8(float val) {
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
  val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
  return val;
}

static __device__ __forceinline__ int32_t find_first_image_for_token(
    int32_t tok, const int32_t* __restrict__ cu_seqlens, int32_t num_images) {
  int32_t lo = 0;
  int32_t hi = num_images - 1;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo) >> 1);
    if (__ldg(cu_seqlens + mid + 1) <= tok) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

struct MmaTile8x32 {
  float v0, v1, v2, v3, v4, v5, v6, v7;

  __device__ __forceinline__ void zero() {
    v0 = 0.0f;
    v1 = 0.0f;
    v2 = 0.0f;
    v3 = 0.0f;
    v4 = 0.0f;
    v5 = 0.0f;
    v6 = 0.0f;
    v7 = 0.0f;
  }

  __device__ __forceinline__ void mma_rc(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    mma_m8n8k4_rc(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void mma_rr(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    mma_m8n8k4_rr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void scale_rows(float a_e, float a_o) {
    v0 *= a_e;
    v1 *= a_e;
    v4 *= a_e;
    v5 *= a_e;
    v2 *= a_o;
    v3 *= a_o;
    v6 *= a_o;
    v7 *= a_o;
  }

  __device__ __forceinline__ void store_half_smem(__half* dst, int32_t stride,
                                                  int32_t r_e, int32_t r_o,
                                                  int32_t col_base, float inv_e,
                                                  float inv_o) const {
    *reinterpret_cast<half2*>(dst + r_e * stride + col_base + 0) =
        __floats2half2_rn(v0 * inv_e, v1 * inv_e);
    *reinterpret_cast<half2*>(dst + r_e * stride + col_base + 4) =
        __floats2half2_rn(v4 * inv_e, v5 * inv_e);
    *reinterpret_cast<half2*>(dst + r_o * stride + col_base + 0) =
        __floats2half2_rn(v2 * inv_o, v3 * inv_o);
    *reinterpret_cast<half2*>(dst + r_o * stride + col_base + 4) =
        __floats2half2_rn(v6 * inv_o, v7 * inv_o);
  }
};

// Explicit scalar register tile buffer (zero arrays -> guaranteed lmem == 0B).
template <int32_t kHeadDim>
struct KvRegBuf32 {
  static constexpr int32_t kD8 = kHeadDim / 8;
  static constexpr int32_t kTotalU4 = 32 * kD8;
  static constexpr int32_t kIters = (kTotalU4 + 127) / 128;

  uint4 r0, r1, r2, r3;

  __device__ __forceinline__ uint4 ld_one(const __half* __restrict__ src,
                                          int32_t g, int32_t kv_tile,
                                          int32_t tile_len, int32_t num_heads,
                                          int32_t head) {
    if (g >= kTotalU4) return make_uint4(0u, 0u, 0u, 0u);
    const int32_t r = g / kD8;
    const int32_t c8 = g - r * kD8;
    if (r >= tile_len) return make_uint4(0u, 0u, 0u, 0u);
    const int64_t off =
        (static_cast<int64_t>(kv_tile + r) * num_heads + head) * kHeadDim +
        (c8 << 3);
    return sm70_fa2::ldg_cg_u4(reinterpret_cast<const uint4*>(src + off));
  }

  template <int32_t kStride>
  __device__ __forceinline__ void st_one(__half (*s_dst)[kStride], int32_t g,
                                         uint4 val) const {
    if (g >= kTotalU4) return;
    const int32_t r = g / kD8;
    const int32_t c8 = g - r * kD8;
    *reinterpret_cast<uint4*>(&s_dst[r][c8 << 3]) = val;
  }

  __device__ __forceinline__ void load(const __half* __restrict__ src,
                                       int32_t kv_tile, int32_t tile_len,
                                       int32_t num_heads, int32_t head,
                                       int32_t tid) {
    r0 = ld_one(src, tid + 0, kv_tile, tile_len, num_heads, head);
    r1 = ld_one(src, tid + 128, kv_tile, tile_len, num_heads, head);
    if constexpr (kIters >= 3) {
      r2 = ld_one(src, tid + 256, kv_tile, tile_len, num_heads, head);
    }
    if constexpr (kIters >= 4) {
      r3 = ld_one(src, tid + 384, kv_tile, tile_len, num_heads, head);
    }
  }

  template <int32_t kStride>
  __device__ __forceinline__ void store(__half (*s_dst)[kStride],
                                        int32_t tid) const {
    st_one(s_dst, tid + 0, r0);
    st_one(s_dst, tid + 128, r1);
    if constexpr (kIters >= 3) st_one(s_dst, tid + 256, r2);
    if constexpr (kIters >= 4) st_one(s_dst, tid + 384, r3);
  }
};

template <int32_t kNTiles>
struct VisionOAccum;

template <>
struct VisionOAccum<2> {
  MmaTile8x32 t0, t1;
  __device__ __forceinline__ void zero() {
    t0.zero();
    t1.zero();
  }
  __device__ __forceinline__ void scale_rows(float a_e, float a_o) {
    t0.scale_rows(a_e, a_o);
    t1.scale_rows(a_e, a_o);
  }
  template <int32_t kStride>
  __device__ __forceinline__ void pv_step(uint2 pa, const __half* v_row_ptr,
                                          int32_t v_col_sub) {
    const uint2 vb0 =
        *reinterpret_cast<const uint2*>(v_row_ptr + 0 + v_col_sub);
    const uint2 vb1 =
        *reinterpret_cast<const uint2*>(v_row_ptr + 32 + v_col_sub);
    t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
    t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
  }
  template <int32_t kStride>
  __device__ __forceinline__ void store_half_smem(__half (*s_out)[kStride],
                                                  int32_t r_e, int32_t r_o,
                                                  int32_t c0, float inv_e,
                                                  float inv_o) const {
    t0.store_half_smem(&s_out[0][0], kStride, r_e, r_o, 0 + c0, inv_e, inv_o);
    t1.store_half_smem(&s_out[0][0], kStride, r_e, r_o, 32 + c0, inv_e, inv_o);
  }
};

template <>
struct VisionOAccum<3> {
  MmaTile8x32 t0, t1, t2;
  __device__ __forceinline__ void zero() {
    t0.zero();
    t1.zero();
    t2.zero();
  }
  __device__ __forceinline__ void scale_rows(float a_e, float a_o) {
    t0.scale_rows(a_e, a_o);
    t1.scale_rows(a_e, a_o);
    t2.scale_rows(a_e, a_o);
  }
  template <int32_t kStride>
  __device__ __forceinline__ void pv_step(uint2 pa, const __half* v_row_ptr,
                                          int32_t v_col_sub) {
    const uint2 vb0 =
        *reinterpret_cast<const uint2*>(v_row_ptr + 0 + v_col_sub);
    const uint2 vb1 =
        *reinterpret_cast<const uint2*>(v_row_ptr + 32 + v_col_sub);
    const uint2 vb2 =
        *reinterpret_cast<const uint2*>(v_row_ptr + 64 + v_col_sub);
    t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
    t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
    t2.mma_rr(pa.x, pa.y, vb2.x, vb2.y);
  }
  template <int32_t kStride>
  __device__ __forceinline__ void store_half_smem(__half (*s_out)[kStride],
                                                  int32_t r_e, int32_t r_o,
                                                  int32_t c0, float inv_e,
                                                  float inv_o) const {
    t0.store_half_smem(&s_out[0][0], kStride, r_e, r_o, 0 + c0, inv_e, inv_o);
    t1.store_half_smem(&s_out[0][0], kStride, r_e, r_o, 32 + c0, inv_e, inv_o);
    t2.store_half_smem(&s_out[0][0], kStride, r_e, r_o, 64 + c0, inv_e, inv_o);
  }
};

template <>
struct VisionOAccum<4> {
  MmaTile8x32 t0, t1, t2, t3;
  __device__ __forceinline__ void zero() {
    t0.zero();
    t1.zero();
    t2.zero();
    t3.zero();
  }
  __device__ __forceinline__ void scale_rows(float a_e, float a_o) {
    t0.scale_rows(a_e, a_o);
    t1.scale_rows(a_e, a_o);
    t2.scale_rows(a_e, a_o);
    t3.scale_rows(a_e, a_o);
  }
  template <int32_t kStride>
  __device__ __forceinline__ void pv_step(uint2 pa, const __half* v_row_ptr,
                                          int32_t v_col_sub) {
    const uint2 vb0 =
        *reinterpret_cast<const uint2*>(v_row_ptr + 0 + v_col_sub);
    const uint2 vb1 =
        *reinterpret_cast<const uint2*>(v_row_ptr + 32 + v_col_sub);
    const uint2 vb2 =
        *reinterpret_cast<const uint2*>(v_row_ptr + 64 + v_col_sub);
    const uint2 vb3 =
        *reinterpret_cast<const uint2*>(v_row_ptr + 96 + v_col_sub);
    t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
    t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
    t2.mma_rr(pa.x, pa.y, vb2.x, vb2.y);
    t3.mma_rr(pa.x, pa.y, vb3.x, vb3.y);
  }
  template <int32_t kStride>
  __device__ __forceinline__ void store_half_smem(__half (*s_out)[kStride],
                                                  int32_t r_e, int32_t r_o,
                                                  int32_t c0, float inv_e,
                                                  float inv_o) const {
    t0.store_half_smem(&s_out[0][0], kStride, r_e, r_o, 0 + c0, inv_e, inv_o);
    t1.store_half_smem(&s_out[0][0], kStride, r_e, r_o, 32 + c0, inv_e, inv_o);
    t2.store_half_smem(&s_out[0][0], kStride, r_e, r_o, 64 + c0, inv_e, inv_o);
    t3.store_half_smem(&s_out[0][0], kStride, r_e, r_o, 96 + c0, inv_e, inv_o);
  }
};

template <int32_t kHeadDim>
__global__ __launch_bounds__(128, 4) void
vision_varlen_fa2_hmma_kernel(const __half* __restrict__ q,
                              const __half* __restrict__ k,
                              const __half* __restrict__ v,
                              const int32_t* __restrict__ cu_seqlens,
                              __half* __restrict__ output, int32_t total_tokens,
                              int32_t num_images, int32_t num_heads,
                              float softmax_scale) {
  static_assert(kHeadDim == 64 || kHeadDim == 72 || kHeadDim == 80 ||
                    kHeadDim == 96 || kHeadDim == 128,
                "kHeadDim must be 64, 72, 80, 96, or 128");
  constexpr int32_t kBM = 32;
  constexpr int32_t kBN = 32;
  constexpr int32_t kD8 = kHeadDim / 8;
  constexpr int32_t kPadCols = ((kHeadDim + 31) / 32) * 32;
  constexpr int32_t kNTiles = kPadCols / 32;
  constexpr int32_t kSmemStride = kPadCols + 8;

  __shared__ alignas(16) __half s_q[kBM][kSmemStride];
  __shared__ alignas(16) __half s_k[kBN][kSmemStride];
  __shared__ alignas(16) __half s_v[kBN][kSmemStride];

  const int32_t tile_tok_start = static_cast<int32_t>(blockIdx.x) * kBM;
  if (tile_tok_start >= total_tokens) return;
  const int32_t tile_tok_end = min(tile_tok_start + kBM, total_tokens);
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t quad = (lane >> 2) & 3;
  const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int32_t q_row = warp * 8 + in_quad;
  const int32_t k_row = quad * 8 + in_quad;
  const int32_t r_e = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t r_o = r_e + 2;
  const int32_t c0 = quad * 8 + (lane & 2);
  const int32_t v_k_sub = lane & 3;
  const int32_t v_col_sub = quad * 8 + ((lane & 16) >> 2);

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = softmax_scale * kLog2E;

  const int32_t img_first =
      find_first_image_for_token(tile_tok_start, cu_seqlens, num_images);

  // Zero padded tail columns of s_v once per CTA (cols kHeadDim..kPadCols-1).
  if constexpr (kHeadDim < kPadCols) {
    constexpr int32_t kTail8 = (kPadCols - kHeadDim) / 8;
    constexpr int32_t kTailTotal = kBN * kTail8;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int32_t g = tid; g < kTailTotal; g += 128) {
      const int32_t r = g / kTail8;
      const int32_t tc8 = g - r * kTail8;
      *reinterpret_cast<uint4*>(&s_v[r][kHeadDim + (tc8 << 3)]) = zero4;
    }
  }

  for (int32_t img = img_first; img < num_images; ++img) {
    const int32_t img_start = __ldg(cu_seqlens + img);
    const int32_t img_end = __ldg(cu_seqlens + img + 1);
    if (img_start >= tile_tok_end) break;
    if (img_end <= tile_tok_start || img_end <= img_start) continue;

    const int32_t seg_q_start = max(tile_tok_start, img_start);
    const int32_t seg_q_end = min(tile_tok_end, img_end);

    // Stage Q[tile_tok_start .. +31] (zeros outside [seg_q_start, seg_q_end)).
    constexpr int32_t kTotalU4 = kBM * kD8;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int32_t g = tid; g < kTotalU4; g += 128) {
      const int32_t r = g / kD8;
      const int32_t c8 = g - r * kD8;
      const int32_t q_tok = tile_tok_start + r;
      uint4 qv = zero4;
      if (q_tok >= seg_q_start && q_tok < seg_q_end) {
        const int64_t q_off =
            (static_cast<int64_t>(q_tok) * num_heads + head) * kHeadDim +
            (c8 << 3);
        qv = __ldg(reinterpret_cast<const uint4*>(q + q_off));
      }
      *reinterpret_cast<uint4*>(&s_q[r][c8 << 3]) = qv;
    }

    // Prologue: load first K tile into s_k.
    KvRegBuf32<kHeadDim> kv_buf;
    kv_buf.load(k, img_start, min(kBN, img_end - img_start), num_heads, head,
                tid);
    kv_buf.store(s_k, tid);
    __syncthreads();

    VisionOAccum<kNTiles> o_acc;
    o_acc.zero();
    float m_e = -FLT_MAX;
    float l_e = 0.0f;
    float m_o = -FLT_MAX;
    float l_o = 0.0f;

    constexpr bool kPrefetchInRegs = (kHeadDim <= 96);

    for (int32_t kv_tile = img_start; kv_tile < img_end; kv_tile += kBN) {
      const int32_t tile_len = min(kBN, img_end - kv_tile);
      const int32_t next_kv_tile = kv_tile + kBN;

      // 1. Load V_cur: overlap in regs for D<=96, direct to dead s_v for D=128
      //    so D=128 stays strictly <= 128 regs with 0B stack/local spill.
      kv_buf.load(v, kv_tile, tile_len, num_heads, head, tid);
      if constexpr (!kPrefetchInRegs) {
        kv_buf.store(s_v, tid);
      }

      // 2. QK^T via Volta HMMA884 (exact kHeadDim/4 steps).
      MmaTile8x32 s_acc;
      s_acc.zero();
      if constexpr (kHeadDim == 128) {
#pragma unroll 1
        for (int32_t c8 = 0; c8 < kD8; ++c8) {
          const uint4 qa = *reinterpret_cast<const uint4*>(&s_q[q_row][c8 << 3]);
          const uint4 kb = *reinterpret_cast<const uint4*>(&s_k[k_row][c8 << 3]);
          s_acc.mma_rc(qa.x, qa.y, kb.x, kb.y);
          s_acc.mma_rc(qa.z, qa.w, kb.z, kb.w);
        }
      } else {
#pragma unroll
        for (int32_t c8 = 0; c8 < kD8; ++c8) {
          const uint4 qa = *reinterpret_cast<const uint4*>(&s_q[q_row][c8 << 3]);
          const uint4 kb = *reinterpret_cast<const uint4*>(&s_k[k_row][c8 << 3]);
          s_acc.mma_rc(qa.x, qa.y, kb.x, kb.y);
          s_acc.mma_rc(qa.z, qa.w, kb.z, kb.w);
        }
      }

      // 3. Commit V_cur to s_v (s_v is dead since Barrier #2 / prologue).
      if constexpr (kPrefetchInRegs) {
        kv_buf.store(s_v, tid);
      }

      // 4. Online softmax + register-only RegP32 warp-shuffle repack (zero s_p).
      const bool ok0 = (c0 + 0 < tile_len);
      const bool ok1 = (c0 + 1 < tile_len);
      const bool ok4 = (c0 + 4 < tile_len);
      const bool ok5 = (c0 + 5 < tile_len);

      const float se0 = ok0 ? (s_acc.v0 * scale_log2) : -FLT_MAX;
      const float se1 = ok1 ? (s_acc.v1 * scale_log2) : -FLT_MAX;
      const float se4 = ok4 ? (s_acc.v4 * scale_log2) : -FLT_MAX;
      const float se5 = ok5 ? (s_acc.v5 * scale_log2) : -FLT_MAX;
      const float tmax_e =
          row_reduce_max_8(fmaxf(fmaxf(se0, se1), fmaxf(se4, se5)));
      const bool has_e = (tmax_e > -1e30f);
      const float m_new_e = has_e ? fmaxf(m_e, tmax_e) : m_e;
      const float alpha_e =
          has_e ? ((l_e > 0.0f) ? fast_exp2(m_e - m_new_e) : 0.0f) : 1.0f;
      const float pe0 = (has_e && ok0) ? fast_exp2(se0 - m_new_e) : 0.0f;
      const float pe1 = (has_e && ok1) ? fast_exp2(se1 - m_new_e) : 0.0f;
      const float pe4 = (has_e && ok4) ? fast_exp2(se4 - m_new_e) : 0.0f;
      const float pe5 = (has_e && ok5) ? fast_exp2(se5 - m_new_e) : 0.0f;
      const float tile_l_e = row_reduce_sum_8((pe0 + pe1) + (pe4 + pe5));
      if (has_e) {
        l_e = fmaf(l_e, alpha_e, tile_l_e);
        m_e = m_new_e;
      }

      const float so2 = ok0 ? (s_acc.v2 * scale_log2) : -FLT_MAX;
      const float so3 = ok1 ? (s_acc.v3 * scale_log2) : -FLT_MAX;
      const float so6 = ok4 ? (s_acc.v6 * scale_log2) : -FLT_MAX;
      const float so7 = ok5 ? (s_acc.v7 * scale_log2) : -FLT_MAX;
      const float tmax_o =
          row_reduce_max_8(fmaxf(fmaxf(so2, so3), fmaxf(so6, so7)));
      const bool has_o = (tmax_o > -1e30f);
      const float m_new_o = has_o ? fmaxf(m_o, tmax_o) : m_o;
      const float alpha_o =
          has_o ? ((l_o > 0.0f) ? fast_exp2(m_o - m_new_o) : 0.0f) : 1.0f;
      const float po2 = (has_o && ok0) ? fast_exp2(so2 - m_new_o) : 0.0f;
      const float po3 = (has_o && ok1) ? fast_exp2(so3 - m_new_o) : 0.0f;
      const float po6 = (has_o && ok4) ? fast_exp2(so6 - m_new_o) : 0.0f;
      const float po7 = (has_o && ok5) ? fast_exp2(so7 - m_new_o) : 0.0f;
      const float tile_l_o = row_reduce_sum_8((po2 + po3) + (po6 + po7));
      if (has_o) {
        l_o = fmaf(l_o, alpha_o, tile_l_o);
        m_o = m_new_o;
      }

      o_acc.scale_rows(alpha_e, alpha_o);

      sm70_fa2::RegP32 reg_p;
      reg_p.pack_f32(pe0, pe1, pe4, pe5, po2, po3, po6, po7, lane);

      // BARRIER #1 of 2: s_v (V_cur) ready; s_k is dead!
      __syncthreads();

      // 5. Load K_next: overlap in regs for D<=96, direct to dead s_k for D=128.
      if (next_kv_tile < img_end) {
        kv_buf.load(k, next_kv_tile, min(kBN, img_end - next_kv_tile),
                    num_heads, head, tid);
        if constexpr (!kPrefetchInRegs) {
          kv_buf.store(s_k, tid);
        }
      }

      // 6. PV via Volta HMMA884 using register-only reg_p + s_v.
      if constexpr (kHeadDim == 128) {
#pragma unroll 1
        for (int32_t ks = 0; ks < 8; ++ks) {
          o_acc.template pv_step<kSmemStride>(
              reg_p.get_dynamic(ks, lane), &s_v[(ks << 2) + v_k_sub][0],
              v_col_sub);
        }
      } else {
        o_acc.template pv_step<kSmemStride>(reg_p.get<0>(lane),
                                            &s_v[0 + v_k_sub][0], v_col_sub);
        o_acc.template pv_step<kSmemStride>(reg_p.get<1>(lane),
                                            &s_v[4 + v_k_sub][0], v_col_sub);
        o_acc.template pv_step<kSmemStride>(reg_p.get<2>(lane),
                                            &s_v[8 + v_k_sub][0], v_col_sub);
        o_acc.template pv_step<kSmemStride>(reg_p.get<3>(lane),
                                            &s_v[12 + v_k_sub][0], v_col_sub);
        o_acc.template pv_step<kSmemStride>(reg_p.get<4>(lane),
                                            &s_v[16 + v_k_sub][0], v_col_sub);
        o_acc.template pv_step<kSmemStride>(reg_p.get<5>(lane),
                                            &s_v[20 + v_k_sub][0], v_col_sub);
        o_acc.template pv_step<kSmemStride>(reg_p.get<6>(lane),
                                            &s_v[24 + v_k_sub][0], v_col_sub);
        o_acc.template pv_step<kSmemStride>(reg_p.get<7>(lane),
                                            &s_v[28 + v_k_sub][0], v_col_sub);
      }

      // 7. Commit K_next to dead s_k + BARRIER #2 of 2: s_k ready, s_v dead!
      if (next_kv_tile < img_end) {
        if constexpr (kPrefetchInRegs) {
          kv_buf.store(s_k, tid);
        }
        __syncthreads();
      }
    }

    // Epilogue: s_q is dead since last Barrier #1. Stage normalized FP16
    // outputs into s_q, sync once, and emit coalesced .cg uint4 stores.
    const float inv_l_e = (l_e > 0.0f) ? (1.0f / l_e) : 0.0f;
    const float inv_l_o = (l_o > 0.0f) ? (1.0f / l_o) : 0.0f;
    o_acc.store_half_smem(s_q, r_e, r_o, c0, inv_l_e, inv_l_o);
    __syncthreads();

#pragma unroll
    for (int32_t g = tid; g < kTotalU4; g += 128) {
      const int32_t r = g / kD8;
      const int32_t c8 = g - r * kD8;
      const int32_t q_tok = tile_tok_start + r;
      if (q_tok >= seg_q_start && q_tok < seg_q_end) {
        const int64_t out_off =
            (static_cast<int64_t>(q_tok) * num_heads + head) * kHeadDim +
            (c8 << 3);
        const uint4 val = *reinterpret_cast<const uint4*>(&s_q[r][c8 << 3]);
        sm70_fa2::stg_cg_u4(reinterpret_cast<uint4*>(output + out_off), val);
      }
    }

    if (img_end >= tile_tok_end) break;
    __syncthreads();
  }
}

template <int32_t kHeadDim>
static inline void ensure_vision_fa2_carveout(int dev) {
  static std::atomic<uint32_t> mask{0u};
  const uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
  if (bit != 0u && (mask.load(std::memory_order_relaxed) & bit) != 0u) return;
  cudaFuncSetAttribute(vision_varlen_fa2_hmma_kernel<kHeadDim>,
                       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  if (bit != 0u) mask.fetch_or(bit, std::memory_order_relaxed);
}

template <int32_t kHeadDim>
static inline OnecatStatus launch_vision_varlen_fa2_hmma(
    const __half* q, const __half* k, const __half* v,
    const int32_t* cu_seqlens, __half* output, int32_t total_tokens,
    int32_t num_images, int32_t num_heads, float scale, int dev,
    cudaStream_t cu) {
  ensure_vision_fa2_carveout<kHeadDim>(dev);
  const dim3 grid(
      static_cast<unsigned int>(onecat::sm70::ceil_div(total_tokens, 32)),
      static_cast<unsigned int>(num_heads), 1u);
  vision_varlen_fa2_hmma_kernel<kHeadDim><<<grid, 128, 0, cu>>>(
      q, k, v, cu_seqlens, output, total_tokens, num_images, num_heads, scale);
  return onecat::sm70::check_kernel_launch("vision_varlen_fa2_hmma_kernel");
}

}  // namespace onecat::vision_fa2
