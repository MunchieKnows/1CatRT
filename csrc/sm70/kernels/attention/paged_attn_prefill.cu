// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Volta SM70 HMMA884 Flash-V100 Prefill
// (head_dim = 64, 128, 256; FP16 / INT8 / FP8 KV). Zero getenv, lmem == 0.

#include "paged_attn_common.cuh"
#include "paged_attn_prefill_fa2.cuh"

namespace {

template <int kHeadDim, OnecatKvCodec kCodec>
__global__ __launch_bounds__(
    (kHeadDim == 256) ? 128 : 256,
    (kHeadDim <= 64) ? 2 : ((kHeadDim == 256) ? 3 : 1))
    void flash_v100_paged_prefill_kernel(
        const __half* __restrict__ q, const void* __restrict__ k_cache,
        const void* __restrict__ v_cache, const float* __restrict__ k_scales,
        const float* __restrict__ v_scales,
        const int32_t* __restrict__ block_table,
        const int32_t* __restrict__ seq_lens,
        const int32_t* __restrict__ query_start_loc,
        const __half* __restrict__ gate, __half* __restrict__ output,
        int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
        int32_t block_size, int32_t sliding_window, float softmax_scale,
        bool is_causal) {
  // D=256 uses BM=32 / 128 threads (24.6 KiB SMEM -> 3 CTAs/SM, zero s_p).
  // D=64/128 use separate s_k & s_v + RegP32 (zero s_p, zero QK->PV barrier).
  constexpr int32_t kBM = (kHeadDim == 256) ? 32 : 64;
  constexpr int32_t kThreads = (kHeadDim == 256) ? 128 : 256;
  constexpr int32_t kBN = 32;
  constexpr int32_t kDChunk = (kHeadDim == 256) ? 128 : kHeadDim;
  constexpr bool kSepKV = (kHeadDim <= 128);

  __shared__ alignas(16) __half s_q[kBM][kHeadDim];
  __shared__ alignas(16) __half s_kv[kBN][kDChunk];
  __shared__ alignas(16) __half s_v_sep[kSepKV ? kBN : 1][kSepKV ? kDChunk : 1];
  __shared__ int64_t s_slot_head[kBN];
  __shared__ float s_ks[kBN];
  __shared__ float s_vs[kBN];
  __shared__ uint8_t s_valid[kBN];
  __shared__ int32_t s_q_lo[kBM];
  __shared__ int32_t s_q_hi[kBM];

  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  // Longest-Processing-Time-First (LPT) tile order: schedule heaviest late
  // causal tiles first so tiny early tiles fill the tail wave!
  const int32_t q_tile_idx =
      (static_cast<int32_t>(gridDim.y) - 1) - static_cast<int32_t>(blockIdx.y);
  const int32_t q_tile_base = q_tile_idx * kBM;
  const int32_t seq = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t q_start = query_start_loc[seq];
  const int32_t q_len = query_start_loc[seq + 1] - q_start;
  if (q_tile_base >= q_len) {
    return;
  }

  const int32_t kv_len = seq_lens[seq];
  const int32_t q_tile_end = min(q_len, q_tile_base + kBM);
  const int32_t prefix_len = kv_len - q_len;

  const int32_t q_pos_min = prefix_len + q_tile_base;
  const int32_t q_pos_max = prefix_len + (q_tile_end - 1);

  const int32_t tile_kv_lo =
      (sliding_window > 0) ? max(0, q_pos_min - sliding_window + 1) : 0;
  int32_t tile_kv_hi = kv_len;
  if (is_causal) {
    tile_kv_hi = min(kv_len, q_pos_max + 1);
  } else if (sliding_window > 0) {
    tile_kv_hi = min(kv_len, q_pos_max + sliding_window);
  }

  const int32_t gqa_ratio = num_q_heads / num_kv_heads;
  const int32_t kv_head = q_head / gqa_ratio;

  // Cooperatively stage Q[q_tile_base .. +kBM-1, 0 .. kHeadDim-1] into swizzled
  // s_q.
  constexpr int32_t kQCols8 = kHeadDim / 8;
  constexpr int32_t kQTotal8 = kBM * kQCols8;
#pragma unroll 1
  for (int32_t g = tid; g < kQTotal8; g += kThreads) {
    const int32_t r = g / kQCols8;
    const int32_t c8 = g - r * kQCols8;
    uint2 u_lo = make_uint2(0u, 0u);
    uint2 u_hi = make_uint2(0u, 0u);
    if (q_tile_base + r < q_len) {
      const __half* qp =
          q +
          (static_cast<int64_t>(q_start + q_tile_base + r) * num_q_heads +
           q_head) *
              kHeadDim +
          c8 * 8;
      if ((reinterpret_cast<uintptr_t>(qp) & 15u) == 0u) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(qp));
        u_lo = make_uint2(raw.x, raw.y);
        u_hi = make_uint2(raw.z, raw.w);
      } else {
        const half2 h01 = __halves2half2(__ldg(qp + 0), __ldg(qp + 1));
        const half2 h23 = __halves2half2(__ldg(qp + 2), __ldg(qp + 3));
        const half2 h45 = __halves2half2(__ldg(qp + 4), __ldg(qp + 5));
        const half2 h67 = __halves2half2(__ldg(qp + 6), __ldg(qp + 7));
        u_lo = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                          *reinterpret_cast<const uint32_t*>(&h23));
        u_hi = make_uint2(*reinterpret_cast<const uint32_t*>(&h45),
                          *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    *reinterpret_cast<uint2*>(&s_q[r][swizzle_c4(r, c8 * 2 + 0) * 4]) = u_lo;
    *reinterpret_cast<uint2*>(&s_q[r][swizzle_c4(r, c8 * 2 + 1) * 4]) = u_hi;
  }
  if (tid < kBM) {
    const int32_t qi = q_tile_base + tid;
    if (qi < q_len) {
      const int32_t q_pos = prefix_len + qi;
      s_q_lo[tid] = (sliding_window > 0) ? max(0, q_pos - sliding_window + 1) : 0;
      if (is_causal) {
        s_q_hi[tid] = min(kv_len, q_pos + 1);
      } else if (sliding_window > 0) {
        s_q_hi[tid] = min(kv_len, q_pos + sliding_window);
      } else {
        s_q_hi[tid] = kv_len;
      }
    } else {
      s_q_lo[tid] = 0;
      s_q_hi[tid] = 0;
    }
  }
  __syncthreads();

  // Per-lane MMA coordinates (minimal live set for 3 CTAs/SM at D=256).
  const int32_t r_e = warp * 8 + ((lane & 16) >> 2) + (lane & 1);
  const int32_t c0 = ((lane >> 2) & 3) * 8 + (lane & 2);

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = softmax_scale * kLog2E;

  FlashOAccum<kHeadDim> o_acc;
  o_acc.zero();
  float m_e = -FLT_MAX;
  float l_e = 0.0f;
  float m_o = -FLT_MAX;
  float l_o = 0.0f;

  const int32_t* seq_blocks =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;

  for (int32_t kv_tile = tile_kv_lo; kv_tile < tile_kv_hi; kv_tile += kBN) {
    // 1. Pre-resolve physical page addresses & scales for all 32 KV tokens
    // once.
    if (tid < kBN) {
      const int32_t kv_pos = kv_tile + tid;
      uint8_t valid = 0u;
      int64_t sh = 0;
      float ks = 1.0f;
      float vs = 1.0f;
      if (kv_pos < tile_kv_hi) {
        const int32_t logical_block = kv_pos / block_size;
        const int32_t block_off = kv_pos - logical_block * block_size;
        const int32_t phys_block =
            (logical_block >= 0 && logical_block < max_blocks_per_seq)
                ? __ldg(seq_blocks + logical_block)
                : -1;
        if (phys_block >= 0) {
          valid = 1u;
          sh = (static_cast<int64_t>(phys_block) * block_size + block_off) *
                   num_kv_heads +
               kv_head;
          if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            ks = __ldg(k_scales + sh) * 128.0f;
            vs = __ldg(v_scales + sh) * 128.0f;
          } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
            ks = __ldg(k_scales + sh) * 256.0f;
            vs = __ldg(v_scales + sh) * 256.0f;
          } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
            ks = __ldg(k_scales + sh);
            vs = __ldg(v_scales + sh);
          }
        }
      }
      s_valid[tid] = valid;
      s_slot_head[tid] = sh;
      s_ks[tid] = ks * scale_log2;
      s_vs[tid] = vs;
    }
    __syncthreads();

    // 2. QK^T via Volta HMMA884 (S[kBM, 32] = Q @ K^T) using .cg KV loads.
    MmaTile8x32 s_acc;
    s_acc.zero();

    const int32_t in_quad = (lane & 3) | ((lane & 16) >> 2);
    const int32_t q_row_smem = warp * 8 + in_quad;
    const int32_t k_row_smem = ((lane >> 2) & 3) * 8 + in_quad;

    onecat::paged_attn_fa2::load_kv_chunk_to_smem_cg<kHeadDim, kDChunk, kCodec,
                                                     kThreads>(
        &s_kv[0][0], k_cache, s_slot_head, s_valid, 0, tid);
    if constexpr (kSepKV) {
      onecat::paged_attn_fa2::load_kv_chunk_to_smem_cg<kHeadDim, kDChunk,
                                                       kCodec, kThreads>(
          &s_v_sep[0][0], v_cache, s_slot_head, s_valid, 0, tid);
    }
    __syncthreads();
    if constexpr (kHeadDim == 256) {
      qk_accumulate_chunk<kHeadDim, kDChunk>(s_acc, &s_q[0][0], &s_kv[0][0],
                                             q_row_smem, k_row_smem, 0);
    } else {
      qk_accumulate_chunk_dual<kHeadDim, kDChunk>(
          s_acc, &s_q[0][0], &s_kv[0][0], q_row_smem, k_row_smem, 0);
    }

    if constexpr (kHeadDim == 256) {
      __syncthreads();
      onecat::paged_attn_fa2::load_kv_chunk_to_smem_cg<kHeadDim, kDChunk,
                                                       kCodec, kThreads>(
          &s_kv[0][0], k_cache, s_slot_head, s_valid, 128, tid);
      __syncthreads();
      qk_accumulate_chunk<kHeadDim, kDChunk>(s_acc, &s_q[0][0], &s_kv[0][0],
                                             q_row_smem, k_row_smem, 32);
    }

    // 3. Branch-free in-register online softmax + register-only RegP32 repack.
    const int32_t kv0 = kv_tile + c0 + 0;
    const int32_t kv1 = kv_tile + c0 + 1;
    const int32_t kv4 = kv_tile + c0 + 4;
    const int32_t kv5 = kv_tile + c0 + 5;
    const bool vld0 = (s_valid[c0 + 0] != 0u);
    const bool vld1 = (s_valid[c0 + 1] != 0u);
    const bool vld4 = (s_valid[c0 + 4] != 0u);
    const bool vld5 = (s_valid[c0 + 5] != 0u);
    const float ks0 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : s_ks[c0 + 0];
    const float ks1 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : s_ks[c0 + 1];
    const float ks4 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : s_ks[c0 + 4];
    const float ks5 = (kCodec == ONECAT_KV_FP16) ? scale_log2 : s_ks[c0 + 5];

    float alpha_e;
    uint32_t pe01_u32, pe45_u32;
    {
      const int32_t lo_e = s_q_lo[r_e];
      const int32_t hi_e = s_q_hi[r_e];
      const bool ok_e0 = vld0 && (kv0 >= lo_e) && (kv0 < hi_e);
      const bool ok_e1 = vld1 && (kv1 >= lo_e) && (kv1 < hi_e);
      const bool ok_e4 = vld4 && (kv4 >= lo_e) && (kv4 < hi_e);
      const bool ok_e5 = vld5 && (kv5 >= lo_e) && (kv5 < hi_e);

      const float se0 = ok_e0 ? (s_acc.v0 * ks0) : -FLT_MAX;
      const float se1 = ok_e1 ? (s_acc.v1 * ks1) : -FLT_MAX;
      const float se4 = ok_e4 ? (s_acc.v4 * ks4) : -FLT_MAX;
      const float se5 = ok_e5 ? (s_acc.v5 * ks5) : -FLT_MAX;

      const float tile_max_e =
          row_reduce_max_8(fmaxf(fmaxf(se0, se1), fmaxf(se4, se5)));
      const bool has_e = (tile_max_e > -1e30f);
      const float m_new_e = has_e ? fmaxf(m_e, tile_max_e) : m_e;
      alpha_e =
          has_e ? ((l_e > 0.0f) ? fast_exp2(m_e - m_new_e) : 0.0f) : 1.0f;
      const float pe0 = (has_e && ok_e0) ? fast_exp2(se0 - m_new_e) : 0.0f;
      const float pe1 = (has_e && ok_e1) ? fast_exp2(se1 - m_new_e) : 0.0f;
      const float pe4 = (has_e && ok_e4) ? fast_exp2(se4 - m_new_e) : 0.0f;
      const float pe5 = (has_e && ok_e5) ? fast_exp2(se5 - m_new_e) : 0.0f;
      const float tile_l_e = row_reduce_sum_8((pe0 + pe1) + (pe4 + pe5));
      if (has_e) {
        l_e = l_e * alpha_e + tile_l_e;
        m_e = m_new_e;
      }
      if constexpr (kCodec == ONECAT_KV_FP16) {
        const half2 h01 = __floats2half2_rn(pe0, pe1);
        const half2 h45 = __floats2half2_rn(pe4, pe5);
        pe01_u32 = *reinterpret_cast<const uint32_t*>(&h01);
        pe45_u32 = *reinterpret_cast<const uint32_t*>(&h45);
      } else {
        const half2 h01 =
            __floats2half2_rn(pe0 * s_vs[c0 + 0], pe1 * s_vs[c0 + 1]);
        const half2 h45 =
            __floats2half2_rn(pe4 * s_vs[c0 + 4], pe5 * s_vs[c0 + 5]);
        pe01_u32 = *reinterpret_cast<const uint32_t*>(&h01);
        pe45_u32 = *reinterpret_cast<const uint32_t*>(&h45);
      }
    }

    float alpha_o;
    uint32_t po23_u32, po67_u32;
    {
      const int32_t r_o = r_e + 2;
      const int32_t lo_o = s_q_lo[r_o];
      const int32_t hi_o = s_q_hi[r_o];
      const bool ok_o2 = vld0 && (kv0 >= lo_o) && (kv0 < hi_o);
      const bool ok_o3 = vld1 && (kv1 >= lo_o) && (kv1 < hi_o);
      const bool ok_o6 = vld4 && (kv4 >= lo_o) && (kv4 < hi_o);
      const bool ok_o7 = vld5 && (kv5 >= lo_o) && (kv5 < hi_o);

      const float so2 = ok_o2 ? (s_acc.v2 * ks0) : -FLT_MAX;
      const float so3 = ok_o3 ? (s_acc.v3 * ks1) : -FLT_MAX;
      const float so6 = ok_o6 ? (s_acc.v6 * ks4) : -FLT_MAX;
      const float so7 = ok_o7 ? (s_acc.v7 * ks5) : -FLT_MAX;

      const float tile_max_o =
          row_reduce_max_8(fmaxf(fmaxf(so2, so3), fmaxf(so6, so7)));
      const bool has_o = (tile_max_o > -1e30f);
      const float m_new_o = has_o ? fmaxf(m_o, tile_max_o) : m_o;
      alpha_o =
          has_o ? ((l_o > 0.0f) ? fast_exp2(m_o - m_new_o) : 0.0f) : 1.0f;
      const float po2 = (has_o && ok_o2) ? fast_exp2(so2 - m_new_o) : 0.0f;
      const float po3 = (has_o && ok_o3) ? fast_exp2(so3 - m_new_o) : 0.0f;
      const float po6 = (has_o && ok_o6) ? fast_exp2(so6 - m_new_o) : 0.0f;
      const float po7 = (has_o && ok_o7) ? fast_exp2(so7 - m_new_o) : 0.0f;
      const float tile_l_o = row_reduce_sum_8((po2 + po3) + (po6 + po7));
      if (has_o) {
        l_o = l_o * alpha_o + tile_l_o;
        m_o = m_new_o;
      }
      if constexpr (kCodec == ONECAT_KV_FP16) {
        const half2 h23 = __floats2half2_rn(po2, po3);
        const half2 h67 = __floats2half2_rn(po6, po7);
        po23_u32 = *reinterpret_cast<const uint32_t*>(&h23);
        po67_u32 = *reinterpret_cast<const uint32_t*>(&h67);
      } else {
        const half2 h23 =
            __floats2half2_rn(po2 * s_vs[c0 + 0], po3 * s_vs[c0 + 1]);
        const half2 h67 =
            __floats2half2_rn(po6 * s_vs[c0 + 4], po7 * s_vs[c0 + 5]);
        po23_u32 = *reinterpret_cast<const uint32_t*>(&h23);
        po67_u32 = *reinterpret_cast<const uint32_t*>(&h67);
      }
    }

    o_acc.scale_rows(alpha_e, alpha_o);
    onecat::sm70_fa2::RegP32 reg_p;
    reg_p.pack_u32(pe01_u32, pe45_u32, po23_u32, po67_u32, lane);

    // 4. PV via Volta HMMA884 (O[kBM, D] += RegP32 @ V[32, D]).
    const int32_t v_k_sub = lane & 3;
    const int32_t pv_base_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
    if constexpr (kHeadDim == 64) {
      onecat::paged_attn_fa2::pv_accumulate_2tiles_regp(
          o_acc.t0, o_acc.t1, reg_p, &s_v_sep[0][0], pv_base_c4, v_k_sub, lane);
    } else if constexpr (kHeadDim == 128) {
      onecat::paged_attn_fa2::pv_accumulate_4tiles_regp(
          o_acc.t0, o_acc.t1, o_acc.t2, o_acc.t3, reg_p, &s_v_sep[0][0],
          pv_base_c4, v_k_sub, lane);
    } else {
      __syncthreads();
      onecat::paged_attn_fa2::load_kv_chunk_to_smem_cg<kHeadDim, kDChunk,
                                                       kCodec, kThreads>(
          &s_kv[0][0], v_cache, s_slot_head, s_valid, 0, tid);
      __syncthreads();
      onecat::paged_attn_fa2::pv_accumulate_4tiles_regp(
          o_acc.t0, o_acc.t1, o_acc.t2, o_acc.t3, reg_p, &s_kv[0][0],
          pv_base_c4, v_k_sub, lane);
      __syncthreads();
      onecat::paged_attn_fa2::load_kv_chunk_to_smem_cg<kHeadDim, kDChunk,
                                                       kCodec, kThreads>(
          &s_kv[0][0], v_cache, s_slot_head, s_valid, 128, tid);
      __syncthreads();
      onecat::paged_attn_fa2::pv_accumulate_4tiles_regp(
          o_acc.t4, o_acc.t5, o_acc.t6, o_acc.t7, reg_p, &s_kv[0][0],
          pv_base_c4, v_k_sub, lane);
    }
    __syncthreads();
  }

  // 5. Epilogue: normalize O into FP16 via now-dead s_q, then coalesced uint4
  // stores. Re-read q_start/q_len (L1-hot) so neither stays live across loop.
  const float inv_l_e = (l_e > 0.0f) ? (1.0f / l_e) : 0.0f;
  const float inv_l_o = (l_o > 0.0f) ? (1.0f / l_o) : 0.0f;
  o_acc.store_half_smem(&s_q[0][0], r_e, r_e + 2, c0, inv_l_e, inv_l_o);
  __syncthreads();

  const int32_t q_start_ep = __ldg(query_start_loc + seq);
  const int32_t q_len_ep = __ldg(query_start_loc + seq + 1) - q_start_ep;
  const int32_t q_tile_base_ep =
      ((static_cast<int32_t>(gridDim.y) - 1) - static_cast<int32_t>(blockIdx.y)) *
      kBM;
  const int32_t q_head_ep = static_cast<int32_t>(blockIdx.x);
#pragma unroll 1
  for (int32_t g = tid; g < kQTotal8; g += kThreads) {
    const int32_t r = g / kQCols8;
    const int32_t c8 = g - r * kQCols8;
    if (q_tile_base_ep + r < q_len_ep) {
      const int64_t out_off =
          (static_cast<int64_t>(q_start_ep + q_tile_base_ep + r) * num_q_heads +
           q_head_ep) *
              kHeadDim +
          c8 * 8;
      uint4 val = *reinterpret_cast<const uint4*>(&s_q[r][c8 * 8]);
      if (gate != nullptr) {
        val = onecat::paged_attn_fa2::apply_gate_u4(val, gate + out_off);
      }
      onecat::sm70_fa2::store_half8_cg(output + out_off, val);
    }
  }
}


template <int kHeadDim, OnecatKvCodec kCodec>
OnecatStatus launch_paged_prefill_impl(const OnecatPagedAttnDesc* desc,
                                       const __half* gate, bool& gate_applied,
                                       int cur_dev, cudaStream_t cu_stream) {
  if constexpr (kHeadDim >= 128) {
    static std::atomic<uint32_t> prefill_carveout_mask{0u};
    const uint32_t dev_bit = 1u << (cur_dev & 31);
    if ((prefill_carveout_mask.load(std::memory_order_relaxed) & dev_bit) ==
        0u) {
      cudaFuncSetAttribute(flash_v100_paged_prefill_kernel<kHeadDim, kCodec>,
                           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      prefill_carveout_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    }
  }
  constexpr int32_t kPrefillBM = (kHeadDim == 256) ? 32 : 64;
  constexpr int32_t kPrefillThreads = (kHeadDim == 256) ? 128 : 256;
  const int32_t num_q_tiles = (desc->max_q_len + kPrefillBM - 1) / kPrefillBM;
  const dim3 grid(static_cast<unsigned int>(desc->num_q_heads),
                  static_cast<unsigned int>(num_q_tiles),
                  static_cast<unsigned int>(desc->num_seqs));
  flash_v100_paged_prefill_kernel<kHeadDim, kCodec>
      <<<grid, kPrefillThreads, 0, cu_stream>>>(
          static_cast<const __half*>(desc->q), desc->k_cache, desc->v_cache,
          static_cast<const float*>(desc->k_scales),
          static_cast<const float*>(desc->v_scales), desc->block_table,
          desc->seq_lens, desc->query_start_loc, gate,
          static_cast<__half*>(desc->output), desc->max_blocks_per_seq,
          desc->num_q_heads, desc->num_kv_heads, desc->block_size,
          desc->sliding_window, desc->softmax_scale, desc->is_causal);
  if (gate != nullptr) gate_applied = true;
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_paged_attention(prefill)");
}

template <OnecatKvCodec kCodec>
OnecatStatus launch_paged_prefill_codec(const OnecatPagedAttnDesc* desc,
                                        const __half* gate, bool& gate_applied,
                                        int cur_dev, cudaStream_t cu_stream) {
  switch (desc->head_dim) {
    case 64:
      return launch_paged_prefill_impl<64, kCodec>(desc, gate, gate_applied,
                                                   cur_dev, cu_stream);
    case 128:
      return launch_paged_prefill_impl<128, kCodec>(desc, gate, gate_applied,
                                                    cur_dev, cu_stream);
    case 256:
      return launch_paged_prefill_impl<256, kCodec>(desc, gate, gate_applied,
                                                    cur_dev, cu_stream);
    default:
      onecat::detail::set_last_error(
          "onecat_paged_attention(prefill): unsupported head_dim");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace

namespace onecat::paged_attn_detail {

OnecatStatus launch_paged_prefill(const OnecatPagedAttnDesc* desc,
                                  const __half* gate, bool& gate_applied,
                                  int cur_dev, cudaStream_t cu_stream) {
  switch (desc->kv_codec) {
    case ONECAT_KV_FP16:
      return launch_paged_prefill_codec<ONECAT_KV_FP16>(
          desc, gate, gate_applied, cur_dev, cu_stream);
    case ONECAT_KV_INT8_PER_TOKEN_HEAD:
      return launch_paged_prefill_codec<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
          desc, gate, gate_applied, cur_dev, cu_stream);
    case ONECAT_KV_FP8_E4M3:
      return launch_paged_prefill_codec<ONECAT_KV_FP8_E4M3>(
          desc, gate, gate_applied, cur_dev, cu_stream);
    case ONECAT_KV_TQ4_NC:
      if (desc->head_dim != 256) {
        onecat::detail::set_last_error(
            "onecat_paged_attention(prefill): ONECAT_KV_TQ4_NC requires head_dim==256");
        return ONECAT_ERR_UNSUPPORTED;
      }
      return launch_paged_prefill_impl<256, ONECAT_KV_TQ4_NC>(
          desc, gate, gate_applied, cur_dev, cu_stream);
    default:
      onecat::detail::set_last_error(
          "onecat_paged_attention: unsupported kv_codec");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

}  // namespace onecat::paged_attn_detail
