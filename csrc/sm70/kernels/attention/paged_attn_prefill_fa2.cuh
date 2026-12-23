// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: SM70 FA2 Paged Prefill Helpers.
//   - Bit-exact fused q_gate epilogue helper (matches sigmoid_mul fallback)
//   - Register-only RegP32 PV accumulators (2-tile, 4-tile, 8-tile BM96)
//   - L1-bypassing (.cg) KV chunk loader for prefill & GQA decode
// STRICT HYGIENE: Zero Torch / CUTLASS / Python / getenv. lmem == 0B.
#pragma once

#include "paged_attn_common.cuh"
#include "sm70_fa2_common.cuh"

namespace onecat::paged_attn_fa2 {

// Bit-exact fused output gating applied AFTER FP16 rounding of attention output.
static __device__ __forceinline__ uint4 apply_gate_u4(uint4 out_u4,
                                                      const __half* gate_ptr) {
  const uint4 gv = sm70_fa2::load_half8_cg(gate_ptr);
  return make_uint4(paged_attn_gate_pair_u32(out_u4.x, gv.x),
                    paged_attn_gate_pair_u32(out_u4.y, gv.y),
                    paged_attn_gate_pair_u32(out_u4.z, gv.z),
                    paged_attn_gate_pair_u32(out_u4.w, gv.w));
}

// L1-bypassing (.cg) cooperative KV chunk loader into swizzled s_kv[32][kDChunk].
template <int kHeadDim, int kDChunk, OnecatKvCodec kCodec, int kThreads = 256>
static __device__ __forceinline__ void load_kv_chunk_to_smem_cg(
    __half* __restrict__ s_kv, const void* __restrict__ cache,
    const int64_t* __restrict__ s_slot_head,
    const uint8_t* __restrict__ s_valid, int32_t d_base, int32_t tid) {
  constexpr int32_t kCols8 = kDChunk / 8;
  constexpr int32_t kTotal8 = 32 * kCols8;

  if constexpr (kThreads == 128 && kDChunk == 128) {
    const int32_t r0 = tid >> 4;
    const int32_t r1 = r0 + 8;
    const int32_t r2 = r0 + 16;
    const int32_t r3 = r0 + 24;
    const int32_t c8 = tid & 15;
    const int32_t col_off = d_base + c8 * 8;

    if constexpr (kCodec == ONECAT_KV_FP16) {
      const __half* base_h = static_cast<const __half*>(cache);
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      auto load_pair = [&](int32_t ra, int32_t rb) {
        const bool va = (s_valid[ra] != 0u);
        const bool vb = (s_valid[rb] != 0u);
        const int64_t oa = s_slot_head[ra] * kHeadDim + col_off;
        const int64_t ob = s_slot_head[rb] * kHeadDim + col_off;
        const uint4 rawa = va ? sm70_fa2::load_half8_cg(base_h + oa) : z4;
        const uint4 rawb = vb ? sm70_fa2::load_half8_cg(base_h + ob) : z4;
        __half* da = s_kv + ra * 128;
        __half* db = s_kv + rb * 128;
        *reinterpret_cast<uint2*>(da + swizzle_c4(ra, c8 * 2 + 0) * 4) =
            make_uint2(rawa.x, rawa.y);
        *reinterpret_cast<uint2*>(da + swizzle_c4(ra, c8 * 2 + 1) * 4) =
            make_uint2(rawa.z, rawa.w);
        *reinterpret_cast<uint2*>(db + swizzle_c4(rb, c8 * 2 + 0) * 4) =
            make_uint2(rawb.x, rawb.y);
        *reinterpret_cast<uint2*>(db + swizzle_c4(rb, c8 * 2 + 1) * 4) =
            make_uint2(rawb.z, rawb.w);
      };
      load_pair(r0, r1);
      load_pair(r2, r3);
      return;
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      const int8_t* base_i8 = static_cast<const int8_t*>(cache);
      const uint2 z2 = make_uint2(0u, 0u);
      const bool v0 = (s_valid[r0] != 0u);
      const bool v1 = (s_valid[r1] != 0u);
      const bool v2 = (s_valid[r2] != 0u);
      const bool v3 = (s_valid[r3] != 0u);
      const uint2 raw0 =
          v0 ? sm70_fa2::ldg_cg_u2(reinterpret_cast<const uint2*>(
                   base_i8 + s_slot_head[r0] * kHeadDim + col_off))
             : z2;
      const uint2 raw1 =
          v1 ? sm70_fa2::ldg_cg_u2(reinterpret_cast<const uint2*>(
                   base_i8 + s_slot_head[r1] * kHeadDim + col_off))
             : z2;
      const uint2 raw2 =
          v2 ? sm70_fa2::ldg_cg_u2(reinterpret_cast<const uint2*>(
                   base_i8 + s_slot_head[r2] * kHeadDim + col_off))
             : z2;
      const uint2 raw3 =
          v3 ? sm70_fa2::ldg_cg_u2(reinterpret_cast<const uint2*>(
                   base_i8 + s_slot_head[r3] * kHeadDim + col_off))
             : z2;
      auto st_i8 = [&](int32_t r, bool vld, uint2 raw) {
        __half* d = s_kv + r * 128;
        *reinterpret_cast<uint2*>(d + swizzle_c4(r, c8 * 2 + 0) * 4) =
            vld ? make_uint2(int8x2_to_half2_div128(raw.x, 0x4140u),
                             int8x2_to_half2_div128(raw.x, 0x4342u))
                : z2;
        *reinterpret_cast<uint2*>(d + swizzle_c4(r, c8 * 2 + 1) * 4) =
            vld ? make_uint2(int8x2_to_half2_div128(raw.y, 0x4140u),
                             int8x2_to_half2_div128(raw.y, 0x4342u))
                : z2;
      };
      st_i8(r0, v0, raw0);
      st_i8(r1, v1, raw1);
      st_i8(r2, v2, raw2);
      st_i8(r3, v3, raw3);
      return;
    } else if constexpr (kCodec == ONECAT_KV_TQ4_NC) {
      const uint8_t* base_u8 = static_cast<const uint8_t*>(cache);
      const bool v0 = (s_valid[r0] != 0u);
      const bool v1 = (s_valid[r1] != 0u);
      const bool v2 = (s_valid[r2] != 0u);
      const bool v3 = (s_valid[r3] != 0u);
      const uint32_t raw0 =
          v0 ? __ldcg(reinterpret_cast<const uint32_t*>(
                   base_u8 + ((s_slot_head[r0] * kHeadDim + col_off) >> 1)))
             : 0u;
      const uint32_t raw1 =
          v1 ? __ldcg(reinterpret_cast<const uint32_t*>(
                   base_u8 + ((s_slot_head[r1] * kHeadDim + col_off) >> 1)))
             : 0u;
      const uint32_t raw2 =
          v2 ? __ldcg(reinterpret_cast<const uint32_t*>(
                   base_u8 + ((s_slot_head[r2] * kHeadDim + col_off) >> 1)))
             : 0u;
      const uint32_t raw3 =
          v3 ? __ldcg(reinterpret_cast<const uint32_t*>(
                   base_u8 + ((s_slot_head[r3] * kHeadDim + col_off) >> 1)))
             : 0u;
      const uint2 z2 = make_uint2(0u, 0u);
      auto st_tq4 = [&](int32_t r, bool vld, uint32_t raw) {
        __half* d = s_kv + r * 128;
        uint2 lo = z2, hi = z2;
        if (vld) onecat::tq4::decode8_h8_unit_half2(raw, lo, hi);
        *reinterpret_cast<uint2*>(d + swizzle_c4(r, c8 * 2 + 0) * 4) = lo;
        *reinterpret_cast<uint2*>(d + swizzle_c4(r, c8 * 2 + 1) * 4) = hi;
      };
      st_tq4(r0, v0, raw0);
      st_tq4(r1, v1, raw1);
      st_tq4(r2, v2, raw2);
      st_tq4(r3, v3, raw3);
      return;
    } else {
      const uint8_t* base_fp8 = static_cast<const uint8_t*>(cache);
      const uint2 z2 = make_uint2(0u, 0u);
      const bool v0 = (s_valid[r0] != 0u);
      const bool v1 = (s_valid[r1] != 0u);
      const bool v2 = (s_valid[r2] != 0u);
      const bool v3 = (s_valid[r3] != 0u);
      const uint2 raw0 =
          v0 ? sm70_fa2::ldg_cg_u2(reinterpret_cast<const uint2*>(
                   base_fp8 + s_slot_head[r0] * kHeadDim + col_off))
             : z2;
      const uint2 raw1 =
          v1 ? sm70_fa2::ldg_cg_u2(reinterpret_cast<const uint2*>(
                   base_fp8 + s_slot_head[r1] * kHeadDim + col_off))
             : z2;
      const uint2 raw2 =
          v2 ? sm70_fa2::ldg_cg_u2(reinterpret_cast<const uint2*>(
                   base_fp8 + s_slot_head[r2] * kHeadDim + col_off))
             : z2;
      const uint2 raw3 =
          v3 ? sm70_fa2::ldg_cg_u2(reinterpret_cast<const uint2*>(
                   base_fp8 + s_slot_head[r3] * kHeadDim + col_off))
             : z2;
      auto st_fp8 = [&](int32_t r, bool vld, uint2 raw) {
        __half* d = s_kv + r * 128;
        *reinterpret_cast<uint2*>(d + swizzle_c4(r, c8 * 2 + 0) * 4) =
            vld ? make_uint2(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                             e4m3x2_to_half2_div256(raw.x, 0x4342u))
                : z2;
        *reinterpret_cast<uint2*>(d + swizzle_c4(r, c8 * 2 + 1) * 4) =
            vld ? make_uint2(e4m3x2_to_half2_div256(raw.y, 0x4140u),
                             e4m3x2_to_half2_div256(raw.y, 0x4342u))
                : z2;
      };
      st_fp8(r0, v0, raw0);
      st_fp8(r1, v1, raw1);
      st_fp8(r2, v2, raw2);
      st_fp8(r3, v3, raw3);
      return;
    }
  } else {
#pragma unroll
    for (int32_t g = tid; g < kTotal8; g += kThreads) {
      const int32_t row = g / kCols8;
      const int32_t c8 = g - row * kCols8;
      uint2 u_lo = make_uint2(0u, 0u);
      uint2 u_hi = make_uint2(0u, 0u);
      if (s_valid[row] != 0u) {
        const int64_t elem_off = s_slot_head[row] * kHeadDim + d_base + c8 * 8;
        if constexpr (kCodec == ONECAT_KV_FP16) {
          const uint4 raw = sm70_fa2::load_half8_cg(
              static_cast<const __half*>(cache) + elem_off);
          u_lo = make_uint2(raw.x, raw.y);
          u_hi = make_uint2(raw.z, raw.w);
        } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
          const uint2 raw = sm70_fa2::ldg_cg_u2(reinterpret_cast<const uint2*>(
              static_cast<const int8_t*>(cache) + elem_off));
          u_lo = make_uint2(int8x2_to_half2_div128(raw.x, 0x4140u),
                            int8x2_to_half2_div128(raw.x, 0x4342u));
          u_hi = make_uint2(int8x2_to_half2_div128(raw.y, 0x4140u),
                            int8x2_to_half2_div128(raw.y, 0x4342u));
        } else {
          const uint2 raw = sm70_fa2::ldg_cg_u2(reinterpret_cast<const uint2*>(
              static_cast<const uint8_t*>(cache) + elem_off));
          u_lo = make_uint2(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                            e4m3x2_to_half2_div256(raw.x, 0x4342u));
          u_hi = make_uint2(e4m3x2_to_half2_div256(raw.y, 0x4140u),
                            e4m3x2_to_half2_div256(raw.y, 0x4342u));
        }
      }
      __half* row_dst = s_kv + row * kDChunk;
      *reinterpret_cast<uint2*>(row_dst + swizzle_c4(row, c8 * 2 + 0) * 4) =
          u_lo;
      *reinterpret_cast<uint2*>(row_dst + swizzle_c4(row, c8 * 2 + 1) * 4) =
          u_hi;
    }
  }
}

// Register-only RegP32 PV accumulators (zero s_p SMEM reads!).
static __device__ __forceinline__ void pv_accumulate_2tiles_regp(
    MmaTile8x32& t0, MmaTile8x32& t1, const sm70_fa2::RegP32& reg_p,
    const __half* __restrict__ s_kv, int32_t base_c4, int32_t v_k_sub,
    int32_t lane) {
  auto step = [&](int32_t kt, uint2 pa) {
    const int32_t v_row = kt + v_k_sub;
    const __half* v_ptr = s_kv + v_row * 64;
    const int32_t vm = swizzle_c4(v_row, 0);
    const uint2 vb0 =
        *reinterpret_cast<const uint2*>(v_ptr + ((0 + base_c4) ^ vm) * 4);
    const uint2 vb1 =
        *reinterpret_cast<const uint2*>(v_ptr + ((8 + base_c4) ^ vm) * 4);
    t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
    t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
  };
  step(0, reg_p.get<0>(lane));
  step(4, reg_p.get<1>(lane));
  step(8, reg_p.get<2>(lane));
  step(12, reg_p.get<3>(lane));
  step(16, reg_p.get<4>(lane));
  step(20, reg_p.get<5>(lane));
  step(24, reg_p.get<6>(lane));
  step(28, reg_p.get<7>(lane));
}

static __device__ __forceinline__ void pv_accumulate_4tiles_regp(
    MmaTile8x32& t0, MmaTile8x32& t1, MmaTile8x32& t2, MmaTile8x32& t3,
    const sm70_fa2::RegP32& reg_p, const __half* __restrict__ s_kv,
    int32_t base_c4, int32_t v_k_sub, int32_t lane) {
  auto step = [&](int32_t kt, uint2 pa) {
    const int32_t v_row = kt + v_k_sub;
    const __half* v_ptr = s_kv + v_row * 128;
    const int32_t vm = swizzle_c4(v_row, 0);
    const uint2 vb0 =
        *reinterpret_cast<const uint2*>(v_ptr + ((0 + base_c4) ^ vm) * 4);
    const uint2 vb1 =
        *reinterpret_cast<const uint2*>(v_ptr + ((8 + base_c4) ^ vm) * 4);
    const uint2 vb2 =
        *reinterpret_cast<const uint2*>(v_ptr + ((16 + base_c4) ^ vm) * 4);
    const uint2 vb3 =
        *reinterpret_cast<const uint2*>(v_ptr + ((24 + base_c4) ^ vm) * 4);
    t0.mma_rr(pa.x, pa.y, vb0.x, vb0.y);
    t1.mma_rr(pa.x, pa.y, vb1.x, vb1.y);
    t2.mma_rr(pa.x, pa.y, vb2.x, vb2.y);
    t3.mma_rr(pa.x, pa.y, vb3.x, vb3.y);
  };
  step(0, reg_p.get<0>(lane));
  step(4, reg_p.get<1>(lane));
  step(8, reg_p.get<2>(lane));
  step(12, reg_p.get<3>(lane));
  step(16, reg_p.get<4>(lane));
  step(20, reg_p.get<5>(lane));
  step(24, reg_p.get<6>(lane));
  step(28, reg_p.get<7>(lane));
}

// Software-pipelined D=256 BM96 PV (8 x 256 x 32) using register-only RegP32.
static __device__ __forceinline__ void pv_accumulate_d256_bm96_regp(
    FlashOAccum<256>& o_acc, const sm70_fa2::RegP32& reg_p,
    const __half* __restrict__ s_v, int32_t lane) {
  const int32_t v_k_sub = lane & 3;
  const int32_t pv_base_c4 = ((lane >> 2) & 3) * 2 + ((lane & 16) >> 4);
  auto ld_v = [&](const __half* vp, int32_t vm, int32_t base_c4) -> uint2 {
    return *reinterpret_cast<const uint2*>(
        vp + (((base_c4 + pv_base_c4) ^ vm) << 2));
  };
  auto pv_step05 = [&](uint32_t p0, uint32_t p1, const __half* vp, int32_t vm,
                       uint2 vb0, uint2 vb1, uint2& vb6, uint2& vb7) {
    const uint2 vb2 = ld_v(vp, vm, 16);
    o_acc.t0.mma_rr(p0, p1, vb0.x, vb0.y);
    const uint2 vb3 = ld_v(vp, vm, 24);
    o_acc.t1.mma_rr(p0, p1, vb1.x, vb1.y);
    const uint2 vb4 = ld_v(vp, vm, 32);
    o_acc.t2.mma_rr(p0, p1, vb2.x, vb2.y);
    const uint2 vb5 = ld_v(vp, vm, 40);
    o_acc.t3.mma_rr(p0, p1, vb3.x, vb3.y);
    vb6 = ld_v(vp, vm, 48);
    o_acc.t4.mma_rr(p0, p1, vb4.x, vb4.y);
    vb7 = ld_v(vp, vm, 56);
    o_acc.t5.mma_rr(p0, p1, vb5.x, vb5.y);
  };

  const __half* vp = s_v + (v_k_sub << 8);
  int32_t vm = swizzle_c4(v_k_sub, 0);
  uint2 vb0 = ld_v(vp, vm, 0);
  uint2 vb1 = ld_v(vp, vm, 8);

#pragma unroll 1
  for (int32_t ks = 0; ks < 8; ++ks) {
    const uint2 pa = reg_p.get_dynamic(ks, lane);
    uint2 vb6, vb7;
    pv_step05(pa.x, pa.y, vp, vm, vb0, vb1, vb6, vb7);
    if (ks < 7) {
      const int32_t v_row_n = ((ks + 1) << 2) + v_k_sub;
      vp = s_v + (v_row_n << 8);
      vm = swizzle_c4(v_row_n, 0);
      vb0 = ld_v(vp, vm, 0);
      o_acc.t6.mma_rr(pa.x, pa.y, vb6.x, vb6.y);
      vb1 = ld_v(vp, vm, 8);
      o_acc.t7.mma_rr(pa.x, pa.y, vb7.x, vb7.y);
    } else {
      o_acc.t6.mma_rr(pa.x, pa.y, vb6.x, vb6.y);
      o_acc.t7.mma_rr(pa.x, pa.y, vb7.x, vb7.y);
    }
  }
}

}  // namespace onecat::paged_attn_fa2
