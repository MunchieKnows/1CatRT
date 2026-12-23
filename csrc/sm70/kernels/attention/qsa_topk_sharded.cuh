// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Sharded 4-CTA Local Top-K & Bitonic Merge
// Helpers (included by qsa_topk.cu inside anonymous namespace).
// Zero getenv, LOCAL == 0 on SM70. Supports runtime 2K..1M+ context lengths
// inside 1M CUDA Graphs (zero HBM score re-read through 256K tokens on TP=2).
#pragma once

constexpr int32_t kQsaLoc4MaxTok = 32;
__device__ uint32_t g_qsa_loc4_hist[kQsaLoc4MaxTok][512];
__device__ uint64_t g_qsa_loc4_ties[kQsaLoc4MaxTok][512];
__device__ uint32_t g_qsa_loc4_ctrl[kQsaLoc4MaxTok][8];

// 4-CTA x 512t sharded local top-K (32..128 CTAs on 80 SMs for M=8..32;
// Green-Context safe on >=16 SMs). Direct L2-hot histogram, REG<=40, LOCAL==0.
// Runtime `my_valid_pages` dispatch keeps zero HBM score re-read up to 8192
// local pages (256K global tokens on TP=2, 512K on TP=4) and streams cleanly
// across all 4 CTAs/token up to 1M+ context inside a 1M CUDA Graph.
__global__ __launch_bounds__(512, 2) void qsa_scores_to_local_topk_4cta_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_positions,
    const int32_t* __restrict__ seq_lens, uint64_t* __restrict__ out_local_pairs,
    int32_t num_seqs, int32_t num_tokens, int32_t max_pages,
    int32_t local_total_cols, int32_t block_size, int32_t topk_num_pages,
    int32_t min_sparse_kv_len, int32_t shard_rank, int32_t shard_count) {
  constexpr uint32_t kParts = 4u;
  __shared__ uint32_t s_fhist[16], s_warp_tot[16], s_b_thr, s_rem, s_tie_tot,
      s_is_last;
  __shared__ __align__(16) uint64_t s_t64[512];

  const uint32_t part = blockIdx.x;
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  if (tok >= num_tokens) return;

  int32_t num_valid_pages = 0, tail_page = -1, causal_cblocks = 0;
  if (!qsa_resolve_tok_meta(token_to_seq, query_positions, seq_lens, tok,
                            num_seqs, max_pages, block_size, min_sparse_kv_len,
                            num_valid_pages, tail_page, causal_cblocks))
    return;
  if (num_valid_pages <= topk_num_pages) return;

  const int32_t full_chunks = num_valid_pages >> 3;
  const int32_t my_full_chunks =
      (full_chunks + shard_count - 1 - shard_rank) / shard_count;
  const int32_t my_valid_pages =
      (my_full_chunks << 3) +
      (((full_chunks % shard_count) == shard_rank) ? (num_valid_pages & 7) : 0);
  uint64_t* out_row =
      out_local_pairs + static_cast<int64_t>(tok) * topk_num_pages;
  const float* score_row =
      scores + static_cast<int64_t>(tok) * local_total_cols;

  if (my_valid_pages <= topk_num_pages) {
    if (part == 0u && tid < topk_num_pages) {
      if (tid < my_valid_pages) {
        const int32_t gp =
            qsa_sharded_local_to_global_page(tid, shard_rank, shard_count);
        out_row[tid] = qsa_pack_key_page(
            qsa_load_sharded_page_key_p4(score_row, tid, gp, tail_page,
                                         causal_cblocks),
            gp);
      } else {
        out_row[tid] = 0ULL;
      }
    }
    return;
  }

  auto load_key_at = [&](int32_t lp) -> uint32_t {
    const int32_t gp =
        qsa_sharded_local_to_global_page(lp, shard_rank, shard_count);
    return qsa_load_sharded_page_key_p4(score_row, lp, gp, tail_page,
                                        causal_cblocks);
  };

  const int32_t reg_chunks = (my_valid_pages <= 2048)
                                 ? 1
                                 : ((my_valid_pages <= 4096)
                                        ? 2
                                        : ((my_valid_pages <= 8192) ? 4 : 0));
  const int32_t p_beg = static_cast<int32_t>(part) * (reg_chunks * 512);
  uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
  bool ok0 = false, ok1 = false, ok2 = false, ok3 = false;

  if (reg_chunks > 0) {
    const int32_t lp0 = p_beg + tid;
    ok0 = (lp0 < my_valid_pages);
    if (ok0) k0 = load_key_at(lp0);
    qsa_hist_add_fast_u32(g_qsa_loc4_hist[tok],
                          ok0 ? qsa_coarse_bin_512(k0) : 0u, ok0, lane);
    if (reg_chunks >= 2) {
      const int32_t lp1 = p_beg + 512 + tid;
      ok1 = (lp1 < my_valid_pages);
      if (ok1) k1 = load_key_at(lp1);
      qsa_hist_add_fast_u32(g_qsa_loc4_hist[tok],
                            ok1 ? qsa_coarse_bin_512(k1) : 0u, ok1, lane);
    }
    if (reg_chunks == 4) {
      const int32_t lp2 = p_beg + 1024 + tid;
      ok2 = (lp2 < my_valid_pages);
      if (ok2) k2 = load_key_at(lp2);
      qsa_hist_add_fast_u32(g_qsa_loc4_hist[tok],
                            ok2 ? qsa_coarse_bin_512(k2) : 0u, ok2, lane);
      const int32_t lp3 = p_beg + 1536 + tid;
      ok3 = (lp3 < my_valid_pages);
      if (ok3) k3 = load_key_at(lp3);
      qsa_hist_add_fast_u32(g_qsa_loc4_hist[tok],
                            ok3 ? qsa_coarse_bin_512(k3) : 0u, ok3, lane);
    }
  } else {
    for (int32_t base = static_cast<int32_t>(part) * 512; base < my_valid_pages;
         base += 2048) {
      const int32_t lp = base + tid;
      const bool ok = (lp < my_valid_pages);
      const uint32_t key = ok ? load_key_at(lp) : 0u;
      qsa_hist_add_fast_u32(g_qsa_loc4_hist[tok],
                            ok ? qsa_coarse_bin_512(key) : 0u, ok, lane);
    }
  }
  __threadfence();
  __syncthreads();

  const uint32_t K = static_cast<uint32_t>(topk_num_pages);
  const uint32_t target = (qsa_ldcg_u32(&g_qsa_loc4_ctrl[tok][4]) + 1u) * kParts;
  if (tid == 0) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(&g_qsa_loc4_ctrl[tok][0])
                 : "memory");
    if (static_cast<int32_t>((prev + 1u) - target) < 0) {
      const long long start = clock64();
      uint32_t iter = 0u, v;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(v)
                     : "l"(&g_qsa_loc4_ctrl[tok][0])
                     : "memory");
        if (((++iter & 0xffffu) == 0u) && (clock64() - start > 4000000000LL))
          __trap();
      } while (static_cast<int32_t>(v - target) < 0);
    }
  }
  __syncthreads();

  const uint32_t bin_id = static_cast<uint32_t>(511 - tid);
  const uint32_t my_cnt = qsa_ldcg_u32(&g_qsa_loc4_hist[tok][bin_id]);
  uint32_t w_sum = my_cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t pv = __shfl_up_sync(0xffffffffu, w_sum, off);
    if (lane >= off) w_sum += pv;
  }
  if (lane == 31) s_warp_tot[warp] = w_sum;
  __syncthreads();
  uint32_t warp_base = 0u;
#pragma unroll 4
  for (int w = 0; w < 16; ++w)
    if (w < warp) warp_base += s_warp_tot[w];
  const uint32_t inc = warp_base + w_sum, exc = inc - my_cnt;
  if (my_cnt > 0u && exc < K && inc >= K) {
    s_b_thr = bin_id;
    s_rem = K - exc;
    s_tie_tot = my_cnt;
  } else if (tid == 511 && inc < K) {
    s_b_thr = 0u;
    s_rem = 0u;
    s_tie_tot = 0u;
  }
  __syncthreads();

  const uint32_t b_thr = s_b_thr, rem = s_rem, tie_tot = s_tie_tot;
  const bool accept_eq = (rem == tie_tot);
  const bool fast_ok = accept_eq || (b_thr != 32u && tie_tot <= 512u);

  if (fast_ok) {
    auto emit_chk = [&](uint32_t key, int32_t lp, bool ok) {
      const uint32_t bin = ok ? qsa_coarse_bin_512(key) : 0u;
      const bool is_gt = ok && (accept_eq ? (bin >= b_thr) : (bin > b_thr));
      const bool is_eq = ok && (!accept_eq) && (bin == b_thr);
      const uint32_t gm = __ballot_sync(0xffffffffu, is_gt);
      if (is_gt) {
        const int32_t gp =
            qsa_sharded_local_to_global_page(lp, shard_rank, shard_count);
        const uint32_t pos =
            qsa_warp_alloc_pos(gm, lane, &g_qsa_loc4_ctrl[tok][1]);
        if (pos < K) out_row[pos] = qsa_pack_key_page(key, gp);
      }
      if (!accept_eq) {
        const uint32_t tm = __ballot_sync(0xffffffffu, is_eq);
        if (is_eq) {
          const int32_t gp =
              qsa_sharded_local_to_global_page(lp, shard_rank, shard_count);
          const uint32_t tp =
              qsa_warp_alloc_pos(tm, lane, &g_qsa_loc4_ctrl[tok][2]);
          if (tp < 512u) {
            const uint64_t packed = qsa_pack_key_page(key, gp);
            asm volatile("st.global.cg.u64 [%0], %1;"
                         :
                         : "l"(&g_qsa_loc4_ties[tok][tp]), "l"(packed)
                         : "memory");
          }
        }
      }
    };
    if (reg_chunks > 0) {
      emit_chk(k0, p_beg + tid, ok0);
      if (reg_chunks >= 2) emit_chk(k1, p_beg + 512 + tid, ok1);
      if (reg_chunks == 4) {
        emit_chk(k2, p_beg + 1024 + tid, ok2);
        emit_chk(k3, p_beg + 1536 + tid, ok3);
      }
    } else {
      for (int32_t base = static_cast<int32_t>(part) * 512;
           base < my_valid_pages; base += 2048) {
        const int32_t lp = base + tid;
        const bool ok = (lp < my_valid_pages);
        const uint32_t key = ok ? load_key_at(lp) : 0u;
        emit_chk(key, lp, ok);
      }
    }
  }

  __threadfence();
  __syncthreads();
  if (tid == 0) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(&g_qsa_loc4_ctrl[tok][3])
                 : "memory");
    s_is_last = (prev + 1u == target) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_is_last) return;
  __threadfence();

  qsa_stcg_u32(&g_qsa_loc4_hist[tok][tid], 0u);
  const uint32_t raw_nt = qsa_ldcg_u32(&g_qsa_loc4_ctrl[tok][2]);
  const uint32_t nt = (raw_nt < 512u) ? raw_nt : 512u;
  if (tid == 0) {
    qsa_stcg_u32(&g_qsa_loc4_ctrl[tok][1], 0u);
    qsa_stcg_u32(&g_qsa_loc4_ctrl[tok][2], 0u);
    qsa_stcg_u32(&g_qsa_loc4_ctrl[tok][4],
                 qsa_ldcg_u32(&g_qsa_loc4_ctrl[tok][4]) + 1u);
  }
  if (!fast_ok) {
    if (warp == 0) {
      qsa_warp0_exact_fallback(score_row, out_row, s_fhist, my_valid_pages, K,
                               tail_page, causal_cblocks, shard_rank,
                               shard_count, lane);
    }
    return;
  }
  if (accept_eq || rem == 0u) return;

  const uint64_t tv =
      (static_cast<uint32_t>(tid) < nt)
          ? static_cast<uint64_t>(__ldcg(
                reinterpret_cast<const unsigned long long*>(
                    &g_qsa_loc4_ties[tok][tid])))
          : 0ULL;
  qsa_bitonic_sort_u64_512_emit(s_t64, tv, nt, rem, out_row + (K - rem), tid,
                                warp, lane);
}

// Compact 512-thread Bitonic Top-K merge for <=544 candidates (6.4 KB SASS,
// REG:22, fits inside Volta 12 KB L1I; covers TP4 Qwen4 4x129=516 with
// overlapped extras warp).
__global__
__launch_bounds__(512, 2) void qsa_merge_sharded_topk_544_bitonic_kernel(
    const uint64_t* __restrict__ gathered_pairs,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_positions,
    const int32_t* __restrict__ seq_lens, int32_t* __restrict__ out_topk_pages,
    int32_t num_seqs, int32_t num_tokens, int32_t max_pages, int32_t block_size,
    int32_t topk_num_pages, int32_t min_sparse_kv_len, int32_t shard_count) {
  __shared__ __align__(16) uint64_t s_a[512];
  __shared__ __align__(16) uint64_t s_ex[32];
  const int32_t tok = static_cast<int32_t>(blockIdx.x),
                tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  if (tok >= num_tokens) return;
  int32_t num_valid_pages = 0, tail_page = -1, causal_cblocks = 0;
  if (!qsa_resolve_tok_meta(token_to_seq, query_positions, seq_lens, tok,
                            num_seqs, max_pages, block_size, min_sparse_kv_len,
                            num_valid_pages, tail_page, causal_cblocks))
    return;
  int32_t* out_row =
      out_topk_pages + static_cast<int64_t>(tok) * topk_num_pages;
  if (num_valid_pages <= topk_num_pages) {
    if (tid < topk_num_pages)
      out_row[tid] = (tid < num_valid_pages) ? tid : -1;
    return;
  }
  const uint32_t K = static_cast<uint32_t>(topk_num_pages);
  const uint32_t total = static_cast<uint32_t>(shard_count * topk_num_pages);
  auto ld_c = [&](uint32_t idx) -> uint64_t {
    if (idx >= total) return 0ULL;
    uint32_t r = 0u, k = idx;
    if (k >= K) {
      k -= K;
      r = 1u;
    }
    if (k >= K) {
      k -= K;
      r = 2u;
    }
    if (k >= K) {
      k -= K;
      r = 3u;
    }
    return __ldg(gathered_pairs +
                 (static_cast<int64_t>(r) * num_tokens + tok) * topk_num_pages +
                 k);
  };
  uint64_t v = ld_c(static_cast<uint32_t>(tid));
  uint64_t vex =
      (warp == 8 && total > 512u) ? ld_c(static_cast<uint32_t>(512 + lane)) : 0ULL;
  const bool d0 = ((warp & 1) == 0);
#pragma unroll 1
  for (int sz = 2; sz <= 32; sz <<= 1) {
    v = qsa_warp_bitonic_merge_compact(v, ((lane & sz) == 0) ? d0 : !d0, lane,
                                       sz >> 1);
  }
  s_a[tid] = v;
  if (warp == 8 && total > 512u) {
#pragma unroll 1
    for (int sz = 2; sz <= 32; sz <<= 1) {
      vex = qsa_warp_bitonic_merge_compact(vex, ((lane & sz) == 0), lane,
                                           sz >> 1);
    }
    s_ex[lane] = vex;
  }
  __syncthreads();
#pragma unroll 1
  for (int kbit = 64; kbit <= 256; kbit <<= 1) {
#pragma unroll 1
    for (int j = kbit >> 1; j >= 32; j >>= 1) {
      if (tid < 256) {
        const int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1)), ixj = i | j;
        const uint64_t a = s_a[i], b = s_a[ixj];
        if (((i & kbit) == 0) ? (b > a) : (a > b)) {
          s_a[i] = b;
          s_a[ixj] = a;
        }
      }
      __syncthreads();
    }
    s_a[tid] =
        qsa_warp_bitonic_merge_compact(s_a[tid], ((tid & kbit) == 0), lane, 16);
    __syncthreads();
  }
  if (tid < 256) {
    const uint64_t h0 = s_a[tid], h1 = s_a[256 + tid];
    s_a[tid] = (h0 >= h1) ? h0 : h1;
    asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll 1
    for (int j = 128; j >= 32; j >>= 1) {
      if (tid < 128) {
        const int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1)), ixj = i | j;
        const uint64_t a = s_a[i], b = s_a[ixj];
        if (b > a) {
          s_a[i] = b;
          s_a[ixj] = a;
        }
      }
      asm volatile("bar.sync 1, 256;" ::: "memory");
    }
    uint64_t win = qsa_warp_bitonic_merge_compact(s_a[tid], true, lane, 16);
    if (total > 512u && tid < topk_num_pages) {
      const uint32_t r = static_cast<uint32_t>(topk_num_pages - 1 - tid);
      if (r < (total - 512u)) {
        const uint64_t ev = s_ex[r];
        if (ev > win) win = ev;
      }
    }
    if (tid < topk_num_pages)
      out_row[tid] =
          (win == 0ULL) ? -1 : static_cast<int32_t>(~static_cast<uint32_t>(win));
  }
}

__global__ __launch_bounds__(256, 4) void qsa_merge_sharded_topk_pages_kernel(
    const uint64_t* __restrict__ gathered_pairs,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_positions,
    const int32_t* __restrict__ seq_lens, int32_t* __restrict__ out_topk_pages,
    int32_t num_seqs, int32_t num_tokens, int32_t max_pages, int32_t block_size,
    int32_t topk_num_pages, int32_t min_sparse_kv_len, int32_t shard_count) {
  constexpr int kThreads = 256;
  __shared__ uint32_t s_hist[512], s_warp_tot[8], s_b_thr, s_gt_target, s_rem,
      s_tie_total;
  __shared__ uint32_t s_chosen, s_chosen_cnt, s_out_cnt;
  const int32_t tok = static_cast<int32_t>(blockIdx.x),
                tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31;
  if (tok >= num_tokens) return;
  int32_t num_valid_pages = 0, tail_page = -1, causal_cblocks = 0;
  if (!qsa_resolve_tok_meta(token_to_seq, query_positions, seq_lens, tok,
                            num_seqs, max_pages, block_size, min_sparse_kv_len,
                            num_valid_pages, tail_page, causal_cblocks))
    return;
  int32_t* out_row =
      out_topk_pages + static_cast<int64_t>(tok) * topk_num_pages;
  if (num_valid_pages <= topk_num_pages) {
    for (int32_t i = tid; i < topk_num_pages; i += kThreads)
      out_row[i] = (i < num_valid_pages) ? i : -1;
    return;
  }
  const uint32_t K = static_cast<uint32_t>(topk_num_pages);
  const uint32_t total_cands =
      static_cast<uint32_t>(shard_count * topk_num_pages);
  auto load_cand = [&](uint32_t idx, uint64_t& v, bool& act) {
    if (idx < total_cands) {
      const uint32_t r = idx / K, k = idx - r * K;
      v = __ldg(gathered_pairs +
                (static_cast<int64_t>(r) * num_tokens + tok) * topk_num_pages +
                k);
      act = (v != 0ULL);
    } else {
      v = 0ULL;
      act = false;
    }
  };
  uint64_t v0 = 0ULL, v1 = 0ULL, v2 = 0ULL, v3 = 0ULL;
  bool a0 = false, a1 = false, a2 = false, a3 = false;
  load_cand(static_cast<uint32_t>(tid), v0, a0);
  if (total_cands > 256u) load_cand(static_cast<uint32_t>(tid) + 256u, v1, a1);
  if (total_cands > 512u) load_cand(static_cast<uint32_t>(tid) + 512u, v2, a2);
  if (total_cands > 768u) load_cand(static_cast<uint32_t>(tid) + 768u, v3, a3);

  s_hist[tid] = 0u;
  s_hist[tid + 256] = 0u;
  if (tid == 0) {
    s_b_thr = 0u;
    s_gt_target = 0u;
    s_rem = K;
    s_tie_total = 0u;
    s_out_cnt = 0u;
  }
  __syncthreads();
  auto coarse_add = [&](uint64_t v, bool a) {
    qsa_hist_add_u32(
        s_hist, a ? qsa_coarse_bin_512(static_cast<uint32_t>(v >> 32)) : 0u, a,
        lane);
  };
  coarse_add(v0, a0);
  if (total_cands > 256u) coarse_add(v1, a1);
  if (total_cands > 512u) coarse_add(v2, a2);
  if (total_cands > 768u) coarse_add(v3, a3);
  __syncthreads();
  qsa_find_512bin_threshold(s_hist, s_warp_tot, &s_b_thr, &s_gt_target, &s_rem,
                            &s_tie_total, K, tid, warp, lane);
  const uint32_t b_thr = s_b_thr, rem = s_rem, tie_total = s_tie_total;
  const bool accept_eq = (rem == tie_total);
  auto coarse_filter = [&](uint64_t v, bool& a) {
    const uint32_t b =
        a ? qsa_coarse_bin_512(static_cast<uint32_t>(v >> 32)) : 0u;
    const bool emit = a && (accept_eq ? (b >= b_thr) : (b > b_thr));
    const uint32_t mask = __ballot_sync(0xffffffffu, emit);
    if (emit) {
      const uint32_t pos = qsa_warp_alloc_pos(mask, lane, &s_out_cnt);
      if (pos < K) out_row[pos] = static_cast<int32_t>(~static_cast<uint32_t>(v));
      a = false;
    } else if (a && b < b_thr) {
      a = false;
    }
  };
  coarse_filter(v0, a0);
  if (total_cands > 256u) coarse_filter(v1, a1);
  if (total_cands > 512u) coarse_filter(v2, a2);
  if (total_cands > 768u) coarse_filter(v3, a3);
  if (tie_total == 0u && rem == 0u) {
    __syncthreads();
    for (uint32_t i = s_out_cnt + static_cast<uint32_t>(tid); i < K;
         i += static_cast<uint32_t>(kThreads))
      out_row[i] = -1;
    return;
  }
  if (accept_eq || rem == 0u) return;
  const int start_shift =
      (b_thr == 32u)
          ? ((max_pages <= 256) ? 0 : ((max_pages <= 65536) ? 8 : 16))
          : ((b_thr >= 63u && b_thr < 463u) ? 43 : 56);
  qsa_radix_select_u64<4>(v0, a0, v1, a1, v2, a2, v3, a3, s_hist, s_warp_tot,
                          &s_chosen, &s_chosen_cnt, &s_rem, &s_out_cnt, out_row,
                          K, start_shift, tid, warp, lane);
}
