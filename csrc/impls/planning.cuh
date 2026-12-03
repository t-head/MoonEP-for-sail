#pragma once

// MoonEP planning kernel entry (C++ port of moonep/planning.py). See
// planning_common.cuh for the phase overview and the shared warp/scan helpers.

#include <moonep/impls/planning_common.cuh>

namespace moonep {

template <int R, int E, int S, int K, int NvSCap, int NvS, int NumVBlocks,
          int MetaStride, int TpeOff, int PlanOff, int BarrierOff, int Topk0Off,
          int OrderOff, int Order0Off, int TokenPadding, int NumSms>
__global__ __launch_bounds__(MOONEP_BLOCK_DIM_P2)
void planning_impl(const int* tpe,        // int32 [E] local tokens-per-expert
                              const int* topk,        // int32 [N = S*K] flat expert ids
                              int* meta,              // int32 [R*MetaStride] NVL meta
                              int* dst,               // int32 [N] out
                              int* cu_seqlens,        // int32 [2*epn] out
                              int* experts_to_copy,   // int32 [R*epn] out
                              int* zfr,               // int32 [2*epn, 2] out
                              int* remote_stats,      // int32 [2] out
                              int* alloc,             // int32 [R*E] scratch
                              int* group_tokens,      // int32 [R] scratch
                              int* z,                 // int32 [R*R] scratch
                              int* local_hist,        // int32 [NumVBlocks*E] scratch
                              int* bar,               // int32 [1] grid barrier
                              int rank) {
    constexpr int epn = E / R;
    constexpr int N = S * K;
    constexpr int NUM_THREADS = MOONEP_BLOCK_DIM_P2;
    constexpr int NUM_WARPS = NUM_THREADS / 32;
    constexpr int WST = NUM_WARPS + 1;
    constexpr int LOG2_R = mp_log2_r(R);
    constexpr int GROUPS = 2 * epn;
    constexpr int GROUPS_PAD = mp_ceil_pow2(GROUPS);
    constexpr int IPT_GROUPS = mp_ceil_div(GROUPS_PAD, NUM_THREADS);
    constexpr int ms = MetaStride;
    constexpr int BARRIER_SLOTS = 3;
    constexpr int SRC_INFO_OFF = BarrierOff + BARRIER_SLOTS;

    // Sub-regions inside the PlanOff plane (all relative to rank 0's chunk
    // unless prefixed with a rank stride).
    constexpr int ALLOC_SUB = 0;
    constexpr int TPE_SUB = E * R;
    constexpr int EOFF_SUB = 2 * E * R;
    constexpr int CU_SUB = 3 * E * R;
    constexpr int ZFR_SUB = CU_SUB + R * GROUPS;
    constexpr int ETC_SUB = ZFR_SUB + 2 * R * GROUPS;
    constexpr int STATS_SUB = ETC_SUB + R * epn;
    // Plan tables live in *this* rank's own chunk: every rank computes the whole
    // plan itself (see Phase A below), so nothing is read out of rank 0.
    const int PB = rank * ms + PlanOff;

    constexpr int S1_TILE = 32;
    constexpr int S1_COLS_RAW = mp_align_up(mp_ceil_div(E, NumSms), S1_TILE);
    constexpr int S1_COLS = S1_COLS_RAW < NUM_THREADS ? S1_COLS_RAW : NUM_THREADS;

    const int pid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    // ------------------------------------------------------------ smem layout
    constexpr int SCRATCH_A = R * S1_COLS;
    constexpr int SCRATCH_B = E + epn + R;
    constexpr int SCRATCH_C = (E + 1) * WST;
    constexpr int SCRATCH_INTS =
        (SCRATCH_A > SCRATCH_B ? SCRATCH_A : SCRATCH_B) > SCRATCH_C
            ? (SCRATCH_A > SCRATCH_B ? SCRATCH_A : SCRATCH_B) : SCRATCH_C;
    extern __shared__ __align__(16) int smem[];
    int* scratch = smem;                     // [SCRATCH_INTS]
    int* s_hist = scratch + SCRATCH_INTS;    // [E]
    int* s_bp = s_hist + E;                  // [E]
    int* s_col = s_bp + E;                   // [E]
    int* s_chosen = s_col + E;               // [epn]
    int* s_wmax = s_chosen + epn;            // [NUM_WARPS]

    // ======================= Phase A: publish tpe ===========================
    // Every rank writes its tokens-per-expert row into *every* rank's gather
    // region, so each rank ends up holding the complete tpe_gather[R, E] and
    // can compute the whole plan locally. This costs R * E ints of egress per
    // rank (symmetric, ~229 KB at R=64, E=896) and replaces the O(R^2 * E)
    // plan broadcast that rank 0 used to fan out to every peer on its own.
    //
    // Flattened into a single grid-strided pass over all R * E/4 vectors when the
    // layout allows it. The obvious form -- R sequential copy_v4_remote calls --
    // measured 12.9us at R=64 because each call only had E/4 = 224 vector stores
    // to spread over NumSms*NUM_THREADS threads; the cost was per-call
    // under-utilization, not bandwidth (R*E ints is merely ~229 KB).
    //
    // E = epn*R is only a multiple of 4 when R is; small-R configurations (R=1,
    // R=2 with an odd epn, e.g. the epn=1025/max_R=2 planning case) are not, so
    // the vectorized path is opt-in and the scalar-head/tail helper stays as the
    // fallback. Those configurations move very little data anyway, so the
    // per-call under-utilization does not matter there.
    constexpr bool TPE_PUBLISH_VEC =
        (E % 4 == 0) and (TpeOff % 4 == 0) and (MetaStride % 4 == 0);
    if constexpr (TPE_PUBLISH_VEC) {
        constexpr int nv = E / 4;
        const long long total = static_cast<long long>(R) * nv;
        const long long stride = static_cast<long long>(NumSms) * NUM_THREADS;
        for (long long w = static_cast<long long>(pid) * NUM_THREADS + tid;
             w < total; w += stride) {
            const int r = static_cast<int>(w / nv);
            const int j = static_cast<int>(w - static_cast<long long>(r) * nv) * 4;
            st_global_v4_s32(meta + (r * ms + TpeOff + rank * E + j),
                             tpe[j], tpe[j + 1], tpe[j + 2], tpe[j + 3]);
        }
    } else {
        for (int r = 0; r < R; ++r)
            copy_v4_remote(meta, r * ms + TpeOff + rank * E, tpe, E, pid, tid,
                           NUM_THREADS, NumSms);
    }
    // Clear this rank's src_info slice here as well. Peers only publish
    // provenance into it during C2, which is after the barrier below, so this
    // one barrier now covers both the tpe publish and the clear -- the clear
    // used to sit just before C2 and need a cross-rank barrier of its own.
    // Nothing between here and C2 reads peer-written state: the plan tables and
    // `order` are each rank's own, ordered by grid_sync.
    for (int idx = pid * NUM_THREADS + tid; idx < NvS; idx += NumSms * NUM_THREADS)
        meta[rank * ms + SRC_INFO_OFF + idx] = -1;
    cross_rank_barrier(meta, ms, BarrierOff, rank, R, bar, NumSms, NUM_THREADS, tid);

    // Every rank recomputes the identical plan into its own chunk. The plan is
    // a deterministic function of tpe_gather[R, E]: the greedy balance / alloc /
    // select passes read fixed state and the only atomics accumulate integer
    // sums and counters (order-independent), so every rank lands on
    // bit-identical tables. Replicating the compute is free in wall time --
    // rank 0 already did all of it while the other R-1 ranks idled at the
    // barrier -- and it removes the broadcast entirely.
    {
        int* z_t = z;   // [R, R] row-major
        for (int i = pid * NUM_THREADS + tid; i < R * R; i += NumSms * NUM_THREADS)
            z[i] = 0;
        for (int i = pid * NUM_THREADS + tid; i < R; i += NumSms * NUM_THREADS)
            group_tokens[i] = 0;
        grid_sync(bar, NumSms, tid);

        // ---- rank-prefix-sum tpe_gather[R, E] -> tpe_cumsum[R, E]; total each
        // home-rank group's tokens into group_tokens.
        const int* tpe_gather = meta + (rank * ms + TpeOff);   // [R, E]
        int* tpe_cumsum = meta + (PB + TPE_SUB);            // [R, E]
        {
            constexpr int EPB = mp_align_up(mp_ceil_div(E, NumSms), S1_TILE);
            const int start_idx = pid * EPB;
            const int end_idx = (start_idx + EPB) < E ? (start_idx + EPB) : E;
            int* s_tpe = scratch;                           // [R, S1_COLS]
            for (int e0 = start_idx; e0 < end_idx; e0 += S1_COLS) {
                for (int idx = tid; idx < R * S1_COLS; idx += NUM_THREADS) {
                    const int r = idx / S1_COLS;
                    const int col = idx - r * S1_COLS;
                    const int ei = e0 + col;
                    s_tpe[r * S1_COLS + col] = (ei < end_idx) ? tpe_gather[r * E + ei] : 0;
                }
                __syncthreads();
                if (tid < S1_COLS) {
                    const int ei = e0 + tid;
                    if (ei < end_idx) {
                        int run = 0;
                        for (int r = 0; r < R; ++r) {
                            run += s_tpe[r * S1_COLS + tid];
                            s_tpe[r * S1_COLS + tid] = run;
                        }
                        atomicAdd(&group_tokens[ei / epn], run);
                    }
                }
                __syncthreads();
                for (int idx = tid; idx < R * S1_COLS; idx += NUM_THREADS) {
                    const int r = idx / S1_COLS;
                    const int col = idx - r * S1_COLS;
                    const int ei = e0 + col;
                    if (ei < end_idx)
                        tpe_cumsum[r * E + ei] = s_tpe[r * S1_COLS + col];
                }
                __syncthreads();
            }
        }
        grid_sync(bar, NumSms, tid);

        // ---- greedy balance: repeatedly move the most-deficient rank back to
        // CAP from the most-surplus rank. Filling a deficit rank completely in
        // one round is what makes every receiver borrow from a single home group.
        if (pid == 0 and tid < 32) {
            const int lane = tid;
            constexpr int CHUNK = mp_ceil_div(R, 32);
            int balance[CHUNK];
            for (int j = 0; j < CHUNK; ++j) {
                const int k = lane + j * 32;
                balance[j] = (k < R) ? (group_tokens[k] - NvSCap) : 0;
            }
            bool keep = true;
            while (keep) {
                int surplus, surplus_rank, deficit, deficit_rank;
                reg_scan_argmax_min_idx<CHUNK, R>(balance, lane, surplus, surplus_rank);
                reg_scan_argmin_min_idx<CHUNK, R>(balance, lane, deficit, deficit_rank);
                if (surplus <= 0 or deficit >= 0) {
                    keep = false;
                } else {
                    const int move_tokens = -deficit;
                    for (int j = 0; j < CHUNK; ++j) {
                        const int k = lane + j * 32;
                        if (k == surplus_rank) balance[j] -= move_tokens;
                        else if (k == deficit_rank) balance[j] = 0;
                    }
                    if (lane == 0)
                        z_t[surplus_rank * R + deficit_rank] = move_tokens;
                    __syncwarp();
                }
            }
        }
        grid_sync(bar, NumSms, tid);

        // ---- split each owner rank's quota across its own experts.
        int* alloc_cumsum = meta + (PB + ALLOC_SUB);   // [E, R]
        {
            int* s_alloc = scratch;                    // [R, epn]
            for (int owner = pid; owner < R; owner += NumSms) {
                const int expert_base = owner * epn;
                for (int idx = tid; idx < epn * R; idx += NUM_THREADS) {
                    const int le = idx / R;
                    const int r = idx - le * R;
                    s_alloc[r * epn + le] =
                        (r == owner) ? tpe_cumsum[(R - 1) * E + expert_base + le] : 0;
                }
                __syncthreads();

                if (tid < 32) {
                    const int lane = tid;
                    constexpr int R_CHUNK = mp_ceil_div(R, 32);
                    constexpr int EPN_CHUNK = mp_ceil_div(epn, 32);
                    int quotas[R_CHUNK], owner_remaining[EPN_CHUNK];
                    for (int j = 0; j < R_CHUNK; ++j) {
                        const int r = lane + j * 32;
                        quotas[j] = (r < R) ? z_t[owner * R + r] : 0;
                    }
                    for (int j = 0; j < EPN_CHUNK; ++j) {
                        const int le = lane + j * 32;
                        owner_remaining[j] = (le < epn) ? s_alloc[owner * epn + le] : 0;
                    }
                    bool keep = true;
                    while (keep) {
                        int max_quota, target_rank;
                        reg_scan_argmax_min_idx<R_CHUNK, R>(quotas, lane, max_quota, target_rank);
                        if (max_quota <= 0) {
                            keep = false;
                        } else {
                            int max_remaining, sel_expert;
                            reg_scan_argmax_min_idx<EPN_CHUNK, epn>(
                                owner_remaining, lane, max_remaining, sel_expert);
                            if (max_remaining <= 0) {
                                keep = false;
                            } else {
                                const int take = max_quota < max_remaining ? max_quota : max_remaining;
                                for (int j = 0; j < R_CHUNK; ++j)
                                    if (lane + j * 32 == target_rank) quotas[j] = max_quota - take;
                                for (int j = 0; j < EPN_CHUNK; ++j)
                                    if (lane + j * 32 == sel_expert)
                                        owner_remaining[j] = max_remaining - take;
                                if (tid == 0) {
                                    s_alloc[target_rank * epn + sel_expert] += take;
                                    s_alloc[owner * epn + sel_expert] = max_remaining - take;
                                }
                                __syncwarp();
                            }
                        }
                    }
                }
                __syncthreads();

                for (int idx = tid; idx < epn * R; idx += NUM_THREADS) {
                    const int r = idx / epn;
                    const int le = idx - r * epn;
                    alloc[r * E + expert_base + le] = s_alloc[r * epn + le];
                }
                __syncthreads();

                for (int le = tid; le < epn; le += NUM_THREADS) {
                    int cum = 0;
                    for (int r = 0; r < R; ++r) {
                        cum += s_alloc[r * epn + le];
                        s_alloc[r * epn + le] = cum;
                    }
                }
                __syncthreads();

                for (int idx = tid; idx < epn * R; idx += NUM_THREADS) {
                    const int le = idx / R;
                    const int r = idx - le * R;
                    alloc_cumsum[(expert_base + le) * R + r] = s_alloc[r * epn + le];
                }
                __syncthreads();
            }
        }
        grid_sync(bar, NumSms, tid);

        // ---- per destination rank: compact all remote experts in ascending
        // global-expert order, then build [local epn | remote epn] groups.
        int* expert_offsets = meta + (PB + EOFF_SUB);        // [R, E]
        int* all_cu = meta + (PB + CU_SUB);                  // [R, 2*epn]
        int* all_zfr = meta + (PB + ZFR_SUB);                // [R, 2*epn, 2]
        int* all_etc = meta + (PB + ETC_SUB);                // [R, epn]
        int* all_stats = meta + (PB + STATS_SUB);            // [R, 2]

        for (int idx = pid * NUM_THREADS + tid; idx < R * 2; idx += NumSms * NUM_THREADS)
            all_stats[idx] = 0;
        grid_sync(bar, NumSms, tid);
        for (int dest = pid; dest < R; dest += NumSms) {
            const int local_start = dest * epn;
            const int local_end = local_start + epn;
            for (int e = tid; e < E; e += NUM_THREADS)
                s_col[e] = alloc[dest * E + e];
            for (int slot = tid; slot < epn; slot += NUM_THREADS) {
                s_chosen[slot] = -1;
                all_etc[dest * epn + slot] = -1;
            }
            __syncthreads();

            // Block-parallel remote expert compaction.  Each thread checks
            // ceil(E/NUM_THREADS) experts, then a warp+block exclusive scan
            // produces a dense list in ascending expert-id order (matching
            // the old serial loop's natural ordering).
            //
            // This replaces the previous tid==0 serial loop over E=896
            // experts which left 511 threads idle and cost ~2 µs per dest
            // rank — a significant fraction of the ~100 µs EP64 regression.
            {
                constexpr int EPT = mp_ceil_div(E, NUM_THREADS);
                int my_is_remote[EPT];
                int my_count = 0;
                for (int j = 0; j < EPT; ++j) {
                    const int e = tid + j * NUM_THREADS;
                    int remote = 0;
                    if (e < E and (e < local_start or e >= local_end) and s_col[e] > 0)
                        remote = 1;
                    my_is_remote[j] = remote;
                    my_count += remote;
                }

                // Block-wide exclusive scan of per-thread remote counts.
                const int lane = tid & 31;
                const int warp_id = tid >> 5;
                const int warp_inc = warp_inclusive_scan(my_count, lane);
                if (lane == 31) s_wmax[warp_id] = warp_inc;
                __syncthreads();
                if (tid == 0) {
                    int acc = 0;
                    for (int w = 0; w < NUM_WARPS; ++w) {
                        const int t = s_wmax[w];
                        s_wmax[w] = acc;
                        acc += t;
                    }
                    // Total remote expert count.
                    all_stats[dest * 2] = acc;
                }
                __syncthreads();
                int pos = s_wmax[warp_id] + warp_inc - my_count;

                // Scatter: each thread writes its remote experts at the
                // computed positions.  Expert ids are in ascending order
                // within each thread (tid + j*NUM_THREADS is monotonic in j)
                // and across threads (lower tid → lower expert id), so the
                // output list is automatically sorted.
                for (int j = 0; j < EPT; ++j) {
                    if (my_is_remote[j]) {
                        const int e = tid + j * NUM_THREADS;
                        if (pos < epn) {
                            s_chosen[pos] = e;
                            all_etc[dest * epn + pos] = e;
                        }
                        atomicAdd(&all_stats[(e / epn) * 2 + 1], 1);
                        ++pos;
                    }
                }
            }
            __syncthreads();

            int cnt_v[IPT_GROUPS], exp_v[IPT_GROUPS], pad_v[IPT_GROUPS];
            int total_padded = 0;
            for (int i = 0; i < IPT_GROUPS; ++i) {
                const int g = tid * IPT_GROUPS + i;
                int token_count = 0, expert_id = -1;
                if (g < GROUPS) {
                    expert_id = (g < epn) ? local_start + g : s_chosen[g - epn];
                    if (expert_id >= 0)
                        token_count = s_col[expert_id];
                }
                int padded = 0;
                if (token_count > 0)
                    padded = (TokenPadding > 1) ? mp_align_up(token_count, TokenPadding)
                                               : token_count;
                cnt_v[i] = token_count;
                exp_v[i] = expert_id;
                pad_v[i] = padded;
                total_padded += padded;
            }

            const int lane = tid & 31;
            const int warp_id = tid >> 5;
            const int inclusive = warp_inclusive_scan(total_padded, lane);
            if (lane == 31) s_wmax[warp_id] = inclusive;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int w = 0; w < NUM_WARPS; ++w) {
                    const int t = s_wmax[w];
                    s_wmax[w] = acc;
                    acc += t;
                }
            }
            __syncthreads();
            int base = s_wmax[warp_id] + inclusive - total_padded;

            for (int i = 0; i < IPT_GROUPS; ++i) {
                const int g = tid * IPT_GROUPS + i;
                if (g < GROUPS) {
                    const int padded_end = base + pad_v[i];
                    if (cnt_v[i] > 0)
                        expert_offsets[dest * E + exp_v[i]] = base;
                    all_cu[dest * GROUPS + g] = padded_end;
                    int pad_start = 0, pad_count = 0;
                    if (cnt_v[i] > 0) {
                        const int extra = pad_v[i] - cnt_v[i];
                        if (extra > 0) {
                            pad_start = base + cnt_v[i];
                            pad_count = extra;
                        }
                    }
                    all_zfr[(dest * GROUPS + g) * 2] = pad_start;
                    all_zfr[(dest * GROUPS + g) * 2 + 1] = pad_count;
                    base += pad_v[i];
                }
            }
            __syncthreads();
        }
        grid_sync(bar, NumSms, tid);
    }

    // ============================ C1 (all ranks) ============================
    // rank 0 no longer offloads its C1 onto rank 1: now that every rank builds
    // the plan itself no rank is privileged, so each just runs its own C1. That
    // also drops the rank0->rank1 topk push and the rank1->rank0 order push
    // (N ints each) and stops rank 1 from running C1 twice.
    int* order = meta + (rank * ms + OrderOff);
    run_c1<E, N, NumVBlocks, NumSms>(topk, order, tpe, local_hist,
                                     s_hist, s_bp, scratch, bar, pid, tid);

    // ============================ C2: compute dst ===========================
    for (int e = tid; e < E; e += NUM_THREADS) s_hist[e] = tpe[e];
    __syncthreads();
    warp_exclusive_scan_e<E>(s_hist, tid);   // s_hist = per-expert local base

    const int* order_in = meta + (rank * ms + OrderOff);
    const int* tpe_cumsum_v = meta + (PB + TPE_SUB);      // [R, E]
    const int* alloc_cumsum_v = meta + (PB + ALLOC_SUB);  // [E, R]
    const int* expert_off_v = meta + (PB + EOFF_SUB);     // [R, E]

    {
        // Kept as a plain one-entry-per-iteration grid-stride loop. Carrying
        // ITEMS_PER_THREAD_P2 searches side by side to overlap the LOG2_R
        // dependent loads (as the DSL does) was measured 1.7us *slower* at
        // R=64: `order` groups tokens by expert, so lanes in a warp share
        // expert_idx and the alloc_cumsum row is already cache-resident --
        // there is no exposed latency to hide, and the extra live registers
        // cost more than the memory parallelism gains.
        const int seg = mp_ceil_div(N, NumSms);
        const int sbeg = pid * seg;
        const int send = (sbeg + seg) < N ? (sbeg + seg) : N;
        for (int idx = sbeg + tid; idx < send; idx += NUM_THREADS) {
            const int offv = order_in[idx];
            const int expert_idx = topk[offv];
            const int prev = (rank > 0) ? tpe_cumsum_v[(rank - 1) * E + expert_idx] : 0;
            const int global_rank = prev + (idx - s_hist[expert_idx]);
            int lo = 0, hi = R, pc = 0;
            for (int step = 0; step < LOG2_R; ++step) {
                const int mid = (lo + hi) >> 1;
                const int ac = alloc_cumsum_v[expert_idx * R + mid];
                if (ac > global_rank) hi = mid;
                else { lo = mid + 1; pc = ac; }
            }
            const int bo = expert_off_v[lo * E + expert_idx];
            const int loff = bo + (global_rank - pc);
            dst[offv] = lo * NvS + bo + (global_rank - pc);
            // Publish provenance into the destination rank's chunk.
            meta[lo * ms + SRC_INFO_OFF + loff] = rank * NvS + offv;
        }
    }
    cross_rank_barrier(meta, ms, BarrierOff, rank, R, bar, NumSms, NUM_THREADS, tid);

    // ==================== canonicalize duplicate destinations ===============
    {
        const int seg = mp_ceil_div(S, NumSms);
        const int sbeg = pid * seg;
        const int send = (sbeg + seg) < S ? (sbeg + seg) : S;
        for (int s = sbeg + tid; s < send; s += NUM_THREADS) {
            const int base_idx = s * K;
            long long seen_lo = 0, seen_hi = 0;
            for (int k = 0; k < K; ++k) {
                const int v = dst[base_idx + k];
                const int d = v / NvS;
                bool dup;
                if (d < 64) {
                    const long long bit = 1LL << d;
                    dup = (seen_lo & bit) != 0;
                    seen_lo |= bit;
                } else {
                    const long long bit = 1LL << (d - 64);
                    dup = (seen_hi & bit) != 0;
                    seen_hi |= bit;
                }
                if (dup)
                    dst[base_idx + k] = -v - 1;
            }
        }
    }

    // ======================== Phase D: copy outputs out =====================
    // All small outputs live in this rank's own chunk; copy this rank's slice.
    if (pid == 0) {
        for (int i = tid; i < 2; i += NUM_THREADS)
            remote_stats[i] = meta[PB + STATS_SUB + rank * 2 + i];
    }
    constexpr int PD_GROUPS = GROUPS;
    {
        const int seg = mp_ceil_div(PD_GROUPS, NumSms);
        const int gbeg = pid * seg;
        const int gend = (gbeg + seg) < PD_GROUPS ? (gbeg + seg) : PD_GROUPS;
        for (int g = gbeg + tid; g < gend; g += NUM_THREADS) {
            cu_seqlens[g] = meta[PB + CU_SUB + rank * PD_GROUPS + g];
            zfr[g * 2 + 0] = meta[PB + ZFR_SUB + (rank * PD_GROUPS + g) * 2 + 0];
            zfr[g * 2 + 1] = meta[PB + ZFR_SUB + (rank * PD_GROUPS + g) * 2 + 1];
        }
    }
    {
        const int seg = mp_ceil_div(R * epn, NumSms);
        const int ebeg = pid * seg;
        const int eend = (ebeg + seg) < R * epn ? (ebeg + seg) : R * epn;
        for (int i = ebeg + tid; i < eend; i += NUM_THREADS)
            experts_to_copy[i] = meta[PB + ETC_SUB + i];
    }
}

}  // namespace moonep
