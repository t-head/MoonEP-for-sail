#pragma once

// MoonEP planning kernel (C++ port of moonep/planning.py).
//
// A single cooperative grid launch runs the whole plan in one kernel:
//
//   Phase A  (all ranks)   every rank publishes its tokens-per-expert row into
//            every rank's gather plane, so all ranks hold tpe_gather[R, E].
//   Plan     (all ranks)   each rank recomputes the *same* plan locally from
//            tpe_gather -- rank-prefix-sum, greedy balance, alloc split and
//            remote-expert compaction -- into its own meta chunk:
//              Balance  greedy surplus -> deficit token transfer producing the
//                       transfer matrix z[R, R]; each round fills one deficit
//                       rank completely, which is what guarantees a receiving
//                       rank borrows from exactly one home group (and hence
//                       B = E/R suffices).
//              Alloc    split each home rank's transfer quota across its own
//                       experts (greedy largest-remaining), giving
//                       alloc[rank, expert] and its per-expert cumulative form.
//              Select   per destination rank compact remote experts in global-id
//                       order, then compute padded cu_seqlens, zero_fill_ranges
//                       and expert_offsets for [local epn | remote epn].
//            The plan is a deterministic function of tpe_gather (the only
//            atomics accumulate order-independent integer sums/counters), so
//            every rank derives bit-identical tables. Replicating this costs no
//            wall time (rank 0 used to do all of it while the other R-1 ranks
//            idled) and removes what used to be an O(R^2 * E) rank-0 broadcast
//            of the plan planes -- at R=64, E=896 that was 43 MB of egress from
//            a single rank and ~2/3 of total planning latency.
//   C1       (all ranks)   histogram + per-expert stable scatter producing
//            `order` (token offsets grouped by expert). Every rank runs its own
//            C1; rank 0 no longer offloads onto rank 1, since no rank is
//            privileged any more.
//   C2       (all ranks)   per top-k entry compute the destination slot `dst`
//            (binary search over alloc_cumsum) and publish `src_info`
//            provenance into the destination rank's chunk.
//   Canon    (all ranks)   canonicalize duplicate destination ranks per token:
//            the first entry stays non-negative, later ones become -raw-1.
//   Phase D  (all ranks)   copy this rank's cu_seqlens / zero_fill_ranges /
//            experts_to_copy / remote_stats out of its own chunk.
//
// Inter-block sync uses the software grid barrier (cooperative launch keeps all
// blocks resident); cross-rank sync uses the self-resetting system-scope atomic
// barrier on the NVLink meta_buf.
//
// NOTE: the DSL overlaps the Phase D output reads with C2 via a cp.async.bulk
// smem staging pipeline. This port reads them directly instead: planning is a
// small fraction of the step time and the staging is a pure latency
// optimization, not a semantic requirement.

#include <moonep/common/moonep_common.cuh>

namespace moonep {

constexpr int MOONEP_BLOCK_DIM_P2 = 512;
constexpr int MOONEP_BLOCK_SIZE_P2 = 2048;
constexpr int MOONEP_ITEMS_PER_THREAD_P2 = MOONEP_BLOCK_SIZE_P2 / MOONEP_BLOCK_DIM_P2;  // 4

__host__ __device__ constexpr int mp_ceil_div(int x, int y) { return (x + y - 1) / y; }
__host__ __device__ constexpr int mp_align_up(int x, int a) { return mp_ceil_div(x, a) * a; }
__host__ __device__ constexpr int mp_ceil_pow2(int x) {
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}
// max(bit_length(R), 1): fixed trip count for the rank binary search.
__host__ __device__ constexpr int mp_log2_r(int R) {
    int b = 0, v = R;
    while (v) { ++b; v >>= 1; }
    return b < 1 ? 1 : b;
}

// ---------------------------------------------------------------- warp scans
// Register-resident warp argmax/argmin over a logical array of N ints where
// lane holds reg[t] = s[lane + t*32]. Tie-breaks mirror the DSL exactly.
template <int NREG, int N>
__device__ __forceinline__ void reg_scan_argmax_min_idx(const int* reg, int lane,
                                                        int& best_val, int& best_idx) {
    int bv = 0x80000000, bi = 0x7FFFFFFF;   // INT_MIN / INT_MAX
    for (int t = 0; t < NREG; ++t) {
        const int k = lane + t * 32;
        if (k < N and reg[t] > bv) { bv = reg[t]; bi = k; }
    }
    best_val = warp_redux_max_s32(bv);
    best_idx = warp_redux_min_s32(bv == best_val ? bi : 0x7FFFFFFF);
}

template <int NREG, int N>
__device__ __forceinline__ void reg_scan_argmin_min_idx(const int* reg, int lane,
                                                        int& best_val, int& best_idx) {
    int bv = 0x7FFFFFFF, bi = 0x7FFFFFFF;
    for (int t = 0; t < NREG; ++t) {
        const int k = lane + t * 32;
        if (k < N and reg[t] < bv) { bv = reg[t]; bi = k; }
    }
    best_val = warp_redux_min_s32(bv);
    best_idx = warp_redux_min_s32(bv == best_val ? bi : 0x7FFFFFFF);
}

// NOTE: packing (value, index) into a single int32 so the argmax needs only one
// redux instead of two was tried on PPU and measured 4.8us *slower* at R=8, even
// though hgobjdump shows redux.sync lowered to a coop-group call
// (__ppukernel_reduce_max_sync_i32, KIND:coop group). The reduces are evidently
// cheap enough that the extra shift/or per element outweighs saving one; keep the
// two-pass form, which also matches the DSL.

// Exclusive prefix sum over s_hist[0, E) done by warp 0 (DSL
// warp_exclusive_scan_e). Ends with a block barrier.
template <int E>
__device__ __forceinline__ void warp_exclusive_scan_e(int* s_hist, int tid) {
    // Block-wide exclusive prefix sum over s_hist[0, E).
    //
    // The DSL (and the original port) did this with a single warp: lane L owns
    // the contiguous span [L*CHUNK, (L+1)*CHUNK) with CHUNK = ceil(E/32) = 28 at
    // E=896, so 32 of 512 threads ran while each walked 28 elements twice. This
    // is called once inside run_c1 and once before C2, and a per-phase probe put
    // the pair at 4.0 + 3.9 = 7.9us at R=64.
    //
    // Widening it to the whole block drops the per-thread span to
    // IPT = ceil(E/NUM_THREADS) = 2 and costs two extra __syncthreads. That
    // trade is safe *here* because this runs once per call -- unlike the top-B
    // select argmax, where the same widening lost badly since its B=112 rounds
    // each paid a fresh block barrier.
    constexpr int NUM_THREADS = MOONEP_BLOCK_DIM_P2;
    constexpr int NUM_WARPS = NUM_THREADS / 32;
    constexpr int IPT = mp_ceil_div(E, NUM_THREADS);
    __shared__ int s_warp_tot[NUM_WARPS];

    const int lane = tid & 31;
    const int warp = tid >> 5;

    // pass 1: sequential exclusive scan inside this thread's own span.
    int tsum = 0;
    for (int j = 0; j < IPT; ++j) {
        const int idx = tid * IPT + j;
        int v = 0;
        if (idx < E) { v = s_hist[idx]; s_hist[idx] = tsum; }
        tsum += v;
    }

    // pass 2: exclusive scan of the NUM_THREADS span totals -- warp shfl scan,
    // then a single warp folds the per-warp totals.
    const int inc = warp_inclusive_scan(tsum, lane);
    if (lane == 31) s_warp_tot[warp] = inc;
    __syncthreads();
    if (tid < 32) {
        const int wv = (tid < NUM_WARPS) ? s_warp_tot[tid] : 0;
        const int wi = warp_inclusive_scan(wv, tid);
        if (tid < NUM_WARPS) s_warp_tot[tid] = wi - wv;   // exclusive
    }
    __syncthreads();
    const int offset = s_warp_tot[warp] + inc - tsum;

    // pass 3: shift this thread's span by its exclusive base.
    for (int j = 0; j < IPT; ++j) {
        const int idx = tid * IPT + j;
        if (idx < E) s_hist[idx] += offset;
    }
    __syncthreads();
}

// Grid-strided vectorized copy of src[0, n) into dst[dst_off, ...): scalar head
// to reach 16 B alignment, int4 body, scalar tail (DSL copy_v4_remote).
__device__ __forceinline__ void copy_v4_remote(int* dst, int dst_off, const int* src,
                                               int n, int pid, int tid, int nth,
                                               int num_sms) {
    const int head = (-dst_off) & 3;
    const int nv = (n - head) >> 2;
    const int stride = num_sms * nth;
    for (int h = pid * nth + tid; h < head; h += stride)
        dst[dst_off + h] = src[h];
    for (int i = pid * nth + tid; i < nv; i += stride) {
        const int j = head + i * 4;
        st_global_v4_s32(dst + (dst_off + j), src[j], src[j + 1], src[j + 2], src[j + 3]);
    }
    for (int off = head + nv * 4 + pid * nth + tid; off < n; off += stride)
        dst[dst_off + off] = src[off];
}

// ------------------------------------------------------------------- C1 pass
// Histogram the flat top-k expert ids, then stably scatter each entry's flat
// offset into `order_out` grouped by expert.
template <int E, int N, int NUM_VBLOCKS, int NumSms>
__device__ void run_c1(const int* topk_in, int* order_out, const int* tpe_counts,
                       int* vblocks_hist, int* s_hist, int* s_bp, int* s_wcount,
                       int* bar_ptr, int pid, int tid) {
    constexpr int NUM_THREADS = MOONEP_BLOCK_DIM_P2;
    constexpr int NUM_WARPS = NUM_THREADS / 32;
    constexpr int WST = NUM_WARPS + 1;
    constexpr int IPT = MOONEP_ITEMS_PER_THREAD_P2;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 1a: per-vblock histogram into gmem.
    for (int vb = pid; vb < NUM_VBLOCKS; vb += NumSms) {
        for (int e = tid; e < E; e += NUM_THREADS) s_hist[e] = 0;
        __syncthreads();
        const int chunk = vb * MOONEP_BLOCK_SIZE_P2;
        for (int p = tid; p < MOONEP_BLOCK_SIZE_P2; p += NUM_THREADS) {
            const int off = chunk + p;
            if (off < N)
                atomicAdd_block(&s_hist[topk_in[off]], 1);
        }
        __syncthreads();
        for (int e = tid; e < E; e += NUM_THREADS)
            vblocks_hist[vb * E + e] = s_hist[e];
        __syncthreads();
    }
    grid_sync(bar_ptr, NumSms, tid);

    // 1b: exclusive scan of each expert's per-vblock counts.
    //
    // Two-level (per-group partial sum -> scan the group sums -> write back the
    // seeded prefixes) so the whole block participates. The obvious form -- one
    // thread per expert walking all NUM_VBLOCKS serially -- leaves only EPB of
    // NUM_THREADS threads busy (32/512 at E=896, NumSms=39, i.e. ~896 of 19968
    // threads grid-wide) and measured a flat 12.2us at both R=8 and R=64, more
    // than 10x above the ~450 KB of traffic's bandwidth floor: it is purely
    // occupancy/latency bound, not bandwidth bound.
    //
    // The expert index stays the fastest-moving axis across threads, so every
    // gmem access is still fully coalesced.
    constexpr int E_SEG = 32;
    constexpr int EPB = mp_align_up(mp_ceil_div(E, NumSms), E_SEG);
    const int e_lo = pid * EPB;
    const int e_hi = (e_lo + EPB) < E ? (e_lo + EPB) : E;
    {
        // ECOLS experts in flight, NGROUPS thread-columns over the vblock axis.
        constexpr int ECOLS = EPB < NUM_THREADS ? EPB : NUM_THREADS;
        constexpr int NG_FIT = NUM_THREADS / ECOLS;                   // >= 1
        constexpr int NGROUPS = NG_FIT < NUM_VBLOCKS ? NG_FIT : NUM_VBLOCKS;
        constexpr int VPG = mp_ceil_div(NUM_VBLOCKS, NGROUPS);
        // s_wcount is only needed by passA below, so borrow it for the group
        // sums here. Its allocation is at least (E + 1) * WST ints.
        static_assert((E + 1) * WST >= NGROUPS * ECOLS,
                      "1b group-sum staging must fit the passA scratch");
        int* s_gsum = s_wcount;                        // [NGROUPS, ECOLS]
        const int ecol = tid % ECOLS;
        const int grp = tid / ECOLS;
        const int vb_beg = grp * VPG;
        const int vb_end = (vb_beg + VPG) < NUM_VBLOCKS ? (vb_beg + VPG) : NUM_VBLOCKS;

        for (int e_base = e_lo; e_base < e_hi; e_base += ECOLS) {
            const int e = e_base + ecol;
            const bool live = (grp < NGROUPS) and (e < e_hi);

            int gsum = 0;
            if (live)
                for (int vb = vb_beg; vb < vb_end; ++vb)
                    gsum += vblocks_hist[vb * E + e];
            // Written even when the expert column is out of range, so the scan
            // below always reads a defined value.
            if (grp < NGROUPS) s_gsum[grp * ECOLS + ecol] = gsum;
            __syncthreads();

            if (tid < ECOLS) {
                int acc = 0;
                for (int g = 0; g < NGROUPS; ++g) {
                    const int v = s_gsum[g * ECOLS + tid];
                    s_gsum[g * ECOLS + tid] = acc;
                    acc += v;
                }
            }
            __syncthreads();

            if (live) {
                int run = s_gsum[grp * ECOLS + ecol];
                for (int vb = vb_beg; vb < vb_end; ++vb) {
                    const int v = vblocks_hist[vb * E + e];
                    vblocks_hist[vb * E + e] = run;
                    run += v;
                }
            }
            __syncthreads();
        }
    }
    grid_sync(bar_ptr, NumSms, tid);

    // Global per-expert base offsets from this rank's tokens-per-expert.
    for (int e = tid; e < E; e += NUM_THREADS) s_hist[e] = tpe_counts[e];
    __syncthreads();
    warp_exclusive_scan_e<E>(s_hist, tid);

    // passA: stable scatter within each vblock.
    const unsigned lanes_lt = (1u << lane) - 1u;
    for (int vb = pid; vb < NUM_VBLOCKS; vb += NumSms) {
        const int chunk = vb * MOONEP_BLOCK_SIZE_P2;
        int my_e[IPT], my_p[IPT], ww[IPT];
        for (int i = 0; i < IPT; ++i) {
            const int p = warp * (32 * IPT) + i * 32 + lane;
            const int off = chunk + p;
            my_p[i] = p;
            my_e[i] = (off < N) ? topk_in[off] : E;
        }
        for (int idx = tid; idx < (E + 1) * WST; idx += NUM_THREADS)
            s_wcount[idx] = 0;
        __syncthreads();
        for (int e = tid; e < E; e += NUM_THREADS)
            s_bp[e] = vblocks_hist[vb * E + e];

        for (int i = 0; i < IPT; ++i) {
            const unsigned peers = match_any_b32(static_cast<unsigned>(my_e[i]));
            int* cell = &s_wcount[my_e[i] * WST + warp];
            const int base = *cell;
            ww[i] = base + __popc(peers & lanes_lt);
            __syncwarp();
            if ((peers & lanes_lt) == 0u)
                *cell = base + __popc(peers);
            __syncwarp();
        }
        __syncthreads();

        for (int e = tid; e < E; e += NUM_THREADS) {
            int cumsum = 0;
            for (int w = 0; w < NUM_WARPS; ++w) {
                const int c = s_wcount[e * WST + w];
                s_wcount[e * WST + w] = cumsum;
                cumsum += c;
            }
        }
        __syncthreads();

        for (int i = 0; i < IPT; ++i) {
            const int ei = my_e[i];
            if (ei < E) {
                const int within = s_wcount[ei * WST + warp] + ww[i];
                const int sp = s_hist[ei] + s_bp[ei] + within;
                order_out[sp] = chunk + my_p[i];
            }
        }
        __syncthreads();
    }
    grid_sync(bar_ptr, NumSms, tid);
}

}  // namespace moonep
