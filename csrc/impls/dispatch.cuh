#pragma once

// MoonEP dispatch kernel (C++ port of moonep/dispatch.py).
//
// Warp roles:
//   [0, ZERO_WARP)   Fresh plans only: scatter weights in expert order and
//                    build dup_groups / dup_loffs / dup_counts from src_info.
//   Next PaddingWarps clear the local shard's padding via zero_fill_ranges.
//   Remaining warps  Scatter token rows to peer slots. On plan reuse, also
//                    scatter any requested weights.
//
// Exit barrier is cross_rank_barrier: dispatch writes peer NVL hidden_buf /
// weight slots, then publishes them via grid_sync + system-scope release/acquire
// atomics before peers consume the rows.
//
// Dedup contract: non-negative `dst` entries copy the payload row. Negative
// entries encode -raw_dst-1 for duplicate top-k entries; they skip the payload
// copy but still scatter the weight. Duplicate rows are expanded in place
// afterwards by the dispatch epilogue.

#include <moonep/common/moonep_common.cuh>

namespace moonep {

// Packed-encoding bit widths, must match moonep/constants.py.
__device__ constexpr int MOONEP_KIDX_BITS = 7;
__device__ constexpr int MOONEP_NVS_BITS = 32 - 1 - MOONEP_KIDX_BITS;  // 24
__device__ constexpr int MOONEP_NVS_MASK = (1 << MOONEP_NVS_BITS) - 1;
__device__ constexpr int MOONEP_INT32_MAX = 0x7FFFFFFF;

template <int H, int R, int S, int K, int ZeroGroups, int NvS, int NvSPadded,
          int MetaStride, int SrcInfoOff, int NumSms, int DataWarps,
          int DedupBuilderWarps, int PaddingWarps, int PeerTile, bool WithWeights,
          bool BuildDedupMap, bool PdlTrigger>
__global__ void dispatch_impl(const char* hidden_sh,        // bf16 [S, H]
                              char* hidden_buf,              // bf16 [R*NvSPadded, H]
                              const int* route_weights,      // int32 view of fp32 [S, K]
                              const int* dst,                // int32 [S*K]
                              int* meta,                     // int32 [R*MetaStride]
                              const int* zero_fill_ranges,   // int32 [ZeroGroups*2]
                              int* bar,                      // int32 [1] grid barrier
                              int* primary_packed,           // int32 [R*S]
                              unsigned* kmask,               // uint32 [R*S]
                              int* kidx_to_loff,             // int32 [R*S*K]
                              int* dup_groups,               // int32 [NvS*3]
                              int* dup_loffs,                // int32 [NvS]
                              int* dup_counts,               // int32 [2]
                              int* dispatch_counters,        // int32 [2]: builder barrier, next row
                              int rank, int weights_off, int order_off, int barrier_off) {
    constexpr int H_BYTES = H * 2;
    constexpr int ROW_I4 = H_BYTES / 16;   // H % 8 == 0 is asserted host-side
    constexpr int ZERO_WARP = BuildDedupMap ? DedupBuilderWarps : 0;
    constexpr int FIRST_DATA_WARP = ZERO_WARP + PaddingWarps;
    constexpr int token_stride = NumSms * DataWarps;
    constexpr bool group_peers = PeerTile > 0;
    // All bulk transfers use the rank-local counter, with or without peer grouping.
#ifdef MOONEP_HAS_PPU_BULK
    constexpr bool dynamic_rows = H_BYTES % MOONEP_BULK_BYTES == 0;
#else
    constexpr bool dynamic_rows = false;
#endif
    int* builder_bar = dispatch_counters;
    int* next_row = dispatch_counters + 1;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bidx = static_cast<int>(blockIdx.x);
    const int num_threads = static_cast<int>(blockDim.x);

    // ================= data warps: row -> K destination scatters ============
    if (warp >= FIRST_DATA_WARP) {
        const int data_warp = warp - FIRST_DATA_WARP;
        // Decode the K destination rows first, then read the source row once
        // and broadcast it to every destination (repeated reads otherwise hit L2).
        //
        // On PPU with a 512 B-aligned row (H_BYTES % 512 == 0) the broadcast
        // rides warp-collective bulk copy: one bulk_load pulls a 512 B chunk
        // into registers and a branch-free stream of bulk stores fans it out,
        // using the remote form for peer ranks (drank != rank) and the local
        // form for this rank's own shard -- the raw/NvS split already tells the
        // two apart. Rows that are not a 512 B multiple (the small-H unit tests)
        // keep the per-lane int4 broadcast. Both are warp-uniform in n_rows and
        // the destination set, which is what lets the bulk path stay collective.

        // Keep adjacent tickets on the same peers for a tile of tokens.
        // Seven passes target one peer each on EP8. Stripe the 15 remote
        // offsets on EP16 over the same passes to limit repeated reads.
        constexpr int passes = group_peers ? 7 : 1;
        constexpr int tile = group_peers ? PeerTile : 1;
        if constexpr (group_peers) {
            static_assert(dynamic_rows && (R == 8 || R == 16) && S % PeerTile == 0);
            static_assert(!WithWeights || BuildDedupMap);
        }

        for (int work = bidx * DataWarps + data_warp; work < S * passes;) {
            const int phase = (work / tile) % passes;
            const int s = group_peers ? (work / (tile * passes)) * tile + work % tile : work;
            const int4* srow = reinterpret_cast<const int4*>(
                hidden_sh + static_cast<long long>(s) * H_BYTES);
            const int sK = s * K;
            int4* rows[K];
            int n_rows = 0;
#ifdef MOONEP_HAS_PPU_BULK
            bool row_remote[K];
#endif
            for (int k = 0; k < K; ++k) {
                const int dv = dst[sK + k];
                const bool store_token = dv >= 0;
                const int raw = store_token ? dv : (-dv - 1);
                const int drank = raw / NvS;
                const int loff = raw - drank * NvS;
                // Phase zero includes the next rank. A local row belongs to
                // one phase only, spread across passes by its token index.
                const int offset = (drank - rank - 1) & (R - 1);
                const int local_phase = s % passes;
                const int remote_phase = R == 16 ? offset % passes : offset;
                const int owner = offset == R - 1 ? local_phase : remote_phase;
                if (store_token && (!group_peers || phase == owner)) {
                    const long long drow =
                        static_cast<long long>(drank) * NvSPadded + loff;
#ifdef MOONEP_HAS_PPU_BULK
                    row_remote[n_rows] = (drank != rank);
#endif
                    rows[n_rows++] =
                        reinterpret_cast<int4*>(hidden_buf + drow * H_BYTES);
                }
                // A saved plan owns dst, but not planning's temporary order.
                if (WithWeights and not BuildDedupMap and lane == 0)
                    meta[static_cast<long long>(drank) * MetaStride + weights_off + loff] =
                        route_weights[sK + k];
            }
#ifdef MOONEP_HAS_PPU_BULK
            if constexpr (H_BYTES % MOONEP_BULK_BYTES == 0) {
                // 512 B == 32 int4; the whole warp moves one chunk together, so
                // every lane passes the same warp-uniform base (no lane stride).
                //
                // A plain one-chunk-at-a-time load/store has a hard load->store
                // dependency per chunk and leaves the link idle between them.
                // Following DeepEP's bulk_copy_warp_iter_broadcast, issue
                // BULK_UNROLL bulk loads back to back so they stay in flight,
                // then fan the group out to every destination with the
                // remote/local decision hoisted above the unrolled stores. All
                // extents are compile-time (H_BYTES % 512 == 0), so the group
                // count and the tail are constants and unroll cleanly.
                //
                // H=3584 fits in one 14-chunk broadcast on the tuned paths, avoiding a
                // second traversal of the destinations for a six-chunk tail.
                constexpr int CHUNK_I4 = MOONEP_BULK_BYTES / 16;
                constexpr int NCHUNK = ROW_I4 / CHUNK_I4;
                constexpr int BULK_UNROLL =
                    (R == 8 || group_peers) && NCHUNK == 14 ? NCHUNK : 8;
                constexpr int NGROUP = NCHUNK / BULK_UNROLL;
                constexpr int NTAIL = NCHUNK % BULK_UNROLL;

                #pragma unroll
                for (int g = 0; g < NGROUP; ++g) {
                    if (group_peers && n_rows == 0)
                        break;
                    const int base = g * BULK_UNROLL * CHUNK_I4;
                    uint4 v[BULK_UNROLL];
                    #pragma unroll
                    for (int u = 0; u < BULK_UNROLL; ++u)
                        bulk_load(v[u], srow + base + u * CHUNK_I4);
                    for (int j = 0; j < n_rows; ++j) {
                        if (row_remote[j]) {
                            #pragma unroll
                            for (int u = 0; u < BULK_UNROLL; ++u)
                                bulk_store_remote(rows[j] + base + u * CHUNK_I4, v[u]);
                        } else {
                            #pragma unroll
                            for (int u = 0; u < BULK_UNROLL; ++u)
                                bulk_store_local(rows[j] + base + u * CHUNK_I4, v[u]);
                        }
                    }
                }

                constexpr int TAIL_BASE = NGROUP * BULK_UNROLL * CHUNK_I4;
                uint4 vt[NTAIL > 0 ? NTAIL : 1];
                #pragma unroll
                for (int t = 0; t < NTAIL; ++t)
                    bulk_load(vt[t], srow + TAIL_BASE + t * CHUNK_I4);
                for (int j = 0; j < n_rows; ++j) {
                    if (row_remote[j]) {
                        #pragma unroll
                        for (int t = 0; t < NTAIL; ++t)
                            bulk_store_remote(rows[j] + TAIL_BASE + t * CHUNK_I4, vt[t]);
                    } else {
                        #pragma unroll
                        for (int t = 0; t < NTAIL; ++t)
                            bulk_store_local(rows[j] + TAIL_BASE + t * CHUNK_I4, vt[t]);
                    }
                }
            } else
#endif
            {
                for (int i = lane; i < ROW_I4; i += 32) {
                    const int4 v = srow[i];
                    for (int j = 0; j < n_rows; ++j)
                        rows[j][i] = v;
                }
            }
            __syncwarp();
            if constexpr (dynamic_rows) {
                // After the first grid stride, claim the next token or
                // (tile, peer, token) item as soon as this warp is ready.
                const int ticket = lane == 0 ? atom_add_relaxed_gpu_s32(next_row, 1) : 0;
                work = token_stride + __shfl_sync(0xffffffff, ticket, 0);
            } else {
                work += token_stride;
            }
        }
    }

    // ================= padding warps: segment-padding zero-fill =================
    if (warp >= ZERO_WARP && warp < FIRST_DATA_WARP) {
        // Padding lengths vary by expert. Stripe each range across warps so
        // long ranges do not all land on one zero warp. Cap the fan-out to
        // bound repeated range reads. Each weight stripe spans a full warp.
        constexpr int padding_workers = NumSms * PaddingWarps;
        constexpr int splits = padding_workers < 16 ? padding_workers : 16;
        const int worker = (warp - ZERO_WARP) * NumSms + bidx;
        int4 z;
        z.x = 0; z.y = 0; z.z = 0; z.w = 0;
        for (int part = worker; part < ZeroGroups * splits; part += padding_workers) {
            const int g = part / splits;
            const int split = part % splits;
            const int pad_start = zero_fill_ranges[g * 2 + 0];
            const int n_pad = zero_fill_ranges[g * 2 + 1];
            // Clear contiguous weights together, outside the hidden-row loop.
            if constexpr (WithWeights) {
                int* weights = meta + static_cast<long long>(rank) * MetaStride + weights_off;
                for (int j = split * 32 + lane; j < n_pad; j += splits * 32)
                    weights[pad_start + j] = 0;
            }
            for (int j = split; j < n_pad; j += splits) {
                const int loff = pad_start + j;
                const long long lrow =
                    static_cast<long long>(rank) * NvSPadded + loff;
                int4* grow = reinterpret_cast<int4*>(hidden_buf + lrow * H_BYTES);
                for (int i = lane; i < ROW_I4; i += 32)
                    grow[i] = z;
            }
        }
    }

    // ================= dedup builders (fresh planning only) =================
    if (BuildDedupMap and warp < ZERO_WARP) {
        constexpr int n_builders = NumSms * DedupBuilderWarps;
        constexpr int CTA_BAR_ID = 8;
        constexpr int CTA_BAR_COUNT = 32 * DedupBuilderWarps;
        const int gb = bidx * DedupBuilderWarps + warp;
        const int is_leader = (gb == 0) ? 1 : 0;

        // C1 groups routes by expert, so adjacent lanes generally write
        // consecutive peer slots. Include duplicates: only payloads are deduped.
        if constexpr (WithWeights) {
            const int* order = meta + static_cast<long long>(rank) * MetaStride + order_off;
            for (int j = gb * 32 + lane; j < S * K; j += n_builders * 32) {
                const int i = order[j];
                const int dv = dst[i];
                const int raw = dv >= 0 ? dv : (-dv - 1);
                const int drank = raw / NvS;
                const int loff = raw - drank * NvS;
                meta[static_cast<long long>(drank) * MetaStride + weights_off + loff] =
                    route_weights[i];
            }
        }

        // Init the per-token primary-election scratch every fresh dispatch.
        constexpr int seg_pk = (R * S + n_builders - 1) / n_builders;
        const int sbeg_pk = seg_pk * gb;
        const int send_pk = (sbeg_pk + seg_pk) < (R * S) ? (sbeg_pk + seg_pk) : (R * S);
        for (int i = sbeg_pk + lane; i < send_pk; i += 32) {
            primary_packed[i] = MOONEP_INT32_MAX;
            kmask[i] = 0u;
        }
        if (gb == 0 and lane < 2)
            dup_counts[lane] = 0;

        // Phase 1: init published.
        named_barrier_sync(CTA_BAR_ID, CTA_BAR_COUNT);
        if (warp == 0)
            cross_warp_sync(builder_bar, NumSms, is_leader);
        named_barrier_sync(CTA_BAR_ID, CTA_BAR_COUNT);

        constexpr int seg_src = (NvS + n_builders - 1) / n_builders;
        const int sbeg_src = gb * seg_src;
        const int send_src = (sbeg_src + seg_src) < NvS ? (sbeg_src + seg_src) : NvS;
        const long long src_info_base =
            static_cast<long long>(rank) * MetaStride + SrcInfoOff;

        // Pass 1: elect one primary local slot per (source rank, token) and
        // record the kidx -> loff mapping for duplicate expansion.
        for (int loff = sbeg_src + lane; loff < send_src; loff += 32) {
            const int info = meta[src_info_base + loff];
            if (info >= 0) {
                const int src_rank = info / NvS;
                const int offv = info - src_rank * NvS;
                const int token = offv / K;
                const int kidx = offv - token * K;
                const int key = src_rank * S + token;
                const int packed = (kidx << MOONEP_NVS_BITS) | loff;
                atom_min_relaxed_gpu_s32(&primary_packed[key], packed);
                atom_or_relaxed_gpu_b32(&kmask[key], 1u << kidx);
                kidx_to_loff[key * K + kidx] = loff;
            }
        }

        // Phase 2: primary election published.
        named_barrier_sync(CTA_BAR_ID, CTA_BAR_COUNT);
        if (warp == 0)
            cross_warp_sync(builder_bar, NumSms, is_leader);
        named_barrier_sync(CTA_BAR_ID, CTA_BAR_COUNT);

        // Pass 2a: tally this lane's primary-with-duplicates groups / dup total.
        int lane_grp_n = 0, lane_dup_n = 0;
        for (int loff = sbeg_src + lane; loff < send_src; loff += 32) {
            const int info = meta[src_info_base + loff];
            if (info >= 0) {
                const int src_rank = info / NvS;
                const int offv = info - src_rank * NvS;
                const int token = offv / K;
                const int key = src_rank * S + token;
                const int packed = primary_packed[key];
                const unsigned mask = kmask[key];
                const int primary_loff = packed & MOONEP_NVS_MASK;
                const int dup_count = popc_b32(mask) - 1;
                if (loff == primary_loff and dup_count > 0) {
                    lane_grp_n += 1;
                    lane_dup_n += dup_count;
                }
            }
        }

        // Per-lane exclusive offsets, then one warp-aggregated atomicAdd per
        // output array reserves this warp's compact prefix range.
        const int incl_grp = warp_inclusive_scan(lane_grp_n, lane);
        const int incl_dup = warp_inclusive_scan(lane_dup_n, lane);
        const int grp_total = __shfl_sync(0xffffffff, incl_grp, 31);
        const int dup_total = __shfl_sync(0xffffffff, incl_dup, 31);
        const int lane_grp_off = incl_grp - lane_grp_n;
        const int lane_dup_off = incl_dup - lane_dup_n;

        int grp_base_w = 0, dup_base_w = 0;
        if (lane == 0) {
            grp_base_w = atom_add_relaxed_gpu_s32(&dup_counts[0], grp_total);
            dup_base_w = atom_add_relaxed_gpu_s32(&dup_counts[1], dup_total);
        }
        grp_base_w = __shfl_sync(0xffffffff, grp_base_w, 0);
        dup_base_w = __shfl_sync(0xffffffff, dup_base_w, 0);

        // Pass 2b: re-classify and emit dup_groups / dup_loffs at the reserved
        // positions. Cross-warp order follows atomicAdd arrival and is NOT
        // stable run-to-run; consumers iterate by index.
        int my_grp = grp_base_w + lane_grp_off;
        int my_dup = dup_base_w + lane_dup_off;
        for (int loff = sbeg_src + lane; loff < send_src; loff += 32) {
            const int info = meta[src_info_base + loff];
            if (info >= 0) {
                const int src_rank = info / NvS;
                const int offv = info - src_rank * NvS;
                const int token = offv / K;
                const int key = src_rank * S + token;
                const int packed = primary_packed[key];
                const unsigned mask = kmask[key];
                const int primary_kidx = packed >> MOONEP_NVS_BITS;
                const int primary_loff = packed & MOONEP_NVS_MASK;
                const int dup_count = popc_b32(mask) - 1;
                if (loff == primary_loff and dup_count > 0) {
                    const int gkey = my_grp * 3;
                    dup_groups[gkey + 0] = loff;
                    dup_groups[gkey + 1] = my_dup;
                    dup_groups[gkey + 2] = dup_count;
                    const int key_row = key * K;
                    unsigned dup_mask = mask & (~(1u << primary_kidx));
                    int pos = 0;
                    while (dup_mask != 0u) {
                        const int cur_kidx = ctz_b32(dup_mask);
                        dup_loffs[my_dup + pos] = kidx_to_loff[key_row + cur_kidx];
                        pos += 1;
                        dup_mask &= (dup_mask - 1u);
                    }
                    my_grp += 1;
                    my_dup += dup_count;
                }
            }
        }
    }

    // ================= exit: publish NVL writes to peer ranks ===============
    cross_rank_barrier(meta, MetaStride, barrier_off, rank, R,
                       bar, NumSms, num_threads, tid);
    // All warps have stopped claiming rows. Reset in the kernel so graph
    // replays and saved-plan launches need no separate initialization.
    if constexpr (dynamic_rows) {
        if (bidx == 0 && tid == 0)
            *next_row = 0;
    }
}

}  // namespace moonep
