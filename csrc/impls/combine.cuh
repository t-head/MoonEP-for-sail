#pragma once

// MoonEP combine kernel (C++ port of moonep/combine.py).
//
// Gathers this rank's tokens back from the peer ranks' NVL shards and K-sums
// them into the token-major output. Also serves as dispatch bwd (summing each
// token's K dispatched grad copies).
//
// The payload rows live on peer ranks, so this kernel is read-bound over NVLink
// and its throughput is set by how many bytes it keeps in flight. PPU bulk
// loads accumulate rows in registers; the fallback stages rows through shared
// memory with a multi-stage cp.async pipeline.
//
// Accumulation stays fp32 in registers with element idx = j*NumThreads + tid,
// and runs in ascending k order per token, which keeps the add order identical
// to the CuTe DSL implementation (and hence its numerics) regardless of how the
// rows were staged.
//
// Dedup contract: non-negative `dst` entries pull one NVL row and accumulate it.
// Negative entries encode -raw_dst-1 for duplicate top-k entries whose payload
// was already pre-reduced into the primary slot by the combine prologue, so the
// hidden path skips them; the weight gather still decodes the raw slot (route
// weights are per-topk and never deduplicated).
//
// The entry cross_rank_barrier publishes the locally staged rows before any peer
// rank's rows are read.

#include <moonep/common/moonep_common.cuh>

namespace moonep {

#ifdef MOONEP_HAS_PPU_BULK
// Small grids have fewer warps to cover peer read latency. Load half a
// row from every primary before consuming the first result. The planner
// marks all but one slot per peer negative, leaving at most R primaries.
template <int H, int R, int K, int NvS, int NvSPadded, int MetaStride,
          int BulkU, bool WithWeights>
__device__ __forceinline__ void combine_half_row(
        float (&acc)[BulkU][8], const __ppu_bfloat16* hidden, const int* dst,
        const int* meta, int* output_sk, int rank, int weights_off, int c0, int sK) {
    constexpr int CHUNK = MOONEP_BULK_BYTES / 2;
    static_assert(R == 8 && K == 16 && H == 2 * BulkU * CHUNK);
    static_assert(NvSPadded <= 0x7fffffff / R);
    const int lane = threadIdx.x & 31;
    // Share one slot index in backward to avoid spilling lane pointers.
    // Keep forward's original row-relative addressing.
    const int slot = sK + lane;
    const int dv = lane < K ? (WithWeights ? dst[slot] : (dst + sK)[lane]) : -1;
    const int peer = dv / NvS;
    const int row = dv + peer * (NvSPadded - NvS);
    const int code = peer == rank ? ~row : row;
    unsigned mask = __ballot_sync(0xffffffffu, dv >= 0);

    // K is even, so slot and lane have the same parity. The buffer
    // layout guarantees the weight index fits in int32.
    const bool gather = WithWeights && lane < K && (slot & 1) == (c0 != 0);
    int weight = 0;
    if (gather) {
        const int raw = dv < 0 ? ~dv : dv;
        weight = meta[raw + (raw / NvS) * (MetaStride - NvS) + weights_off];
    }

    auto load_next = [&](uint4* v) {
        const int src = __shfl_sync(0xffffffffu, code, __ffs(mask) - 1);
        mask &= mask - 1;
        const long long index = src < 0 ? ~src : src;
        #pragma unroll
        for (int u = 0; u < BulkU; ++u) {
            const void* ptr = hidden + index * H + (c0 + u) * CHUNK;
            if (src >= 0)
                bulk_load_remote(v[u], ptr);
            else
                bulk_load(v[u], ptr);
        }
    };
    auto accumulate = [&](int u, const uint4& v) {
        const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&v);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 f = ppu_bfloat1622float2(pairs[e]);
            acc[u][2 * e] += f.x;
            acc[u][2 * e + 1] += f.y;
        }
    };

    // Taking the lowest mask bit each time preserves ascending k.
    uint4 values[R][BulkU];
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        if (mask) {
            load_next(values[i]);
        } else {
            #pragma unroll
            for (int u = 0; u < BulkU; ++u)
                values[i][u] = make_uint4(0, 0, 0, 0);
        }
    }
    #pragma unroll
    for (int u = 0; u < BulkU; ++u) {
        #pragma unroll
        for (int i = 0; i < R; ++i)
            accumulate(u, values[i][u]);
    }

    // Direct callers can supply a dst without the planner's deduplication.
    while (mask) {
        uint4 extra[BulkU];
        load_next(extra);
        #pragma unroll
        for (int u = 0; u < BulkU; ++u)
            accumulate(u, extra[u]);
    }
    if (gather)
        output_sk[slot] = weight;
}

// Read two primary rows per warp before accumulating. Keep this path
// separate so the 1024-thread kernels stay within their register budget.
template <int H, int R, int K, int NvS, int NvSPadded, int BulkU>
__device__ __forceinline__ void combine_paired_rows(float (&acc)[BulkU][8],
                                                    const __ppu_bfloat16* hidden,
                                                    const int* dst, int rank) {
    static_assert(K <= 32 && H == BulkU * (MOONEP_BULK_BYTES / 2));
    const int lane = threadIdx.x & 31;
    const int dv = lane < K ? dst[lane] : -1;
    unsigned mask = __ballot_sync(0xffffffffu, dv >= 0);

    // Encode locality in the sign bit so one shuffle gives
    // every lane the padded row and the correct load type.
    static_assert(NvSPadded <= 0x7fffffff / R);
    const int peer = dv / NvS;
    const int row_id = dv + peer * (NvSPadded - NvS);
    const int code = peer == rank ? ~row_id : row_id;

    // Consume primary slots in ascending k order and issue both
    // groups of reads before using the first result.
    auto load_next = [&](uint4* v) {
        const int src_id = __shfl_sync(0xffffffffu, code, __ffs(mask) - 1);
        mask &= mask - 1;
        const long long row = src_id < 0 ? ~src_id : src_id;
        #pragma unroll
        for (int u = 0; u < BulkU; ++u) {
            const void* src = hidden + row * H + u * (MOONEP_BULK_BYTES / 2);
            if (src_id >= 0)
                bulk_load_remote(v[u], src);
            else
                bulk_load(v[u], src);
        }
    };

    auto accumulate = [&](const uint4* v) {
        #pragma unroll
        for (int u = 0; u < BulkU; ++u) {
            const auto* pairs = reinterpret_cast<const __ppu_bfloat162*>(&v[u]);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = ppu_bfloat1622float2(pairs[e]);
                acc[u][2 * e] += f.x;
                acc[u][2 * e + 1] += f.y;
            }
        }
    };

    while (mask) {
        uint4 first[BulkU], second[BulkU];
        load_next(first);
        const bool paired = mask != 0;
        if (paired)
            load_next(second);
        accumulate(first);
        if (paired)
            accumulate(second);
    }
}
#endif

template <int H, int R, int S, int K, int NvS, int NvSPadded, int MetaStride,
          int NumSms, int NumThreads, int Stages, bool WithWeights, bool PdlLaunch,
          int BulkU = 1, bool TunedReads = false>
__global__ __launch_bounds__(NumThreads)
void combine_impl(__ppu_bfloat16* output,       // bf16 [S, H]
                  int* output_sk,               // int32 view of fp32 [S, K]
                  const __ppu_bfloat16* hidden, // bf16 [R*NvSPadded, H]
                  int* meta,                    // int32 [R*MetaStride]
                  const int* dst,               // int32 [S*K]
                  int* bar,                     // int32 [2] grid barrier, next row
                  int rank, int weights_off, int barrier_off) {
    constexpr int H_PER_THR = H / NumThreads;
    constexpr int H_BYTES = H * static_cast<int>(sizeof(__ppu_bfloat16));
    // Each warp can claim its next token independently on the bulk path.
    // EP64/BulkU=2 stripes one token across eight warps, which must advance together.
    constexpr int WARPS_PER_TOKEN = (R == 64 && BulkU == 2) ? 8 : 1;
#ifdef MOONEP_HAS_PPU_BULK
    constexpr bool DYNAMIC_ROWS = H_BYTES % MOONEP_BULK_BYTES == 0 && WARPS_PER_TOKEN == 1;
#else
    constexpr bool DYNAMIC_ROWS = false;
#endif
    constexpr bool HALF_ROW = TunedReads && BulkU == 7;
    constexpr bool PAIR_ROWS = TunedReads && BulkU == 14 && (R == 16 || NumSms == 16);
    // With a full 14-chunk row in flight, reserve two warps to gather
    // weights concurrently. The remaining warps pull hidden rows.
    constexpr int WEIGHT_WARPS = TunedReads && WithWeights && BulkU == 14 ? 2 : 0;
    const int tid = static_cast<int>(threadIdx.x);

    // smem: Stages row buffers for the cp.async pipeline.
    extern __shared__ __align__(16) char smem_raw[];
    __ppu_bfloat16* stage_base = reinterpret_cast<__ppu_bfloat16*>(smem_raw);

    // Reuse the entry barrier to publish a fresh local ticket counter on
    // every launch, including graph replay. No extra grid sync is needed.
    if constexpr (DYNAMIC_ROWS) {
        if (blockIdx.x == 0 && tid == 0)
            bar[1] = 0;
    }
    // Entry barrier: every peer rank's combine staging is visible to us.
    cross_rank_barrier(meta, MetaStride, barrier_off, rank, R,
                       bar, NumSms, NumThreads, tid);

    constexpr int tpb = (S + NumSms - 1) / NumSms;
    const int s_beg = static_cast<int>(blockIdx.x) * tpb;
    const int s_end = (s_beg + tpb) < S ? (s_beg + tpb) : S;

#ifdef MOONEP_HAS_PPU_BULK
    if constexpr (H_BYTES % MOONEP_BULK_BYTES == 0) {
        // PPU: pull peer rows into registers with remote bulk copy and K-sum them
        // there. bulk_load* targets registers, never smem, so the cp.async
        // pipeline below does not apply and the latency -- ~2.6 us for a remote
        // bulk load -- has to be covered by concurrency instead. A standalone
        // sweep of this link needs ~4 chunks in flight per warp at 39 CTAs x 16
        // warps to reach its 343 GB/s ceiling, so that is what this aims for.
        //
        // The loop nest is what makes that affordable. A warp owns whole tokens
        // and unrolls over the row's 512 B chunks, with k *outside* the unroll:
        // for each k it issues BulkU loads, folds them into BulkU accumulators,
        // and moves on. PAIR_ROWS issues two such groups of loads before
        // the first use. HALF_ROW collects up to R groups before the
        // first use. All paths accumulate in fp32 in ascending k order.
        //
        // No de-interleave anywhere: a bulk op deals a chunk's 128 ints to lanes
        // stride-32 (lane L holds ints L, 32+L, 64+L, 96+L), and load and store
        // use the same mapping, so summing the raw uint4s and storing them back
        // lands every element where it belongs. Summation is ascending in k,
        // matching the DSL numerics; drank == rank takes the local bulk load.
        constexpr int CHUNK_BF16 = MOONEP_BULK_BYTES / 2;   // 256 bf16 per chunk
        constexpr int NCHUNK = H / CHUNK_BF16;
        constexpr int NWARPS = NumThreads / 32;
        const int warp = tid >> 5;
        static_assert(NWARPS > WEIGHT_WARPS);
        static_assert((NWARPS - WEIGHT_WARPS) % WARPS_PER_TOKEN == 0);
        constexpr int TOKEN_GROUPS = (NWARPS - WEIGHT_WARPS) / WARPS_PER_TOKEN;
        const int token_group = warp / WARPS_PER_TOKEN;
        const int chunk_warp = warp % WARPS_PER_TOKEN;

        // Warps in one token group own disjoint chunk windows, so they need no
        // reduction or synchronization: each output chunk still has one warp
        // and folds valid rows in ascending k order. WARPS_PER_TOKEN=1 compiles
        // to the original schedule. At BulkU=2/H=3584, eight warps fully expose
        // the seven chunk windows (one warp is idle), at the cost of reducing
        // concurrently active tokens from 32 to 4.
        // Assign one row per data warp up front. Peer reads finish at
        // different times, so let each free warp claim its next whole row.
        // Keep the static increment in the loop header. Moving it into
        // the body increases register pressure at H=7168 on M890P.
        const int start = DYNAMIC_ROWS ? static_cast<int>(blockIdx.x) * TOKEN_GROUPS : s_beg;
        const int end = DYNAMIC_ROWS ? S : s_end;
        for (int s = start + token_group; s < end; s += DYNAMIC_ROWS ? 0 : TOKEN_GROUPS) {
            if constexpr (WEIGHT_WARPS > 0) {
                if (token_group >= TOKEN_GROUPS)
                    break;
            }
            const int sK = s * K;
            // Make the last partial window a compile-time constant. With
            // BulkU=8 and H=7168, a runtime tail spills at 1024 threads.
            constexpr int CHUNK_UNROLL =
                BulkU == 8 && NCHUNK % BulkU != 0 ? (NCHUNK + BulkU - 1) / BulkU : 1;
            #pragma unroll CHUNK_UNROLL
            for (int c0 = chunk_warp * BulkU; c0 < NCHUNK;
                 c0 += WARPS_PER_TOKEN * BulkU) {
                float acc[BulkU][8];
                #pragma unroll
                for (int u = 0; u < BulkU; ++u)
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        acc[u][e] = 0.0f;

                if constexpr (HALF_ROW) {
                    combine_half_row<H, R, K, NvS, NvSPadded, MetaStride, BulkU, WithWeights>(
                        acc, hidden, dst, meta, output_sk, rank, weights_off, c0, sK);
                } else if constexpr (PAIR_ROWS) {
                    combine_paired_rows<H, R, K, NvS, NvSPadded, BulkU>(acc, hidden, dst + sK, rank);
                } else {
                    for (int k = 0; k < K; ++k) {
                        const int dv = dst[sK + k];
                        if (dv < 0)
                            continue;
                        const int drank = dv / NvS;
                        const long long srow = static_cast<long long>(drank) * NvSPadded
                                               + (dv - drank * NvS);
                        const __ppu_bfloat16* row = hidden + srow * H;
                        const bool remote = drank != rank;

                        uint4 v[BulkU];
                        #pragma unroll
                        for (int u = 0; u < BulkU; ++u) {
                            const int c = c0 + u;
                            if (c >= NCHUNK)
                                break;
                            const void* g = row + static_cast<long long>(c) * CHUNK_BF16;
                            if (remote)
                                bulk_load_remote(v[u], g);
                            else
                                bulk_load(v[u], g);
                        }
                        #pragma unroll
                        for (int u = 0; u < BulkU; ++u) {
                            if (c0 + u >= NCHUNK)
                                break;
                            const unsigned* w = reinterpret_cast<const unsigned*>(&v[u]);
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                const float2 f = ppu_bfloat1622float2(
                                    *reinterpret_cast<const __ppu_bfloat162*>(&w[e]));
                                acc[u][2 * e] += f.x;
                                acc[u][2 * e + 1] += f.y;
                            }
                        }
                    }
                }

                #pragma unroll
                for (int u = 0; u < BulkU; ++u) {
                    const int c = c0 + u;
                    if (c >= NCHUNK)
                        break;
                    uint4 o;
                    unsigned* ow = reinterpret_cast<unsigned*>(&o);
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const __ppu_bfloat162 b2 = ppu_float22bfloat162_rn(
                            make_float2(acc[u][2 * e], acc[u][2 * e + 1]));
                        ow[e] = *reinterpret_cast<const unsigned*>(&b2);
                    }
                    bulk_store_local(output + static_cast<long long>(s) * H
                                     + static_cast<long long>(c) * CHUNK_BF16, o);
                }
            }
            if constexpr (DYNAMIC_ROWS) {
                const int ticket = (tid & 31) == 0 ? atom_add_relaxed_gpu_s32(bar + 1, 1) : 0;
                s = NumSms * TOKEN_GROUPS + __shfl_sync(0xffffffff, ticket, 0);
            }
        }
    } else
#endif
    {
    // Multi-stage staging with cp.async. The fallback is latency-bound on the
    // NVLink read, so a pipeline supplies the throughput; reading rows straight into
    // registers exposes the full fill latency once per row because the
    // accumulate depends on the load.
    //
    // cp.async is a per-thread instruction, so the whole CTA issues a row
    // cooperatively (a strided int4
    // loop, which needs no relation between ROW_I4 and NumThreads) and every
    // thread walks the issue cursor rather than electing thread 0. And
    // `wait_group` only observes the calling thread's own groups, so the stage
    // handoff is fenced with __syncthreads() on both sides: once for the staged
    // row to be visible to the threads that did not copy that part of it, once
    // for every thread to be done reading before the stage is refilled.
    //
    // Completion tracking relies on the per-thread group count being exactly
    // `Stages` at every wait: the prefill commits Stages groups and each
    // consumed row retires one and commits one, so `wait_group<Stages - 1>`
    // always retires precisely the stage about to be read. That invariant is
    // why issue_next() commits a group even after the row stream is exhausted --
    // an empty group completes immediately and keeps the count aligned.
    constexpr int ROW_I4 = H_BYTES / 16;
    int4* stage4 = reinterpret_cast<int4*>(smem_raw);

    int si = s_beg, ki = 0, seq_issue = 0;
    auto issue_next = [&]() {
        while (si < s_end) {
            if (ki >= K) {
                ++si;
                ki = 0;
                continue;
            }
            const int dv = dst[si * K + ki];
            ++ki;
            if (dv >= 0) {
                const int drank = dv / NvS;
                const int loff = dv - drank * NvS;
                const long long srow =
                    static_cast<long long>(drank) * NvSPadded + loff;
                const int4* g =
                    reinterpret_cast<const int4*>(hidden + srow * H);
                int4* s = stage4 + static_cast<long long>(seq_issue % Stages) * ROW_I4;
                for (int i = tid; i < ROW_I4; i += NumThreads)
                    cp_async_cg_shared_global_16(s + i, g + i);
                break;
            }
        }
        cp_async_commit_group();
        ++seq_issue;
    };

    for (int i = 0; i < Stages; ++i)
        issue_next();

    int seq_cons = 0;
    float acc[H_PER_THR];
    for (int s = s_beg; s < s_end; ++s) {
        const int sK = s * K;
        for (int j = 0; j < H_PER_THR; ++j)
            acc[j] = 0.0f;

        int n = 0;
        for (int k = 0; k < K; ++k)
            if (dst[sK + k] >= 0)
                ++n;

        for (int t = 0; t < n; ++t) {
            const int st = seq_cons % Stages;
            cp_async_wait_group<Stages - 1>();
            __syncthreads();

            const __ppu_bfloat16* row = stage_base + static_cast<long long>(st) * H;
            for (int j = 0; j < H_PER_THR; ++j)
                acc[j] += ppu_bfloat162float(row[j * NumThreads + tid]);

            // All threads are done with this stage; everyone helps refill it.
            __syncthreads();
            issue_next();
            ++seq_cons;
        }

        __ppu_bfloat16* orow = output + static_cast<long long>(s) * H;
        for (int j = 0; j < H_PER_THR; ++j)
            orow[j * NumThreads + tid] = ppu_float2bfloat16(acc[j]);
    }
    }

    // HALF_ROW gathers weights inline. Other schedules gather here
    // from the raw slots, including duplicates.
    constexpr int weight_threads = WEIGHT_WARPS ? WEIGHT_WARPS * 32 : NumThreads;
    const int weight_tid = tid - (NumThreads - weight_threads);
    if (WithWeights && !HALF_ROW && weight_tid >= 0) {
        const int sk_beg = s_beg * K;
        const int sk_end = s_end * K;
        for (int sk = sk_beg + weight_tid; sk < sk_end; sk += weight_threads) {
            int raw = dst[sk];
            if (raw < 0)
                raw = -raw - 1;
            const int drank = raw / NvS;
            const int loff = raw - drank * NvS;
            output_sk[sk] =
                meta[static_cast<long long>(drank) * MetaStride + weights_off + loff];
        }
    }
}

}  // namespace moonep
