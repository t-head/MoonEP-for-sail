#pragma once

// MoonEP dispatch epilogue kernel (C++ port of moonep/dispatch_epilogue.py).
//
// In-place duplicate expansion on the local NVL shard after dispatch: for each
// duplicate group the primary row (the only copy dispatch actually sent over
// NVLink) is fanned out to every duplicate slot of the same shard. This is the
// reverse of the combine prologue's duplicates -> primary reduction.
//
// The primary row is read into registers once per group and then broadcast to
// every duplicate slot, so a group costs one row read plus dup_n row writes --
// re-reading the primary inside the duplicate loop would double the HBM traffic
// and serialize each store behind a dependent load. The stores to distinct
// duplicate rows are independent, which is what keeps enough writes in flight.
//
// Plan-owned dedup structures drive all work: dup_groups holds the
// (primary_loff, dup_start, dup_n) headers, dup_loffs the compact flat
// duplicate slots, and dup_counts[0] the valid dup_groups prefix length (read
// on device, no host sync). Groups are taken round-robin (group i -> block
// i % NumSms), so the launch grid must equal NumSms.
//
// Runs entirely on local memory: no cross-rank barrier. It must be launched
// after dispatch on the same stream (dispatch's exit cross_rank_barrier
// publishes the remote NVL writes it reads).

#include <moonep/common/moonep_common.cuh>

namespace moonep {

template <int H, int NvS, int NumSms, int NumThreads, bool PdlLaunch>
__global__ void dispatch_epilogue_impl(char* hidden_local,        // bf16 [NvS, H] bytes
                                       const int* dup_groups,     // int32 [NvS*3]
                                       const int* dup_loffs,      // int32 [NvS]
                                       const int* dup_counts) {   // int32 [2]
    constexpr int H_BYTES = H * 2;
    constexpr int N16 = H_BYTES / 16;   // H % 8 == 0 is asserted host-side
    constexpr int V_PER_THR = (N16 + NumThreads - 1) / NumThreads;
    const int tid = static_cast<int>(threadIdx.x);

    const int n_groups = dup_counts[0];
#ifdef MOONEP_HAS_PPU_BULK
    if constexpr (H_BYTES % MOONEP_BULK_BYTES == 0) {
        // PPU: move the row with warp-collective 512 B bulk copies instead of
        // per-lane 16 B stores. Every destination here is this rank's own shard,
        // so all stores take the local form.
        //
        // The row is cut into 512 B chunks and dealt out to the warps, so each
        // warp owns CPW of them and holds them in registers across the whole
        // duplicate loop, and the primary is still read once. A narrow CTA makes
        // CPW large, which is not the same as more bytes in flight -- CPW *
        // NWARPS is NCHUNK either way -- it just lengthens the chain each warp
        // has to walk per duplicate. Widening the CTA pays for small rows and
        // stops paying for large ones; see dispatch_epilogue_threads in
        // kernels/dispatch.hpp for where the crossover sits.
        //
        // The chunk index is a function of `warp` and the unrolled `c` only, so
        // it is warp-uniform -- required, since a bulk op takes one warp-uniform
        // base address and all 32 lanes must reach it together. Keeping the
        // register array statically indexed also matters on PPU: a
        // runtime-indexed local array is lowered to shared memory (see the note
        // on DeepEP's bulk_copy_warp_iter_local_broadcast), which would eat the
        // block's smem budget.
        constexpr int CHUNK_I4 = MOONEP_BULK_BYTES / 16;
        constexpr int NCHUNK = N16 / CHUNK_I4;
        constexpr int NWARPS = NumThreads / 32;
        constexpr int CPW = (NCHUNK + NWARPS - 1) / NWARPS;
        const int warp = tid >> 5;

        uint4 bulkreg[CPW];
        for (int g = static_cast<int>(blockIdx.x); g < n_groups; g += NumSms) {
            const int primary = dup_groups[g * 3 + 0];
            const int dup_start = dup_groups[g * 3 + 1];
            const int dup_n = dup_groups[g * 3 + 2];

            const int4* prow = reinterpret_cast<const int4*>(
                hidden_local + static_cast<long long>(primary) * H_BYTES);
            #pragma unroll
            for (int c = 0; c < CPW; ++c) {
                const int ch = warp + c * NWARPS;
                if (ch < NCHUNK)
                    bulk_load(bulkreg[c], prow + ch * CHUNK_I4);
            }

            for (int i = 0; i < dup_n; ++i) {
                const int dl = dup_loffs[dup_start + i];
                int4* drow = reinterpret_cast<int4*>(
                    hidden_local + static_cast<long long>(dl) * H_BYTES);
                #pragma unroll
                for (int c = 0; c < CPW; ++c) {
                    const int ch = warp + c * NWARPS;
                    if (ch < NCHUNK)
                        bulk_store_local(drow + ch * CHUNK_I4, bulkreg[c]);
                }
            }
        }
        return;
    }
#endif
    int4 reg[V_PER_THR];
    for (int g = static_cast<int>(blockIdx.x); g < n_groups; g += NumSms) {
        const int primary = dup_groups[g * 3 + 0];
        const int dup_start = dup_groups[g * 3 + 1];
        const int dup_n = dup_groups[g * 3 + 2];

        const int4* prow = reinterpret_cast<const int4*>(
            hidden_local + static_cast<long long>(primary) * H_BYTES);
        for (int t = 0; t < V_PER_THR; ++t) {
            const int j = t * NumThreads + tid;
            if (j < N16)
                reg[t] = prow[j];
        }

        for (int i = 0; i < dup_n; ++i) {
            const int dl = dup_loffs[dup_start + i];
            int4* drow = reinterpret_cast<int4*>(
                hidden_local + static_cast<long long>(dl) * H_BYTES);
            for (int t = 0; t < V_PER_THR; ++t) {
                const int j = t * NumThreads + tid;
                if (j < N16)
                    drow[j] = reg[t];
            }
        }
    }
}

}  // namespace moonep
