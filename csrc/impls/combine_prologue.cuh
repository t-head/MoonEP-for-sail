#pragma once

// MoonEP combine prologue kernel (C++ port of moonep/combine_prologue.py).
//
// In-place duplicate accumulation on the local NVL shard, run immediately
// before combine: for each duplicate group the primary row plus its duplicate
// rows are summed in fp32 and the result is stored back into the primary row.
// This is the reverse of the dispatch epilogue's primary -> duplicates fan-out.
//
// Rows are traversed 16 B at a time (int4 = 8 bf16 per thread per access) rather
// than element-wise: this kernel is HBM-bound and 2 B scalar accesses cannot
// build enough memory-level parallelism to cover the load latency. Each thread
// owns whole int4 chunks, unpacking them into 8 fp32 accumulators.
//
// Per-element accumulation order (primary, then duplicates in ascending order)
// is what fixes the numerics, and it is independent of how elements are assigned
// to threads, so the wider access pattern is bit-identical to an element-wise one.
//
// Plan-owned dedup structures drive all work: dup_groups holds the
// (primary_loff, dup_start, dup_n) headers, dup_loffs the compact flat
// duplicate slots, and dup_counts[0] the valid dup_groups prefix length (read
// on device, no host sync). Groups are taken round-robin (group i -> block
// i % NumSms), so the launch grid must equal NumSms.
//
// In-place safety: each thread reads its own elements of the primary row into
// registers before any write, duplicate rows are read-only, and groups are
// disjoint (a primary appears in exactly one group), so no barrier is needed.
//
// No cross-rank barrier here; combine's entry barrier publishes the shard.

#include <moonep/common/moonep_common.cuh>

namespace moonep {

template <int H, int NvS, int NumSms, int NumThreads, bool PdlTrigger>
__global__ void combine_prologue_impl(__ppu_bfloat16* hidden_local,  // bf16 [NvS, H]
                                      const int* dup_groups,        // int32 [NvS*3]
                                      const int* dup_loffs,         // int32 [NvS]
                                      const int* dup_counts) {      // int32 [2]
    constexpr int N16 = H / 8;    // int4 chunks per row; H % 8 == 0 host-side
    constexpr int V_PER_THR = (N16 + NumThreads - 1) / NumThreads;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_groups = dup_counts[0];

#ifdef MOONEP_HAS_PPU_BULK
    if constexpr ((H * 2) % MOONEP_BULK_BYTES == 0) {
        // PPU: move the rows with warp-collective 512 B bulk copies instead of
        // per-lane 16 B accesses. Every row here -- primary and duplicates -- is
        // on this rank's own shard, so all traffic takes the local form.
        //
        // The row's 512 B chunks are dealt out across the CTA's warps and each
        // warp keeps its CPW chunks in fp32 accumulators for the whole duplicate
        // loop, so the primary is read once. What the CTA width buys is not more
        // bytes in flight -- CPW * NWARPS is NCHUNK either way -- but a shorter
        // dependent chain: fewer chunks per warp means less accumulate work
        // behind each load, over more warps to interleave. See kCombineAccThreads
        // in kernels/combine.hpp. Mirrors the dispatch epilogue, which is this
        // kernel's fan-out counterpart.
        //
        // The chunk index is a function of `warp` and the unrolled `c` only, so
        // the bulk base is warp-uniform and all 32 lanes reach it together, and
        // the accumulator array stays statically indexed -- a runtime-indexed
        // local array is lowered to shared memory on PPU. Load and store share
        // the same stride-32 lane mapping, so accumulating raw uint4 components
        // and storing them back keeps every element in its own place.
        //
        // Accumulation order (primary, then duplicates ascending) is unchanged,
        // which is what fixes the numerics.
        constexpr int CHUNK_BF16 = MOONEP_BULK_BYTES / 2;   // 256 bf16 per chunk
        constexpr int NCHUNK = H / CHUNK_BF16;
        constexpr int NWARPS = NumThreads / 32;
        constexpr int CPW = (NCHUNK + NWARPS - 1) / NWARPS;
        const int warp = tid >> 5;

        float bacc[CPW][8];
        for (int g = static_cast<int>(blockIdx.x); g < n_groups; g += NumSms) {
            const int primary = dup_groups[g * 3 + 0];
            const int dup_start = dup_groups[g * 3 + 1];
            const int dup_n = dup_groups[g * 3 + 2];

            __ppu_bfloat16* prow = hidden_local + static_cast<long long>(primary) * H;

            #pragma unroll
            for (int t = 0; t < CPW; ++t) {
                const int ch = warp + t * NWARPS;
                if (ch >= NCHUNK)
                    break;
                uint4 v;
                bulk_load(v, prow + static_cast<long long>(ch) * CHUNK_BF16);
                const unsigned* w = reinterpret_cast<const unsigned*>(&v);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 f = ppu_bfloat1622float2(
                        *reinterpret_cast<const __ppu_bfloat162*>(&w[e]));
                    bacc[t][2 * e] = f.x;
                    bacc[t][2 * e + 1] = f.y;
                }
            }

            for (int i = 0; i < dup_n; ++i) {
                const __ppu_bfloat16* drow =
                    hidden_local + static_cast<long long>(dup_loffs[dup_start + i]) * H;
                #pragma unroll
                for (int t = 0; t < CPW; ++t) {
                    const int ch = warp + t * NWARPS;
                    if (ch >= NCHUNK)
                        break;
                    uint4 v;
                    bulk_load(v, drow + static_cast<long long>(ch) * CHUNK_BF16);
                    const unsigned* w = reinterpret_cast<const unsigned*>(&v);
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 f = ppu_bfloat1622float2(
                            *reinterpret_cast<const __ppu_bfloat162*>(&w[e]));
                        bacc[t][2 * e] += f.x;
                        bacc[t][2 * e + 1] += f.y;
                    }
                }
            }

            #pragma unroll
            for (int t = 0; t < CPW; ++t) {
                const int ch = warp + t * NWARPS;
                if (ch >= NCHUNK)
                    break;
                uint4 o;
                unsigned* ow = reinterpret_cast<unsigned*>(&o);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const __ppu_bfloat162 b2 = ppu_float22bfloat162_rn(
                        make_float2(bacc[t][2 * e], bacc[t][2 * e + 1]));
                    ow[e] = *reinterpret_cast<const unsigned*>(&b2);
                }
                bulk_store_local(prow + static_cast<long long>(ch) * CHUNK_BF16, o);
            }
        }
    } else
#endif
    {
    float acc[V_PER_THR * 8];
    for (int g = static_cast<int>(blockIdx.x); g < n_groups; g += NumSms) {
        const int primary = dup_groups[g * 3 + 0];
        const int dup_start = dup_groups[g * 3 + 1];
        const int dup_n = dup_groups[g * 3 + 2];

        __ppu_bfloat16* prow = hidden_local + static_cast<long long>(primary) * H;
        const int4* prow4 = reinterpret_cast<const int4*>(prow);
        for (int t = 0; t < V_PER_THR; ++t) {
            const int c = t * NumThreads + tid;
            if (c < N16) {
                const int4 v = prow4[c];
                const __ppu_bfloat16* h = reinterpret_cast<const __ppu_bfloat16*>(&v);
                for (int e = 0; e < 8; ++e)
                    acc[t * 8 + e] = ppu_bfloat162float(h[e]);
            }
        }

        for (int i = 0; i < dup_n; ++i) {
            const int dl = dup_loffs[dup_start + i];
            const int4* drow4 = reinterpret_cast<const int4*>(
                hidden_local + static_cast<long long>(dl) * H);
            for (int t = 0; t < V_PER_THR; ++t) {
                const int c = t * NumThreads + tid;
                if (c < N16) {
                    const int4 v = drow4[c];
                    const __ppu_bfloat16* h = reinterpret_cast<const __ppu_bfloat16*>(&v);
                    for (int e = 0; e < 8; ++e)
                        acc[t * 8 + e] += ppu_bfloat162float(h[e]);
                }
            }
        }

        int4* prow4w = reinterpret_cast<int4*>(prow);
        for (int t = 0; t < V_PER_THR; ++t) {
            const int c = t * NumThreads + tid;
            if (c < N16) {
                int4 v;
                __ppu_bfloat16* h = reinterpret_cast<__ppu_bfloat16*>(&v);
                for (int e = 0; e < 8; ++e)
                    h[e] = ppu_float2bfloat16(acc[t * 8 + e]);
                prow4w[c] = v;
            }
        }
    }
    }
}

}  // namespace moonep
