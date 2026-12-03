#pragma once

// MoonEP inter-rank sync kernel (C++ port of moonep/inter_rank_sync.py).
//
// A single-CTA cross-rank barrier over the shared meta_buf barrier slots, used
// to align EP ranks immediately before launching planning so comm timings are
// less affected by CPU-side / upstream stream skew.
//
// This is the simplest MoonEP kernel and exercises the full JIT + cooperative
// launch + cross_rank_barrier chain end to end.

#include <moonep/common/moonep_common.cuh>

namespace moonep {

// Template params are the compile-time constants (JIT specialization keys);
// runtime params are the pointers + rank + barrier offset.
template <int R, int MetaStride, int NumThreads>
__global__ void inter_rank_sync_impl(int* meta_ptr,   // int32 [R * MetaStride]
                                     int* bar_ptr,     // int32 [1] grid barrier counter
                                     int rank,
                                     int barrier_off) {
    const int tid = static_cast<int>(threadIdx.x);
    // Single CTA (grid=1), so nsm = 1 for the internal grid_sync.
    cross_rank_barrier(meta_ptr, MetaStride, barrier_off, rank, R,
                       bar_ptr, /*nsm=*/1, NumThreads, tid);
}

}  // namespace moonep
