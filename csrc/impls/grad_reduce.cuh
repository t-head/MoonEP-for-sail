#pragma once

#include <moonep/common/moonep_common.cuh>

namespace moonep {

template <int EPN, int H, int Hp, int R, int MetaStride, int NumSms,
          int NumThreads, int TileElems, int Stages, int BulkU = 1>
__global__ void grad_reduce_impl(float* local_grad,
                                 float* reduce_buf,
                                 const int* experts,
                                 int* meta,
                                 int* bar,
                                 long long rank_stride,
                                 int rank,
                                 int barrier_off,
                                 int use_bulk) {
    constexpr long long BLK = static_cast<long long>(H) * Hp;
    constexpr int TILES = static_cast<int>(BLK / TileElems);
    constexpr int TPT = TileElems / NumThreads;
    const int tid = static_cast<int>(threadIdx.x);
    const int bidx = static_cast<int>(blockIdx.x);
    const int rank_base = rank * EPN;

    extern __shared__ __align__(16) int tables[];
    int* sexp = tables;
    int* off = sexp + R * EPN;
    int* alist = off + EPN + 1;
    int* slist = alist + EPN;
    int* clist = slist + R * EPN;
    int* cnts = clist + EPN;
    int* cur = cnts + 2;

    for (int i = tid; i < R * EPN; i += NumThreads)
        sexp[i] = experts[i];
    for (int i = tid; i <= EPN; i += NumThreads)
        off[i] = 0;
    if (tid == 0)
        cnts[1] = 0;
    __syncthreads();

    for (int rb = tid; rb < R * EPN; rb += NumThreads) {
        const int le = sexp[rb] - rank_base;
        if (le >= 0 and le < EPN)
            atomicAdd(&off[le + 1], 1);
    }
    for (int slot = tid; slot < EPN; slot += NumThreads) {
        if (sexp[rank * EPN + slot] >= 0) {
            const int pos = atomicAdd(&cnts[1], 1);
            clist[pos] = slot;
        }
    }
    __syncthreads();

    // Warp-parallel prefix sum and stable active-expert compaction. Each lane
    // owns a contiguous EPN slice so alist remains in ascending expert order.
    if (tid < 32) {
        const int lane = tid;
        constexpr int IPT = (EPN + 31) / 32;
        int thread_sum = 0;
        int thread_active = 0;
        for (int i = 0; i < IPT; ++i) {
            const int le = lane * IPT + i;
            if (le < EPN) {
                const int count = off[le + 1];
                thread_sum += count;
                thread_active += count > 0;
            }
        }
        const int sum_inclusive = warp_inclusive_scan(thread_sum, lane);
        const int active_inclusive = warp_inclusive_scan(thread_active, lane);
        int run = sum_inclusive - thread_sum;
        int active_pos = active_inclusive - thread_active;
        for (int i = 0; i < IPT; ++i) {
            const int le = lane * IPT + i;
            if (le < EPN) {
                const int count = off[le + 1];
                if (count > 0)
                    alist[active_pos++] = le;
                run += count;
                off[le + 1] = run;
            }
        }
        const int total_active = __shfl_sync(0xffffffffu, active_inclusive, 31);
        if (lane == 0)
            cnts[0] = total_active;
    }
    __syncthreads();

    for (int le = tid; le < EPN; le += NumThreads)
        cur[le] = off[le];
    __syncthreads();

    if ((tid >> 5) == 0) {
        const int lane = tid & 31;
        const unsigned lanes_lt = (1u << lane) - 1u;
        constexpr int NUM_CHUNKS = (R * EPN + 31) / 32;
        for (int chunk = 0; chunk < NUM_CHUNKS; ++chunk) {
            const int rb = chunk * 32 + lane;
            int le = EPN;
            if (rb < R * EPN) {
                const int expert = sexp[rb] - rank_base;
                if (expert >= 0 and expert < EPN)
                    le = expert;
            }
            const unsigned peers = match_any_b32(static_cast<unsigned>(le));
            int base = 0;
            int pos = 0;
            if (le < EPN) {
                base = cur[le];
                pos = base + __popc(peers & lanes_lt);
            }
            __syncwarp();
            if (le < EPN and (peers & lanes_lt) == 0u)
                cur[le] = base + __popc(peers);
            __syncwarp();
            if (le < EPN)
                slist[pos] = rb;
        }
    }
    __syncthreads();

    const int n_active = cnts[0];

#ifdef MOONEP_HAS_PPU_BULK
    if (use_bulk != 0) {
        constexpr int CHUNK_F32 = MOONEP_BULK_BYTES / static_cast<int>(sizeof(float));
        constexpr long long NCHUNK = BLK / CHUNK_F32;
        constexpr int NWARPS = NumThreads / 32;
        const int warp = tid >> 5;
        const long long global_warp = static_cast<long long>(bidx) * NWARPS + warp;
        const long long global_warps = static_cast<long long>(NumSms) * NWARPS;

        for (int active_idx = 0; active_idx < n_active; ++active_idx) {
            const int le = alist[active_idx];
            const int begin = off[le];
            const int nslots = off[le + 1] - begin;
            float* grad = local_grad + static_cast<long long>(le) * BLK;

            for (long long c0 = global_warp * BulkU;
                 c0 < NCHUNK; c0 += global_warps * BulkU) {
                float accum[BulkU][4];
                #pragma unroll
                for (int u = 0; u < BulkU; ++u) {
                    if (c0 + u >= NCHUNK)
                        break;
                    uint4 value;
                    bulk_load(value, grad + (c0 + u) * CHUNK_F32);
                    const float* source = reinterpret_cast<const float*>(&value);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q)
                        accum[u][q] = source[q];
                }

                for (int s = 0; s < nslots; ++s) {
                    const int rb = slist[begin + s];
                    const int source_rank = rb / EPN;
                    const int slot = rb - source_rank * EPN;
                    const float* row = reduce_buf
                        + static_cast<long long>(source_rank) * rank_stride
                        + static_cast<long long>(slot) * BLK;
                    uint4 values[BulkU];
                    #pragma unroll
                    for (int u = 0; u < BulkU; ++u) {
                        if (c0 + u >= NCHUNK)
                            break;
                        const void* source = row + (c0 + u) * CHUNK_F32;
                        if (source_rank == rank)
                            bulk_load(values[u], source);
                        else
                            bulk_load_remote(values[u], source);
                    }
                    #pragma unroll
                    for (int u = 0; u < BulkU; ++u) {
                        if (c0 + u >= NCHUNK)
                            break;
                        const float* source = reinterpret_cast<const float*>(&values[u]);
                        #pragma unroll
                        for (int q = 0; q < 4; ++q)
                            accum[u][q] += source[q];
                    }
                }

                #pragma unroll
                for (int u = 0; u < BulkU; ++u) {
                    if (c0 + u >= NCHUNK)
                        break;
                    uint4 value;
                    float* output = reinterpret_cast<float*>(&value);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q)
                        output[q] = accum[u][q];
                    bulk_store_local(grad + (c0 + u) * CHUNK_F32, value);
                }
            }
        }
    } else
#endif
    {
        static_assert(TileElems % (4 * NumThreads) == 0,
                      "grad_reduce vector path requires float4 work per thread");
        constexpr int TPT4 = TPT / 4;
        const int total_work = n_active * TILES;
        for (int work = bidx; work < total_work; work += NumSms) {
            const int le = alist[work / TILES];
            const int tile = work - (work / TILES) * TILES;
            const long long chunk_offset = static_cast<long long>(tile) * TileElems;
            const int begin = off[le];
            const int nslots = off[le + 1] - begin;

            float4* grad = reinterpret_cast<float4*>(
                local_grad + static_cast<long long>(le) * BLK + chunk_offset);
            float4 accum[TPT4];
            for (int j = 0; j < TPT4; ++j)
                accum[j] = grad[j * NumThreads + tid];

            for (int s = 0; s < nslots; ++s) {
                const int rb = slist[begin + s];
                const int source_rank = rb / EPN;
                const int slot = rb - source_rank * EPN;
                const float4* row = reinterpret_cast<const float4*>(
                    reduce_buf + static_cast<long long>(source_rank) * rank_stride
                    + static_cast<long long>(slot) * BLK + chunk_offset);
                for (int j = 0; j < TPT4; ++j) {
                    const float4 value = row[j * NumThreads + tid];
                    accum[j].x += value.x;
                    accum[j].y += value.y;
                    accum[j].z += value.z;
                    accum[j].w += value.w;
                }
            }

            for (int j = 0; j < TPT4; ++j)
                grad[j * NumThreads + tid] = accum[j];
        }
    }

    fence_acq_rel_sys();
    cross_rank_barrier(meta, MetaStride, barrier_off, rank, R,
                       bar, NumSms, NumThreads, tid);

    float4 zero;
    zero.x = 0.0f;
    zero.y = 0.0f;
    zero.z = 0.0f;
    zero.w = 0.0f;
    constexpr long long V4 = BLK / 4;
    const int n_consumed = cnts[1];
    for (int i = 0; i < n_consumed; ++i) {
        const int slot = clist[i];
        float4* base = reinterpret_cast<float4*>(
            reduce_buf + static_cast<long long>(rank) * rank_stride
            + static_cast<long long>(slot) * BLK);
        for (long long value = static_cast<long long>(bidx) * NumThreads + tid;
             value < V4; value += static_cast<long long>(NumSms) * NumThreads)
            base[value] = zero;
    }
}

}  // namespace moonep
