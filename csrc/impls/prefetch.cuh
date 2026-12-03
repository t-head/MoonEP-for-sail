#pragma once

#include <moonep/common/moonep_common.cuh>

#ifdef MOONEP_HAS_LTOKI_DEVICE
#include <lt_oki.h>
#include <lt_oki_device.cuh>
#endif

namespace moonep {

template <int Tensor, int EPN, int NumSms, int NumThreads,
          int BulkMask, int BulkU>
__device__ __forceinline__ void prefetch_tensor(
        const char* source, char* pool,
        long long nbytes, long long rank_stride,
        int local_expert, int begin, int end,
        const int* slots, int rank) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bidx = static_cast<int>(blockIdx.x);
    const char* src = source + static_cast<long long>(local_expert) * nbytes;
#ifdef MOONEP_HAS_PPU_BULK
    if constexpr ((BulkMask & (1 << Tensor)) != 0) {
        constexpr int NWARPS = NumThreads / 32;
        constexpr int CHUNK_BYTES = MOONEP_BULK_BYTES;
        const int warp = tid >> 5;
        const long long global_warp =
            static_cast<long long>(bidx) * NWARPS + warp;
        const long long grid_warps =
            static_cast<long long>(NumSms) * NWARPS;
        const long long chunks = nbytes / CHUNK_BYTES;

        // Slot-outer / chunk-inner: each slot's writes form a contiguous
        // chunk stream, maximising bulk-store pipeline utilisation and link
        // throughput.  Every 512 B chunk is loaded once and stored once
        // (1 read + 1 write per chunk per slot).
        for (int s = begin; s < end; ++s) {
            const int rb = slots[s];
            const int dst_rank = rb / EPN;
            const int slot = rb - dst_rank * EPN;
            char* dst = pool
                + static_cast<long long>(dst_rank) * rank_stride
                + static_cast<long long>(slot) * nbytes;
            if (dst_rank == rank) {
                for (long long c0 = global_warp * BulkU;
                     c0 < chunks; c0 += grid_warps * BulkU) {
                    #pragma unroll
                    for (int u = 0; u < BulkU; ++u) {
                        if (c0 + u >= chunks)
                            break;
                        uint4 v;
                        bulk_load(v, src + (c0 + u) * CHUNK_BYTES);
                        bulk_store_local(
                            dst + (c0 + u) * CHUNK_BYTES, v);
                    }
                }
            } else {
                for (long long c0 = global_warp * BulkU;
                     c0 < chunks; c0 += grid_warps * BulkU) {
                    #pragma unroll
                    for (int u = 0; u < BulkU; ++u) {
                        if (c0 + u >= chunks)
                            break;
                        uint4 v;
                        bulk_load(v, src + (c0 + u) * CHUNK_BYTES);
                        bulk_store_remote(
                            dst + (c0 + u) * CHUNK_BYTES, v);
                    }
                }
            }
        }
        return;
    }
#endif
    const long long global_thread =
        static_cast<long long>(bidx) * NumThreads + tid;
    const long long grid_threads =
        static_cast<long long>(NumSms) * NumThreads;
    // Non-bulk fallback: slot-outer / offset-inner.
    for (int s = begin; s < end; ++s) {
        const int rb = slots[s];
        const int dst_rank = rb / EPN;
        const int slot = rb - dst_rank * EPN;
        char* dst = pool
            + static_cast<long long>(dst_rank) * rank_stride
            + static_cast<long long>(slot) * nbytes;
        for (long long off = global_thread * 16;
             off < nbytes; off += grid_threads * 16) {
            const int4 value = *reinterpret_cast<const int4*>(src + off);
            *reinterpret_cast<int4*>(dst + off) = value;
        }
    }
}

#ifdef MOONEP_HAS_LTOKI_DEVICE
inline constexpr uint64_t kLtOkiMaxDmaBytes = (1ull << 30) - 256;

template <int EPN, int NumThreads>
__device__ __forceinline__ void prefetch_tensor_local(
        const char* source, char* pool,
        long long nbytes, long long rank_stride,
        int n_active, const int* active_experts,
        const int* offsets, const int* slots, int rank) {
    const long long thread = static_cast<long long>(threadIdx.x);
    for (int active_idx = 0; active_idx < n_active; ++active_idx) {
        const int local_expert = active_experts[active_idx];
        const char* src = source + static_cast<long long>(local_expert) * nbytes;
        for (int s = offsets[local_expert]; s < offsets[local_expert + 1]; ++s) {
            const int rb = slots[s];
            const int dst_rank = rb / EPN;
            if (dst_rank != rank)
                continue;
            const int slot = rb - dst_rank * EPN;
            char* dst = pool
                + static_cast<long long>(dst_rank) * rank_stride
                + static_cast<long long>(slot) * nbytes;
            for (long long off = thread * 16;
                 off < nbytes; off += static_cast<long long>(NumThreads) * 16) {
                const int4 value = *reinterpret_cast<const int4*>(src + off);
                *reinterpret_cast<int4*>(dst + off) = value;
            }
        }
    }
}

// Upper bound on the copy WQEs one remote copy of an nbytes tensor puts on a
// queue: a die slice is never larger than the whole tensor.
__device__ __forceinline__ uint32_t ltoki_max_segments(long long nbytes) {
    return static_cast<uint32_t>(
        (static_cast<uint64_t>(nbytes) + kLtOkiMaxDmaBytes - 1) / kLtOkiMaxDmaBytes);
}

template <int EPN>
__device__ __forceinline__ uint32_t prefetch_tensor_ltoki_remote(
        ltOkiQP_t qp, const char* source, char* pool,
        long long nbytes, long long rank_stride,
        int n_active, const int* active_experts,
        const int* offsets, const int* slots, int rank,
        int group, int die, int num_groups, int die_num) {
    uint32_t written = 0;
    int remote_index = 0;
    for (int active_idx = 0; active_idx < n_active; ++active_idx) {
        const int local_expert = active_experts[active_idx];
        const char* src = source + static_cast<long long>(local_expert) * nbytes;
        for (int s = offsets[local_expert]; s < offsets[local_expert + 1]; ++s) {
            const int rb = slots[s];
            const int dst_rank = rb / EPN;
            if (dst_rank == rank)
                continue;
            const int op_group = remote_index % num_groups;
            ++remote_index;
            if (op_group != group)
                continue;

            const int slot = rb - dst_rank * EPN;
            char* dst = pool
                + static_cast<long long>(dst_rank) * rank_stride
                + static_cast<long long>(slot) * nbytes;
            const uint64_t total = static_cast<uint64_t>(nbytes);
            const uint64_t regular_slice = total / die_num;
            const uint64_t slice_off = static_cast<uint64_t>(die) * regular_slice;
            uint64_t remaining =
                die + 1 == die_num ? total - slice_off : regular_slice;
            uint64_t copied = 0;
            while (remaining > 0) {
                const uint64_t chunk =
                    remaining < kLtOkiMaxDmaBytes ? remaining : kLtOkiMaxDmaBytes;
                ltOkiQPWriteIcnDmaCopyWqe(
                    qp,
                    reinterpret_cast<uint64_t>(src) + slice_off + copied,
                    reinterpret_cast<uint64_t>(dst) + slice_off + copied,
                    chunk, /*Local2Remote=*/true);
                ++written;
                copied += chunk;
                remaining -= chunk;
            }
        }
    }
    return written;
}
#endif

template <int R, int EPN, int MetaStride, int NumSms, int NumThreads,
          int NumTensors, int BulkMask, int BulkU, bool UseLtOki>
__global__ void prefetch_impl(
        const char* src0, const char* src1, const char* src2,
        const char* src3, const char* src4, const char* src5,
        char* dst0, char* dst1, char* dst2,
        char* dst3, char* dst4, char* dst5,
        const int* experts, int* meta, int* bar,
        long long bytes0, long long bytes1, long long bytes2,
        long long bytes3, long long bytes4, long long bytes5,
        long long stride0, long long stride1, long long stride2,
        long long stride3, long long stride4, long long stride5,
        int rank, int barrier_off,
        void* oki_qps_raw, uint64_t* oki_step_counter,
        int oki_num_qps, int oki_rings_per_die) {
    static_assert(NumTensors >= 1 and NumTensors <= 6);
    const int tid = static_cast<int>(threadIdx.x);
    const int rank_base = rank * EPN;

    extern __shared__ int tables[];
    int* sexp = tables;
    int* offsets = sexp + R * EPN;
    int* slots = offsets + EPN + 1;
    int* cursors = slots + R * EPN;
    for (int i = tid; i < R * EPN; i += NumThreads)
        sexp[i] = experts[i];
    for (int i = tid; i <= EPN; i += NumThreads)
        offsets[i] = 0;
    __syncthreads();
    for (int rb = tid; rb < R * EPN; rb += NumThreads) {
        const int local_expert = sexp[rb] - rank_base;
        if (local_expert >= 0 and local_expert < EPN)
            atomicAdd(&offsets[local_expert + 1], 1);
    }
    __syncthreads();
    // Warp-parallel prefix sum over expert fan-out counts. Each lane owns a
    // contiguous EPN slice, scans it locally, then the warp scan supplies the
    // exclusive base of that slice. This preserves exactly:
    //   cursors[e]   = sum(count[0:e])
    //   offsets[e+1] = sum(count[0:e+1])
    if (tid < 32) {
        const int lane = tid;
        constexpr int IPT = (EPN + 31) / 32;
        int thread_sum = 0;
        for (int i = 0; i < IPT; ++i) {
            const int local_expert = lane * IPT + i;
            if (local_expert < EPN)
                thread_sum += offsets[local_expert + 1];
        }
        const int inclusive = warp_inclusive_scan(thread_sum, lane);
        int running = inclusive - thread_sum;
        for (int i = 0; i < IPT; ++i) {
            const int local_expert = lane * IPT + i;
            if (local_expert < EPN) {
                const int count = offsets[local_expert + 1];
                cursors[local_expert] = running;
                running += count;
                offsets[local_expert + 1] = running;
            }
        }
    }
    __syncthreads();

    // Stable warp-parallel bucket scatter. Warp 0 processes 32 rb entries per
    // round, groups equal local_expert values with match_any, and reserves one
    // contiguous range per group. Rounds are ordered and lower lanes write lower
    // positions, so each expert's slots preserve the original ascending-rb order.
    if (tid < 32) {
        const int lane = tid;
        const unsigned lanes_lt = (1u << lane) - 1u;
        for (int rb0 = 0; rb0 < R * EPN; rb0 += 32) {
            const int rb = rb0 + lane;
            const int local_expert =
                (rb < R * EPN) ? (sexp[rb] - rank_base) : EPN;
            const bool valid = local_expert >= 0 and local_expert < EPN;
            const unsigned peers = match_any_b32(
                static_cast<unsigned>(valid ? local_expert : EPN));
            if (valid) {
                const int leader = __ffs(static_cast<int>(peers)) - 1;
                int base = 0;
                if (lane == leader) {
                    base = cursors[local_expert];
                    cursors[local_expert] = base + __popc(peers);
                }
                base = __shfl_sync(peers, base, leader);
                slots[base + __popc(peers & lanes_lt)] = rb;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Stable warp-parallel active-expert compaction. Chunks and lanes both
    // advance in expert-id order, so cursors[0:n_active] remains sorted exactly
    // like the former tid0 serial loop.
    if (tid < 32) {
        const int lane = tid;
        const unsigned lanes_lt = (1u << lane) - 1u;
        int n_active = 0;
        for (int e0 = 0; e0 < EPN; e0 += 32) {
            const int local_expert = e0 + lane;
            const bool active =
                local_expert < EPN and
                offsets[local_expert] < offsets[local_expert + 1];
            const unsigned active_mask = __ballot_sync(0xffffffffu, active);
            if (active)
                cursors[n_active + __popc(active_mask & lanes_lt)] = local_expert;
            n_active += __popc(active_mask);
        }
        if (lane == 0)
            sexp[0] = n_active;
    }
    __syncthreads();

    const int n_active = sexp[0];
    if constexpr (UseLtOki) {
#ifdef MOONEP_HAS_LTOKI_DEVICE
        static_assert(NumSms == 1);
        auto* step_shared = reinterpret_cast<uint64_t*>(cursors + EPN + 1);
        if (tid == 0) {
            *step_shared = atomicAdd(
                reinterpret_cast<unsigned long long*>(oki_step_counter), 1ull) + 1;
        }
        __syncthreads();
        const uint64_t oki_step = *step_shared;
#ifdef MOONEP_LTOKI_DEBUG
        if (rank == 0 and tid == 0)
            printf("MoonEP ltOki kernel: enter qps=%p step=%llu num_qps=%d rings=%d\n",
                   oki_qps_raw, static_cast<unsigned long long>(oki_step),
                   oki_num_qps, oki_rings_per_die);
#endif
        prefetch_tensor_local<EPN, NumThreads>(
            src0, dst0, bytes0, stride0,
            n_active, cursors, offsets, slots, rank);
        if constexpr (NumTensors >= 2)
            prefetch_tensor_local<EPN, NumThreads>(
                src1, dst1, bytes1, stride1,
                n_active, cursors, offsets, slots, rank);
        if constexpr (NumTensors >= 3)
            prefetch_tensor_local<EPN, NumThreads>(
                src2, dst2, bytes2, stride2,
                n_active, cursors, offsets, slots, rank);
        if constexpr (NumTensors >= 4)
            prefetch_tensor_local<EPN, NumThreads>(
                src3, dst3, bytes3, stride3,
                n_active, cursors, offsets, slots, rank);
        if constexpr (NumTensors >= 5)
            prefetch_tensor_local<EPN, NumThreads>(
                src4, dst4, bytes4, stride4,
                n_active, cursors, offsets, slots, rank);
        if constexpr (NumTensors >= 6)
            prefetch_tensor_local<EPN, NumThreads>(
                src5, dst5, bytes5, stride5,
                n_active, cursors, offsets, slots, rank);
        __syncthreads();

        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int die_num = oki_num_qps / oki_rings_per_die;
        if (warp < oki_num_qps) {
            const int group = warp / die_num;
            const int die = warp - group * die_num;
            const int qp_idx = die * oki_rings_per_die + group;
            auto* qps = static_cast<ltOkiQP_t*>(oki_qps_raw);
            const ltOkiQP_t qp = qps[qp_idx];
            volatile uint64_t* cq = ltOkiQPGetCQ(qp);
#ifdef MOONEP_LTOKI_DEBUG
            if (rank == 0 and warp == 0 and lane == 0)
                printf("MoonEP ltOki kernel: qp=%p cq=%p\n", qp, cq);
#endif
            // Reserve an upper bound and post only the WQEs actually written.
            // The k-th remote copy of each tensor rides ring k % rings, so a
            // ring gets at most ceil(fanout / rings) copies per tensor. fanout
            // also counts local slots, so a ring may write no copy; it still
            // posts the tail fence it polls on.
            const int fanout = offsets[EPN];
            const bool active = lane == 0 and fanout > group;
            if (active) {
                uint32_t segments = ltoki_max_segments(bytes0);
                if constexpr (NumTensors >= 2)
                    segments += ltoki_max_segments(bytes1);
                if constexpr (NumTensors >= 3)
                    segments += ltoki_max_segments(bytes2);
                if constexpr (NumTensors >= 4)
                    segments += ltoki_max_segments(bytes3);
                if constexpr (NumTensors >= 5)
                    segments += ltoki_max_segments(bytes4);
                if constexpr (NumTensors >= 6)
                    segments += ltoki_max_segments(bytes5);
                const uint32_t max_copies = static_cast<uint32_t>(
                    (fanout + oki_rings_per_die - 1) / oki_rings_per_die);
                // Copies, at most one ICN fence and the tail CQ fence.
                const uint32_t max_wqes = max_copies * segments + 2;
                if (max_wqes > LT_OKI_QP_DEPTH)
                    device_trap();
                uint32_t skip = 0;
                uint32_t reserve_count = max_wqes;
                const uint32_t wqe_base =
                    ltOkiReserveWqeSlots(qp, reserve_count, skip);
#ifdef MOONEP_LTOKI_DEBUG
                if (rank == 0 and warp == 0)
                    printf("MoonEP ltOki kernel: reserved base=%u count=%u\n",
                           wqe_base, reserve_count);
#endif
                uint32_t written = 0;
                written += prefetch_tensor_ltoki_remote<EPN>(
                    qp, src0, dst0, bytes0, stride0,
                    n_active, cursors, offsets, slots, rank,
                    group, die, oki_rings_per_die, die_num);
                if constexpr (NumTensors >= 2)
                    written += prefetch_tensor_ltoki_remote<EPN>(
                        qp, src1, dst1, bytes1, stride1,
                        n_active, cursors, offsets, slots, rank,
                        group, die, oki_rings_per_die, die_num);
                if constexpr (NumTensors >= 3)
                    written += prefetch_tensor_ltoki_remote<EPN>(
                        qp, src2, dst2, bytes2, stride2,
                        n_active, cursors, offsets, slots, rank,
                        group, die, oki_rings_per_die, die_num);
                if constexpr (NumTensors >= 4)
                    written += prefetch_tensor_ltoki_remote<EPN>(
                        qp, src3, dst3, bytes3, stride3,
                        n_active, cursors, offsets, slots, rank,
                        group, die, oki_rings_per_die, die_num);
                if constexpr (NumTensors >= 5)
                    written += prefetch_tensor_ltoki_remote<EPN>(
                        qp, src4, dst4, bytes4, stride4,
                        n_active, cursors, offsets, slots, rank,
                        group, die, oki_rings_per_die, die_num);
                if constexpr (NumTensors >= 6)
                    written += prefetch_tensor_ltoki_remote<EPN>(
                        qp, src5, dst5, bytes5, stride5,
                        n_active, cursors, offsets, slots, rank,
                        group, die, oki_rings_per_die, die_num);
                if (written + 2 > max_wqes)
                    device_trap();
                uint32_t posted = written;
                if (written > 0) {
                    // The ICN fence retires only after every earlier remote
                    // write on this queue has landed, so the CQ fence behind
                    // it also covers remote visibility. It writes a peer's
                    // meta-chunk tail, one uint64 per queue that nobody reads;
                    // aiming it at this rank's own memory hung the queue on
                    // hardware.
                    const int peer = (rank + 1 + qp_idx % (R - 1)) % R;
                    uint64_t* fence_slot = reinterpret_cast<uint64_t*>(
                        meta + static_cast<long long>(peer + 1) * MetaStride)
                        - LT_OKI_MAX_QUEUE_NUM + qp_idx;
                    ltOkiQPWriteIcnFenceWqe(
                        qp, reinterpret_cast<uint64_t>(fence_slot), oki_step,
                        /*relax=*/false);
                    ++posted;
                }
                ltOkiQPWriteFenceWqe(
                    qp, reinterpret_cast<uint64_t>(cq), oki_step,
                    /*dieIdx=*/die, /*fence64=*/true);
                ltOkiPostSend(qp, wqe_base, posted + 1);
                ltOkiRingDB(qp);
#ifdef MOONEP_LTOKI_DEBUG
                if (rank == 0 and warp == 0)
                    printf("MoonEP ltOki kernel: posted written=%u\n", posted + 1);
#endif
            }
            __syncwarp();
            if (active)
                ltOkiPollCQ(const_cast<uint64_t*>(cq), oki_step);
#ifdef MOONEP_LTOKI_DEBUG
            if (rank == 0 and warp == 0 and lane == 0)
                printf("MoonEP ltOki kernel: poll done\n");
#endif
            __syncwarp();
        }
        __syncthreads();
#else
        static_assert(not UseLtOki,
                      "ltOki prefetch requires MOONEP_HAS_LTOKI_DEVICE");
#endif
    } else {
        for (int active_idx = 0; active_idx < n_active; ++active_idx) {
            const int local_expert = cursors[active_idx];
            const int begin = offsets[local_expert];
            const int end = offsets[local_expert + 1];
            prefetch_tensor<0, EPN, NumSms, NumThreads, BulkMask, BulkU>(
                src0, dst0, bytes0, stride0,
                local_expert, begin, end, slots, rank);
            if constexpr (NumTensors >= 2)
                prefetch_tensor<1, EPN, NumSms, NumThreads, BulkMask, BulkU>(
                    src1, dst1, bytes1, stride1,
                    local_expert, begin, end, slots, rank);
            if constexpr (NumTensors >= 3)
                prefetch_tensor<2, EPN, NumSms, NumThreads, BulkMask, BulkU>(
                    src2, dst2, bytes2, stride2,
                    local_expert, begin, end, slots, rank);
            if constexpr (NumTensors >= 4)
                prefetch_tensor<3, EPN, NumSms, NumThreads, BulkMask, BulkU>(
                    src3, dst3, bytes3, stride3,
                    local_expert, begin, end, slots, rank);
            if constexpr (NumTensors >= 5)
                prefetch_tensor<4, EPN, NumSms, NumThreads, BulkMask, BulkU>(
                    src4, dst4, bytes4, stride4,
                    local_expert, begin, end, slots, rank);
            if constexpr (NumTensors >= 6)
                prefetch_tensor<5, EPN, NumSms, NumThreads, BulkMask, BulkU>(
                    src5, dst5, bytes5, stride5,
                    local_expert, begin, end, slots, rank);
        }
    }

    fence_acq_rel_sys();
    cross_rank_barrier(meta, MetaStride, barrier_off, rank, R,
                       bar, NumSms, NumThreads, tid);
}

}  // namespace moonep
