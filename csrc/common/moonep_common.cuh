#pragma once

// MoonEP shared device helpers (PPU C++ translation of moonep/_common.py).
//
// These are the low-level inline-PTX primitives every MoonEP kernel depends on:
//   - software cooperative grid barrier (grid_sync)
//   - self-resetting system-scope cross-rank barrier (cross_rank_barrier)
//   - all-participating-warp barrier (cross_warp_sync)
//   - cp.async G2S wrappers
//   - vectorized global store

#include <cstdint>
#include <hggc.h>
#include <hggc_bf16.h>

#if !defined(MOONEP_USE_SDK_2V3) && __has_include(<sail/cooperative_groups.h>)
#define MOONEP_USE_SDK_2V3
#endif

namespace moonep {

__device__ __forceinline__ float2 ppu_bfloat1622float2(__ppu_bfloat162 x) {
#if defined(MOONEP_USE_SDK_2V3)
    return __hg_bfloat1622float2(x);
#else
    return __bfloat1622float2(x);
#endif
}

__device__ __forceinline__ __ppu_bfloat162 ppu_float22bfloat162_rn(float2 x) {
#if defined(MOONEP_USE_SDK_2V3)
    return __hg_float22bfloat162_rn(x);
#else
    return __float22bfloat162_rn(x);
#endif
}

__device__ __forceinline__ float ppu_bfloat162float(__ppu_bfloat16 x) {
#if defined(MOONEP_USE_SDK_2V3)
    return __hg_bfloat162float(x);
#else
    return __bfloat162float(x);
#endif
}

__device__ __forceinline__ __ppu_bfloat16 ppu_float2bfloat16(float x) {
#if defined(MOONEP_USE_SDK_2V3)
    return __hg_float2bfloat16(x);
#else
    return __float2bfloat16(x);
#endif
}

// grid_sync sentinel: per-round whole-grid increments sum to 0x80000000; a
// flipped top bit means all arrived (matches DeepGEMM grid_sync / _common.py).
__device__ constexpr int GRID_SYNC_TAG = static_cast<int>(0x80000000u);
__device__ constexpr int WARP_SYNC_TAG = static_cast<int>(0x80000000u);
// spin-wait timeout, fail-fast on hang.
__device__ constexpr long long BARRIER_TIMEOUT_CYCLES = 100LL * 2000000000LL;

// ============================================================================
// Low-level inline-PTX helpers
// ============================================================================

__device__ __forceinline__ long long clock64_ptx() {
    long long v;
    asm volatile("ppu.mov.u64 %0, %%clock64;" : "=l"(v) :: "memory");
    return v;
}

__device__ __forceinline__ void device_trap() {
    __trap();
}

__device__ __forceinline__ int atom_add_release_gpu(int* ptr, int val) {
    int old;
    asm volatile("ppu.atom.release.gpu.global.add.s32 %0, [%1], %2;"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ int atom_add_relaxed_gpu_s32(int* ptr, int val) {
    int old;
    asm volatile("ppu.atom.relaxed.gpu.global.add.s32 %0, [%1], %2;"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ int atom_min_relaxed_gpu_s32(int* ptr, int val) {
    int old;
    asm volatile("ppu.atom.relaxed.gpu.global.min.s32 %0, [%1], %2;"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ unsigned atom_or_relaxed_gpu_b32(unsigned* ptr, unsigned val) {
    unsigned old;
    asm volatile("ppu.atom.relaxed.gpu.global.or.b32 %0, [%1], %2;"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ int ld_acquire_gpu_s32(const int* ptr) {
    int v;
    asm volatile("ppu.ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void red_add_release_sys(int* ptr, int val) {
    asm volatile("ppu.atom.release.sys.global.add.s32 _, [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ int ld_acquire_sys_s32(const int* ptr) {
    int v;
    asm volatile("ppu.ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ int popc_b32(unsigned v) { return __popc(v); }

// Count trailing zeros = bit-reverse then count leading zeros. Returns 32 for
// input 0; callers must guarantee non-zero input (matches _common.py ctz_b32).
__device__ __forceinline__ int ctz_b32(unsigned v) {
    unsigned r;
    asm("ppu.brev.b32 %0, %1; ppu.clz.b32 %0, %0;" : "=r"(r) : "r"(v));
    return static_cast<int>(r);
}

// One 128-bit signed store: st.global.v4.s32, NVLink transactions /4.
__device__ __forceinline__ void st_global_v4_s32(void* addr, int x, int y, int z, int w) {
    asm volatile("ppu.st.global.v4.s32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}

__device__ __forceinline__ unsigned smem_ptr_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// ============================================================================
// cp.async (Ampere+) inline-PTX wrappers
// ============================================================================
//
// Per-thread async global -> shared copies with group-based completion
// tracking. These are issued by every participating thread and `wait_group`
// only observes the calling thread's own groups, so a CTA-wide stage handoff
// still needs __syncthreads(). Available from SM80 on, which is MoonEP's floor.

// 16 B is the widest cp.async and the only size that allows `.cg` (bypass L1);
// the staged rows are read once, so there is nothing to keep in L1.
__device__ __forceinline__ void cp_async_cg_shared_global_16(void* dst_smem,
                                                             const void* src_gmem) {
    asm volatile("ppu.cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(smem_ptr_u32(dst_smem)), "l"(src_gmem) : "memory");
}

// ============================================================================
// PPU bulk copy (MOONEP_HAS_PPU_BULK)
// ============================================================================
//
// Warp-collective 512 B moves: every lane contributes one 16 B uint4, so a
// single call transfers 32 * 16 = 512 B and the pointer handed to it is
// warp-uniform (the base of the 512 B block), not per-lane. Global memory only
// -- these do not accept smem operands.
//
// The store side is split by destination: `remote` is the form that reaches a
// peer rank over the interconnect, `local` the one for this rank's own shard.
// Picking the wrong one is not a correctness question but a throughput one, so
// callers classify destinations once and then issue a branch-free stream (see
// dispatch.cuh). Mirrors DeepEP's bulk_load_cg / bulk_store_{remote,local}_cg.
#ifdef MOONEP_HAS_PPU_BULK

constexpr int MOONEP_BULK_BYTES = 512;

__device__ __forceinline__ void bulk_load(uint4& val, const void* src_gmem) {
    val = __ppu_global_ldcg_bulk_b32x4(src_gmem);
}

// Remote counterpart of bulk_load: pulls a peer rank's 512 B chunk over the
// interconnect. Measured latency is ~2.6 us, 32x a local bulk load, so a caller
// only reaches the link's bandwidth by keeping many of these in flight at once.
//
// The 128 ints of a chunk are dealt to lanes stride-32, not contiguously: lane L
// receives ints L, 32+L, 64+L, 96+L in val.{x,y,z,w}. Anything that reassembles
// a contiguous row from the result has to undo that interleave.
__device__ __forceinline__ void bulk_load_remote(uint4& val, const void* src_gmem) {
    val = __ppu_remote_load_bulk_volatile_b32x4(
        reinterpret_cast<const volatile void*>(src_gmem));
}

__device__ __forceinline__ void bulk_store_remote(void* dst_gmem, uint4& val) {
    __ppu_remote_store_bulk_volatile_b32x4(dst_gmem, val);
}

__device__ __forceinline__ void bulk_store_local(void* dst_gmem, uint4& val) {
    __ppu_global_store_bulk_volatile_b32x4(dst_gmem, val);
}

#endif  // MOONEP_HAS_PPU_BULK

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}

// N must be a compile-time constant (PTX requires an immediate): wait until at
// most N of this thread's committed groups are still pending.
template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("ppu.cp.async.wait_group %0;" :: "n"(N) : "memory");
}

// ============================================================================
// Warp collectives / named barrier
// ============================================================================

// Inclusive prefix sum across a warp (equivalent of the DSL
// `warp_inclusive_scan`).
__device__ __forceinline__ int warp_inclusive_scan(int v, int lane) {
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, v, offset);
        if (lane >= offset)
            v += y;
    }
    return v;
}

// Warp-wide signed reductions (PTX redux.sync, sm_80+). Equivalent of the DSL
// `cute.arch.warp_redux_sync(v, "max"/"min"/"add")`; the result is broadcast to
// every lane.
__device__ __forceinline__ int warp_redux_max_s32(int v) {
    int r;
    asm("ppu.redux.sync.max.s32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}

__device__ __forceinline__ int warp_redux_min_s32(int v) {
    int r;
    asm("ppu.redux.sync.min.s32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}

__device__ __forceinline__ int warp_redux_add_s32(int v) {
    int r;
    asm("ppu.redux.sync.add.s32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
    return r;
}

// __match_any_sync(0xffffffff, val) -> peer mask (DSL `match_any_b32`).
__device__ __forceinline__ unsigned match_any_b32(unsigned val) {
    unsigned r;
    asm volatile("ppu.match.any.sync.b32 %0, %1, %2;"
                 : "=r"(r) : "r"(val), "r"(0xffffffffu));
    return r;
}


// Hardware named barrier. ids 0..7 are reserved by __syncthreads / CUTLASS
// pipelines, so callers use id >= 8. `count` is the number of participating
// threads (must be a multiple of 32).
__device__ __forceinline__ void named_barrier_sync(int id, int count) {
    // HGCC's intrinsic permits system-fence scheduling across this barrier.
    asm volatile("ppu.bar.sync %0, %1;" :: "r"(id), "r"(count) : "memory");
}

__device__ __forceinline__ void fence_acq_rel_sys() {
    asm volatile("ppu.fence.acq_rel.sys;" ::: "memory");
}

// ============================================================================
// Software cooperative grid barrier (self-resetting; matches _common.py)
// ============================================================================
//
// bar_ptr[0] is the arrive counter: SM0 adds TAG-(nsm-1), every other SM adds
// 1, totaling exactly +0x80000000 per round, so the low 31 bits stay 0 and no
// reset is needed; a flipped top bit means all have arrived.
__device__ __forceinline__ void grid_sync(int* bar_ptr, int nsm, int tid) {
    __syncthreads();
    if (tid == 0) {
        const int pid = static_cast<int>(blockIdx.x);
        int inc = (pid == 0) ? (GRID_SYNC_TAG - (nsm - 1)) : 1;
        const int old = atom_add_release_gpu(bar_ptr, inc);
        bool done = false;
        while (not done) {
            const int cur = ld_acquire_gpu_s32(bar_ptr);
            done = ((cur ^ old) & GRID_SYNC_TAG) != 0;
        }
    }
    __syncthreads();
}

// ============================================================================
// Self-resetting system-scope cross-rank barrier (matches _common.py)
// ============================================================================
//
// grid_sync -> only block 0 sends the cross-rank +/-1 signal -> grid_sync.
// Each rank reuses 3 int32 slots at barrier_off: +0/+1 are the two phase
// signals sent by peers, +2 is the local phase/sign state. A single atomic
// with alternating phase/sign self-resets, so an all-zero initial state is
// already correct.
//
// meta_buf: int32 view of the merged meta buffer; meta_stride = meta_chunk_padded.
__device__ __forceinline__ void cross_rank_barrier(int* meta_buf, int meta_stride,
                                                    int barrier_off, int rank, int num_ranks,
                                                    int* bar_ptr, int nsm, int num_threads, int tid) {
    grid_sync(bar_ptr, nsm, tid);
    if (blockIdx.x == 0) {
        const int status = meta_buf[rank * meta_stride + barrier_off + 2] & 3;
        const int phase = status & 1;
        const int sign = status >> 1;
        if (tid < num_ranks) {
            int* peer = meta_buf + (tid * meta_stride + barrier_off + phase);
            const int delta = (sign != 0) ? -1 : 1;
            red_add_release_sys(peer, delta);
        }
        __syncthreads();
        if (tid == 0) {
            // Device scope is sufficient and is what the reference implementation
            // used: this slot lives in the rank's own chunk and is only ever
            // written by this thread and read by this rank. A system-scope atomic
            // here would widen the coherence domain for no reason.
            atom_add_relaxed_gpu_s32(meta_buf + (rank * meta_stride + barrier_off + 2), 1);
            const int target = (sign != 0) ? 0 : num_ranks;
            int* own = meta_buf + (rank * meta_stride + barrier_off + phase);
            bool done = false;
            const long long start = clock64_ptx();
            while (not done) {
                const int cur = ld_acquire_sys_s32(own);
                done = (cur == target);
                if ((clock64_ptx() - start) >= BARRIER_TIMEOUT_CYCLES) {
                    printf("MoonEP cross_rank_barrier timeout (100s): rank=%d off=%d phase=%d "
                           "sign=%d signal=%d target=%d\n",
                           rank, barrier_off, phase, sign, cur, target);
                    device_trap();
                }
            }
        }
    }
    grid_sync(bar_ptr, nsm, tid);
}

// ============================================================================
// All-participating-warp barrier (matches _common.py cross_warp_sync)
// ============================================================================
//
// lane 0 of each participating warp arrives once and spin-waits until all have
// arrived. `leader` must be non-zero on exactly one participating warp (it
// contributes the large self-resetting increment).
__device__ __forceinline__ void cross_warp_sync(int* bar_ptr, int nparticipants, int leader) {
    __syncwarp();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int inc = (leader != 0) ? (WARP_SYNC_TAG - (nparticipants - 1)) : 1;
    if (lane == 0) {
        const int old = atom_add_release_gpu(bar_ptr, inc);
        bool done = false;
        const long long start = clock64_ptx();
        while (not done) {
            const int cur = ld_acquire_gpu_s32(bar_ptr);
            done = ((cur ^ old) & WARP_SYNC_TAG) != 0;
            if ((clock64_ptx() - start) >= BARRIER_TIMEOUT_CYCLES) {
                printf("MoonEP builder barrier timeout, trapping\n");
                device_trap();
            }
        }
    }
    __syncwarp();
}

}  // namespace moonep
