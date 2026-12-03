#pragma once

// MoonEP planning host launcher (C++ port of the host side of
// moonep/planning.py). Single cooperative grid launch, 512 threads per CTA.

#include <hggc.h>

#include "../jit/launch_runtime.hpp"
#include "../jit/utils.hpp"

namespace moonep {

inline constexpr int kPlanningThreads = 512;   // MOONEP_BLOCK_DIM_P2

class PlanningRuntime final : public jit::LaunchRuntime<PlanningRuntime> {
public:
    struct Args {
        int R, E, S, K, NvS_cap, NvS, num_vblocks, meta_stride;
        int tpe_off, plan_off, barrier_off, topk0_off, order_off, order0_off;
        int token_padding, num_sms;

        const int* tpe;
        const int* topk;
        int* meta;
        int* dst;
        int* cu_seqlens;
        int* experts_to_copy;
        int* zfr;
        int* remote_stats;
        int* alloc;
        int* group_tokens;
        int* z;
        int* local_hist;
        int* bar;
        int rank;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return jit::format(
            "#include <moonep/impls/planning.cuh>\n"
            "\n"
            "using namespace moonep;\n"
            "\n"
            "static void __instantiate_kernel() {\n"
            "    auto ptr = reinterpret_cast<void*>(\n"
            "        &planning_impl<%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d>);\n"
            "}\n",
            args.R, args.E, args.S, args.K, args.NvS_cap, args.NvS,
            args.num_vblocks, args.meta_stride, args.tpe_off, args.plan_off,
            args.barrier_off, args.topk0_off, args.order_off, args.order0_off,
            args.token_padding, args.num_sms);
    }

    static void launch_impl(const jit::KernelHandle& kernel,
                            const jit::LaunchConfigHandle& config, Args args) {
        MOONEP_LAUNCH_CHECK(jit::launch_kernel(
            kernel, config,
            args.tpe, args.topk, args.meta, args.dst, args.cu_seqlens,
            args.experts_to_copy, args.zfr, args.remote_stats, args.alloc,
            args.group_tokens, args.z, args.local_hist, args.bar, args.rank));
    }
};

// Shared-memory footprint, mirroring the kernel's smem layout exactly.
inline int planning_smem_bytes(int R, int E, int num_sms) {
    const int epn = E / R;
    const int num_warps = kPlanningThreads / 32;
    const int s1_tile = 32;
    int s1_cols = ((E + num_sms - 1) / num_sms + s1_tile - 1) / s1_tile * s1_tile;
    if (s1_cols > kPlanningThreads)
        s1_cols = kPlanningThreads;
    const int a = R * s1_cols;
    const int b = E + epn + R;
    const int c = (E + 1) * (num_warps + 1);
    int scratch = a > b ? a : b;
    if (c > scratch)
        scratch = c;
    // scratch + s_hist[E] + s_bp[E] + s_col[E] + s_chosen[epn]
    // + s_wmax[num_warps]
    const int total_ints = scratch + 3 * E + epn + num_warps;
    return total_ints * static_cast<int>(sizeof(int));
}

inline void launch_planning(const void* tpe, const void* topk, void* meta,
                            void* dst, void* cu_seqlens, void* experts_to_copy,
                            void* zfr, void* remote_stats, void* alloc,
                            void* group_tokens, void* z, void* local_hist, void* bar,
                            int R, int E, int S, int K, int NvS_cap, int NvS,
                            int num_vblocks, int meta_stride,
                            int tpe_off, int plan_off, int barrier_off,
                            int topk0_off, int order_off, int order0_off,
                            int token_padding, int num_sms, int rank,
                            const HGstream& stream) {
    MOONEP_HOST_ASSERT(E % R == 0);
    MOONEP_HOST_ASSERT(num_sms > 0);
    MOONEP_HOST_ASSERT(R <= 128);   // dst duplicate canonicalization bitset

    const int smem = planning_smem_bytes(R, E, num_sms);
    // The scratch layout must fit the device's opt-in shared-memory budget.
    MOONEP_HOST_ASSERT(smem <= jit::device_runtime->get_num_smem_bytes());

    const PlanningRuntime::Args args = {
        .R = R, .E = E, .S = S, .K = K, .NvS_cap = NvS_cap, .NvS = NvS,
        .num_vblocks = num_vblocks, .meta_stride = meta_stride,
        .tpe_off = tpe_off, .plan_off = plan_off, .barrier_off = barrier_off,
        .topk0_off = topk0_off, .order_off = order_off, .order0_off = order0_off,
        .token_padding = token_padding, .num_sms = num_sms,
        .tpe = static_cast<const int*>(tpe),
        .topk = static_cast<const int*>(topk),
        .meta = static_cast<int*>(meta),
        .dst = static_cast<int*>(dst),
        .cu_seqlens = static_cast<int*>(cu_seqlens),
        .experts_to_copy = static_cast<int*>(experts_to_copy),
        .zfr = static_cast<int*>(zfr),
        .remote_stats = static_cast<int*>(remote_stats),
        .alloc = static_cast<int*>(alloc),
        .group_tokens = static_cast<int*>(group_tokens),
        .z = static_cast<int*>(z),
        .local_hist = static_cast<int*>(local_hist),
        .bar = static_cast<int*>(bar),
        .rank = rank,
        // cooperative: grid_sync / cross_rank_barrier need all CTAs resident.
        .launch_args = jit::LaunchArgs(num_sms, kPlanningThreads, smem, /*cluster=*/1,
                                       /*cooperative=*/true, /*pdl=*/false),
    };
    const auto code = PlanningRuntime::generate(args);
    const auto runtime = jit::compiler->build("planning", code);
    PlanningRuntime::launch(runtime, args, stream);
}

}  // namespace moonep
