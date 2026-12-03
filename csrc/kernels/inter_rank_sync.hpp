#pragma once

// MoonEP inter-rank sync host launcher (C++ port of the host side of
// moonep/inter_rank_sync.py). Follows the DeepEP LaunchRuntime pattern:
//   generate_impl -> emit the .cu that instantiates the templated kernel
//   launch_impl    -> bind runtime kernel params
//   launch_xxx()   -> compute launch config, JIT-build, launch

#include <hggc.h>

#include "../jit/launch_runtime.hpp"
#include "../jit/utils.hpp"

namespace moonep {

class InterRankSyncRuntime final : public jit::LaunchRuntime<InterRankSyncRuntime> {
public:
    struct Args {
        int R;
        int meta_stride;
        int num_threads;

        int* meta_ptr;
        int* bar_ptr;
        int rank;
        int barrier_off;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return jit::format(
            "#include <moonep/impls/inter_rank_sync.cuh>\n"
            "\n"
            "using namespace moonep;\n"
            "\n"
            "static void __instantiate_kernel() {\n"
            "    auto ptr = reinterpret_cast<void*>(&inter_rank_sync_impl<%d, %d, %d>);\n"
            "}\n",
            args.R, args.meta_stride, args.num_threads);
    }

    static void launch_impl(const jit::KernelHandle& kernel,
                            const jit::LaunchConfigHandle& config, Args args) {
        MOONEP_LAUNCH_CHECK(jit::launch_kernel(
            kernel, config, args.meta_ptr, args.bar_ptr, args.rank, args.barrier_off));
    }
};

inline int inter_rank_sync_num_threads(int R) {
    MOONEP_HOST_ASSERT(R > 0 and R <= 1024);
    const int warps = (R + 31) / 32;
    return warps < 1 ? 32 : warps * 32;
}

inline void launch_inter_rank_sync(int* meta_ptr, int* bar_ptr,
                                   int R, int meta_stride, int rank, int barrier_off,
                                   const HGstream& stream) {
    const int num_threads = inter_rank_sync_num_threads(R);
    const InterRankSyncRuntime::Args args = {
        .R = R,
        .meta_stride = meta_stride,
        .num_threads = num_threads,
        .meta_ptr = meta_ptr,
        .bar_ptr = bar_ptr,
        .rank = rank,
        .barrier_off = barrier_off,
        // single CTA, cooperative (software grid barrier), no smem, no PDL
        .launch_args = jit::LaunchArgs(/*grid_dim_x=*/1, num_threads, /*smem=*/0,
                                       /*cluster=*/1, /*cooperative=*/true, /*pdl=*/false),
    };
    const auto code = InterRankSyncRuntime::generate(args);
    const auto runtime = jit::compiler->build("inter_rank_sync", code);
    InterRankSyncRuntime::launch(runtime, args, stream);
}

}  // namespace moonep
