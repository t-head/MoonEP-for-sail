#pragma once

#include <hggc.h>

#include "../dispatch_strategy.hpp"
#include "../jit/launch_runtime.hpp"
#include "../jit/toolchain.hpp"
#include "../jit/utils.hpp"

namespace moonep {

inline constexpr int kGradReduceTileElems = 4096;
inline constexpr int kGradReduceThreads = 256;
inline constexpr int kGradReduceBulkThreads = 1024;
inline constexpr int kGradReduceBulkUnroll = 8;

class GradReduceRuntime final : public jit::LaunchRuntime<GradReduceRuntime> {
public:
    struct Args {
        int epn, H, Hp, R, meta_stride, num_sms, num_threads, stages, bulk_u,
            use_bulk;
        long long rank_stride;

        float* local_grad;
        float* reduce_buf;
        const int* experts;
        int* meta;
        int* bar;
        int rank, barrier_off;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return jit::format(
            "#include <moonep/impls/grad_reduce.cuh>\n"
            "\n"
            "using namespace moonep;\n"
            "\n"
            "static void __instantiate_kernel() {\n"
            "    auto ptr = reinterpret_cast<void*>(\n"
            "        &grad_reduce_impl<%d, %d, %d, %d, %d, %d, %d, %d, %d, %d>);\n"
            "}\n",
            args.epn, args.H, args.Hp, args.R, args.meta_stride,
            args.num_sms, args.num_threads, kGradReduceTileElems, args.stages,
            args.bulk_u);
    }

    static void launch_impl(const jit::KernelHandle& kernel,
                            const jit::LaunchConfigHandle& config, Args args) {
        if (jit::Toolchain::is_ppu)
            set_dispatch_strategy(reinterpret_cast<void*>(kernel));
        MOONEP_LAUNCH_CHECK(jit::launch_kernel(
            kernel, config,
            args.local_grad, args.reduce_buf, args.experts, args.meta, args.bar,
            args.rank_stride, args.rank, args.barrier_off, args.use_bulk));
    }
};

inline void launch_grad_reduce(void* local_grad, void* reduce_buf,
                               const void* experts, void* meta, void* bar,
                               int epn, int H, int Hp, int R,
                               long long rank_stride, int meta_stride,
                               int num_sms, int rank, int barrier_off,
                               bool bulk_aligned, const HGstream& stream) {
    MOONEP_HOST_ASSERT(H % 128 == 0 and Hp % 128 == 0);
    MOONEP_HOST_ASSERT((static_cast<long long>(H) * Hp) % kGradReduceTileElems == 0);
    MOONEP_HOST_ASSERT(kGradReduceTileElems % kGradReduceThreads == 0);
    MOONEP_HOST_ASSERT(rank_stride >= static_cast<long long>(epn) * H * Hp);
    MOONEP_HOST_ASSERT(num_sms > 0);

    const int stages = 1;
    const bool ppu_bulk = jit::Toolchain::is_ppu and bulk_aligned and
        (static_cast<long long>(H) * Hp * sizeof(float)) % 512 == 0;
    const int num_threads = ppu_bulk ? kGradReduceBulkThreads : kGradReduceThreads;
    const int bulk_u = ppu_bulk ? kGradReduceBulkUnroll : 1;
    const int smem = (2 * R * epn + 4 * epn + 3) * static_cast<int>(sizeof(int));
    MOONEP_HOST_ASSERT(smem <= jit::device_runtime->get_num_smem_bytes());

    const GradReduceRuntime::Args args = {
        .epn = epn, .H = H, .Hp = Hp, .R = R,
        .meta_stride = meta_stride, .num_sms = num_sms,
        .num_threads = num_threads, .stages = stages, .bulk_u = bulk_u,
        .use_bulk = ppu_bulk ? 1 : 0, .rank_stride = rank_stride,
        .local_grad = static_cast<float*>(local_grad),
        .reduce_buf = static_cast<float*>(reduce_buf),
        .experts = static_cast<const int*>(experts),
        .meta = static_cast<int*>(meta), .bar = static_cast<int*>(bar),
        .rank = rank, .barrier_off = barrier_off,
        .launch_args = jit::LaunchArgs(num_sms, num_threads, smem,
                                       /*cluster=*/1, /*cooperative=*/true,
                                       /*pdl=*/false),
    };
    const auto code = GradReduceRuntime::generate(args);
    const auto runtime = jit::compiler->build("grad_reduce", code);
    GradReduceRuntime::launch(runtime, args, stream);
}

}  // namespace moonep
