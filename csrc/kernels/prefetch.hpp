#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <hggc.h>

#include "../dispatch_strategy.hpp"
#include "../prefetch_ltoki.hpp"
#include "../jit/launch_runtime.hpp"
#include "../jit/toolchain.hpp"
#include "../jit/utils.hpp"

namespace moonep {

inline constexpr int kPrefetchThreads = 256;
inline constexpr int kPrefetchPpuThreads = 1024;
inline constexpr int kPrefetchBulkUnroll = 2;

class PrefetchRuntime final : public jit::LaunchRuntime<PrefetchRuntime> {
public:
    struct Args {
        int R, epn, meta_stride, num_sms, num_threads, num_tensors, bulk_mask,
            bulk_u, rank, barrier_off, oki_num_qps, oki_rings_per_die;
        bool use_ltoki;
        void* oki_qps;
        uint64_t* oki_step_counter;
        std::array<const char*, 6> src;
        std::array<char*, 6> dst;
        std::array<long long, 6> expert_bytes;
        std::array<long long, 6> rank_stride_bytes;
        const int* experts;
        int* meta;
        int* bar;
        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return jit::format(
            "#include <moonep/impls/prefetch.cuh>\n"
            "using namespace moonep;\n"
            "static void __instantiate_kernel() {\n"
            "  auto ptr = reinterpret_cast<void*>(\n"
            "    &prefetch_impl<%d, %d, %d, %d, %d, %d, %d, %d, %d>);\n"
            "}\n",
            args.R, args.epn, args.meta_stride, args.num_sms, args.num_threads,
            args.num_tensors, args.bulk_mask, args.bulk_u,
            static_cast<int>(args.use_ltoki));
    }

    static void launch_impl(const jit::KernelHandle& kernel,
                            const jit::LaunchConfigHandle& config, Args args) {
        if (jit::Toolchain::is_ppu)
            set_dispatch_strategy(reinterpret_cast<void*>(kernel));
        MOONEP_LAUNCH_CHECK(jit::launch_kernel(
            kernel, config,
            args.src[0], args.src[1], args.src[2], args.src[3], args.src[4], args.src[5],
            args.dst[0], args.dst[1], args.dst[2], args.dst[3], args.dst[4], args.dst[5],
            args.experts, args.meta, args.bar,
            args.expert_bytes[0], args.expert_bytes[1], args.expert_bytes[2],
            args.expert_bytes[3], args.expert_bytes[4], args.expert_bytes[5],
            args.rank_stride_bytes[0], args.rank_stride_bytes[1],
            args.rank_stride_bytes[2], args.rank_stride_bytes[3],
            args.rank_stride_bytes[4], args.rank_stride_bytes[5],
            args.rank, args.barrier_off, args.oki_qps, args.oki_step_counter,
            args.oki_num_qps, args.oki_rings_per_die));
    }
};

inline void launch_prefetch(
        const std::array<const void*, 6>& src,
        const std::array<void*, 6>& dst,
        const std::array<long long, 6>& expert_bytes,
        const std::array<long long, 6>& rank_stride_bytes,
        const int* experts, int* meta, int* bar,
        int epn, int R, int meta_stride, int num_sms,
        int num_tensors, int rank, int barrier_off,
        const HGstream& stream) {
    MOONEP_HOST_ASSERT(num_tensors >= 1 and num_tensors <= 6);
    MOONEP_HOST_ASSERT(num_sms > 0);
    const auto [arch_major, arch_minor] = jit::device_runtime->get_arch_pair();
    const int default_ltoki =
        jit::Toolchain::is_ppu and arch_major == 8 and arch_minor == 9 and
        PrefetchLtOkiRuntime::available();
    const bool use_ltoki =
        jit::get_env<int>("MOONEP_ENABLE_PREFETCH_LTOKI", default_ltoki) != 0;
    if (use_ltoki and not jit::Toolchain::is_ppu)
        throw std::runtime_error(
            "MOONEP_ENABLE_PREFETCH_LTOKI is only supported on PPU");

    int bulk_mask = 0;
    if (jit::Toolchain::is_ppu and not use_ltoki) {
        for (int i = 0; i < num_tensors; ++i) {
            const bool aligned =
                reinterpret_cast<std::uintptr_t>(src[i]) % 512 == 0 and
                reinterpret_cast<std::uintptr_t>(dst[i]) % 512 == 0 and
                expert_bytes[i] % 512 == 0 and rank_stride_bytes[i] % 512 == 0;
            if (aligned)
                bulk_mask |= 1 << i;
        }
    }
    int launch_sms = num_sms;
    int num_threads =
        jit::Toolchain::is_ppu ? kPrefetchPpuThreads : kPrefetchThreads;
    void* oki_qps = nullptr;
    uint64_t* oki_step_counter = nullptr;
    int oki_num_qps = 0;
    int oki_rings_per_die = 0;
    std::unique_lock<std::mutex> oki_lock;
    PrefetchLtOkiRuntime* oki_runtime = nullptr;
    if (use_ltoki) {
        oki_runtime = &PrefetchLtOkiRuntime::current();
        oki_lock = std::unique_lock<std::mutex>(oki_runtime->launch_mutex());
        // MoonEP's supported prefetch flow uses one communication stream per
        // device, so same-stream ordering already serializes access to the QPs.
        // oki_runtime->wait_for_previous(stream);
        oki_qps = oki_runtime->device_qps();
        oki_step_counter = oki_runtime->device_step_counter();
        oki_num_qps = oki_runtime->num_qps();
        oki_rings_per_die = oki_runtime->rings_per_die();
        launch_sms = 1;
        num_threads = oki_num_qps * 32;
    }

    PrefetchRuntime::Args args = {
        .R = R, .epn = epn, .meta_stride = meta_stride,
        .num_sms = launch_sms, .num_threads = num_threads,
        .num_tensors = num_tensors, .bulk_mask = bulk_mask,
        .bulk_u = kPrefetchBulkUnroll,
        .rank = rank, .barrier_off = barrier_off,
        .oki_num_qps = oki_num_qps, .oki_rings_per_die = oki_rings_per_die,
        .use_ltoki = use_ltoki, .oki_qps = oki_qps,
        .oki_step_counter = oki_step_counter,
        .experts = experts, .meta = meta, .bar = bar,
        .launch_args = jit::LaunchArgs(
            launch_sms, num_threads,
            (2 * R * epn + 2 * epn + 1 + (use_ltoki ? 3 : 0)) *
                static_cast<int>(sizeof(int)),
            /*cluster=*/1, /*cooperative=*/not use_ltoki,
            /*pdl=*/false),
    };
    for (int i = 0; i < 6; ++i) {
        args.src[i] = static_cast<const char*>(src[i]);
        args.dst[i] = static_cast<char*>(dst[i]);
        args.expert_bytes[i] = expert_bytes[i];
        args.rank_stride_bytes[i] = rank_stride_bytes[i];
    }
    const auto code = PrefetchRuntime::generate(args);
    std::shared_ptr<jit::KernelRuntime> runtime;
    if (use_ltoki) {
        auto [extra_flags, extra_inputs] = prefetch_ltoki_jit_options();
        runtime = jit::compiler->build(
            "prefetch_ltoki", code, extra_flags, extra_inputs);
    } else {
        runtime = jit::compiler->build("prefetch", code);
    }
    PrefetchRuntime::launch(runtime, args, stream);
    // if (use_ltoki)
    //     oki_runtime->record(stream);
}

}  // namespace moonep
