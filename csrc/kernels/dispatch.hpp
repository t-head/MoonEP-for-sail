#pragma once

// MoonEP dispatch host launcher (C++ port of the host side of
// moonep/dispatch.py). Cooperative launch (the kernel ends in a
// cross_rank_barrier built on the software grid barrier).

#include <hggc.h>

#include "../jit/device_runtime.hpp"
#include "../jit/launch_runtime.hpp"
#include "../jit/toolchain.hpp"
#include "../jit/utils.hpp"
#include "../dispatch_strategy.hpp"

namespace moonep {

// Default matches DEDUP_BUILDER_WARPS in moonep/constants.py.
inline constexpr int kDedupBuilderWarps = 4;
// Data warps that stage + scatter token rows.
inline constexpr int kDispatchDataWarps = 6;

struct DispatchWarpConfig {
    int data, builders, padding;
    int peer_tile = 0;  // Tokens per peer pass. Zero keeps a single broadcast.
};

inline DispatchWarpConfig dispatch_warps(int H, int R, int S, int K,
                                          int zero_groups, int num_sms,
                                          bool single_pass_weights) {
    // Measured on M890P. Keep the tuned configurations specific to ppu_15.
    // There are two padding ranges per local expert.
    if (R == 16 && S == 8192 && H == 3584 && K == 16 && zero_groups == 2 * (896 / 16) &&
        (num_sms == 16 || num_sms == 32) && !single_pass_weights &&
        jit::device_runtime->get_arch_pair() == std::pair{8, 9})
        return {num_sms == 16 ? 16 : 6, 4, 1, 1024};

    if (R == 8 && S == 8192 && H == 3584 && K == 16 && zero_groups == 2 * (896 / 8) &&
        (num_sms == 8 || num_sms == 10 || num_sms == 12 || num_sms == 16 ||
         num_sms == 24 || num_sms == 32 || num_sms == 39) &&
        jit::device_runtime->get_arch_pair() == std::pair{8, 9}) {
        switch (num_sms) {
            case 8:  return {20, 8, 4};
            case 10: return {16, 8, 4};
            case 12: return {12, 8, 3};
            case 16:
            case 24:
                if (!single_pass_weights)
                    return {num_sms == 16 ? 20 : 12, 4, 1, 8192};
                break;
            case 32:
            case 39:
                if (!single_pass_weights)
                    return {num_sms == 32 ? 7 : kDispatchDataWarps, 4, 1, 2048};
                break;
        }
    }
    return {kDispatchDataWarps, kDedupBuilderWarps, 1};
}

class DispatchRuntime final : public jit::LaunchRuntime<DispatchRuntime> {
public:
    struct Args {
        int H, R, S, K, zero_groups, NvS, NvS_padded, meta_stride, src_info_off, num_sms;
        DispatchWarpConfig warps;
        bool with_weights, build_dedup_map, pdl_trigger;

        const char* hidden_sh;
        char* hidden_buf;
        const int* route_weights;
        const int* dst;
        int* meta;
        const int* zero_fill_ranges;
        int* bar;
        int* primary_packed;
        unsigned* kmask;
        int* kidx_to_loff;
        int* dup_groups;
        int* dup_loffs;
        int* dup_counts;
        int* dispatch_counters;
        int rank, weights_off, order_off, barrier_off;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return jit::format(
            "#include <moonep/impls/dispatch.cuh>\n"
            "\n"
            "using namespace moonep;\n"
            "\n"
            "static void __instantiate_kernel() {\n"
            "    auto ptr = reinterpret_cast<void*>(\n"
            "        &dispatch_impl<%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %s, %s, %s>);\n"
            "}\n",
            args.H, args.R, args.S, args.K, args.zero_groups, args.NvS, args.NvS_padded,
            args.meta_stride, args.src_info_off, args.num_sms,
            args.warps.data, args.warps.builders, args.warps.padding, args.warps.peer_tile,
            args.with_weights ? "true" : "false",
            args.build_dedup_map ? "true" : "false",
            args.pdl_trigger ? "true" : "false");
    }

    static void launch_impl(const jit::KernelHandle& kernel,
                            const jit::LaunchConfigHandle& config, Args args) {
        if (jit::Toolchain::is_ppu)
            set_dispatch_strategy(reinterpret_cast<void*>(kernel));
        MOONEP_LAUNCH_CHECK(jit::launch_kernel(
            kernel, config,
            args.hidden_sh, args.hidden_buf, args.route_weights, args.dst, args.meta,
            args.zero_fill_ranges, args.bar,
            args.primary_packed, args.kmask, args.kidx_to_loff,
            args.dup_groups, args.dup_loffs, args.dup_counts, args.dispatch_counters,
            args.rank, args.weights_off, args.order_off, args.barrier_off));
    }
};

inline void launch_dispatch(const void* hidden_sh, void* hidden_buf,
                            const void* route_weights, const void* dst, void* meta,
                            const void* zero_fill_ranges, void* bar,
                            void* primary_packed, void* kmask, void* kidx_to_loff,
                            void* dup_groups, void* dup_loffs, void* dup_counts,
                            void* dispatch_counters,
                            int H, int R, int S, int K, int zero_groups,
                            int NvS, int NvS_padded, int meta_stride, int src_info_off,
                            int num_sms, int rank, int weights_off, int order_off, int barrier_off,
                            bool with_weights, bool build_dedup_map, bool pdl_trigger,
                            const HGstream& stream) {
    MOONEP_HOST_ASSERT(H % 8 == 0);
    MOONEP_HOST_ASSERT(num_sms > 0);

    pdl_trigger = false;

    // Saved-plan weights are scattered by the data warps, once per slot.
    const auto warps = dispatch_warps(H, R, S, K, zero_groups, num_sms,
                                      with_weights && !build_dedup_map);
    const int num_warps = warps.data + warps.padding + (build_dedup_map ? warps.builders : 0);
    MOONEP_HOST_ASSERT(num_warps <= 32);
    const int num_threads = num_warps * 32;
    const int smem = 0;

    const DispatchRuntime::Args args = {
        .H = H, .R = R, .S = S, .K = K, .zero_groups = zero_groups,
        .NvS = NvS, .NvS_padded = NvS_padded, .meta_stride = meta_stride,
        .src_info_off = src_info_off, .num_sms = num_sms,
        .warps = warps,
        .with_weights = with_weights, .build_dedup_map = build_dedup_map,
        .pdl_trigger = pdl_trigger,
        .hidden_sh = static_cast<const char*>(hidden_sh),
        .hidden_buf = static_cast<char*>(hidden_buf),
        .route_weights = static_cast<const int*>(route_weights),
        .dst = static_cast<const int*>(dst),
        .meta = static_cast<int*>(meta),
        .zero_fill_ranges = static_cast<const int*>(zero_fill_ranges),
        .bar = static_cast<int*>(bar),
        .primary_packed = static_cast<int*>(primary_packed),
        .kmask = static_cast<unsigned*>(kmask),
        .kidx_to_loff = static_cast<int*>(kidx_to_loff),
        .dup_groups = static_cast<int*>(dup_groups),
        .dup_loffs = static_cast<int*>(dup_loffs),
        .dup_counts = static_cast<int*>(dup_counts),
        .dispatch_counters = static_cast<int*>(dispatch_counters),
        .rank = rank, .weights_off = weights_off, .order_off = order_off, .barrier_off = barrier_off,
        // cooperative: the kernel's exit cross_rank_barrier uses the software
        // grid barrier, which requires all CTAs resident.
        .launch_args = jit::LaunchArgs(num_sms, num_threads, smem, /*cluster=*/1,
                                       /*cooperative=*/true, pdl_trigger),
    };
    const auto code = DispatchRuntime::generate(args);
    const auto runtime = jit::compiler->build("dispatch", code);
    DispatchRuntime::launch(runtime, args, stream);
}

// ------------------------------------------------------ dispatch epilogue

// CTA width for the dispatch epilogue, the counterpart of kCombineAccThreads in
// kernels/combine.hpp: it sets CPW = ceil((H*2/512) / (this/32)), the chunks of
// the primary row each warp holds in registers across the duplicate loop. Wider
// CTAs shorten that per-warp chain and add warps to interleave over the store
// latency, worth ~11% of the kernel across 64 ranks at H=3584 (CPW 4 -> 1).
//
// Unlike the combine prologue, that is not a free win here: the duplicate loop
// is fire-and-forget bulk stores with no dependent chain to shorten, so a wide
// CTA only scatters one row's chunks over more warps and loses the per-warp run
// of back-to-back stores. Past some row size that loss wins -- measured on PPU
// at 8 ranks as +3% of the kernel at H=3584 but +15% at H=7168 -- so the wide
// CTA is taken only below the large-H end. H=3584 and H=7168 are the two points
// measured; the narrow width is what every H shipped before.
inline constexpr int kDispatchEpilogueThreads = 512;
inline constexpr int kDispatchEpilogueThreadsLargeH = 128;

inline constexpr int dispatch_epilogue_threads(int H) {
    return H >= 7168 ? kDispatchEpilogueThreadsLargeH : kDispatchEpilogueThreads;
}

class DispatchEpilogueRuntime final : public jit::LaunchRuntime<DispatchEpilogueRuntime> {
public:
    struct Args {
        int H, NvS, num_sms, num_threads;
        bool pdl_launch;

        char* hidden_local;
        const int* dup_groups;
        const int* dup_loffs;
        const int* dup_counts;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return jit::format(
            "#include <moonep/impls/dispatch_epilogue.cuh>\n"
            "\n"
            "using namespace moonep;\n"
            "\n"
            "static void __instantiate_kernel() {\n"
            "    auto ptr = reinterpret_cast<void*>(\n"
            "        &dispatch_epilogue_impl<%d, %d, %d, %d, %s>);\n"
            "}\n",
            args.H, args.NvS, args.num_sms, args.num_threads,
            args.pdl_launch ? "true" : "false");
    }

    static void launch_impl(const jit::KernelHandle& kernel,
                            const jit::LaunchConfigHandle& config, Args args) {
        MOONEP_LAUNCH_CHECK(jit::launch_kernel(
            kernel, config,
            args.hidden_local, args.dup_groups, args.dup_loffs, args.dup_counts));
    }
};

inline void launch_dispatch_epilogue(void* hidden_local, const void* dup_groups,
                                     const void* dup_loffs, const void* dup_counts,
                                     int H, int NvS, int num_sms, bool pdl_launch,
                                     const HGstream& stream) {
    MOONEP_HOST_ASSERT(H % 8 == 0);
    MOONEP_HOST_ASSERT(num_sms > 0);

    pdl_launch = false;

    // Per-group work is small (read one primary row, write ~1-2 duplicates), so
    // a single resident CTA per SM cannot keep enough stores in flight to
    // saturate HBM. The group loop is a plain grid stride over independent
    // groups, so the grid is oversubscribed to put several groups in flight per
    // SM. See kDedupCtaMult in kernels/combine.hpp.
    const int grid = num_sms * 4;

    // One read of the selector feeds both the NumThreads template argument and
    // the launch config: if those two disagree the kernel remaps the chunks it
    // reads, silently and without any diagnostic.
    const int threads = dispatch_epilogue_threads(H);

    const DispatchEpilogueRuntime::Args args = {
        .H = H, .NvS = NvS, .num_sms = grid, .num_threads = threads,
        .pdl_launch = pdl_launch,
        .hidden_local = static_cast<char*>(hidden_local),
        .dup_groups = static_cast<const int*>(dup_groups),
        .dup_loffs = static_cast<const int*>(dup_loffs),
        .dup_counts = static_cast<const int*>(dup_counts),
        // Round-robin group assignment requires the NumSms template arg to equal
        // the grid. No grid or cross-rank barrier here, so a cooperative launch
        // is unnecessary -- and it would cap the grid at what stays resident.
        .launch_args = jit::LaunchArgs(grid, threads, /*smem=*/0,
                                       /*cluster=*/1, /*cooperative=*/false,
                                       /*pdl=*/false),
    };
    const auto code = DispatchEpilogueRuntime::generate(args);
    const auto runtime = jit::compiler->build("dispatch_epilogue", code);
    DispatchEpilogueRuntime::launch(runtime, args, stream);
}

}  // namespace moonep
