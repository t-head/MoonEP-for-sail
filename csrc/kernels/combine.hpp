#pragma once

// MoonEP combine + combine-prologue host launchers (C++ port of the host sides
// of moonep/combine.py and moonep/combine_prologue.py).
//
// The PPU bulk path varies CTA width without changing the order of the
// fp32 additions for any output element.

#include <algorithm>
#include <hggc.h>

#include "../jit/launch_runtime.hpp"
#include "../jit/toolchain.hpp"
#include "../jit/utils.hpp"
#include "../dispatch_strategy.hpp"

namespace moonep {

// CTA width for the combine prologue, which is what sets its
// CPW = ceil((H/256) / (this/32)): the chunks each warp carries in fp32
// accumulators across the duplicate loop. Wider CTAs give every warp fewer
// chunks, so less dependent accumulate work sits behind each load and there are
// more warps to interleave over the wait -- measured on PPU as the dominant
// term, worth ~25% of the kernel at H=3584 (CPW 4 -> 1) while leaving H=7168 at
// its HBM roofline. Deliberately wider than CombinePrologueKernel.ACC_THREADS
// in the DSL; the numerics are unaffected because the per-element accumulation
// order (primary, then duplicates ascending) does not depend on the thread map.
inline constexpr int kCombineAccThreads = 512;

// Grid oversubscription for the two dedup fan-out/reduce kernels. Their per-group
// work is far too small to fill an SM, and neither uses a grid-wide barrier, so
// running several CTAs per SM is what supplies the memory-level parallelism.
inline constexpr int kDedupCtaMult = 4;

// --------------------------------------------------------------- combine
class CombineRuntime final : public jit::LaunchRuntime<CombineRuntime> {
public:
    struct Args {
        int H, R, S, K, NvS, NvS_padded, meta_stride, num_sms;
        int num_threads, stages, bulk_u;
        bool with_weights, pdl_launch, tuned_reads;

        void* output;
        int* output_sk;
        const void* hidden;
        int* meta;
        const int* dst;
        int* bar;
        int rank, weights_off, barrier_off;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return jit::format(
            "#include <moonep/impls/combine.cuh>\n"
            "\n"
            "using namespace moonep;\n"
            "\n"
            "static void __instantiate_kernel() {\n"
            "    auto ptr = reinterpret_cast<void*>(\n"
            "        &combine_impl<%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %s, %s, %d, %s>);\n"
            "}\n",
            args.H, args.R, args.S, args.K, args.NvS, args.NvS_padded,
            args.meta_stride, args.num_sms, args.num_threads, args.stages,
            args.with_weights ? "true" : "false",
            args.pdl_launch ? "true" : "false", args.bulk_u,
            args.tuned_reads ? "true" : "false");
    }

    static void launch_impl(const jit::KernelHandle& kernel,
                            const jit::LaunchConfigHandle& config, Args args) {
        if (jit::Toolchain::is_ppu)
            set_dispatch_strategy(reinterpret_cast<void*>(kernel));
        MOONEP_LAUNCH_CHECK(jit::launch_kernel(
            kernel, config,
            args.output, args.output_sk, args.hidden, args.meta, args.dst, args.bar,
            args.rank, args.weights_off, args.barrier_off));
    }
};

// Accumulator width. 256 threads when H allows an exact split (fewer fp32
// accumulators per thread, more parallelism in the smem drain), else 128. H is
// always a multiple of 128, so one of the two divides it exactly.
//
// MOONEP_COMBINE_THREADS overrides it, but only where the PPU bulk path applies.
// That path covers a ~2.6 us remote load latency with concurrency rather than a
// pipeline, so its best warp count is not the one that suits the smem drain --
// while the staging paths still need H to divide across the block (H_PER_THR), so
// a small-H row on the fallback would abort on a wide override.
inline int combine_num_threads(int H, bool ppu_bulk) {
    if (ppu_bulk) {
        if (const int env = jit::get_env<int>("MOONEP_COMBINE_THREADS"); env > 0) {
            MOONEP_HOST_ASSERT(env % 32 == 0 and env <= 1024);
            return env;
        }
        // Block size is a pure concurrency knob here. A full CTA supplies enough
        // warps to saturate remote reads at low SM counts with the default BulkU.
        return 1024;
    }
    return (H % 256 == 0) ? 256 : 128;
}

// Chunks a warp keeps in flight per iteration on the PPU bulk path: how many
// consecutive 512 B chunks of *one* source row a warp pulls back to back.
// Together with the block size this sets the in-flight depth.
//
// The best depth shrinks as the EP group grows, because what caps it is
// contention on the *serving* side, not this rank's own latency hiding: a shard
// is read concurrently by R-1 peers, and a deeper burst occupies the target's
// read path longer, so past some point head-of-line blocking costs more than
// the extra memory-level parallelism buys. Remote writes do not have this
// problem (they are posted), which is why dispatch is insensitive to R while
// combine is not. Measured combine fwd GB/s at E=896, H=3584, K=16, S=8192,
// 39 SMs, 1024 threads (repeats where the spread mattered):
//
//   BulkU      1        2         4          8
//   R=8    194.9    290.2     331.5     *338.5
//   R=32       -   279.5*    269-294    259-271     (all within ~4% run-to-run)
//   R=64   189.7   *280.8     265.1      255.0
//
// R=8 and R=64 have clear, opposite optima (a fixed 8 costs R=64 about 10%, a
// fixed 2 costs R=8 about 14%); R=32 is a flat, noisy plateau where 2/4/8 tie.
// 128 / R clamped to [2, 8] lands on each end's optimum and inside the R=32
// plateau. The upper clamp is also a launch limit: BulkU >= 16 at 1024 threads
// exceeds the register budget ('too many resources requested'). Only H=3584 was
// swept -- MOONEP_COMBINE_BULK_UNROLL overrides for shapes whose chunks-per-row
// (H / 256) differs enough to move the optimum.
inline int combine_bulk_unroll(int R) {
    if (const int env = jit::get_env<int>("MOONEP_COMBINE_BULK_UNROLL"); env > 0)
        return env;
    const int depth = R > 0 ? 128 / R : 8;
    return depth < 2 ? 2 : (depth > 8 ? 8 : depth);
}

// Depth of the row staging pipeline. Deeper keeps more NVLink reads in flight,
// which is what sets this kernel's throughput; bounded by the opt-in smem budget
// and capped since the return diminishes once the link is saturated.
inline int combine_stages(int H) {
    constexpr int kMaxStages = 12;
    const int row_bytes = H * 2;
    const int budget = jit::device_runtime->get_num_smem_bytes() - 2048;
    int stages = budget / row_bytes;
    if (stages > kMaxStages)
        stages = kMaxStages;
    MOONEP_HOST_ASSERT(stages >= 1);
    return stages;
}

inline void launch_combine(void* output, void* output_sk, const void* hidden,
                           void* meta, const void* dst, void* bar,
                           int H, int R, int S, int K, int NvS, int NvS_padded,
                           int meta_stride, int num_sms,
                           int rank, int weights_off, int barrier_off,
                           bool with_weights, bool pdl_launch,
                           const HGstream& stream) {
    MOONEP_HOST_ASSERT(num_sms > 0);
    // The staging path moves 16-B units; H % 8 == 0 is checked on the Python side.
    MOONEP_HOST_ASSERT((H * 2) % 16 == 0);

    pdl_launch = false;

    const int stages = combine_stages(H);

    // The PPU bulk path accumulates in registers and never touches the staging
    // buffers, so asking for them would cap residency for nothing: 86 KB at
    // H=3584 leaves ~3 CTAs per SM, and this path's whole defence against the
    // remote load latency is having many warps resident. Request none.
    const bool ppu_bulk = jit::Toolchain::is_ppu and (H * 2) % 512 == 0;
    // Only the read widths and warp counts are shape-specific. Manual
    // overrides select the generic reader and keep dynamic row scheduling.
    const bool tuned_reads =
        ppu_bulk && S == 8192 && H == 3584 && K == 16 &&
        ((R == 8 && num_sms >= 8 && num_sms <= 39) || (R == 16 && num_sms == 32)) &&
        jit::device_runtime->get_arch_pair() == std::pair{8, 9} &&
        jit::get_env<int>("MOONEP_COMBINE_THREADS") <= 0 &&
        jit::get_env<int>("MOONEP_COMBINE_BULK_UNROLL") <= 0;
    // EP8 uses half rows on small grids. Both EP16 at 32 SMs and EP8
    // at 16 SMs issue two whole rows per data warp before accumulating.
    const bool half_row = tuned_reads && (num_sms == 8 || num_sms == 12);
    const bool full_row = tuned_reads && (num_sms == 16 || num_sms >= 24);
    int num_threads;
    if (tuned_reads && R == 16) {
        // Limit outstanding peer reads on skewed routes. Backward adds
        // dedicated weight warps to keep the same number of data warps.
        num_threads = 32 * (6 + (with_weights ? 2 : 0));
    } else if (half_row || full_row) {
        num_threads = 32 * std::min(16, 448 / num_sms);
    } else {
        num_threads = combine_num_threads(H, ppu_bulk);
    }
    const int bulk_u = half_row ? 7 : (full_row ? 14 : combine_bulk_unroll(R));
    // Only the staging paths split H across threads (H_PER_THR); the bulk path
    // deals 512 B chunks to warps and does not care.
    if (not ppu_bulk)
        MOONEP_HOST_ASSERT(H % num_threads == 0);
    const int smem = ppu_bulk ? 0 : stages * H * 2;
    MOONEP_HOST_ASSERT(smem <= jit::device_runtime->get_num_smem_bytes());

    const CombineRuntime::Args args = {
        .H = H, .R = R, .S = S, .K = K, .NvS = NvS, .NvS_padded = NvS_padded,
        .meta_stride = meta_stride, .num_sms = num_sms,
        .num_threads = num_threads, .stages = stages, .bulk_u = bulk_u,
        .with_weights = with_weights, .pdl_launch = pdl_launch, .tuned_reads = half_row || full_row,
        .output = output,
        .output_sk = static_cast<int*>(output_sk),
        .hidden = hidden,
        .meta = static_cast<int*>(meta),
        .dst = static_cast<const int*>(dst),
        .bar = static_cast<int*>(bar),
        .rank = rank, .weights_off = weights_off, .barrier_off = barrier_off,
        // cooperative: entry cross_rank_barrier uses the software grid barrier.
        .launch_args = jit::LaunchArgs(num_sms, num_threads, smem,
                                       /*cluster=*/1, /*cooperative=*/true, pdl_launch),
    };
    const auto code = CombineRuntime::generate(args);
    const auto runtime = jit::compiler->build("combine", code);
    CombineRuntime::launch(runtime, args, stream);
}

// ------------------------------------------------------ combine prologue
class CombinePrologueRuntime final : public jit::LaunchRuntime<CombinePrologueRuntime> {
public:
    struct Args {
        int H, NvS, num_sms;
        bool pdl_trigger;

        void* hidden_local;
        const int* dup_groups;
        const int* dup_loffs;
        const int* dup_counts;

        jit::LaunchArgs launch_args;
    };

    static std::string generate_impl(const Args& args) {
        return jit::format(
            "#include <moonep/impls/combine_prologue.cuh>\n"
            "\n"
            "using namespace moonep;\n"
            "\n"
            "static void __instantiate_kernel() {\n"
            "    auto ptr = reinterpret_cast<void*>(\n"
            "        &combine_prologue_impl<%d, %d, %d, %d, %s>);\n"
            "}\n",
            args.H, args.NvS, args.num_sms, kCombineAccThreads,
            args.pdl_trigger ? "true" : "false");
    }

    static void launch_impl(const jit::KernelHandle& kernel,
                            const jit::LaunchConfigHandle& config, Args args) {
        MOONEP_LAUNCH_CHECK(jit::launch_kernel(
            kernel, config,
            args.hidden_local, args.dup_groups, args.dup_loffs, args.dup_counts));
    }
};

inline void launch_combine_prologue(void* hidden_local, const void* dup_groups,
                                    const void* dup_loffs, const void* dup_counts,
                                    int H, int NvS, int num_sms, bool pdl_trigger,
                                    const HGstream& stream) {
    MOONEP_HOST_ASSERT(H % 8 == 0);
    MOONEP_HOST_ASSERT(num_sms > 0);

    pdl_trigger = false;

    // Per-group work is small (one primary row plus ~1-2 duplicates), so a
    // single resident CTA per SM cannot keep enough loads in flight to saturate
    // HBM. The group loop is a plain grid stride over independent groups, so the
    // grid is oversubscribed to put several groups in flight per SM.
    const int grid = num_sms * kDedupCtaMult;

    const CombinePrologueRuntime::Args args = {
        .H = H, .NvS = NvS, .num_sms = grid, .pdl_trigger = pdl_trigger,
        .hidden_local = hidden_local,
        .dup_groups = static_cast<const int*>(dup_groups),
        .dup_loffs = static_cast<const int*>(dup_loffs),
        .dup_counts = static_cast<const int*>(dup_counts),
        // Round-robin group assignment requires the NumSms template arg to equal
        // the grid. No grid or cross-rank barrier here, so a cooperative launch
        // is unnecessary -- and it would cap the grid at what stays resident.
        .launch_args = jit::LaunchArgs(grid, kCombineAccThreads, /*smem=*/0,
                                       /*cluster=*/1, /*cooperative=*/false,
                                       /*pdl=*/false),
    };
    const auto code = CombinePrologueRuntime::generate(args);
    const auto runtime = jit::compiler->build("combine_prologue", code);
    CombinePrologueRuntime::launch(runtime, args, stream);
}

}  // namespace moonep
