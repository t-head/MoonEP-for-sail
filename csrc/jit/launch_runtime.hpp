#pragma once

// MoonEP JIT LaunchRuntime: the CRTP base every per-kernel Runtime derives
// from. Derived classes implement `generate_impl(args)` (produce the .cu
// source string) and `launch_impl(kernel, config, args)` (bind kernel params).
// Mirrors DeepEP's LaunchRuntime; MoonEP kernels launch cooperatively.

#include <hggc.h>
#include <optional>
#include <string>
#include <utility>

#include "compiler.hpp"
#include "handle.hpp"
#include "utils.hpp"

namespace moonep::jit {

struct LaunchArgs {
    std::pair<int, int> grid_dim;
    int num_threads;
    int smem_size;
    int cluster_dim;
    bool cooperative;
    bool pdl_enabled;

    LaunchArgs(const int& grid_dim_x, const int& num_threads, const int& smem_size = 0,
               const int& cluster_dim = 1, const bool& cooperative = true,
               const bool& pdl_enabled = false)
        : grid_dim({grid_dim_x, 1}), num_threads(num_threads), smem_size(smem_size),
          cluster_dim(cluster_dim), cooperative(cooperative), pdl_enabled(pdl_enabled) {}
};

template <typename Derived>
class LaunchRuntime {
public:
    template <typename Args>
    static std::string generate(const Args& args) {
        auto code = Derived::generate_impl(args);
        if (get_env<int>("MOONEP_JIT_DEBUG"))
            printf("MoonEP generated kernel code:\n%s\n", code.c_str());
        return code;
    }

    template <typename Args>
    static void launch(const std::shared_ptr<KernelRuntime>& kernel_runtime, const Args& args,
                       const HGstream& stream) {
        const auto kernel = kernel_runtime->kernel;
        const LaunchArgs& la = args.launch_args;

        const dim3 grid_dim = {static_cast<unsigned>(la.grid_dim.first),
                               static_cast<unsigned>(la.grid_dim.second), 1};
        const dim3 block_dim = {static_cast<unsigned>(la.num_threads), 1, 1};
        auto config = construct_launch_config(kernel, stream, la.smem_size, grid_dim, block_dim,
                                              la.cluster_dim, la.cooperative, la.pdl_enabled);
        if (get_env<int>("MOONEP_JIT_DEBUG"))
            printf("MoonEP launch: grid %d x %d, block %d, smem %d, coop %d, pdl %d\n",
                   la.grid_dim.first, la.grid_dim.second, la.num_threads, la.smem_size,
                   la.cooperative, la.pdl_enabled);
        Derived::launch_impl(kernel, config, args);
    }
};

}  // namespace moonep::jit
