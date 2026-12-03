#pragma once

// MoonEP JIT handle layer: load a JIT-compiled hgbin via the HGGC driver API
// and build a launch config. Unlike DeepEP (which had an NVSHMEM/runtime-API
// branch), MoonEP only needs the driver-API path, and it must support
// cooperative launch (software grid barrier) plus PDL (programmatic dependent
// launch) since every MoonEP kernel launches cooperatively.

#include <hggc.h>
#include <filesystem>
#include <string>

#include "utils.hpp"

namespace moonep::jit {

#ifndef MOONEP_DRIVER_CHECK
#define MOONEP_DRIVER_CHECK(cmd)                                              \
    do {                                                                      \
        HGresult err = (cmd);                                                 \
        if (err != HGGC_SUCCESS) {                                            \
            const char* err_str = nullptr;                                    \
            hgGetErrorString(err, &err_str);                                  \
            fprintf(stderr, "MoonEP HGGC driver error %s:%d '%s'\n",          \
                    __FILE__, __LINE__, err_str ? err_str : "unknown");       \
            fflush(stderr);                                                   \
            std::abort();                                                     \
        }                                                                     \
    } while (0)
#endif

using LibraryHandle = HGmodule;
using KernelHandle = HGfunction;
using LaunchConfigHandle = HGlaunchConfig;
using LaunchAttrHandle = HGlaunchAttribute;

inline KernelHandle load_kernel(const std::filesystem::path& hgbin_path, const std::string& func_name,
                                LibraryHandle* library_opt = nullptr) {
    LibraryHandle library;
    KernelHandle kernel;
    MOONEP_DRIVER_CHECK(hgModuleLoad(&library, hgbin_path.c_str()));
    MOONEP_DRIVER_CHECK(hgModuleGetFunction(&kernel, library, func_name.c_str()));
    if (library_opt != nullptr)
        *library_opt = library;
    return kernel;
}

inline void unload_library(const LibraryHandle& library) {
    const auto error = hgModuleUnload(library);
    MOONEP_HOST_ASSERT(error == HGGC_SUCCESS or error == HGGC_ERROR_DEINITIALIZED);
}

inline LaunchConfigHandle construct_launch_config(const KernelHandle& kernel,
                                                  const HGstream& stream, const int& smem_size,
                                                  const dim3& grid_dim, const dim3& block_dim,
                                                  const int& cluster_dim,
                                                  const bool& cooperative, const bool& enable_pdl) {
    if (smem_size > 0)
        MOONEP_DRIVER_CHECK(hgFuncSetAttribute(
            kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_size));

    LaunchConfigHandle config;
    config.gridDimX = grid_dim.x;
    config.gridDimY = grid_dim.y;
    config.gridDimZ = grid_dim.z;
    config.blockDimX = block_dim.x;
    config.blockDimY = block_dim.y;
    config.blockDimZ = block_dim.z;
    config.sharedMemBytes = smem_size;
    config.hStream = stream;

    // Attributes: cooperative + optional cluster + optional PDL.
    // NOTES: must be `static` so the storage outlives the launch call.
    static thread_local LaunchAttrHandle attrs[3];
    config.attrs = attrs;
    config.numAttrs = 0;

    if (cooperative) {
        auto& attr = attrs[config.numAttrs++];
        attr.id = HG_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attr.value.cooperative = 1;
    }
    if (cluster_dim > 1) {
        auto& attr = attrs[config.numAttrs++];
        attr.id = HG_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attr.value.clusterDim.x = cluster_dim;
        attr.value.clusterDim.y = 1;
        attr.value.clusterDim.z = 1;
    }
    if (enable_pdl) {
        auto& attr = attrs[config.numAttrs++];
        attr.id = HG_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attr.value.programmaticStreamSerializationAllowed = 1;
    }
    return config;
}

template <typename... ActTypes>
auto launch_kernel(const KernelHandle& kernel, const LaunchConfigHandle& config, ActTypes&&... args) {
    void* ptr_args[] = {&args...};
    return hgLaunchKernelEx(&config, kernel, ptr_args, nullptr);
}

#define MOONEP_LAUNCH_CHECK MOONEP_DRIVER_CHECK

}  // namespace moonep::jit
