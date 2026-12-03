#pragma once

// MoonEP JIT runtime cache: process-wide map from cache directory to a loaded
// KernelRuntime, so a hgbin is only loaded once per process. Mirrors DeepEP.

#include <filesystem>
#include <memory>
#include <unordered_map>

#include "kernel_runtime.hpp"

namespace moonep::jit {

class KernelRuntimeCache {
    std::unordered_map<std::string, std::shared_ptr<KernelRuntime>> cache;

public:
    KernelRuntimeCache() = default;

    void clear() { cache.clear(); }

    std::shared_ptr<KernelRuntime> get(const std::filesystem::path& dir_path) {
        if (const auto it = cache.find(dir_path.string()); it != cache.end())
            return it->second;
        if (KernelRuntime::check_validity(dir_path))
            return cache[dir_path.string()] = std::make_shared<KernelRuntime>(dir_path);
        return nullptr;
    }
};

static auto kernel_runtime_cache = std::make_shared<KernelRuntimeCache>();

}  // namespace moonep::jit
