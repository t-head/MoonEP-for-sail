#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <hggc.h>

namespace moonep {

class PrefetchLtOkiRuntime final {
    struct Impl;
    std::unique_ptr<Impl> impl_;

    explicit PrefetchLtOkiRuntime(int device_idx);

public:
    PrefetchLtOkiRuntime(const PrefetchLtOkiRuntime&) = delete;
    PrefetchLtOkiRuntime& operator=(const PrefetchLtOkiRuntime&) = delete;
    ~PrefetchLtOkiRuntime();

    static PrefetchLtOkiRuntime& current();
    static bool available();

    std::mutex& launch_mutex();
    void* device_qps() const;
    int num_qps() const;
    int rings_per_die() const;
    uint64_t* device_step_counter() const;
    void wait_for_previous(HGstream stream) const;
    void record(HGstream stream);
};

std::pair<std::string, std::vector<std::filesystem::path>>
prefetch_ltoki_jit_options();

}  // namespace moonep
