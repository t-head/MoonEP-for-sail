#pragma once

// MoonEP JIT device runtime: cached device-property queries used to pick the
// target PPU architecture and launch limits. Mirrors DeepEP's device_runtime.

#include <hggc_runtime.h>
#include <memory>
#include <string>
#include <utility>

#include "utils.hpp"

namespace moonep::jit {

#ifndef MOONEP_HGGC_CHECK
#define MOONEP_HGGC_CHECK(cmd)                                                \
    do {                                                                      \
        hggcError_t err = (cmd);                                              \
        if (err != hggcSuccess) {                                            \
            fprintf(stderr, "MoonEP HGGC error %s:%d '%s'\n",                 \
                    __FILE__, __LINE__, hggcGetErrorString(err));             \
            fflush(stderr);                                                   \
            std::abort();                                                     \
        }                                                                     \
    } while (0)
#endif

class DeviceRuntime {
    int64_t cached_clock_rate = 0;
    std::shared_ptr<hggcDeviceProp> cached_prop;

    std::shared_ptr<hggcDeviceProp> get_prop() {
        if (cached_prop == nullptr) {
            int device_idx;
            hggcDeviceProp prop{};
            MOONEP_HGGC_CHECK(hggcGetDevice(&device_idx));
            MOONEP_HGGC_CHECK(hggcGetDeviceProperties(&prop, device_idx));
            cached_prop = std::make_shared<hggcDeviceProp>(prop);
        }
        return cached_prop;
    }

public:
    int64_t get_clock_rate() {
        if (cached_clock_rate == 0) {
            int device_idx, rate;
            MOONEP_HGGC_CHECK(hggcGetDevice(&device_idx));
            MOONEP_HGGC_CHECK(hggcDeviceGetAttribute(&rate, hggcDevAttrClockRate, device_idx));
            cached_clock_rate = static_cast<int64_t>(rate) * 1000ll;  // kHz -> Hz
        }
        return cached_clock_rate;
    }

    int get_num_smem_bytes() { return static_cast<int>(get_prop()->sharedMemPerBlockOptin); }

    int get_num_sms() { return get_prop()->multiProcessorCount; }

    std::pair<int, int> get_arch_pair() {
        const auto prop = get_prop();
        return {prop->major, prop->minor};
    }

    // Map runtime compute capability to the HGCC target architecture.
    std::string get_arch() {
        const auto [major, minor] = get_arch_pair();
        if (major == 8 and minor == 0)
            return "-arch=ppu_10";
        if (major == 8 and minor == 9)
            return "-arch=ppu_15";
        MOONEP_HOST_UNREACHABLE(format("Unsupported PPU architecture: %d.%d", major, minor));
    }

    int get_arch_major() { return get_arch_pair().first; }
};

static auto device_runtime = LazyInit<DeviceRuntime>([]() { return std::make_shared<DeviceRuntime>(); });

}  // namespace moonep::jit
