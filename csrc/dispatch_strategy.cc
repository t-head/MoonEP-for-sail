#include "dispatch_strategy.hpp"

#include <pccl.h>

#if !__has_include(<pccl_device/kernel_dispatch.h>)

namespace moonep {

void set_dispatch_strategy(void*) {}

}  // namespace moonep

#else

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <pccl_device/kernel_dispatch.h>

namespace moonep {

void set_dispatch_strategy(void* kernel) {
    static const bool enabled = []() {
        const char* value = std::getenv("MOONEP_ENABLE_DISPATCH_STRATEGY");
        return value == nullptr or std::strcmp(value, "0") != 0;
    }();
    if (not enabled)
        return;

    pcclxKernelDispatchConfig_t config = PCCLX_KERNEL_DISPATCH_CONFIG_INITIALIZER;
    config.policy = PCCLX_KERNEL_DISPATCH_DRV_DEFAULT;
    config.oneBatchPerCe = 0;
    config.tbPerCu = 1;
    config.d2dDispPingPongEn = 1;

    const auto result = pcclxKernelSetDispatchConfigByHandle(
        reinterpret_cast<HGfunction>(kernel), &config);
    if (result != pcclSuccess) {
        std::fprintf(stderr, "MoonEP PCCL dispatch configuration failed: %s\n",
                     pcclGetErrorString(result));
        std::fflush(stderr);
        std::abort();
    }
}

}  // namespace moonep

#endif
