#include "prefetch_ltoki.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>
#include <unistd.h>

#include <hggc_runtime.h>

#include "jit/toolchain.hpp"
#include "jit/utils.hpp"

#ifdef MOONEP_HAS_LTOKI_HOST
#include <lt_oki.h>
#endif

namespace moonep {
namespace {

[[noreturn]] void throw_ltoki_unavailable() {
    throw std::runtime_error(
        "MoonEP was built without ltOki host support; rebuild with PPU_SDK available");
}

void CHECK_HGGC(const hggcError_t status, const char* call) {
    if (status != hggcSuccess)
        throw std::runtime_error(jit::format(
            "MoonEP HGGC call %s failed: %s", call, hggcGetErrorString(status)));
}

void CHECK_HG(const HGresult status, const char* call) {
    if (status == HGGC_SUCCESS)
        return;
    const char* error = nullptr;
    hgGetErrorString(status, &error);
    throw std::runtime_error(jit::format(
        "MoonEP HGGC driver call %s failed: %s", call,
        error == nullptr ? "unknown error" : error));
}

#ifdef MOONEP_HAS_LTOKI_HOST
void CHECK_LTOKI(const ltOkiStatus_t status, const char* call) {
    if (status != LT_OKI_SUCCESS)
        throw std::runtime_error(jit::format(
            "MoonEP ltOki call %s failed with status %d", call,
            static_cast<int>(status)));
}
#endif

}  // namespace

struct PrefetchLtOkiRuntime::Impl {
#ifdef MOONEP_HAS_LTOKI_HOST
    int device_idx = -1;
    ltOkiDevice_t device{};
    std::vector<ltOkiQP_t> host_qps;
    void* device_qps = nullptr;
    uint64_t* device_step_counter = nullptr;
    int rings_per_die = LT_OKI_DMA_RING_PER_DIE;
    HGevent serial_event{};
    bool device_open = false;
    bool event_created = false;
    bool event_recorded = false;
    std::mutex launch_mutex;

    explicit Impl(const int device_idx_) : device_idx(device_idx_) {
        const bool debug = jit::get_env<int>("MOONEP_JIT_DEBUG") != 0;
        if (debug)
            fprintf(stderr, "MoonEP ltOki: opening device %d\n", device_idx);
        CHECK_LTOKI(ltOkiOpenDevice(&device, device_idx), "ltOkiOpenDevice");
        device_open = true;
        if (debug)
            fprintf(stderr, "MoonEP ltOki: device %d opened\n", device_idx);
        for (int queue_id = 0; queue_id < LT_OKI_MAX_QUEUE_NUM; ++queue_id) {
            ltOkiQP_t qp{};
            if (ltOkiCreateQP(&qp, device, /*isRemote=*/true, queue_id,
                              LT_OKI_QP_DEPTH) != LT_OKI_SUCCESS)
                break;
            host_qps.push_back(qp);
        }
        if (debug)
            fprintf(stderr, "MoonEP ltOki: created %zu remote QPs on device %d\n",
                    host_qps.size(), device_idx);

        constexpr int kMaxWarpsPerBlock = 32;
        const int usable_qps =
            std::min(static_cast<int>(host_qps.size()), kMaxWarpsPerBlock) /
            rings_per_die * rings_per_die;
        while (static_cast<int>(host_qps.size()) > usable_qps) {
            CHECK_LTOKI(ltOkiDestroyQP(device, host_qps.back()),
                        "ltOkiDestroyQP");
            host_qps.pop_back();
        }
        if (host_qps.empty()) {
            CHECK_LTOKI(ltOkiCloseDevice(device), "ltOkiCloseDevice");
            device_open = false;
            throw std::runtime_error(
                "MoonEP ltOki prefetch could not create a complete die of remote QPs");
        }

        if (debug)
            fprintf(stderr, "MoonEP ltOki: publishing QP handles for device %d\n", device_idx);
        const auto qp_bytes = host_qps.size() * sizeof(ltOkiQP_t);
        CHECK_HGGC(hggcMalloc(&device_qps, qp_bytes), "hggcMalloc(qps)");
        CHECK_HGGC(hggcMemcpy(device_qps, host_qps.data(), qp_bytes,
                              hggcMemcpyHostToDevice), "hggcMemcpy(qps)");
        CHECK_HGGC(hggcMalloc(&device_step_counter, sizeof(uint64_t)),
                   "hggcMalloc(step_counter)");
        CHECK_HGGC(hggcMemset(device_step_counter, 0, sizeof(uint64_t)),
                   "hggcMemset(step_counter)");
        CHECK_HG(hgEventCreate(&serial_event, HG_EVENT_DISABLE_TIMING),
                 "hgEventCreate");
        event_created = true;
        if (debug)
            fprintf(stderr, "MoonEP ltOki: device %d runtime ready\n", device_idx);
    }

    ~Impl() {
        if (event_recorded)
            hgEventSynchronize(serial_event);
        if (event_created)
            hgEventDestroy(serial_event);
        if (device_step_counter != nullptr)
            hggcFree(device_step_counter);
        if (device_qps != nullptr)
            hggcFree(device_qps);
        for (auto qp : host_qps)
            ltOkiDestroyQP(device, qp);
        if (device_open)
            ltOkiCloseDevice(device);
    }
#else
    explicit Impl(int) { throw_ltoki_unavailable(); }
#endif
};

PrefetchLtOkiRuntime::PrefetchLtOkiRuntime(const int device_idx)
    : impl_(std::make_unique<Impl>(device_idx)) {}

PrefetchLtOkiRuntime::~PrefetchLtOkiRuntime() = default;

bool PrefetchLtOkiRuntime::available() {
#ifdef MOONEP_HAS_LTOKI_HOST
    return true;
#else
    return false;
#endif
}

PrefetchLtOkiRuntime& PrefetchLtOkiRuntime::current() {
#ifdef MOONEP_HAS_LTOKI_HOST
    int device_idx = -1;
    CHECK_HGGC(hggcGetDevice(&device_idx), "hggcGetDevice");
    static auto* states_mutex = new std::mutex;
    static auto* states =
        new std::unordered_map<int, std::unique_ptr<PrefetchLtOkiRuntime>>;
    std::lock_guard<std::mutex> guard(*states_mutex);
    auto& state = (*states)[device_idx];
    if (state == nullptr)
        state.reset(new PrefetchLtOkiRuntime(device_idx));
    return *state;
#else
    throw_ltoki_unavailable();
#endif
}

std::mutex& PrefetchLtOkiRuntime::launch_mutex() {
#ifdef MOONEP_HAS_LTOKI_HOST
    return impl_->launch_mutex;
#else
    throw_ltoki_unavailable();
#endif
}

void* PrefetchLtOkiRuntime::device_qps() const {
#ifdef MOONEP_HAS_LTOKI_HOST
    return impl_->device_qps;
#else
    throw_ltoki_unavailable();
#endif
}

int PrefetchLtOkiRuntime::num_qps() const {
#ifdef MOONEP_HAS_LTOKI_HOST
    return static_cast<int>(impl_->host_qps.size());
#else
    throw_ltoki_unavailable();
#endif
}

int PrefetchLtOkiRuntime::rings_per_die() const {
#ifdef MOONEP_HAS_LTOKI_HOST
    return impl_->rings_per_die;
#else
    throw_ltoki_unavailable();
#endif
}

uint64_t* PrefetchLtOkiRuntime::device_step_counter() const {
#ifdef MOONEP_HAS_LTOKI_HOST
    return impl_->device_step_counter;
#else
    throw_ltoki_unavailable();
#endif
}

void PrefetchLtOkiRuntime::wait_for_previous(const HGstream stream) const {
#ifdef MOONEP_HAS_LTOKI_HOST
    HGstreamCaptureStatus capture_status = HG_STREAM_CAPTURE_STATUS_NONE;
    CHECK_HG(hgStreamIsCapturing(stream, &capture_status),
             "hgStreamIsCapturing");
    if (capture_status == HG_STREAM_CAPTURE_STATUS_NONE and impl_->event_recorded)
        CHECK_HG(hgStreamWaitEvent(stream, impl_->serial_event, 0),
                 "hgStreamWaitEvent");
#else
    (void)stream;
    throw_ltoki_unavailable();
#endif
}

void PrefetchLtOkiRuntime::record(const HGstream stream) {
#ifdef MOONEP_HAS_LTOKI_HOST
    HGstreamCaptureStatus capture_status = HG_STREAM_CAPTURE_STATUS_NONE;
    CHECK_HG(hgStreamIsCapturing(stream, &capture_status),
             "hgStreamIsCapturing");
    if (capture_status == HG_STREAM_CAPTURE_STATUS_NONE) {
        CHECK_HG(hgEventRecord(impl_->serial_event, stream), "hgEventRecord");
        impl_->event_recorded = true;
    }
#else
    (void)stream;
    throw_ltoki_unavailable();
#endif
}

std::pair<std::string, std::vector<std::filesystem::path>>
prefetch_ltoki_jit_options() {
#ifdef MOONEP_HAS_LTOKI_HOST
    const auto root = jit::Toolchain::ppu_home;
    if (root.empty())
        throw std::runtime_error(
            "MOONEP_ENABLE_PREFETCH_LTOKI requires PPU_SDK or PPU_PATH");

    const auto include_dir = root / "include";
    const auto target_include_dir = root / "targets" / "x86_64-linux" / "include";
    const std::array device_libraries = {
        root / "targets" / "x86_64-linux" / "lib" / "liblt_oki_device_simt.a",
        root / "lib" / "liblt_oki_device_simt.a",
    };
    std::filesystem::path device_library;
    for (const auto& candidate : device_libraries) {
        if (std::filesystem::exists(candidate)) {
            device_library = candidate;
            break;
        }
    }
    if (device_library.empty())
        throw std::runtime_error(
            "MOONEP_ENABLE_PREFETCH_LTOKI cannot find liblt_oki_device_simt.a");

    std::string flags = "-rdc=true -DMOONEP_HAS_LTOKI_DEVICE";
    if (jit::Toolchain::sdk_home != root)
        flags += jit::format(" -I %s", (jit::Toolchain::sdk_home / "include").c_str());
    flags += jit::format(" -I %s -I %s", include_dir.c_str(), target_include_dir.c_str());
    if (jit::get_env<int>("MOONEP_JIT_DEBUG") != 0)
        flags += " -DMOONEP_LTOKI_DEBUG";
    return {std::move(flags), {device_library}};
#else
    throw_ltoki_unavailable();
#endif
}

}  // namespace moonep
