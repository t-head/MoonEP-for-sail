#pragma once

// MoonEP JIT shared utilities (self-contained; no external fmt/NCCL deps).
//
// Provides the small host-side helpers the JIT layer needs: environment
// variable access, external command invocation (HGCC / hgobjdump), filesystem
// helpers, a stable hex digest for cache keys, UUID generation, and a lazy
// singleton wrapper. These mirror the roles of DeepEP's utils/{system,hash,
// format,lazy_init}.hpp but are trimmed to MoonEP's needs.

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <utility>

namespace moonep::jit {

// ------------------------------------------------------------------ assertion
// NOTE: std::abort() does not flush stdio, and a redirected stderr (e.g. under
// torchrun's per-rank log files) is block-buffered, so the message must be
// flushed explicitly or it is lost.
#define MOONEP_HOST_ASSERT(cond)                                              \
    do {                                                                      \
        if (not (cond)) {                                                     \
            fprintf(stderr, "MoonEP JIT assertion failed: %s (%s:%d)\n",      \
                    #cond, __FILE__, __LINE__);                               \
            fflush(stderr);                                                   \
            std::abort();                                                     \
        }                                                                     \
    } while (0)

#define MOONEP_HOST_UNREACHABLE(msg)                                          \
    do {                                                                      \
        fprintf(stderr, "MoonEP JIT unreachable: %s (%s:%d)\n",               \
                std::string(msg).c_str(), __FILE__, __LINE__);                \
        fflush(stderr);                                                       \
        std::abort();                                                         \
    } while (0)

// ------------------------------------------------------------------ env access
inline std::string get_env_str(const std::string& name, const std::string& fallback = "") {
    const char* value = std::getenv(name.c_str());
    return value == nullptr ? fallback : std::string(value);
}

template <typename T>
T get_env(const std::string& name, const T& fallback = T());

template <>
inline int get_env<int>(const std::string& name, const int& fallback) {
    const auto raw = get_env_str(name);
    if (raw.empty())
        return fallback;
    try {
        return std::stoi(raw);
    } catch (...) {
        return fallback;
    }
}

template <>
inline std::string get_env<std::string>(const std::string& name, const std::string& fallback) {
    const auto raw = get_env_str(name);
    return raw.empty() ? fallback : raw;
}

// ------------------------------------------------------------------ external cmd
// Run a shell command, capturing merged stdout+stderr. Returns (exit_code, output).
inline std::pair<int, std::string> call_external_command(const std::string& command) {
    std::string full = command + " 2>&1";
    std::array<char, 4096> buffer{};
    std::string output;
    FILE* pipe = ::popen(full.c_str(), "r");
    if (pipe == nullptr)
        return {-1, "failed to popen: " + command};
    while (::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr)
        output += buffer.data();
    const int status = ::pclose(pipe);
    const int exit_code = (status == -1) ? -1 : (status >> 8) & 0xff;
    return {exit_code, output};
}

// ------------------------------------------------------------------ filesystem
inline std::filesystem::path make_dirs(const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
    return path;
}

inline void safe_remove_all(const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
}

// ------------------------------------------------------------------ hashing
// FNV-1a 64-bit -> hex string. Stable across runs/processes, which is all the
// cache-key needs (no cryptographic strength required).
inline std::string get_hex_digest(const std::string& data) {
    uint64_t hash = 1469598103934665603ull;  // FNV offset basis
    for (const unsigned char c : data) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ull;  // FNV prime
    }
    std::ostringstream oss;
    oss << std::hex << hash;
    return oss.str();
}

// ------------------------------------------------------------------ uuid
inline std::string get_uuid() {
    static std::mutex mtx;
    std::lock_guard<std::mutex> guard(mtx);
    static std::mt19937_64 rng{std::random_device{}()};
    const uint64_t a = rng();
    const uint64_t b = rng();
    std::ostringstream oss;
    oss << std::hex << a << b << "-" << ::getpid();
    return oss.str();
}

// ------------------------------------------------------------------ tiny format
// Minimal printf-style formatter used by the JIT layer to build commands and
// kernel signatures (avoids a bundled fmt dependency).
template <typename... Args>
std::string format(const std::string& fmt, Args&&... args) {
    const int size = std::snprintf(nullptr, 0, fmt.c_str(), args...);
    MOONEP_HOST_ASSERT(size >= 0);
    std::string out(static_cast<size_t>(size) + 1, '\0');
    std::snprintf(out.data(), out.size(), fmt.c_str(), args...);
    out.pop_back();  // drop trailing '\0'
    return out;
}

// ------------------------------------------------------------------ lazy init
template <typename T>
class LazyInit {
    std::function<std::shared_ptr<T>()> factory;
    std::shared_ptr<T> instance;
    std::once_flag flag;

public:
    explicit LazyInit(std::function<std::shared_ptr<T>()> factory) : factory(std::move(factory)) {}

    std::shared_ptr<T> operator->() {
        std::call_once(flag, [this]() { instance = factory(); });
        return instance;
    }
};

}  // namespace moonep::jit
