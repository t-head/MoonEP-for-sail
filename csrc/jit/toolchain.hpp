#pragma once

// Resolution of the external toolchain binaries the JIT shells out to.

#include <filesystem>
#include <string>

#include "utils.hpp"

namespace moonep::jit {

class Toolchain {
public:
    static std::filesystem::path sdk_home;
    static std::filesystem::path ppu_home;
    static std::filesystem::path hgcc_path;
    static std::filesystem::path objdump_path;
    static constexpr bool is_ppu = true;

    static void prepare_init(const std::string& sdk_home_by_python,
                             const std::string& ppu_home_by_python) {
        sdk_home = sdk_home_by_python;
        ppu_home = ppu_home_by_python;
        MOONEP_HOST_ASSERT(not sdk_home.empty());

        hgcc_path = sdk_home / "bin" / "hgcc";
        if (const auto env = get_env<std::string>("MOONEP_JIT_HGCC_COMPILER"); not env.empty())
            hgcc_path = env;

        objdump_path = ppu_home / "bin" / "hgobjdump";
        if (const auto env = get_env<std::string>("MOONEP_JIT_OBJDUMP"); not env.empty())
            objdump_path = env;
    }
};

inline std::filesystem::path Toolchain::sdk_home;
inline std::filesystem::path Toolchain::ppu_home;
inline std::filesystem::path Toolchain::hgcc_path;
inline std::filesystem::path Toolchain::objdump_path;

}  // namespace moonep::jit
