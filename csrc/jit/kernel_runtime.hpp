#pragma once

// MoonEP JIT kernel runtime: given a compiled cache directory, locate the
// single kernel symbol in the hgbin (via hgobjdump) and load it.
// Mirrors DeepEP's kernel_runtime but drops the NVSHMEM library init.

#include <algorithm>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "handle.hpp"
#include "toolchain.hpp"
#include "utils.hpp"

namespace moonep::jit {

class KernelRuntime final {
public:
    LibraryHandle library{};
    KernelHandle kernel{};

    explicit KernelRuntime(const std::filesystem::path& dir_path) {
        MOONEP_HOST_ASSERT(not Toolchain::objdump_path.empty());

        const auto hgbin_path = dir_path / "kernel.hgbin";
        if (get_env<int>("MOONEP_JIT_DEBUG"))
            printf("MoonEP JIT loading HGBIN: %s\n", hgbin_path.c_str());

        // Enumerate entry symbols, skipping compiler-internal names.
        // hgobjdump lists them under `--list-elf`, prefixed with `Func`.
        const std::vector<std::string> illegal_names = {
            "vprintf", "__instantiate_kernel", "__internal", "__assertfail"};
        const auto list_flag = "--list-elf";
        const auto [exit_code, symbols] = call_external_command(
            format("%s %s %s", Toolchain::objdump_path.c_str(), list_flag, hgbin_path.c_str()));
        MOONEP_HOST_ASSERT(exit_code == 0);

        const auto is_entry_line = [](const std::string& line) {
            return line.find("Func") == 0;
        };

        std::istringstream iss(symbols);
        std::vector<std::string> symbol_names;
        for (std::string line; std::getline(iss, line);) {
            if (is_entry_line(line) and
                std::none_of(illegal_names.begin(), illegal_names.end(),
                             [&](const auto& name) { return line.find(name) != std::string::npos; })) {
                const auto last_space = line.rfind(' ');
                symbol_names.push_back(line.substr(last_space + 1));
            }
        }

        if (symbol_names.size() != 1) {
            printf("MoonEP corrupted JIT cache directory (expected 1 kernel symbol, found %zu): %s, "
                   "please run `rm -rf %s` and restart.\n",
                   symbol_names.size(), dir_path.c_str(), dir_path.c_str());
            for (const auto& name : symbol_names)
                printf("  symbol: %s\n", name.c_str());
            MOONEP_HOST_ASSERT(false and "Corrupted JIT cache directory");
        }

        kernel = load_kernel(hgbin_path, symbol_names[0], &library);
    }

    static bool check_validity(const std::filesystem::path& dir_path) {
        if (not std::filesystem::exists(dir_path))
            return false;
        if (not std::filesystem::exists(dir_path / "kernel.cu") or
            not std::filesystem::exists(dir_path / "kernel.hgbin")) {
            printf("MoonEP corrupted JIT cache directory (missing kernel.cu/.hgbin): %s\n",
                   dir_path.c_str());
            MOONEP_HOST_ASSERT(false and "Corrupted JIT cache directory");
        }
        return true;
    }

    ~KernelRuntime() noexcept(false) { unload_library(library); }
};

}  // namespace moonep::jit
