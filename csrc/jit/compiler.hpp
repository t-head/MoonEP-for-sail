#pragma once

// MoonEP JIT compiler: compiles a generated .cu source string to a hgbin with
// HGCC, caching by (name, compiler signature, flags, code) hash under
// ~/.moonep. Mirrors DeepEP's compiler.hpp, minus NCCL and with CUTLASS C++
// includes wired in for the device code.
//
// Environment:
//   MOONEP_JIT_CACHE_DIR   override cache dir (default ~/.moonep)
//   MOONEP_JIT_DEBUG       verbose logging
//   MOONEP_JIT_CPP_STANDARD  C++ standard (default 20)
//   MOONEP_JIT_HGCC_COMPILER override hgcc path
//   MOONEP_JIT_OBJDUMP       override hgobjdump path
//   MOONEP_CUTLASS_INCLUDE   path to CUTLASS include dir (C++ CuTe headers)
//   MOONEP_JIT_DUMP_ISA      dump device assembly
//   MOONEP_JIT_PRINT_COMPILER_COMMAND  echo the hgcc command

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <regex>
#include <string>
#include <vector>

#include "cache.hpp"
#include "device_runtime.hpp"
#include "toolchain.hpp"
#include "utils.hpp"

namespace moonep::jit {

class Compiler {
public:
    static std::filesystem::path library_root_path;
    static std::filesystem::path library_include_path;
    static std::filesystem::path cutlass_include;

    static void prepare_init(const std::string& library_root_path_,
                             const std::string& cutlass_include_by_python) {
        library_root_path = library_root_path_;
        library_include_path = library_root_path / "include";
        cutlass_include = cutlass_include_by_python;
    }

    std::string signature, flags;
    std::filesystem::path cache_dir_path;
    mutable std::string include_tree_hash;

    // Hash every device header under the include tree so that editing any
    // `.cuh` invalidates the cache (the generated .cu only #includes them, so
    // hashing the generated string alone would miss header edits).
    std::string get_include_tree_hash() const {
        if (not include_tree_hash.empty())
            return include_tree_hash;
        std::string acc;
        const auto root = library_include_path;
        if (std::filesystem::exists(root)) {
            std::vector<std::filesystem::path> files;
            for (const auto& entry : std::filesystem::recursive_directory_iterator(root))
                if (entry.is_regular_file())
                    files.push_back(entry.path());
            std::sort(files.begin(), files.end());
            for (const auto& p : files) {
                std::ifstream in(p, std::ios::binary);
                std::string data((std::istreambuf_iterator<char>(in)),
                                 std::istreambuf_iterator<char>());
                acc += p.string() + "#" + get_hex_digest(data) + "$";
            }
        }
        include_tree_hash = get_hex_digest(acc);
        return include_tree_hash;
    }

    Compiler() {
        MOONEP_HOST_ASSERT(not library_root_path.empty());
        MOONEP_HOST_ASSERT(not Toolchain::sdk_home.empty());

        cache_dir_path = std::filesystem::path(get_env<std::string>("HOME")) / ".moonep";
        if (const auto env = get_env<std::string>("MOONEP_JIT_CACHE_DIR"); not env.empty())
            cache_dir_path = env;

        const auto [hgcc_major, hgcc_minor] = get_hgcc_version();
        signature = format("HGCC%d.%d", hgcc_major, hgcc_minor);

        const auto arch = device_runtime->get_arch();
        const int cpp_std = get_env<int>("MOONEP_JIT_CPP_STANDARD", 20);

        std::string cutlass_flag;
        if (not cutlass_include.empty())
            cutlass_flag = format(" -I %s -I %s/cute",
                                  cutlass_include.c_str(), cutlass_include.c_str());

        flags = format(
            "-std=c++%d %s "
            "-I %s%s "
            "-Xcompiler=-fPIC,-O3,-Wno-deprecated-declarations,-Wno-abi "
            "-O3 -dopt 3 --expt-relaxed-constexpr --expt-extended-lambda",
            cpp_std, arch.c_str(), library_include_path.c_str(), cutlass_flag.c_str());

        if (get_env<int>("MOONEP_JIT_DEBUG") or get_env<int>("MOONEP_JIT_PTXAS_VERBOSE"))
            flags += " --llvm-options --resource-usage";
        if (get_env<int>("MOONEP_JIT_DEBUG") or get_env<int>("MOONEP_JIT_WITH_LINEINFO"))
            flags += " -lineinfo";
        // The PPU bulk copy builtins (__ppu_*_bulk_b32x4) are compiler intrinsics
        // that only exist in the PPU toolchain. The flag enables these paths in
        // the device code and lands in the JIT cache key.
        flags += " -DMOONEP_HAS_PPU_BULK";
        if (const auto extra = get_env<std::string>("MOONEP_JIT_EXTRA_FLAGS"); not extra.empty())
            flags += " " + extra;
    }

    std::pair<int, int> get_hgcc_version() const {
        MOONEP_HOST_ASSERT(std::filesystem::exists(Toolchain::hgcc_path));
        const auto [rc, output] = call_external_command(std::string(Toolchain::hgcc_path) + " --version");
        MOONEP_HOST_ASSERT(rc == 0);
        int major, minor;
        std::smatch match;
        MOONEP_HOST_ASSERT(std::regex_search(output, match, std::regex(R"((?:release|version)\s+(\d+\.\d+))")));
        std::sscanf(match[1].str().c_str(), "%d.%d", &major, &minor);
        return {major, minor};
    }

    std::filesystem::path make_tmp_dir() const { return make_dirs(cache_dir_path / "tmp"); }

    static void fsync_path(const std::filesystem::path& path) {
        const auto fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            ::fsync(fd);
            ::close(fd);
        }
    }

    static void fsync_dir(const std::filesystem::path& dir_path) {  // NOLINT(*-no-recursion)
        for (const auto& entry : std::filesystem::directory_iterator(dir_path)) {
            if (entry.is_directory())
                fsync_dir(entry.path());
            else if (entry.is_regular_file())
                fsync_path(entry.path());
        }
        fsync_path(dir_path);
    }

    static void put(const std::filesystem::path& path, const std::string& data) {
        std::ofstream out(path, std::ios::binary);
        MOONEP_HOST_ASSERT(static_cast<bool>(out.write(data.data(), data.size())));
        out.close();
        fsync_path(path);
    }

    std::shared_ptr<KernelRuntime> build(
            const std::string& name, const std::string& code,
            const std::string& extra_flags = "",
            const std::vector<std::filesystem::path>& extra_inputs = {}) const {
        std::string build_flags = flags;
        if (not extra_flags.empty())
            build_flags += " " + extra_flags;
        std::string extra_input_signature;
        for (const auto& input : extra_inputs) {
            MOONEP_HOST_ASSERT(std::filesystem::exists(input));
            extra_input_signature += input.string() + "#" +
                                     std::to_string(std::filesystem::file_size(input)) + "#" +
                                     std::to_string(std::filesystem::last_write_time(input)
                                                        .time_since_epoch().count()) + "$";
        }
        const auto link_mode_signature =
            extra_inputs.empty() ? std::string() : "$$device-link-hgbin-v1";
        const auto kernel_signature =
            name + "$$" + signature + "$$" + build_flags + "$$" +
            extra_input_signature + link_mode_signature + "$$" +
            get_include_tree_hash() + "$$" + code;
        const auto dir_path = cache_dir_path / "cache" /
                              format("kernel.%s.%s", name.c_str(), get_hex_digest(kernel_signature).c_str());

        if (const auto runtime = kernel_runtime_cache->get(dir_path); runtime != nullptr)
            return runtime;

        // Compile into a temp dir, then atomically rename the whole directory.
        const auto tmp_dir_path = make_tmp_dir() / get_uuid();
        make_dirs(tmp_dir_path);

        const auto tmp_hgbin_path = tmp_dir_path / "kernel.hgbin";
        compile(code, tmp_dir_path, tmp_hgbin_path,
                build_flags, extra_inputs);

        if (get_env<int>("MOONEP_JIT_DUMP_ISA"))
            disassemble(tmp_hgbin_path, tmp_dir_path / "kernel.isa");

        fsync_dir(tmp_dir_path);

        make_dirs(dir_path.parent_path());
        std::error_code ec;
        std::filesystem::rename(tmp_dir_path, dir_path, ec);
        if (ec)
            safe_remove_all(tmp_dir_path);  // another rank won the race

        const auto runtime = kernel_runtime_cache->get(dir_path);
        MOONEP_HOST_ASSERT(runtime != nullptr);
        return runtime;
    }

    void disassemble(const std::filesystem::path& hgbin_path, const std::filesystem::path& isa_path) const {
        const auto dump_flag = "--dump-isa";
        const auto command = format("%s %s %s > %s", Toolchain::objdump_path.c_str(), dump_flag,
                                    hgbin_path.c_str(), isa_path.c_str());
        const auto [rc, output] = call_external_command(command);
        if (rc != 0) {
            printf("%s failed: %s\n", Toolchain::objdump_path.c_str(), output.c_str());
            MOONEP_HOST_ASSERT(false and "objdump failed");
        }
    }

    void compile(const std::string& code, const std::filesystem::path& dir_path,
                 const std::filesystem::path& hgbin_path,
                 const std::string& build_flags,
                 const std::vector<std::filesystem::path>& extra_inputs) const {
        const auto code_path = dir_path / "kernel.cu";
        put(code_path, code);

        std::string input_args;
        for (const auto& input : extra_inputs)
            input_args += " " + input.string();

        const auto compile_dir = make_tmp_dir();
        std::string output;
        if (extra_inputs.empty()) {
            const auto command = format("cd %s && %s %s -hgbin -o %s %s",
                                        compile_dir.c_str(), Toolchain::hgcc_path.c_str(), code_path.c_str(),
                                        hgbin_path.c_str(), build_flags.c_str());
            if (get_env<int>("MOONEP_JIT_DEBUG") or
                get_env<int>("MOONEP_JIT_PRINT_COMPILER_COMMAND"))
                printf("Running HGCC command: %s\n", command.c_str());
            const auto [rc, command_output] = call_external_command(command);
            output = command_output;
            if (rc != 0) {
                printf("HGCC compilation failed: %s\n", output.c_str());
                MOONEP_HOST_ASSERT(false and "HGCC compilation failed");
            }
        } else {
            MOONEP_HOST_ASSERT(Toolchain::is_ppu);
            const auto object_path = dir_path / "kernel.o";
            const auto compile_command = format("cd %s && %s %s -dc -o %s %s",
                                                compile_dir.c_str(), Toolchain::hgcc_path.c_str(),
                                                code_path.c_str(), object_path.c_str(), build_flags.c_str());
            if (get_env<int>("MOONEP_JIT_DEBUG") or
                get_env<int>("MOONEP_JIT_PRINT_COMPILER_COMMAND"))
                printf("Running HGCC RDC command: %s\n", compile_command.c_str());
            const auto [compile_rc, compile_output] =
                call_external_command(compile_command);
            output = compile_output;
            if (compile_rc != 0) {
                printf("HGCC RDC compilation failed: %s\n", output.c_str());
                MOONEP_HOST_ASSERT(false and "HGCC RDC compilation failed");
            }

            MOONEP_HOST_ASSERT(std::filesystem::exists(Toolchain::hgcc_path));
            const auto link_command = format(
                "cd %s && %s -arch=ppu_15 -dlink -hgbin%s %s -o %s",
                compile_dir.c_str(), Toolchain::hgcc_path.c_str(), input_args.c_str(),
                object_path.c_str(), hgbin_path.c_str());
            if (get_env<int>("MOONEP_JIT_DEBUG") or
                get_env<int>("MOONEP_JIT_PRINT_COMPILER_COMMAND"))
                printf("Running HGCC device-link command: %s\n", link_command.c_str());
            const auto [link_rc, link_output] = call_external_command(link_command);
            output += link_output;
            if (link_rc != 0) {
                printf("HGCC device link failed: %s\n", link_output.c_str());
                MOONEP_HOST_ASSERT(false and "HGCC device link failed");
            }
        }

        if (get_env<int>("MOONEP_JIT_DEBUG") or get_env<int>("MOONEP_JIT_PTXAS_VERBOSE"))
            printf("%s", output.c_str());
    }
};

inline std::filesystem::path Compiler::library_root_path;
inline std::filesystem::path Compiler::library_include_path;
inline std::filesystem::path Compiler::cutlass_include;

static auto compiler = LazyInit<Compiler>([]() { return std::make_shared<Compiler>(); });

}  // namespace moonep::jit
