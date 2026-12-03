#pragma once

// MoonEP JIT public init entry, registered into the pybind `_C` module. Python
// calls `_C.init_jit(library_root, sdk_home, ppu_home, cutlass_include)` before first launch.

#include <pybind11/pybind11.h>
#include <cstdio>
#include <exception>
#include <string>

#include "compiler.hpp"
#include "kernel_runtime.hpp"

namespace moonep::jit {

// Fatal paths here end in std::abort(), which does not flush stdio. Under
// torchrun the per-rank stderr is a file and therefore block buffered, so
// without this any diagnostic printed just before aborting is lost — including
// the C++ runtime's own "terminate called after throwing ..." message, which
// turns an ordinary uncaught exception into a silent SIGABRT.
inline void make_diagnostics_unbuffered() {
    setvbuf(stderr, nullptr, _IONBF, 0);
    std::set_terminate([]() {
        if (auto e = std::current_exception()) {
            try {
                std::rethrow_exception(e);
            } catch (const std::exception& ex) {
                fprintf(stderr, "MoonEP JIT terminating on uncaught exception: %s\n",
                        ex.what());
            } catch (...) {
                fprintf(stderr, "MoonEP JIT terminating on unknown exception\n");
            }
        } else {
            fprintf(stderr, "MoonEP JIT terminating (no active exception)\n");
        }
        fflush(stderr);
        std::abort();
    });
}

inline void init(const std::string& library_root_path,
                 const std::string& sdk_home_path_by_python,
                 const std::string& ppu_home_path_by_python,
                 const std::string& cutlass_include_by_python) {
    make_diagnostics_unbuffered();
    Toolchain::prepare_init(sdk_home_path_by_python, ppu_home_path_by_python);
    Compiler::prepare_init(library_root_path, cutlass_include_by_python);
}

inline void register_apis(pybind11::module_& m) {
    m.def("init_jit", &init,
          pybind11::arg("library_root_path"),
          pybind11::arg("sdk_home"),
          pybind11::arg("ppu_home"),
          pybind11::arg("cutlass_include") = std::string(""));
}

}  // namespace moonep::jit
