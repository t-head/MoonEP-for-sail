"""
moonep build script. Compiles the HGGC extension `moonep._C` (the pybind11
module living in csrc/bindings.cu) into the `moonep` package so it can be
imported as `from moonep import _C` after either:

  pip install -e .                              # editable install (preferred)

or, for a quick in-place build without installing:

  python setup.py build_ext --inplace

The .so lands at `moonep/_C.<abi-tag>.so`.

Only the thin host/pybind layer is built ahead of time. The kernels themselves
live as HGGC C++ templates in csrc/impls and are compiled at runtime by the JIT
in csrc/jit (HGCC per specialization, cached under ~/.moonep), so this build
does not need to enumerate kernel specializations.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import torch


from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CppExtension
from torch.utils.cpp_extension import PPU_HOME as SDK_HOME


REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
PCCL_HOME = os.environ.get("PCCL_HOME")
if PCCL_HOME:
    PCCL_INCLUDE_DIR = os.path.join(PCCL_HOME, "include")
    PCCL_LIBRARY = os.path.join(PCCL_HOME, "lib", "libpccl.so")
else:
    PCCL_INCLUDE_DIR = "/usr/local/pccl/include"
    PCCL_LIBRARY = "/usr/local/pccl/lib/libpccl.so"
PPU_SDK_ROOT = (os.environ.get("PPU_SDK") or os.environ.get("PPU_PATH")
               or (SDK_HOME if getattr(torch.version, "sail", None) is not None else None)
               or "/usr/local/PPU_SDK")
PPU_SDK_INCLUDE_DIR = os.path.join(PPU_SDK_ROOT, "include")
PPU_TARGET_INCLUDE_DIR = os.path.join(PPU_SDK_ROOT, "targets", "x86_64-linux", "include")
PPU_TARGET_LIBRARY_DIR = os.path.join(PPU_SDK_ROOT, "targets", "x86_64-linux", "lib")


def shared_library_name(path: str) -> str:
    """从 lib*.so 路径提取 -l 名称，避免嵌入绝对路径。"""
    filename = os.path.basename(path)
    match = re.fullmatch(r"lib(.+)\.so", filename)
    if match is None:
        raise ValueError(f"Unsupported shared library filename: {filename}")
    return match.group(1)


def detect_hggc_version() -> tuple[int, int, int]:
    """Mirror PCCL's hgcc --version, then PPU_SDK-path fallback."""
    hgcc = os.path.join(PPU_SDK_ROOT, "bin", "hgcc")
    if os.path.isfile(hgcc):
        try:
            result = subprocess.run(
                [hgcc, "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=5,
                check=False,
            )
            match = re.search(
                r"version\s+(\d+)\.(\d+)(?:\.(\d+))?",
                result.stdout,
                flags=re.IGNORECASE,
            )
            if result.returncode == 0 and match:
                return tuple(int(value or 0) for value in match.groups())
        except (OSError, subprocess.SubprocessError):
            pass

    match = re.search(r"PPU_SDK_v*(\d+)\.(\d+)(?:\.(\d+))?", PPU_SDK_ROOT)
    if match:
        return tuple(int(value or 0) for value in match.groups())
    return 0, 0, 0


HGGC_MAJOR, HGGC_MINOR, HGGC_PATCH = detect_hggc_version()
HGGC_VERSION_CODE = HGGC_MAJOR * 10000 + HGGC_MINOR * 100 + HGGC_PATCH
HGGC_HAS_OKI = HGGC_VERSION_CODE >= 20200

LTOKI_HEADER = next(
    (
        path
        for path in (
            os.path.join(PPU_SDK_INCLUDE_DIR, "lt_oki.h"),
            os.path.join(PPU_TARGET_INCLUDE_DIR, "lt_oki.h"),
        )
        if os.path.isfile(path)
    ),
    None,
)
LTOKI_LIBRARY = next(
    (
        path
        for path in (
            os.path.join(PPU_TARGET_LIBRARY_DIR, "liblt_oki.so"),
            os.path.join(PPU_SDK_ROOT, "lib", "liblt_oki.so"),
        )
        if os.path.isfile(path)
    ),
    None,
)
HGGCRT_LIBRARY = next(
    (
        path
        for path in (
            os.path.join(PPU_SDK_ROOT, "lib", "libhggc_wrapper.so"),
            os.path.join(PPU_SDK_ROOT, "lib", "libhggcrt.13.0.so"),
        )
        if os.path.isfile(path)
    ),
    None,
)
HAS_LTOKI_FILES = (
    LTOKI_HEADER is not None
    and LTOKI_LIBRARY is not None
    and HGGCRT_LIBRARY is not None
)
HAS_LTOKI = HGGC_HAS_OKI and HAS_LTOKI_FILES

# Device headers that the runtime JIT compiles against. They must be reachable
# as `<moonep/common/...>` / `<moonep/impls/...>` from the include root that
# `_C.init_jit(library_root, ...)` derives (`<moonep package>/include`), so they
# are staged out of csrc/ into the package at build time and shipped as
# package_data.
_JIT_HEADER_DIRS = ("common", "impls")


def stage_jit_headers() -> None:
    include_root = os.path.join(REPO_ROOT, "moonep", "include", "moonep")
    for sub in _JIT_HEADER_DIRS:
        src = os.path.join(REPO_ROOT, "csrc", sub)
        dst = os.path.join(include_root, sub)
        if not os.path.isdir(src):
            continue
        os.makedirs(dst, exist_ok=True)
        for name in os.listdir(src):
            if name.endswith((".cuh", ".h", ".hpp")):
                shutil.copy2(os.path.join(src, name), os.path.join(dst, name))


class BuildExtensionWithHeaders(BuildExtension):
    """Stage the JIT device headers before building the extension."""

    def run(self):
        stage_jit_headers()
        super().run()


# Also stage on plain `pip install`/sdist paths where build_ext may not run first.
stage_jit_headers()

hgcc_flags = [
    "-arch=ppu_10",
    "-O3",
    "-dopt",
    "3",
    "--use_fast_math",
    "-std=c++20",
    "--expt-extended-lambda",
    "--expt-relaxed-constexpr",
    "-forward-unknown-to-host-compiler",
    "-Xcompiler=-Wno-psabi",
    "-Xcompiler=-fno-strict-aliasing",
    "-DNDEBUG",
    "-lineinfo",
    "-ftemplate-backtrace-limit=0",
    "-D__HGGC_NO_HALF_OPERATORS__",
    "-D__HGGC_NO_HALF_CONVERSIONS__",
    "-D__HGGC_NO_BFLOAT16_CONVERSIONS__",
    "-D__HGGC_NO_HALF2_OPERATORS__",
]
compat_header = Path(torch.__file__).resolve().parent / ".ppu_compat" / "compatible_wrapper.h"
if getattr(torch.version, "sail", None) is not None and compat_header.is_file():
    hgcc_flags.extend(["-include", str(compat_header)])

cxx_flags = [
    "-O3",
    "-fno-strict-aliasing",
    "-Wno-psabi",
    f"-I{PCCL_INCLUDE_DIR}",
    f"-idirafter{PPU_SDK_INCLUDE_DIR}",
]

shared_libraries = [PCCL_LIBRARY]
if HAS_LTOKI:
    cxx_flags.extend([
        "-DMOONEP_HAS_LTOKI_HOST",
        f"-I{PPU_SDK_INCLUDE_DIR}",
        f"-I{PPU_TARGET_INCLUDE_DIR}",
    ])
    shared_libraries.extend([LTOKI_LIBRARY, HGGCRT_LIBRARY])

library_dirs = list(dict.fromkeys([
    *(os.path.dirname(path) for path in shared_libraries),
    *(os.path.join(SDK_HOME, name) for name in ("lib", "lib64")
      if os.path.isdir(os.path.join(SDK_HOME, name))),
]))
libraries = ["hg_wrapper", "hggc_wrapper", "torch_cuda", "c10_cuda",
             *(shared_library_name(path) for path in shared_libraries)]


ext_modules = [
    CppExtension(
        name="moonep._C",
        sources=[
            os.path.join("csrc", "bindings.cu"),
            os.path.join("csrc", "dispatch_strategy.cc"),
            os.path.join("csrc", "prefetch_ltoki.cc"),
        ],
        include_dirs=[
            os.path.join(REPO_ROOT, "csrc"),
            os.path.join(SDK_HOME, "include"),
        ],
        libraries=libraries,
        library_dirs=library_dirs,
        extra_compile_args={
            "cxx": cxx_flags,
            "nvcc": hgcc_flags,
        },
    ),
]


setup(
    name="moonep",
    version="0.1.0",
    packages=find_packages(include=["moonep", "moonep.*"]),
    package_data={"moonep": ["include/moonep/*/*.cuh"]},
    include_package_data=True,
    # No Python kernel-DSL dependency: every kernel is an HGGC C++ source under
    # csrc/impls compiled at runtime by the JIT in csrc/jit. torch is required
    # but intentionally not pinned here so an existing install is never
    # disturbed.
    install_requires=[],
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtensionWithHeaders},
)
