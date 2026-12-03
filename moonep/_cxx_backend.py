"""Shared plumbing for the C++/JIT kernel backend.

All MoonEP kernels are compiled at runtime by the JIT in ``csrc/jit`` from the
device sources in ``csrc/impls``. This module owns the one-time JIT
initialization that tells the compiler where the staged headers, the PPU
toolkit and (optionally) the CUTLASS C++ headers live.
"""

import os
import torch

_JIT_INITED = False


def ensure_jit() -> None:
    """Initialize the runtime JIT compiler once per process.

    Idempotent and cheap after the first call; every kernel launcher calls it
    before its first launch so importing ``moonep`` stays side-effect free.
    """
    global _JIT_INITED
    if _JIT_INITED:
        return

    from torch.utils.cpp_extension import PPU_HOME as SDK_HOME

    from moonep import _C

    # Headers are staged into moonep/include/moonep/{common,impls} at build
    # time (see setup.py) so an installed wheel is self-contained.
    library_root = os.path.dirname(os.path.abspath(__file__))
    sdk_home = SDK_HOME
    ppu_home = (os.environ.get("PPU_SDK") or os.environ.get("PPU_PATH")
               or (SDK_HOME if getattr(torch.version, "sail", None) is not None else None)
               or "/usr/local/PPU_SDK")
    cutlass_include = os.environ.get("MOONEP_CUTLASS_INCLUDE", "")

    _C.init_jit(library_root, sdk_home, ppu_home, cutlass_include)
    _JIT_INITED = True
