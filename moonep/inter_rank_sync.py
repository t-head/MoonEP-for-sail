"""
MoonEP inter-rank sync — host wrapper for the C++/JIT kernel.

A single-CTA cross-rank barrier over the shared meta_buf barrier slots, used to
align EP ranks immediately before launching planning so planning/communication
timings are less affected by CPU-side or upstream stream skew.
"""

import torch

from moonep._cxx_backend import ensure_jit


def launch_inter_rank_sync(ctx: dict) -> None:
    """Launch the pre-planning inter-rank sync kernel on the current stream."""
    assert ctx['meta_buf'].dtype == torch.int32 and ctx['meta_buf'].is_contiguous()

    from moonep import _C

    ensure_jit()
    _C.launch_inter_rank_sync_cxx(
        ctx['meta_buf'],
        ctx['grid_sync_bar'],
        int(ctx['R']),
        int(ctx['meta_chunk_padded']),
        int(ctx['rank']),
        int(ctx['BARRIER_OFF']),
    )
