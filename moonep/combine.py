"""
MoonEP combine — host wrapper for the C++/JIT kernel.

Gathers this rank's tokens back from the peer ranks' NVL shards and K-sums them
into a token-major ``[S, H]`` output. Also serves as dispatch bwd (summing each
token's K dispatched grad copies).

``launch_combine`` pulls back only the deduped payload rows (``dst >= 0``);
duplicate entries are pre-reduced into their primary slot by the combine
prologue on the destination rank (``moonep/combine_prologue.py``). The kernel
runs a cross-rank publish barrier at entry before reading peer ranks' staged
NVL rows.
"""

import torch

from moonep._cxx_backend import ensure_jit

# The kernel accumulates with 128 threads owning H / 128 fp32 registers each,
# matching the CuTe DSL ACC-warp layout (and hence its numerics).
ACC_THREADS = 128


def launch_combine(
    ctx: dict,
    output_sh,
    dst,
    output_sk=None,
    *,
    pdl_launch: bool = False,
):
    """Launch the combine kernel.

    Args:
        output_sh: [S, H] bf16 output buffer to receive the per-token
            accumulated result.
        dst: [N=S*K] int32 routing offsets (must match the dispatch that
            populated hidden_buf / weights_buf). Non-negative entries encode
            ``dest_rank * NvS + local_offset`` and are pulled and accumulated.
            Negative entries encode the same raw destination as
            ``-raw_dst - 1`` (duplicate top-k entries, pre-reduced into the
            primary slot by the combine prologue): the hidden path skips
            them, the weights gather decodes and reads them as usual.
        output_sk: [S, K] fp32 buffer to receive gathered route weights, or
            None to skip the weights gather (a placeholder tensor is passed to
            satisfy the non-null pointer constraint; the kernel ignores it when
            with_weights=False).
    """
    with_weights = output_sk is not None
    if not with_weights:
        # Placeholder; kernel will not dereference.
        output_sk = dst

    assert output_sh.dtype == torch.bfloat16 and output_sh.is_contiguous(), \
        "output_sh must be contiguous bf16"
    assert dst.dtype == torch.int32 and dst.is_contiguous(), \
        "dst must be contiguous int32"
    assert ctx['hidden_buf'].dtype == torch.bfloat16 and ctx['hidden_buf'].is_contiguous()
    assert ctx['meta_buf'].dtype == torch.int32 and ctx['meta_buf'].is_contiguous()
    if with_weights:
        assert output_sk.dtype == torch.float32 and output_sk.is_contiguous(), \
            "output_sk must be contiguous fp32"
    assert ctx['H'] % ACC_THREADS == 0, \
        f"H must be a multiple of ACC_THREADS={ACC_THREADS} " \
        "(also covers the 16-B bulk-copy alignment requirement)"

    H = int(ctx['H'])
    R = int(ctx['R'])
    S = int(ctx['S'])
    K = int(ctx['K'])
    NvS = int(ctx['NvS'])
    NvS_padded = int(ctx['NvS_padded'])
    meta_stride = int(ctx['meta_chunk_padded'])
    num_sms = int(ctx['num_sms'])

    # int32 view onto fp32 output_sk so the kernel always sees an int32 ptr
    # (a 4-byte gather, no fp32 arithmetic).
    sk_int = output_sk.view(torch.int32) if with_weights else output_sk

    from moonep import _C

    ensure_jit()
    _C.launch_combine_cxx(
        output_sh, sk_int, ctx['hidden_buf'], ctx['meta_buf'], dst,
        ctx['combine_counters'],
        H, R, S, K, NvS, NvS_padded, meta_stride, num_sms,
        int(ctx['rank']), int(ctx['WEIGHTS_OFF']), int(ctx['BARRIER_OFF']),
        with_weights, bool(pdl_launch),
    )
