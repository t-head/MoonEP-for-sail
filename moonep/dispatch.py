"""
MoonEP dispatch — host wrapper for the C++/JIT kernel.

The kernel scatters each token row directly to its expert-grouped destination
slots on the peer ranks, scatters the per-topk route weights into the NVL meta
buffer, zero-fills the segment-padding rows of the local NVL shard (driven by
``plan.zero_fill_ranges``), and on fresh-planning paths materializes the
plan-owned dedup structures (``dup_groups`` / ``dup_loffs`` / ``dup_counts``);
plan-reuse paths keep those tensors untouched.

Dedup contract: non-negative ``dst`` entries copy the payload row. Negative
entries encode ``-raw_dst - 1`` for duplicate top-k entries; they skip the
payload copy but still scatter the corresponding weight. The in-place duplicate
expansion on the NVL shard lives in ``moonep/dispatch_epilogue.py``.
"""

import torch

from moonep._cxx_backend import ensure_jit
from moonep.constants import KIDX_BITS
from moonep.planning import MoonEPCommPlan


def _check_dedup_builder_bounds(ctx: dict) -> None:
    R = int(ctx['R'])
    S = int(ctx['S'])
    K = int(ctx['K'])
    NvS = int(ctx['NvS'])
    NvS_BITS = 32 - 1 - KIDX_BITS
    N = S * K
    int32_max = 2**31 - 1
    assert N <= NvS, (
        f"src_info NvS-stride encoding requires S*K <= NvS, got S*K={N}, NvS={NvS}"
    )
    assert R * NvS <= int32_max, (
        "src_info linear encoding requires R*NvS <= int32_max: "
        f"R={R}, NvS={NvS}, R*NvS={R * NvS}, int32_max={int32_max}"
    )
    assert K <= (1 << KIDX_BITS) - 1, (
        f"primary_packed encoding requires K <= "
        f"{(1 << KIDX_BITS) - 1}, got {K}"
    )
    assert NvS <= (1 << NvS_BITS) - 1, (
        f"primary_packed encoding requires NvS <= "
        f"{(1 << NvS_BITS) - 1}, got {NvS}"
    )
    assert K <= 32, f"kmask bitmask requires K <= 32, got {K}"


def _check_dispatch_plan(ctx: dict, hidden_sh: torch.Tensor, plan: MoonEPCommPlan) -> None:
    S = int(ctx['S'])
    K = int(ctx['K'])
    N = S * K
    R = int(ctx['R'])
    E = int(ctx['E'])
    epn = E // R
    NvS = int(ctx['NvS'])
    dev = hidden_sh.device

    assert plan.N == N, f"plan.N must be S*K={N}, got {plan.N}"
    assert plan.R == R, f"plan.R must match ctx R={R}, got {plan.R}"
    assert plan.K == K, f"plan.K must match ctx K={K}, got {plan.K}"
    assert plan.NvS == NvS, f"plan.NvS must match ctx NvS={NvS}, got {plan.NvS}"

    def _check_tensor(t: torch.Tensor, name: str, shape: tuple[int, ...]) -> None:
        assert t.dtype == torch.int32 and t.is_contiguous(), \
            f"{name} must be contiguous int32"
        assert tuple(t.shape) == shape, \
            f"{name} must be shape {shape}, got {tuple(t.shape)}"
        assert t.device == dev, \
            f"{name} must be on {dev}, got {t.device}"

    _check_tensor(plan.dst, "dst", (N,))
    _check_tensor(plan.zero_fill_ranges, "zero_fill_ranges", (2 * epn, 2))
    _check_tensor(plan.dup_groups, "dup_groups", (NvS, 3))
    _check_tensor(plan.dup_loffs, "dup_loffs", (NvS,))
    _check_tensor(plan.dup_counts, "dup_counts", (2,))


def _check_dedup_builder_tensors(ctx: dict, dev: torch.device) -> None:
    R = int(ctx['R'])
    S = int(ctx['S'])
    K = int(ctx['K'])

    def _check_scratch(name: str, numel: int) -> None:
        assert name in ctx, f"ctx missing {name}"
        t = ctx[name]
        assert t.dtype == torch.int32 and t.is_contiguous(), \
            f"{name} must be contiguous int32"
        assert t.numel() == numel, \
            f"{name} must have {numel} elements, got {t.numel()}"
        assert t.device == dev, \
            f"{name} must be on {dev}, got {t.device}"

    _check_scratch("primary_packed", R * S)
    _check_scratch("kmask", R * S)
    _check_scratch("kidx_to_loff", R * S * K)


def launch_dispatch(
    ctx: dict,
    hidden_sh,
    route_weights_sk,
    plan,
    *,
    build_dedup_map: bool = True,
    pdl_trigger: bool = False,
):
    """Launch the dispatch kernel.

    Args:
        hidden_sh: [S, H] bf16 source hidden states.
        route_weights_sk: [S, K] fp32 route weights, or None to skip the
            weights scatter (a placeholder tensor is passed to satisfy the
            non-null pointer constraint; the kernel ignores it when
            with_weights=False).
        plan: communication plan carrying ``dst``, ``zero_fill_ranges`` and
            the plan-owned dedup structures. Non-negative ``dst`` entries
            encode ``dest_rank * NvS + local_offset`` and copy the payload.
            Negative entries encode ``-raw_dst - 1`` and only scatter the
            corresponding weight.
        build_dedup_map: true only immediately after fresh planning. Reuse and
            backward paths pass false so the saved dedup structures
            (``dup_groups`` / ``dup_loffs`` / ``dup_counts``) are not rebuilt
            from stale ``src_info`` scratch. The zero-fill runs on both paths.

    The in-place duplicate expansion on the NVL shard is a separate kernel —
    call ``moonep.dispatch_epilogue.launch_dispatch_epilogue`` afterwards on the
    same stream.
    """
    assert isinstance(plan, MoonEPCommPlan)
    with_weights = route_weights_sk is not None
    if not with_weights:
        # Placeholder; kernel will not dereference.
        route_weights_sk = plan.dst

    H = int(ctx['H'])
    R = int(ctx['R'])
    S = int(ctx['S'])
    K = int(ctx['K'])
    E = int(ctx['E'])
    epn = E // R

    assert hidden_sh.dtype == torch.bfloat16 and hidden_sh.is_contiguous(), \
        "hidden_sh must be contiguous bf16"
    assert hidden_sh.is_cuda, "hidden_sh must be a CUDA tensor"
    assert tuple(hidden_sh.shape) == (S, H), \
        f"hidden_sh must be shape [S={S}, H={H}], got {tuple(hidden_sh.shape)}"
    _check_dispatch_plan(ctx, hidden_sh, plan)
    assert ctx['hidden_buf'].dtype == torch.bfloat16 and ctx['hidden_buf'].is_contiguous()
    assert ctx['hidden_buf'].device == hidden_sh.device
    assert ctx['meta_buf'].dtype == torch.int32 and ctx['meta_buf'].is_contiguous()
    assert ctx['meta_buf'].device == hidden_sh.device
    assert ctx['grid_sync_bar'].dtype == torch.int32 and ctx['grid_sync_bar'].is_contiguous()
    assert ctx['grid_sync_bar'].numel() == 1
    assert ctx['grid_sync_bar'].device == hidden_sh.device
    dispatch_counters = ctx['dispatch_counters']
    assert dispatch_counters.dtype == torch.int32 and dispatch_counters.is_contiguous()
    assert dispatch_counters.numel() == 2 and dispatch_counters.device == hidden_sh.device
    if with_weights:
        assert route_weights_sk.dtype == torch.float32 and route_weights_sk.is_contiguous(), \
            "route_weights_sk must be contiguous fp32"
        assert tuple(route_weights_sk.shape) == (S, K), \
            f"route_weights_sk must be shape [S={S}, K={K}], got {tuple(route_weights_sk.shape)}"
        assert route_weights_sk.device == hidden_sh.device
    assert ctx['H'] % 8 == 0, "H must be multiple of 8 for 16-B bulk-copy alignment"
    if build_dedup_map:
        _check_dedup_builder_bounds(ctx)
        _check_dedup_builder_tensors(ctx, hidden_sh.device)

    NvS = int(ctx['NvS'])
    NvS_padded = int(ctx['NvS_padded'])
    meta_stride = int(ctx['meta_chunk_padded'])
    SRC_INFO_OFF = int(ctx['SRC_INFO_OFF'])
    num_sms = int(ctx['num_sms'])

    # int32 view onto the fp32 weights so the kernel always sees an int32 ptr
    # (a 4-byte gather, no fp32 arithmetic).
    w_int = route_weights_sk.view(torch.int32) if with_weights else route_weights_sk
    # Builder scratch is only dereferenced on fresh-planning launches; the
    # reuse path passes a harmless placeholder to satisfy the pointer args.
    primary_packed = ctx['primary_packed'] if build_dedup_map else plan.dst
    kmask = ctx['kmask'] if build_dedup_map else plan.dst
    kidx_to_loff = ctx['kidx_to_loff'] if build_dedup_map else plan.dst

    from moonep import _C

    ensure_jit()
    _C.launch_dispatch_cxx(
        hidden_sh, ctx['hidden_buf'], w_int, plan.dst, ctx['meta_buf'],
        plan.zero_fill_ranges, ctx['grid_sync_bar'],
        primary_packed, kmask, kidx_to_loff,
        plan.dup_groups, plan.dup_loffs, plan.dup_counts, dispatch_counters,
        H, R, S, K, 2 * epn, NvS, NvS_padded, meta_stride, SRC_INFO_OFF,
        num_sms, int(ctx['rank']), int(ctx['WEIGHTS_OFF']), int(ctx['ORDER_OFF']),
        int(ctx['BARRIER_OFF']),
        with_weights, build_dedup_map, bool(pdl_trigger),
    )
