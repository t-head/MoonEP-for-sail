"""MoonEP planning — host wrapper for the C++/JIT planning kernel.

A single cooperative grid launch (num_sms blocks) runs Phase A/B/C/D in one
kernel and produces the canonical ``dst`` (with negative encoding for
duplicates), cu_seqlens, experts_to_copy, zero_fill_ranges and remote_stats.
Fresh dispatch then builds the plan-owned dedup structures from ``dst`` and
the ``src_info`` scratch; plan reuse reuses these structures directly.
Inter-block sync uses a software grid barrier (cooperative launch keeps all
blocks resident); cross-rank sync uses a system-scope atomic self-resetting
barrier on the NVLink meta_buf.

The device implementation lives in ``csrc/impls/planning.cuh`` and is compiled
at runtime by the JIT in ``csrc/jit``.
"""

from dataclasses import dataclass

import torch

from moonep._cxx_backend import ensure_jit
from moonep.constants import KIDX_BITS


@dataclass(frozen=True, slots=True)
class MoonEPCommPlan:
    dst: torch.Tensor
    experts_to_copy: torch.Tensor
    zero_fill_ranges: torch.Tensor
    remote_stats: torch.Tensor
    N: int
    R: int
    E: int
    NvS: int
    K: int

    # Dedup structures written by the dispatch builder and consumed by the
    # dispatch epilogue / combine prologue. dup_counts = [n_groups, n_dup_loffs];
    # only the compact prefix of dup_groups/dup_loffs is valid, and the ordering
    # is decided by the builder's atomicAdd — not guaranteed to be stable.
    dup_groups: torch.Tensor
    dup_loffs: torch.Tensor
    dup_counts: torch.Tensor

    def __post_init__(self) -> None:
        N = int(self.N)
        R = int(self.R)
        E = int(self.E)
        epn = E // R
        NvS = int(self.NvS)
        assert self.dst.dtype == torch.int32 and self.dst.is_contiguous()
        assert self.dst.numel() == N
        assert self.experts_to_copy.dtype == torch.int32 and self.experts_to_copy.is_contiguous()
        assert tuple(self.experts_to_copy.shape) == (R, epn)
        assert self.remote_stats.dtype == torch.int32 and self.remote_stats.is_contiguous()
        assert tuple(self.remote_stats.shape) == (2,)
        assert self.zero_fill_ranges.dtype == torch.int32 and self.zero_fill_ranges.is_contiguous()
        assert tuple(self.zero_fill_ranges.shape) == (2 * epn, 2)
        assert self.dup_groups.dtype == torch.int32 and self.dup_groups.is_contiguous()
        assert tuple(self.dup_groups.shape) == (NvS, 3)
        assert self.dup_loffs.dtype == torch.int32 and self.dup_loffs.is_contiguous()
        assert tuple(self.dup_loffs.shape) == (NvS,)
        assert self.dup_counts.dtype == torch.int32 and self.dup_counts.is_contiguous()
        assert tuple(self.dup_counts.shape) == (2,)

    def clone(self) -> "MoonEPCommPlan":
        return type(self)(
            dst=self.dst.clone(),
            experts_to_copy=self.experts_to_copy.clone(),
            zero_fill_ranges=self.zero_fill_ranges.clone(),
            remote_stats=self.remote_stats.clone(),
            dup_groups=self.dup_groups.clone(),
            dup_loffs=self.dup_loffs.clone(),
            dup_counts=self.dup_counts.clone(),
            N=self.N,
            R=self.R,
            E=self.E,
            NvS=self.NvS,
            K=self.K,
        )


# ============================================================
# Compile-time constants (mirrored in csrc/impls/planning_common.cuh)
# ============================================================
BLOCK_SIZE_P2 = 2048
BLOCK_DIM_P2 = 512
ITEMS_PER_THREAD_P2 = BLOCK_SIZE_P2 // BLOCK_DIM_P2  # 4


def ceil_div(x, y):
    return (x + y - 1) // y


def align_up(x, alignment):
    return ceil_div(x, alignment) * alignment


def ceil_pow2(x):
    return 1 << (x - 1).bit_length()


def _round4(n):
    return (n + 3) & ~3


def allocate_planning_outputs(ctx: dict):
    """Allocate a ``(MoonEPCommPlan, cu_seqlens)`` pair on the current stream.

    The plan-owned dedup tensors are allocated here so the returned plan is
    complete, but fresh planning leaves their contents for the dispatch builder
    to materialize.
    """
    E = ctx['E']
    R = ctx['R']
    epn = E // R
    S = ctx['S']
    K = ctx['K']
    N = S * K
    NvS = ctx['NvS']
    dev = ctx['meta_buf'].device

    # Kernel grid-stride writes get vectorized (up to 4×int32 = 16B).
    # Over-allocate output tensors to a multiple of 4 and then slice, avoiding
    # an out-of-bounds full-vector write at the tail (returned shapes unchanged).
    dst = torch.empty(_round4(N), dtype=torch.int32, device=dev)[:N]
    cu_seqlens = torch.empty(_round4(2 * epn), dtype=torch.int32, device=dev)[:2 * epn]
    experts_to_copy = torch.empty(_round4(R * epn), dtype=torch.int32, device=dev)[
        :R * epn
    ].view(R, epn)
    zero_fill_ranges = torch.empty(
        _round4(4 * epn), dtype=torch.int32, device=dev
    )[:4 * epn].view(2 * epn, 2)
    remote_stats = torch.empty(_round4(2), dtype=torch.int32, device=dev)[:2]
    dup_groups = torch.empty(
        _round4(NvS * 3), dtype=torch.int32, device=dev
    )[:NvS * 3].view(NvS, 3)
    dup_loffs = torch.empty(_round4(NvS), dtype=torch.int32, device=dev)[:NvS]
    dup_counts = torch.empty(_round4(2), dtype=torch.int32, device=dev)[:2]

    plan = MoonEPCommPlan(
        dst=dst,
        experts_to_copy=experts_to_copy,
        zero_fill_ranges=zero_fill_ranges,
        remote_stats=remote_stats,
        dup_groups=dup_groups,
        dup_loffs=dup_loffs,
        dup_counts=dup_counts,
        N=N,
        R=R,
        E=E,
        NvS=NvS,
        K=K,
    )
    return plan, cu_seqlens


def _check_planning_outputs(ctx: dict, cu_seqlens, plan) -> None:
    assert isinstance(plan, MoonEPCommPlan)
    E = ctx['E']
    R = ctx['R']
    epn = E // R
    assert plan.N == ctx['S'] * ctx['K']
    assert plan.R == R
    assert plan.E == E
    assert plan.NvS == ctx['NvS']
    assert plan.K == ctx['K']
    assert cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous()
    assert tuple(cu_seqlens.shape) == (2 * epn,)


def _check_dedup_encoding_bounds(ctx: dict) -> None:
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
    assert R <= 128, (
        f"dst duplicate canonicalization rank bitset requires R <= 128, got {R}"
    )
    assert K <= (1 << KIDX_BITS) - 1, (
        f"primary_packed encoding requires K <= {(1 << KIDX_BITS) - 1}, got {K}"
    )
    assert NvS <= (1 << NvS_BITS) - 1, (
        f"primary_packed encoding requires NvS <= {(1 << NvS_BITS) - 1}, got {NvS}"
    )
    assert K <= 32, f"kmask bitmask requires K <= 32, got {K}"


def _launch_planning_kernel(ctx, topk, tpe, dst, cu_seqlens,
                            experts_to_copy, zero_fill_ranges, remote_stats):
    from moonep import _C

    ensure_jit()
    _C.launch_planning_cxx(
        tpe, topk, ctx['meta_buf'], dst, cu_seqlens,
        experts_to_copy, zero_fill_ranges, remote_stats,
        ctx['alloc'], ctx['group_tokens'], ctx['z'], ctx['local_hist'],
        ctx['grid_sync_bar'],
        int(ctx['R']), int(ctx['E']), int(ctx['S']), int(ctx['K']),
        int(ctx['NvS_capacity']), int(ctx['NvS']), int(ctx['num_vblocks']),
        int(ctx['meta_chunk_padded']),
        int(ctx['TPE_OFF']), int(ctx['PLAN_OFF']), int(ctx['BARRIER_OFF']),
        int(ctx['TOPK0_OFF']), int(ctx['ORDER_OFF']), int(ctx['ORDER0_OFF']),
        int(ctx['token_padding']), int(ctx['num_sms']), int(ctx['rank']),
    )


def launch_planning(
    ctx: dict,
    topk_experts_flat,
    tokens_per_expert,
    cu_seqlens,
    plan,
) -> None:
    """Run the planning kernel; may reuse caller-allocated output objects.

    Results are written in-place into ``plan.dst``, ``plan.experts_to_copy``,
    ``plan.zero_fill_ranges``, ``plan.remote_stats`` and ``cu_seqlens``.
    The plan-owned dedup structures are materialized in the fresh dispatch
    builder; the reuse path with an existing plan reuses these tensors
    directly.
    """
    _check_planning_outputs(ctx, cu_seqlens, plan)
    _check_dedup_encoding_bounds(ctx)

    _launch_planning_kernel(
        ctx, topk_experts_flat, tokens_per_expert,
        plan.dst, cu_seqlens, plan.experts_to_copy,
        plan.zero_fill_ranges, plan.remote_stats,
    )
