"""
MoonEP dispatch epilogue — host wrapper for the C++/JIT kernel.

In-place duplicate expansion on the local NVL shard after dispatch: for each
duplicate group the primary row (the only copy dispatch sent over NVLink) is
fanned out to every duplicate slot of the same shard. The reverse reduction for
the combine direction lives in ``moonep/combine_prologue.py``.

Runs entirely on local memory (no cross-rank barrier). It must be launched after
the dispatch kernel on the same stream, since dispatch's exit
cross_rank_barrier publishes the remote NVL writes this kernel reads.
"""

import torch

from moonep._cxx_backend import ensure_jit
from moonep.planning import MoonEPCommPlan


def _check_epilogue_plan(
    ctx: dict,
    plan: MoonEPCommPlan,
    dev: torch.device,
) -> None:
    NvS = int(ctx['NvS'])
    assert isinstance(plan, MoonEPCommPlan)
    assert plan.NvS == NvS, f"plan.NvS must match ctx NvS={NvS}, got {plan.NvS}"

    def _check_tensor(t: torch.Tensor, name: str, shape: tuple[int, ...]) -> None:
        assert t.dtype == torch.int32 and t.is_contiguous(), \
            f"{name} must be contiguous int32"
        assert tuple(t.shape) == shape, \
            f"{name} must be shape {shape}, got {tuple(t.shape)}"
        assert t.device == dev, \
            f"{name} must be on {dev}, got {t.device}"

    _check_tensor(plan.dup_groups, "dup_groups", (NvS, 3))
    _check_tensor(plan.dup_loffs, "dup_loffs", (NvS,))
    _check_tensor(plan.dup_counts, "dup_counts", (2,))


def launch_dispatch_epilogue(
    ctx: dict,
    plan: MoonEPCommPlan,
    *,
    pdl_launch: bool = False,
):
    """Expand duplicate rows in place on the local NVL shard.

    Must run after ``launch_dispatch`` on the same stream: dispatch's exit
    cross_rank_barrier publishes the remote NVL writes this kernel reads.
    Consumes the plan-owned ``dup_groups`` / ``dup_loffs`` / ``dup_counts``
    (``dup_counts[0]`` is read on device — no host synchronization).
    """
    H = int(ctx['H'])
    NvS = int(ctx['NvS'])
    num_sms = int(ctx['num_sms_dedup'])
    dev = ctx['hidden_buf_local'].device
    device_index = dev.index

    assert ctx['H'] % 8 == 0, "H must be multiple of 8 for 16-B bulk-copy alignment"
    assert ctx['hidden_buf_local'].dtype == torch.bfloat16 and \
        ctx['hidden_buf_local'].is_contiguous()
    assert ctx['hidden_buf_local'].is_cuda, "hidden_buf_local must be a CUDA tensor"
    assert tuple(ctx['hidden_buf_local'].shape) == (NvS, H), \
        f"hidden_buf_local must be shape ({NvS}, {H}), " \
        f"got {tuple(ctx['hidden_buf_local'].shape)}"
    assert device_index is not None, "dispatch epilogue requires a CUDA device"
    _check_epilogue_plan(ctx, plan, dev)

    from moonep import _C

    ensure_jit()
    _C.launch_dispatch_epilogue_cxx(
        ctx['hidden_buf_local'], plan.dup_groups, plan.dup_loffs,
        plan.dup_counts, H, NvS, num_sms, bool(pdl_launch),
    )
