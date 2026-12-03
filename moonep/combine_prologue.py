"""
MoonEP combine prologue — host wrapper for the C++/JIT kernel.

In-place duplicate accumulation on the local NVL shard before combine: for each
duplicate group the primary row and its duplicate rows are summed in fp32 and
the result is stored back into the primary row. The dispatch epilogue fans a
primary out to its duplicates; this kernel is the reverse reduction for the
combine direction.

The caller stages the combine input into the NVL shard first
(``zero_copy=False`` copies the user tensor in with ``tensor.copy_``;
``zero_copy=True`` requires the FFN output to already alias the shard).

This kernel only stages the local rank's combine inputs and has no cross-rank
barrier. Launch it immediately before ``launch_combine`` on the same stream; the
combine kernel performs the cross-rank publish barrier at entry before consuming
peer ranks' staged rows.
"""

import torch

from moonep._cxx_backend import ensure_jit
from moonep.planning import MoonEPCommPlan

# The kernel accumulates with 128 threads owning H / 128 fp32 registers each,
# matching the CuTe DSL ACC-warp layout (and hence its numerics).
ACC_THREADS = 128


def _check_prologue_plan(ctx: dict, plan: MoonEPCommPlan, dev: torch.device) -> None:
    assert isinstance(plan, MoonEPCommPlan), "plan must be a MoonEPCommPlan"
    NvS = int(ctx['NvS'])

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


def launch_combine_prologue(
    ctx: dict,
    plan: MoonEPCommPlan,
    *,
    pdl_trigger: bool = False,
):
    """Accumulate duplicate rows into their primary row on the NVL shard.

    Must run after the combine input has been staged into
    ``ctx['hidden_buf_local']`` and before ``launch_combine`` on the same
    stream. Consumes the plan-owned ``dup_groups`` / ``dup_loffs`` /
    ``dup_counts`` from a fresh dispatch builder (reuse paths pass the saved
    tensors unchanged).
    """
    H = int(ctx['H'])
    NvS = int(ctx['NvS'])
    num_sms = int(ctx['num_sms_dedup'])
    dev = ctx['hidden_buf_local'].device
    device_index = dev.index

    assert H % ACC_THREADS == 0, \
        f"H must be a multiple of ACC_THREADS={ACC_THREADS} " \
        "(also covers the 16-B bulk-copy alignment requirement)"
    assert ctx['hidden_buf_local'].dtype == torch.bfloat16 and \
        ctx['hidden_buf_local'].is_contiguous()
    assert ctx['hidden_buf_local'].is_cuda, "hidden_buf_local must be a CUDA tensor"
    assert tuple(ctx['hidden_buf_local'].shape) == (NvS, H), \
        f"hidden_buf_local must be shape ({NvS}, {H}), " \
        f"got {tuple(ctx['hidden_buf_local'].shape)}"
    assert device_index is not None, "combine prologue requires a CUDA device"
    assert plan.K <= 32, \
        "combine prologue's duplicate expansion covers dup_count <= 31; " \
        f"got K={plan.K}"
    _check_prologue_plan(ctx, plan, dev)

    from moonep import _C

    ensure_jit()
    _C.launch_combine_prologue_cxx(
        ctx['hidden_buf_local'], plan.dup_groups, plan.dup_loffs,
        plan.dup_counts, H, NvS, num_sms, bool(pdl_trigger),
    )
