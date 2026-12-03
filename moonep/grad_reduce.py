"""MoonEP remote expert gradient reduction."""

import torch

from moonep._cxx_backend import ensure_jit

M_BLOCK = 128
N_BLOCK = 128


def launch_grad_reduce(
    local_expert_grads: torch.Tensor,
    reduce_buffers: torch.Tensor,
    experts_to_copy: torch.Tensor,
    rank: int,
    num_sms: int,
    meta_buf: torch.Tensor,
    meta_stride: int,
    barrier_off: int,
    grid_sync_bar: torch.Tensor,
) -> None:
    """Reduce all ranks' prefetch-slot gradients into local expert gradients."""
    assert local_expert_grads.dtype == torch.float32
    assert local_expert_grads.is_contiguous() and local_expert_grads.ndim == 3
    assert local_expert_grads.data_ptr() % 16 == 0
    assert reduce_buffers.dtype == torch.float32 and reduce_buffers.ndim == 4
    assert reduce_buffers[0].is_contiguous()
    assert experts_to_copy.dtype == torch.int32 and experts_to_copy.is_contiguous()
    assert experts_to_copy.ndim == 2

    epn, H, Hp = (int(x) for x in local_expert_grads.shape)
    R = int(reduce_buffers.shape[0])
    assert tuple(reduce_buffers.shape[1:]) == (epn, H, Hp)
    assert tuple(experts_to_copy.shape) == (R, epn)
    assert 0 <= int(rank) < R
    assert H % M_BLOCK == 0 and Hp % N_BLOCK == 0
    assert isinstance(num_sms, int) and num_sms > 0

    device_index = local_expert_grads.device.index
    assert device_index is not None
    assert reduce_buffers.device.index == device_index
    assert experts_to_copy.device.index == device_index
    assert meta_buf.device.index == device_index
    assert grid_sync_bar.device.index == device_index
    assert meta_buf.dtype == torch.int32 and meta_buf.is_contiguous()
    assert grid_sync_bar.dtype == torch.int32 and grid_sync_bar.is_contiguous()
    assert grid_sync_bar.numel() == 1

    rank_stride = int(reduce_buffers.stride(0))
    rank_numel = reduce_buffers[0].numel()
    assert rank_stride >= rank_numel
    assert reduce_buffers.data_ptr() % 16 == 0
    assert rank_stride * reduce_buffers.element_size() % 16 == 0
    end = reduce_buffers.storage_offset() + (R - 1) * rank_stride + rank_numel
    assert end * reduce_buffers.element_size() <= reduce_buffers.untyped_storage().nbytes()

    from moonep import _C

    ensure_jit()
    _C.launch_grad_reduce_cxx(
        local_expert_grads,
        reduce_buffers,
        experts_to_copy,
        meta_buf,
        grid_sync_bar,
        epn,
        H,
        Hp,
        R,
        rank_stride,
        int(meta_stride),
        int(num_sms),
        int(rank),
        int(barrier_off),
    )
