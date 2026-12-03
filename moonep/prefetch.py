"""MoonEP fused owner-push expert-weight prefetch."""

from collections.abc import Sequence

import torch

from moonep._cxx_backend import ensure_jit

M_BLOCK = 128
N_BLOCK = 128
_ELEM_TYPES = {
    torch.bfloat16: 2,
    torch.int8: 1,
    torch.uint8: 1,
    torch.float8_e4m3fn: 1,
    torch.float8_e5m2: 1,
}
_QUANTIZED_ELEM_TYPES = tuple(
    dtype for dtype in _ELEM_TYPES if dtype != torch.bfloat16
)


def prefetch_retile_nbytes(per_expert_nbytes: int) -> int:
    tile = M_BLOCK * N_BLOCK
    return (per_expert_nbytes + tile - 1) // tile * tile


def retile_for_prefetch(t: torch.Tensor) -> torch.Tensor:
    assert t.is_contiguous(), "retile_for_prefetch requires a contiguous tensor"
    n = int(t.shape[0])
    per_expert = t.nbytes // n if n else 0
    tile = M_BLOCK * N_BLOCK
    assert per_expert % tile == 0, (
        f"retile_for_prefetch: per-expert extent {per_expert} bytes is not a "
        f"multiple of {tile}; allocate {prefetch_retile_nbytes(per_expert)} "
        f"bytes per expert instead"
    )
    return t.view(torch.uint8).reshape(n, M_BLOCK, -1)


def _validate_rank_strided_pair(local, pool, epn, R, dtype, device_index):
    assert local.dtype == dtype and local.is_contiguous()
    assert local.ndim >= 1 and int(local.shape[0]) == epn
    assert local.data_ptr() % 16 == 0
    assert pool.dtype == dtype and pool.ndim == local.ndim + 1
    assert tuple(pool.shape[:2]) == (R, epn)
    assert tuple(pool.shape[2:]) == tuple(local.shape[1:])
    assert pool[0].is_contiguous()
    rank_numel = pool[0].numel()
    rank_stride = int(pool.stride(0))
    assert rank_stride >= rank_numel
    assert pool.data_ptr() % 16 == 0
    assert rank_stride * pool.element_size() % 16 == 0
    end = pool.storage_offset() + (R - 1) * rank_stride + rank_numel
    assert end * pool.element_size() <= pool.untyped_storage().nbytes()
    assert local.device.index == device_index and pool.device.index == device_index
    return int(local[0].numel()) * local.element_size()


def _validate_prefetch_pair(local, pool, epn, R, dtype, device_index):
    _validate_rank_strided_pair(local, pool, epn, R, dtype, device_index)
    assert local.ndim == 3 and pool.ndim == 4
    H, Hp = (int(x) for x in local.shape[1:])
    assert H % M_BLOCK == 0 and Hp % N_BLOCK == 0


def _prepare_scales(scales, epn, R, device_index, weight_dtype):
    if scales is None:
        return (), ()
    assert len(scales) == 3
    assert weight_dtype in _QUANTIZED_ELEM_TYPES, (
        "prefetch scales require int8, uint8, float8_e4m3fn, or float8_e5m2 "
        f"weights; got {weight_dtype}"
    )
    locals_out = []
    pools_out = []
    for local, pool in scales:
        per_expert_nbytes = _validate_rank_strided_pair(
            local, pool, epn, R, local.dtype, device_index
        )
        assert local[0].numel() > 1, (
            "per-tensor scales are not supported by prefetch; keep them resident "
            "and index them by global expert id"
        )
        assert per_expert_nbytes % 16 == 0, (
            "prefetch block/channel scale extent must be a multiple of 16 bytes "
            f"per expert, got {per_expert_nbytes}"
        )
        # Scale semantics belong to the consuming GEMM. Prefetch only flattens
        # one block-wise or channel-wise scale tensor per weight into bytes.
        local_bytes = local.view(torch.uint8).reshape(epn, per_expert_nbytes)
        pool_bytes = pool.view(torch.uint8).as_strided(
            (R, epn, per_expert_nbytes),
            (int(pool.stride(0)) * pool.element_size(), per_expert_nbytes, 1),
        )
        locals_out.append(local_bytes)
        pools_out.append(pool_bytes)
    return tuple(locals_out), tuple(pools_out)


_PREFETCH_TENSOR_COUNTS = tuple(range(1, 7))


def _normalize_prefetch_tensor_pairs(
    local_tensors: Sequence[torch.Tensor],
    prefetch_buffers: Sequence[torch.Tensor],
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Normalize one collective's supported source/destination tensor pairs."""
    if isinstance(local_tensors, torch.Tensor) or not isinstance(
        local_tensors, Sequence
    ):
        raise TypeError("local_tensors must be a sequence of tensors")
    if isinstance(prefetch_buffers, torch.Tensor) or not isinstance(
        prefetch_buffers, Sequence
    ):
        raise TypeError("prefetch_buffers must be a sequence of tensors")
    local_tensors = tuple(local_tensors)
    prefetch_buffers = tuple(prefetch_buffers)
    assert len(local_tensors) == len(prefetch_buffers), (
        "prefetch_tensors requires equally sized tensor sequences"
    )
    assert len(local_tensors) in _PREFETCH_TENSOR_COUNTS, (
        "prefetch_tensors supports 1 to 6 tensor pairs"
    )
    return local_tensors, prefetch_buffers


def _launch_prefetch_tensors(
    local_tensors: tuple[torch.Tensor, ...],
    prefetch_buffers: tuple[torch.Tensor, ...],
    experts_to_copy: torch.Tensor,
    rank: int,
    num_sms: int,
    meta_buf: torch.Tensor,
    meta_stride: int,
    barrier_off: int,
    grid_sync_bar: torch.Tensor,
):
    """Validate and launch a specialized 1–6 tensor prefetch."""
    assert len(local_tensors) == len(prefetch_buffers)
    assert len(local_tensors) in _PREFETCH_TENSOR_COUNTS
    first_local = local_tensors[0]
    first_pool = prefetch_buffers[0]
    assert first_local.ndim >= 1 and first_pool.ndim == first_local.ndim + 1
    epn = int(first_local.shape[0])
    R = int(first_pool.shape[0])
    device_index = first_pool.device.index
    assert epn > 0 and R > 0 and device_index is not None

    for local, pool in zip(local_tensors, prefetch_buffers, strict=True):
        per_expert_nbytes = _validate_rank_strided_pair(
            local, pool, epn, R, local.dtype, device_index
        )
        assert per_expert_nbytes % 16 == 0, (
            "prefetch tensor extent must be a multiple of 16 bytes per expert, "
            f"got {per_expert_nbytes}"
        )

    assert experts_to_copy.dtype == torch.int32 and experts_to_copy.is_contiguous()
    assert tuple(experts_to_copy.shape) == (R, epn)
    assert experts_to_copy.device.index == device_index
    assert 0 <= int(rank) < R
    assert isinstance(num_sms, int) and num_sms > 0
    assert meta_buf.dtype == torch.int32 and meta_buf.is_contiguous()
    assert meta_buf.device.index == device_index
    assert grid_sync_bar.dtype == torch.int32 and grid_sync_bar.is_contiguous()
    assert grid_sync_bar.numel() == 1
    assert grid_sync_bar.device.index == device_index

    from moonep import _C

    with torch.cuda.device(device_index):
        ensure_jit()
        _C.launch_prefetch_cxx(
            list(local_tensors), list(prefetch_buffers), experts_to_copy,
            meta_buf, grid_sync_bar,
            epn, R, int(meta_stride), int(num_sms), int(rank), int(barrier_off),
        )


def launch_prefetch(
    local_weights: tuple[torch.Tensor, ...],
    prefetch_buffers: tuple[torch.Tensor, ...],
    experts_to_copy: torch.Tensor,
    rank: int,
    num_sms: int,
    meta_buf: torch.Tensor,
    meta_stride: int,
    barrier_off: int,
    grid_sync_bar: torch.Tensor,
    scales: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
):
    assert len(local_weights) == 3 and len(prefetch_buffers) == 3
    dtype = local_weights[0].dtype
    assert dtype in _ELEM_TYPES
    assert local_weights[0].ndim == 3 and prefetch_buffers[0].ndim == 4
    epn = int(local_weights[0].shape[0])
    R = int(prefetch_buffers[0].shape[0])
    device_index = prefetch_buffers[0].device.index
    assert device_index is not None

    for local, pool in zip(local_weights, prefetch_buffers, strict=True):
        _validate_prefetch_pair(local, pool, epn, R, dtype, device_index)

    assert experts_to_copy.dtype == torch.int32 and experts_to_copy.is_contiguous()
    assert tuple(experts_to_copy.shape) == (R, epn)
    assert experts_to_copy.device.index == device_index
    assert 0 <= int(rank) < R
    assert isinstance(num_sms, int) and num_sms > 0
    assert meta_buf.dtype == torch.int32 and meta_buf.is_contiguous()
    assert meta_buf.device.index == device_index
    assert grid_sync_bar.dtype == torch.int32 and grid_sync_bar.is_contiguous()
    assert grid_sync_bar.numel() == 1
    assert grid_sync_bar.device.index == device_index

    scale_locals, scale_pools = _prepare_scales(
        scales, epn, R, device_index, dtype
    )
    for local, pool in zip(scale_locals, scale_pools, strict=True):
        _validate_rank_strided_pair(
            local, pool, epn, R, torch.uint8, device_index
        )
    all_locals = (*local_weights, *scale_locals)
    all_pools = (*prefetch_buffers, *scale_pools)

    from moonep import _C

    ensure_jit()
    _C.launch_prefetch_cxx(
        list(all_locals), list(all_pools), experts_to_copy,
        meta_buf, grid_sync_bar,
        epn, R, int(meta_stride), int(num_sms), int(rank), int(barrier_off),
    )
