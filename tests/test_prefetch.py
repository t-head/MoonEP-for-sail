"""
Remote expert prefetch correctness test.

Run with:
    torchrun --nproc_per_node=8 -m pytest -s tests/test_prefetch.py

Coverage axes:
  - shapes: single tile, multi tile, rectangular tiles, production
    7168x3072 (>2^31-element local expert offsets at local ids >= 98).
  - plans: hand-picked (holes, duplicates, self/remote slots, multiple
    owners), empty, asymmetric send/receive, random multi-seed.
  - pipeline: tiles-per-CTA both below and far above the smem stage count,
    so the producer/consumer state and the deferred consumer_release wrap
    many times within one launch.
  - fused inputs: three independent weight pools and optional three scale
    pools share one launch.
  - lifecycle: collective completion and repeated launches on one Buffer.
  - stress (opt-in, MOONEP_PREFETCH_STRESS_ITERS): thousands of launches
    with changing plans, so the ltOki QP rings wrap past their 32K WQE slots.
"""

import math
import os

import pytest
import torch
import torch.distributed as dist

from moonep import Buffer, MoonEPCommPlan
from moonep.buffer import create_nvl_dist_tensor, pad_to_granularity
from moonep.prefetch import _normalize_prefetch_tensor_pairs, launch_prefetch
from tests.kernel_test_utils import local_device


K3_H, K3_I = 3584, 3072


@pytest.mark.parametrize("count", range(1, 7))
def test_generic_cpu_pair_counts(count):
    local = tuple(torch.empty(1, dtype=torch.uint8) for _ in range(count))
    pools = tuple(torch.empty(1, 1, dtype=torch.uint8) for _ in range(count))
    normalized_local, normalized_pools = _normalize_prefetch_tensor_pairs(
        local, pools
    )
    assert normalized_local == local
    assert normalized_pools == pools


@pytest.mark.parametrize("count", (0, 7))
def test_generic_cpu_rejects_unsupported_pair_counts(count):
    tensors = tuple(torch.empty(1, dtype=torch.uint8) for _ in range(count))
    with pytest.raises(AssertionError, match="1 to 6"):
        _normalize_prefetch_tensor_pairs(tensors, tensors)


def test_generic_cpu_rejects_mismatched_pair_counts():
    with pytest.raises(AssertionError, match="equally sized"):
        _normalize_prefetch_tensor_pairs(
            (torch.empty(1),), (torch.empty(1), torch.empty(1))
        )


@pytest.mark.parametrize("count", (0, 7))
def test_generic_cpu_native_rejects_unsupported_pair_counts(count):
    from moonep import _C

    tensors = [torch.empty(1, dtype=torch.uint8) for _ in range(count)]
    metadata = torch.empty(1, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="1 to 6"):
        _C.launch_prefetch_cxx(
            tensors,
            tensors,
            metadata,
            metadata,
            metadata,
            1,
            1,
            1,
            1,
            0,
            0,
        )


def _random_experts(epn, num_slots, seed):
    """Random local ids with ~40% holes and possible duplicates."""
    g = torch.Generator()
    g.manual_seed(seed)
    live = torch.rand(num_slots, generator=g) < 0.6
    ids = torch.randint(0, epn, (num_slots,), generator=g, dtype=torch.int32)
    return torch.where(live, ids, torch.full_like(ids, -1)).tolist()


# Contain both aligned cases and rank padding cases without enlarging epn.
CASES = [
    {
        "name": "single_tile_one_buffer",
        "epn": 64,  # 2 MiB bf16 rank chunk at 128x128.
        "H": 128,
        "Hp": 128,
        "num_sms": 1,
        "owner_offset": 1,
        "experts": lambda epn: [epn - 1],
    },
    {
        "name": "multi_tile_with_unused_slot",
        "epn": 16,  # 2 MiB bf16 rank chunk at 256x256.
        "H": 256,
        "Hp": 256,
        "num_sms": 8,
        "owner_offset": 1,
        "pattern": "self_remote",
        "experts": lambda epn: [0, epn - 1, epn // 2, -1],
    },
    {
        "name": "rectangular_wide_tiles_duplicates",
        "epn": 32,  # 6 MiB bf16 rank chunk at 256x384.
        "H": 256,
        "Hp": 384,
        "num_sms": 16,
        "owner_offset": 2,
        "pattern": "multiple_owners",
        "experts": lambda epn: [epn - 1, 0, epn // 2, epn // 2, -1],
    },
    {
        "name": "more_sms_than_tiles",
        "epn": 16,
        "H": 512,
        "Hp": 128,
        "num_sms": 32,
        "owner_offset": 3,
        "pattern": "asymmetric",
        "experts": lambda epn: [epn - 1, 1, -1],
    },
    # All -1: total_tiles == 0. The kernel must pass the warp split and the
    # final cp_async_bulk_wait_group(0) without issuing a single load/store,
    # leaving every sentinel intact.
    {
        "name": "empty_plan",
        "epn": 64,  # 2 MiB bf16 rank chunk at 128x128.
        "H": 128,
        "Hp": 128,
        "num_sms": 8,
        "owner_offset": 1,
        "repeats": 2,
        "experts": lambda epn: [-1, -1, -1, -1],
    },
    # 96 tiles on 2 CTAs = 48 tiles per CTA >> stages (<= 6): the load
    # pipeline and the deferred consumer_release wrap many times within one
    # launch. The other cases give each CTA at most ~2 tiles and never wrap.
    {
        "name": "pipeline_wraparound",
        "epn": 16,
        "H": 512,
        "Hp": 384,
        "num_sms": 2,
        "owner_offset": 1,
        "repeats": 3,
        "experts": lambda epn: [3, epn - 1, 3, 0, epn // 2, epn - 1, 7, 1],
    },
    # Production-like expert shape where local_expert * H * Hp crosses 2^31
    # elements (local ids >= 98 at 7168x3072). Catches 32-bit offset
    # arithmetic anywhere in the TMA descriptor / addressing chain.
    {
        "name": "i64_offset_7168x3072",
        "epn": 104,
        "H": 7168,
        "Hp": 3072,
        "num_sms": 32,
        "owner_offset": 1,
        "experts": lambda epn: [epn - 1, 98, -1],
    },
    # ---- Quantized experts -------------------------------------------------
    {
        "name": "mxfp4_packed_k3_gate_up",
        "epn": 8,
        "H": 2 * K3_I,
        "Hp": K3_H // 2,
        "num_sms": 32,
        "owner_offset": 1,
        "dtype": torch.uint8,
        "experts": lambda epn: [epn - 1, 0, -1],
    },
    {
        "name": "mxfp4_packed_k3_down",
        "epn": 8,
        "H": K3_H,
        "Hp": K3_I // 2,
        "num_sms": 32,
        "owner_offset": 2,
        "pattern": "multiple_owners",
        "dtype": torch.uint8,
        "experts": lambda epn: [1, epn - 1, 1, -1],
    },
    # ue8m0 block scales, re-tiled. Hp=4096 pads the scale extent so an epn=8
    # rank chunk is VMM-granularity aligned.
    {
        "name": "mxfp4_sf_k3_gate_up_retiled",
        "epn": 8,
        "H": 128,
        "Hp": 4096,  # 4 MiB uint8 rank chunk at epn=8.
        "num_sms": 16,
        "owner_offset": 1,
        "dtype": torch.uint8,
        "scales": True,
        "experts": lambda epn: [epn - 1, 2, 2, -1],
    },
    {
        "name": "mxfp4_sf_k3_down_retiled",
        "epn": 8,
        "H": 128,
        "Hp": 4096,  # 4 MiB uint8 rank chunk at epn=8.
        "num_sms": 16,
        "owner_offset": 3,
        "dtype": torch.uint8,
        "scales": True,
        "experts": lambda epn: [0, epn - 1, -1],
    },
    {
        "name": "fp8_e4m3fn_weights",
        "epn": 8,
        "H": 256,
        "Hp": 256,
        "num_sms": 8,
        "owner_offset": 1,
        "dtype": torch.float8_e4m3fn,
        "experts": lambda epn: [epn - 1, 0, -1],
    },
    {
        "name": "fp8_e5m2_weights",
        "epn": 8,
        "H": 256,
        "Hp": 128,
        "num_sms": 8,
        "owner_offset": 2,
        "dtype": torch.float8_e5m2,
        "experts": lambda epn: [1, epn - 1, -1],
    },
    {
        "name": "fp8_e4m3fn_block_scales",
        "epn": 8,
        "H": 512,
        "Hp": 512,
        "num_sms": 16,
        "owner_offset": 1,
        "dtype": torch.float8_e4m3fn,
        "scales": True,
        "scale_dtype": torch.float32,
        "scale_shapes": ((4, 4), (4, 4), (4, 4)),
        "experts": lambda epn: [epn - 1, 2, -1],
    },
    {
        "name": "fp8_e5m2_channel_scales",
        "epn": 8,
        "H": 256,
        "Hp": 384,
        "num_sms": 16,
        "owner_offset": 2,
        "dtype": torch.float8_e5m2,
        "scales": True,
        "scale_dtype": torch.float32,
        "scale_shapes": ((256,), (256,), (384,)),
        "experts": lambda epn: [0, epn - 1, -1],
    },
    {
        "name": "int8_mixed_block_channel_scales",
        "epn": 8,
        "H": 512,
        "Hp": 512,
        "num_sms": 16,
        "owner_offset": 3,
        "dtype": torch.int8,
        "scales": True,
        "scale_dtype": torch.float32,
        "scale_shapes": ((4, 4), (4, 4), (512,)),
        "experts": lambda epn: [1, epn - 1, 1, -1],
    },
    {
        "name": "int8_channel_scales",
        "epn": 8,
        "H": 512,
        "Hp": 384,
        "num_sms": 16,
        "owner_offset": 1,
        "pattern": "multiple_owners",
        "dtype": torch.int8,
        "scales": True,
        "scale_dtype": torch.float32,
        "scale_shapes": ((512,), (512,), (512,)),
        "experts": lambda epn: [epn - 1, 0, epn // 2, -1],
    },
    # Random plans (holes, duplicates, uneven coverage) with 16 active slots.
    {
        "name": "random_plan_s1",
        "epn": 32,
        "H": 256,
        "Hp": 128,
        "num_sms": 16,
        "owner_offset": 2,
        "experts": lambda epn: _random_experts(epn, 16, seed=1),
    },
    {
        "name": "random_plan_s2",
        "epn": 32,
        "H": 256,
        "Hp": 128,
        "num_sms": 16,
        "owner_offset": 1,
        "experts": lambda epn: _random_experts(epn, 16, seed=2),
    },
    {
        "name": "random_plan_s3",
        "epn": 32,
        "H": 256,
        "Hp": 128,
        "num_sms": 16,
        "owner_offset": 3,
        "experts": lambda epn: _random_experts(epn, 16, seed=3),
    },
    {
        "name": "strided_small_epn",
        "epn": 3,
        "H": 128,
        "Hp": 128,
        "num_sms": 1,
        "owner_offset": 1,
        "experts": lambda epn: [2, 0, -1],
    },
    {
        "name": "strided_non_row_aligned_mixed_pools",
        "epn": 3,
        "H": 384,
        "Hp": 640,
        "num_sms": 2,
        "owner_offset": 1,
        "pattern": "multiple_owners",
        "mixed_strides": True,
        "offset_bytes": 128,
        "repeats": 3,
        "experts": lambda epn: [2, 0, 2],
    },
    {
        "name": "strided_same_shape_different_stride",
        "epn": 3,
        "H": 384,
        "Hp": 640,
        "num_sms": 2,
        "owner_offset": 1,
        "extra_rank_pages": 1,
        "experts": lambda epn: [2, 0, -1],
    },
    {
        "name": "strided_empty_plan",
        "epn": 3,
        "H": 128,
        "Hp": 128,
        "num_sms": 8,
        "owner_offset": 1,
        "repeats": 2,
        "experts": lambda epn: [-1, -1, -1],
    },
    {
        "name": "strided_epn1",
        "epn": 1,
        "H": 128,
        "Hp": 128,
        "num_sms": 1,
        "owner_offset": 1,
        "repeats": 2,
        "experts": lambda epn: [0],
    },
    {
        "name": "strided_weights_fp32_scales",
        "epn": 3,
        "H": 256,
        "Hp": 256,
        "num_sms": 2,
        "owner_offset": 1,
        "pattern": "multiple_owners",
        "dtype": torch.uint8,
        "scales": True,
        "scale_dtype": torch.float32,
        "scale_shape": (64, 64),
        "mixed_strides": True,
        "offset_bytes": 128,
        "repeats": 3,
        "experts": lambda epn: [2, 0, -1],
    },
]


@pytest.fixture(scope="module")
def dist_env():
    if "RANK" not in os.environ:
        pytest.skip("test_prefetch requires torchrun with at least 2 GPUs")

    owns_process_group = not dist.is_initialized()
    if owns_process_group:
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(local_device())
    R = dist.get_world_size()
    if R < 2:
        if owns_process_group:
            dist.destroy_process_group()
        pytest.skip("test_prefetch requires at least 2 GPUs")

    yield rank, R

    dist.barrier(device_ids=[local_device()])
    if owns_process_group:
        dist.destroy_process_group()


def _fill_random(shape, dtype, gen):
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return torch.randint(
            0, 256, shape, dtype=torch.uint8, device="cuda", generator=gen
        ).view(dtype)
    if dtype.is_floating_point:
        return torch.randn(shape, dtype=dtype, device="cuda", generator=gen)
    info = torch.iinfo(dtype)
    return torch.randint(
        info.min, info.max, shape, dtype=dtype, device="cuda", generator=gen
    )


def _sentinel_for(dtype):
    if dtype.is_floating_point:
        return -16.0  # exactly representable by bf16, fp32, and both FP8 dtypes
    return 0xAB if dtype == torch.uint8 else 123


def _remote_owner(rank, R, owner_offset):
    owner_offset %= R
    if owner_offset == 0:
        owner_offset = 1
    return (rank + owner_offset) % R


def _expert_seed(owner, local_expert, epn, shape, tensor_id):
    shape_hash = sum((i + 17) * int(dim) for i, dim in enumerate(shape))
    return (
        2026 + owner * 100_003 + local_expert + epn * 13 + shape_hash
        + tensor_id * 1_000_003
    )


def _expert_value(owner, local_expert, epn, shape, dtype, tensor_id):
    gen = torch.Generator(device="cuda").manual_seed(
        _expert_seed(owner, local_expert, epn, shape, tensor_id)
    )
    return _fill_random(shape, dtype, gen)


def _make_local_experts(rank, epn, shape, dtype, tensor_id):
    local = torch.empty(epn, *shape, dtype=dtype, device="cuda")
    for local_expert in range(epn):
        local[local_expert].copy_(
            _expert_value(rank, local_expert, epn, shape, dtype, tensor_id)
        )
    return local


def _make_plan(case, R, epn):
    local_ids = case["experts"](epn)
    assert len(local_ids) <= epn
    plan = torch.full((R, epn), -1, dtype=torch.int32)
    pattern = case.get("pattern", "ring")
    for dst in range(R):
        for b, local_expert in enumerate(local_ids):
            if local_expert < 0:
                continue
            if pattern == "ring":
                owner = _remote_owner(dst, R, case["owner_offset"])
            elif pattern == "self_remote":
                owner = dst if b % 2 == 0 else _remote_owner(
                    dst, R, case["owner_offset"]
                )
            elif pattern == "multiple_owners":
                owner = (dst + 1 + b) % R
            elif pattern == "asymmetric":
                if dst != 0:
                    continue
                owner = 1
            else:
                raise ValueError(f"unknown prefetch pattern: {pattern}")
            plan[dst, b] = owner * epn + local_expert
    return plan.to("cuda")


def _make_pool(rank, R, epn, shape, dtype, case, tensor_id):
    offset_bytes = case.get("offset_bytes", 0)
    extra_pages = tensor_id if case.get("mixed_strides", False) else case.get("extra_rank_pages", 0)
    expert_numel = math.prod(shape)
    stride_bytes = pad_to_granularity(epn * expert_numel * dtype.itemsize + offset_bytes)
    stride_bytes += extra_pages * pad_to_granularity(1)
    rank_stride = stride_bytes // dtype.itemsize
    backing = create_nvl_dist_tensor([rank_stride], dtype, rank, R).view(R, rank_stride)
    inner_strides = []
    running = 1
    for dim in reversed(shape):
        inner_strides.insert(0, running)
        running *= dim
    pool = backing.as_strided(
        (R, epn, *shape),
        (rank_stride, expert_numel, *inner_strides),
        storage_offset=offset_bytes // dtype.itemsize,
    )
    return pool, backing


def run_case(rank, R, case):
    epn = case["epn"]
    H = case["H"]
    Hp = case["Hp"]
    num_sms = case["num_sms"]
    dtype = case.get("dtype", torch.bfloat16)
    dev = "cuda"

    assert H % 128 == 0 and Hp % 128 == 0, \
        f"{case['name']}: H/Hp must be multiples of 128"

    local_weights = tuple(
        _make_local_experts(rank, epn, (H, Hp), dtype, tensor_id)
        for tensor_id in range(3)
    )
    prefetch_buffers, weight_backings = zip(*(
        _make_pool(rank, R, epn, (H, Hp), dtype, case, tensor_id)
        for tensor_id in range(3)
    ))
    if case.get("scales", False):
        scale_dtype = case.get("scale_dtype", dtype)
        scale_shapes = case.get("scale_shapes")
        if scale_shapes is None:
            scale_shapes = (case.get("scale_shape", (H, Hp)),) * 3
        assert len(scale_shapes) == 3
        local_scales = tuple(
            _make_local_experts(rank, epn, shape, scale_dtype, tensor_id)
            for tensor_id, shape in zip(range(3, 6), scale_shapes, strict=True)
        )
        scale_buffers, scale_backings = zip(*(
            _make_pool(rank, R, epn, shape, scale_dtype, case, tensor_id)
            for tensor_id, shape in zip(range(3, 6), scale_shapes, strict=True)
        ))
        scales = tuple(zip(local_scales, scale_buffers, strict=True))
    else:
        scale_buffers = ()
        scale_backings = ()
        scales = None
    experts_to_copy = _make_plan(case, R, epn)
    buffer = Buffer(
        S=1,
        H=H,
        K=1,
        E=epn * R,
        num_ep_ranks=R,
        num_sms=num_sms,
        token_padding=1,
        explicitly_destroy=True,
    )
    try:
        ctx = buffer._require_ctx()
        ok = True
        for _ in range(case.get("repeats", 1)):
            for backing in (*weight_backings, *scale_backings):
                backing[rank].fill_(_sentinel_for(backing.dtype))
            torch.cuda.synchronize()
            dist.barrier(device_ids=[local_device()])

            launch_prefetch(
                local_weights,
                prefetch_buffers,
                experts_to_copy,
                rank=rank,
                num_sms=num_sms,
                meta_buf=ctx["meta_buf"],
                meta_stride=int(ctx["meta_chunk_padded"]),
                barrier_off=int(ctx["BARRIER_OFF"]),
                grid_sync_bar=ctx["grid_sync_bar"],
                scales=scales,
            )
            torch.cuda.synchronize()

            for tensor_id, prefetch_buffer in enumerate(
                (*prefetch_buffers, *scale_buffers)
            ):
                sentinel = _sentinel_for(prefetch_buffer.dtype)
                for b in range(epn):
                    expert = int(experts_to_copy[rank, b].item())
                    if expert < 0:
                        expected = torch.full_like(
                            prefetch_buffer[rank, b], sentinel
                        )
                    else:
                        owner, local_expert = divmod(expert, epn)
                        expected = _expert_value(
                            owner, local_expert, epn, tuple(prefetch_buffer.shape[2:]),
                            prefetch_buffer.dtype, tensor_id
                        )
                    actual_bytes = prefetch_buffer[rank, b].view(torch.uint8)
                    expected_bytes = expected.view(torch.uint8)
                    if not torch.equal(actual_bytes, expected_bytes):
                        ok = False
                        different_bytes = int((actual_bytes != expected_bytes).sum().item())
                        print(
                            f"[rank {rank}] {case['name']} mismatch: "
                            f"tensor={tensor_id}, slot={b}, expert={expert}, "
                            f"different_bytes={different_bytes}"
                        )
            for pool, backing in zip(
                (*prefetch_buffers, *scale_buffers), (*weight_backings, *scale_backings), strict=True
            ):
                begin = pool.storage_offset()
                end = begin + pool[rank].numel()
                sentinel = _sentinel_for(backing.dtype)
                padding_ok = bool((backing[rank, :begin] == sentinel).all()) and bool(
                    (backing[rank, end:] == sentinel).all()
                )
                if not padding_ok:
                    ok = False
                    print(f"[rank {rank}] {case['name']}: pool padding was modified")
    finally:
        buffer.destroy()

    ok_tensor = torch.tensor([int(ok)], dtype=torch.int32, device=dev)
    dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN)
    assert ok_tensor.item() == 1, f"{case['name']} failed"

    if rank == 0:
        print(
            f"  [PASS] {case['name']}: epn={epn}, "
            f"H={H}, Hp={Hp}, dtype={dtype}, num_sms={num_sms}"
        )

    dist.barrier(device_ids=[local_device()])


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_prefetch_case(dist_env, case):
    rank, R = dist_env
    if rank == 0:
        print(f"[test_prefetch] Running case={case['name']} with R={R}")
    run_case(rank, R, case)


def test_prefetch_scale_validation(dist_env):
    rank, R = dist_env
    epn = 2
    plan = torch.full((R, epn), -1, dtype=torch.int32, device="cuda")
    buffer = Buffer(
        S=1,
        H=128,
        K=1,
        E=epn * R,
        num_ep_ranks=R,
        num_sms=1,
        token_padding=1,
        explicitly_destroy=True,
    )

    def make_weights(dtype):
        local = torch.zeros(epn, 128, 128, dtype=dtype, device="cuda")
        pool, _ = _make_pool(rank, R, epn, (128, 128), dtype, {}, 0)
        return (local,) * 3, (pool,) * 3

    def call(weights, pools, scale_pair):
        ctx = buffer._require_ctx()
        launch_prefetch(
            weights,
            pools,
            plan,
            rank=rank,
            num_sms=1,
            meta_buf=ctx["meta_buf"],
            meta_stride=int(ctx["meta_chunk_padded"]),
            barrier_off=int(ctx["BARRIER_OFF"]),
            grid_sync_bar=ctx["grid_sync_bar"],
            scales=(scale_pair,) * 3,
        )

    try:
        quant_weights, quant_pools = make_weights(torch.int8)
        tensor_scale = torch.ones(epn, 1, dtype=torch.float32, device="cuda")
        tensor_pool, _ = _make_pool(rank, R, epn, (1,), torch.float32, {}, 1)
        with pytest.raises(AssertionError, match="per-tensor scales"):
            call(quant_weights, quant_pools, (tensor_scale, tensor_pool))

        short_scale = torch.ones(epn, 3, dtype=torch.float32, device="cuda")
        short_pool, _ = _make_pool(rank, R, epn, (3,), torch.float32, {}, 2)
        with pytest.raises(AssertionError, match="multiple of 16 bytes"):
            call(quant_weights, quant_pools, (short_scale, short_pool))

        bf16_weights, bf16_pools = make_weights(torch.bfloat16)
        valid_scale = torch.ones(epn, 4, dtype=torch.float32, device="cuda")
        valid_pool, _ = _make_pool(rank, R, epn, (4,), torch.float32, {}, 3)
        with pytest.raises(AssertionError, match="prefetch scales require"):
            call(bf16_weights, bf16_pools, (valid_scale, valid_pool))
    finally:
        buffer.destroy()


_GENERIC_DTYPES = (
    torch.bfloat16,
    torch.uint8,
    torch.int8,
    torch.float32,
    torch.float8_e4m3fn,
)


@pytest.mark.parametrize("count", (1, 2, 4, 5))
def test_generic_prefetch_actual_transfer(dist_env, count):
    """Exercise each non-legacy specialization with one mixed-dtype launch."""
    rank, R = dist_env
    epn = 2
    shape = (16,)
    case = {
        "owner_offset": 1,
        "experts": lambda _epn: [0, 1],
    }
    local_tensors = tuple(
        _make_local_experts(rank, epn, shape, _GENERIC_DTYPES[i], 100 + i)
        for i in range(count)
    )
    pools, backings = zip(*(
        _make_pool(rank, R, epn, shape, _GENERIC_DTYPES[i], {}, 100 + i)
        for i in range(count)
    ))
    experts_to_copy = _make_plan(case, R, epn)
    buffer = Buffer(
        S=1,
        H=128,
        K=1,
        E=epn * R,
        num_ep_ranks=R,
        num_sms=1,
        token_padding=1,
        explicitly_destroy=True,
    )
    try:
        for backing in backings:
            backing[rank].fill_(_sentinel_for(backing.dtype))
        torch.cuda.synchronize()
        dist.barrier(device_ids=[local_device()])

        plan = MoonEPCommPlan(
            dst=torch.empty(1, dtype=torch.int32, device="cuda"),
            experts_to_copy=experts_to_copy,
            zero_fill_ranges=torch.empty(
                2 * epn, 2, dtype=torch.int32, device="cuda"
            ),
            remote_stats=torch.empty(2, dtype=torch.int32, device="cuda"),
            dup_groups=torch.empty(1, 3, dtype=torch.int32, device="cuda"),
            dup_loffs=torch.empty(1, dtype=torch.int32, device="cuda"),
            dup_counts=torch.empty(2, dtype=torch.int32, device="cuda"),
            N=1,
            R=R,
            E=epn * R,
            NvS=1,
            K=1,
        )
        buffer.prefetch_tensors(
            plan,
            local_tensors=local_tensors,
            prefetch_buffers=pools,
        )
        torch.cuda.synchronize()

        for tensor_id, pool in enumerate(pools):
            for slot in range(epn):
                expert = int(experts_to_copy[rank, slot].item())
                owner, local_expert = divmod(expert, epn)
                expected = _expert_value(
                    owner,
                    local_expert,
                    epn,
                    shape,
                    pool.dtype,
                    100 + tensor_id,
                )
                assert torch.equal(
                    pool[rank, slot].view(torch.uint8), expected.view(torch.uint8)
                )
    finally:
        buffer.destroy()


# ---- Opt-in stress -----------------------------------------------------------
# Every launch reserves WQE slots on each active ltOki QP, so enough launches
# wrap each LT_OKI_QP_DEPTH ring several times. Each iteration draws a fresh
# plan with a random fill ratio (reservation sizes vary, so the ring end lands
# at different offsets), refreshes the sources with iteration-specific bytes and
# checks every local slot plus the pool padding afterwards.
#
#   MOONEP_ENABLE_PREFETCH_LTOKI=1 MOONEP_PREFETCH_STRESS_ITERS=5000 \
#       torchrun --nproc_per_node=8 -m pytest -s tests/test_prefetch.py -k stress
STRESS_ITERS = int(os.environ.get("MOONEP_PREFETCH_STRESS_ITERS", "0"))
_LTOKI_RINGS = 8  # LT_OKI_DMA_RING_PER_DIE
_LTOKI_QP_DEPTH = 32 * 1024


def _stress_plan(R, epn, it):
    """Same [R, epn] plan on every rank: mostly remote owners, ~5% self."""
    g = torch.Generator()
    g.manual_seed(20261010 + it)
    dst = torch.arange(R).view(R, 1).expand(R, epn)
    owner = (dst + torch.randint(1, R, (R, epn), generator=g)) % R
    owner = torch.where(torch.rand(R, epn, generator=g) < 0.05, dst, owner)
    local = torch.randint(0, epn, (R, epn), generator=g)
    fill = 0.3 + 0.7 * torch.rand(1, generator=g).item()
    live = torch.rand(R, epn, generator=g) < fill
    plan = torch.where(live, owner * epn + local, torch.full_like(owner, -1))
    return plan.to(torch.int32)


def _stress_value(it, owner, local, tensor_id):
    # 1..170 never collides with the 0xAB uint8 sentinel.
    return (1 + (it * 37 + owner * 101 + local * 7 + tensor_id * 59) % 170).to(torch.uint8)


@pytest.mark.skipif(STRESS_ITERS <= 0, reason="set MOONEP_PREFETCH_STRESS_ITERS")
def test_prefetch_stress(dist_env):
    rank, R = dist_env
    epn, H, Hp, num_sms = 128, 128, 128, 16
    dtype = torch.uint8  # scales ride along only with uint8 weights
    sentinel = _sentinel_for(dtype)
    sources = [torch.empty(epn, H, Hp, dtype=dtype, device="cuda") for _ in range(6)]
    pools, backings = zip(*(
        _make_pool(rank, R, epn, (H, Hp), dtype, {}, tensor_id) for tensor_id in range(6)
    ))
    scales = tuple(zip(sources[3:], pools[3:], strict=True))
    ids = torch.arange(epn, device="cuda")
    buffer = Buffer(
        S=1,
        H=H,
        K=1,
        E=epn * R,
        num_ep_ranks=R,
        num_sms=num_sms,
        token_padding=1,
        explicitly_destroy=True,
    )
    reserved = 0  # WQE slots reserved on this rank's ring-0 QPs
    bad = []
    try:
        ctx = buffer._require_ctx()
        for it in range(STRESS_ITERS):
            plan_cpu = _stress_plan(R, epn, it)
            plan = plan_cpu.cuda()
            for tensor_id, src in enumerate(sources):
                src.copy_(_stress_value(it, rank, ids, tensor_id).view(epn, 1, 1).expand_as(src))
            for backing in backings:
                backing[rank].fill_(sentinel)
            torch.cuda.synchronize()
            dist.barrier(device_ids=[local_device()])

            launch_prefetch(
                tuple(sources[:3]),
                tuple(pools[:3]),
                plan,
                rank=rank,
                num_sms=num_sms,
                meta_buf=ctx["meta_buf"],
                meta_stride=int(ctx["meta_chunk_padded"]),
                barrier_off=int(ctx["BARRIER_OFF"]),
                grid_sync_bar=ctx["grid_sync_bar"],
                scales=scales,
            )
            torch.cuda.synchronize()

            row = plan[rank].long()
            owner = torch.div(row, epn, rounding_mode="floor")
            local = torch.remainder(row, epn)
            for tensor_id, (pool, backing) in enumerate(zip(pools, backings, strict=True)):
                expected = torch.where(
                    row >= 0,
                    _stress_value(it, owner, local, tensor_id),
                    torch.full_like(row, sentinel, dtype=dtype),
                ).view(epn, 1, 1).expand(epn, H, Hp)
                end = pool.storage_offset() + pool[rank].numel()
                if not torch.equal(pool[rank], expected) or not bool(
                    (backing[rank, end:] == sentinel).all()
                ):
                    wrong = int((pool[rank] != expected).flatten(1).any(1).sum().item())
                    if len(bad) < 10:
                        bad.append((it, tensor_id, wrong))

            mine = (plan_cpu >= 0) & (torch.div(plan_cpu, epn, rounding_mode="floor") == rank)
            fanout = int(mine.sum())
            if fanout > 0:
                reserved += 6 * ((fanout + _LTOKI_RINGS - 1) // _LTOKI_RINGS) + 2
            if rank == 0 and (it + 1) % 500 == 0:
                print(
                    f"[stress] it={it + 1} rank0 ring-0 reserved={reserved} "
                    f"(~{reserved / _LTOKI_QP_DEPTH:.1f} wraps) failures={len(bad)}",
                    flush=True,
                )
    finally:
        buffer.destroy()

    least = torch.tensor([reserved], dtype=torch.int64, device="cuda")
    dist.all_reduce(least, op=dist.ReduceOp.MIN)
    ok = torch.tensor([int(not bad)], dtype=torch.int32, device="cuda")
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if rank == 0:
        print(
            f"[stress] {STRESS_ITERS} launches: every rank's ring-0 QPs reserved "
            f">= {int(least.item())} WQE slots "
            f"(~{int(least.item()) / _LTOKI_QP_DEPTH:.1f} wraps of {_LTOKI_QP_DEPTH})",
            flush=True,
        )
    assert ok.item() == 1, f"rank {rank} mismatches (iter, tensor, slots): {bad}"
    dist.barrier(device_ids=[local_device()])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
