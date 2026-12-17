import os
import shutil
import socket
import struct
import tempfile

import torch
import torch.distributed as dist

from moonep._C import (
    nvl_dist_alloc,
    nvl_dist_map,
    nvl_fabric_supported,
    get_vmm_granularity,
)

_USE_FABRIC: bool | None = None
_NODE_LOCAL_CHECKED = False


def use_fabric() -> bool:
    """Whether to publish VMM allocations as fabric handles.

    Fabric handles are the only shareable-handle form that can leave a node: the
    handle is a fixed-size POD blob, so it travels over the process group like any
    other payload. A POSIX file descriptor cannot -- SCM_RIGHTS duplicates a kernel
    object reference, not data -- so the POSIX path only works within one node.

    Fabric is therefore preferred when the allocation, export, and import probe
    succeeds; otherwise we fall back to POSIX fds, which restricts the EP group
    to a single node. Override with MOONEP_USE_FABRIC=0/1.
    """
    global _USE_FABRIC
    if _USE_FABRIC is None:
        env = os.environ.get("MOONEP_USE_FABRIC")
        if env is not None:
            _USE_FABRIC = env not in ("", "0")
        else:
            _USE_FABRIC = nvl_fabric_supported()
    return _USE_FABRIC


def pad_to_granularity(nbytes: int) -> int:
    """Round up nbytes to VMM granularity for the active handle type."""
    gran = get_vmm_granularity(use_fabric())
    return ((nbytes + gran - 1) // gran) * gran


def pad_dim0_for_alignment(chunk_shape: list[int], dtype: torch.dtype) -> int:
    """Compute the padded dim0 so that chunk bytes are aligned to VMM granularity.

    Returns the padded dim0 value (>= chunk_shape[0]).
    """
    inner_size = dtype.itemsize
    for d in chunk_shape[1:]:
        inner_size *= d  # bytes per row

    nbytes = chunk_shape[0] * inner_size
    padded_bytes = pad_to_granularity(nbytes)
    padded_dim0 = padded_bytes // inner_size
    # Ensure exact alignment
    while padded_dim0 * inner_size % get_vmm_granularity(use_fabric()) != 0:
        padded_dim0 += 1
    return padded_dim0


def _assert_group_is_node_local(group: dist.ProcessGroup | None) -> None:
    """Fail with a clear message if the POSIX fd path is used across hosts.

    Without this the failure surfaces as a bind error or a 120 s socket timeout
    inside the fd handshake, which does not point at the actual cause. Fabric
    handles are the only form that can leave a node, so the fix is always to
    make ``use_fabric()`` true.
    """
    global _NODE_LOCAL_CHECKED
    if _NODE_LOCAL_CHECKED:
        return
    hosts = [None] * dist.get_world_size(group)
    dist.all_gather_object(hosts, socket.gethostname(), group=group)
    distinct = sorted(set(hosts))
    assert len(distinct) == 1, (
        "MoonEP is exchanging VMM handles as POSIX file descriptors, which "
        f"cannot cross a host, but this EP group spans {len(distinct)} hosts "
        f"({', '.join(distinct)}). Fabric handles are required for a "
        "multi-node group: check that the device reports fabric support and "
        "that the IMEX service is running on every node, or set "
        "MOONEP_USE_FABRIC=1 to force the fabric path."
    )
    _NODE_LOCAL_CHECKED = True


def _exchange_ipc_fds(
    local_fd: int | None,
    sender_ranks: list[int],
    local_rank: int,
    world_size: int,
    group: dist.ProcessGroup | None,
) -> dict[int, int]:
    """Pass POSIX fds between ranks via per-rank unix datagram sockets.

    Ranks listed in ``sender_ranks`` must pass their exported fd as
    ``local_fd`` (other ranks pass None). Every rank receives one fd from
    each sender; the kernel dups the fd into the receiving process
    (SCM_RIGHTS), so the returned fds are owned by this process and must be
    closed by the caller after import. The sender's own fd may be closed as
    soon as this function returns — a trailing barrier guarantees all peers
    have already received their copy.

    Node-local by construction: the rendezvous directory is an ordinary
    per-host temp dir and SCM_RIGHTS duplicates a kernel object reference, not
    data. A group spanning hosts must therefore use fabric handles, so refuse
    early rather than fail deep inside the socket handshake.
    """
    _assert_group_is_node_local(group)

    # Group-rank 0 creates a shared dir; broadcast the path to the group.
    if local_rank == 0:
        dir_path = tempfile.mkdtemp(prefix="moonep_ipc_")
    else:
        dir_path = None
    obj = [dir_path]
    src = dist.get_global_rank(group, 0) if group is not None else 0
    dist.broadcast_object_list(obj, src=src, group=group)
    dir_path = obj[0]

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.bind(os.path.join(dir_path, f"rank_{local_rank}"))
    sock.settimeout(120)
    # All sockets must be bound before any send.
    dist.barrier(group=group)

    try:
        if local_fd is not None:
            payload = struct.pack("<i", local_rank)
            anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS,
                    struct.pack("<i", local_fd))]
            for dst in range(world_size):
                sock.sendmsg([payload], anc, 0,
                             os.path.join(dir_path, f"rank_{dst}"))

        fds = {}
        try:
            while len(fds) < len(sender_ranks):
                msg, ancdata, _flags, _addr = sock.recvmsg(16, socket.CMSG_SPACE(4))
                src_rank = struct.unpack("<i", msg[:4])[0]
                for level, ctype, cdata in ancdata:
                    if level == socket.SOL_SOCKET and ctype == socket.SCM_RIGHTS:
                        fds[src_rank] = struct.unpack("<i", cdata[:4])[0]
                        break
                else:
                    raise RuntimeError("received IPC message without an fd")
        except Exception:
            # SCM_RIGHTS fds are plain ints owned by this process; sock.close()
            # below does not close them, so drop any already received.
            for fd in fds.values():
                os.close(fd)
            raise
    finally:
        sock.close()
        # Everyone has received their fds; safe to tear down the sockets and
        # for senders to close their original fd.
        dist.barrier(group=group)
        if local_rank == 0:
            shutil.rmtree(dir_path, ignore_errors=True)
    return fds


def _all_gather_fabric_words(local_words: list[int], world_size: int,
                             group: dist.ProcessGroup | None) -> list[int]:
    """Gather every rank's fabric handle words, flattened rank-major.

    A fabric handle is opaque POD, so an ordinary object all-gather is enough --
    no fd passing, which is exactly what lets an EP group span nodes.
    """
    gathered: list[list[int] | None] = [None] * world_size
    dist.all_gather_object(gathered, list(local_words), group=group)
    flat: list[int] = []
    for r in range(world_size):
        words = gathered[r]
        assert words is not None and len(words) == len(local_words), \
            f"rank {r} returned a malformed fabric handle"
        flat.extend(words)
    return flat


def _map_nvl_dist_tensor(
    chunk_shape: list[int],
    dtype: torch.dtype,
    local_fd: int,
    local_fabric_words: list[int],
    keepalive: torch.Tensor,
    local_rank: int,
    world_size: int,
    group: dist.ProcessGroup | None,
) -> torch.Tensor:
    if use_fabric():
        all_words = _all_gather_fabric_words(local_fabric_words, world_size, group)
        full_tensor = nvl_dist_map(
            chunk_shape=chunk_shape,
            dtype=dtype,
            fds=[],
            fabric_words=all_words,
            local_rank=local_rank,
            world_size=world_size,
            use_fabric=True,
        )
    else:
        try:
            fds = _exchange_ipc_fds(local_fd, list(range(world_size)),
                                    local_rank, world_size, group)
        finally:
            os.close(local_fd)
        all_fds = [fds[r] for r in range(world_size)]
        try:
            full_tensor = nvl_dist_map(
                chunk_shape=chunk_shape,
                dtype=dtype,
                fds=all_fds,
                fabric_words=[],
                local_rank=local_rank,
                world_size=world_size,
                use_fabric=False,
            )
        finally:
            for fd in all_fds:
                os.close(fd)
    full_tensor._keepalive = keepalive
    return full_tensor


def create_nvl_dist_tensor(
    chunk_shape: list[int],
    dtype: torch.dtype,
    local_rank: int,
    world_size: int,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Allocate an NVLink distributed tensor with all-RW access.

    chunk_shape MUST already be padded to VMM granularity alignment.
    Use pad_dim0_for_alignment() to compute the padded dim0.

    `local_rank` and `world_size` must match the given `group` (or the default
    group when `group is None`). All ranks in the group exchange their chunk
    handles so every rank ends up with one contiguous VA covering all chunks.
    """
    keepalive, local_fd, fabric_words = nvl_dist_alloc(
        shape=chunk_shape, dtype=dtype, use_fabric=use_fabric())
    return _map_nvl_dist_tensor(
        chunk_shape, dtype, local_fd, fabric_words, keepalive,
        local_rank, world_size, group,
    )


def create_nvl_single_owner_tensor(
    shape: list[int],
    dtype: torch.dtype,
    owner_rank: int,
    local_rank: int,
) -> torch.Tensor:
    """Allocate a VMM tensor on one GPU, visible to all ranks via NVLink.

    The physical memory resides on owner_rank's GPU.  All ranks get an RW
    mapping so the resulting tensor can be read/written from any rank (remote
    accesses go over NVLink).  shape must already be padded to VMM granularity
    (use pad_dim0_for_alignment).
    """
    world_size = dist.get_world_size()
    keepalive = None
    local_fd = None
    fabric_words: list[int] = []
    if local_rank == owner_rank:
        keepalive, local_fd, fabric_words = nvl_dist_alloc(
            shape=shape, dtype=dtype, use_fabric=use_fabric())

    if use_fabric():
        # Broadcast the owner's handle words to everyone.
        payload = [list(fabric_words) if local_rank == owner_rank else None]
        dist.broadcast_object_list(payload, src=owner_rank)
        owner_words = payload[0]
        assert owner_words, "owner produced no fabric handle"
        tensor = nvl_dist_map(
            chunk_shape=shape, dtype=dtype,
            fds=[], fabric_words=owner_words,
            local_rank=0, world_size=1, use_fabric=True,
        )
    else:
        try:
            fds = _exchange_ipc_fds(local_fd, [owner_rank], local_rank,
                                    world_size, group=None)
        finally:
            if local_fd is not None:
                os.close(local_fd)
        owner_fd = fds[owner_rank]
        try:
            tensor = nvl_dist_map(
                chunk_shape=shape, dtype=dtype,
                fds=[owner_fd], fabric_words=[],
                local_rank=0, world_size=1, use_fabric=False,
            )
        finally:
            os.close(owner_fd)

    if local_rank == owner_rank:
        tensor._keepalive = keepalive
    return tensor
