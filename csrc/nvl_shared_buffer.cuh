#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <vector>

#include <hggc.h>
#include <hggc_runtime.h>

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#ifndef HGCHECK
#define HGCHECK(cmd) do {                                      \
    HGresult err = cmd;                                            \
    if (err != HGGC_SUCCESS) {                                     \
        const char *errStr;                                        \
        hgGetErrorString(err, &errStr);                            \
        fprintf(stderr, "Failed: HGGC error %s:%d '%s'\n",        \
            __FILE__, __LINE__, errStr);                           \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
} while(0)
#endif

#ifndef HGGCCHECK
#define HGGCCHECK(cmd) do {                                    \
    hggcError_t err = cmd;                                         \
    if (err != hggcSuccess) {                                      \
        fprintf(stderr, "Failed: HGGC error %s:%d '%s'\n",        \
            __FILE__, __LINE__, hggcGetErrorString(err));          \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
} while(0)
#endif

// Shareable-handle type used to publish a VMM allocation to peer ranks.
//
// FABRIC is required whenever the EP group spans more than one node: the handle
// is a fixed-size POD blob that can be exchanged over any transport. A POSIX
// file descriptor cannot leave the node -- SCM_RIGHTS duplicates a kernel object
// reference, not data -- so the POSIX path is node-local by construction and is
// kept only for devices where the fabric-handle probe fails.
//
// Unlike DeepEP, the non-fabric path cannot fall back to
// hggcMalloc + hggcIpcGetMemHandle: MoonEP's kernels address peers through a
// single contiguous base (`meta + r*meta_stride`), which requires reserving one
// VA span and mapping each peer's chunk at its own slot. hggcIpcOpenMemHandle
// does not let the caller choose the VA, so both paths stay on VMM and only the
// handle type differs.
static inline bool nvl_fabric_supported() {
    int device_id;
    HGGCCHECK(hggcGetDevice(&device_id));
    int supported = 0;
    if (hgDeviceGetAttribute(&supported,
                             HG_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
                             device_id) != HGGC_SUCCESS)
        return false;
    if (supported == 0)
        return false;

    // The attribute only reports driver capability; probe allocation, export,
    // and import before selecting fabric handles. If any step fails, use the
    // POSIX path instead of failing during buffer creation.
    //
    // Export alone is not a sufficient probe: PPU (Zhenwu) accelerators create
    // and export a fabric handle happily and only fail on import, with
    // HGGC_ERROR_UNKNOWN. Import is on the critical path anyway -- a rank
    // imports every peer's handle, including the round trip through its own on
    // the single-owner path -- so the probe covers it too.
    HGmemAllocationProp prop = {};
    prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    prop.requestedHandleTypes = HG_MEM_HANDLE_TYPE_FABRIC;
    size_t granularity = 0;
    if (hgMemGetAllocationGranularity(&granularity, &prop,
                                      HG_MEM_ALLOC_GRANULARITY_RECOMMENDED) != HGGC_SUCCESS)
        return false;
    HGmemGenericAllocationHandle handle;
    if (hgMemCreate(&handle, granularity, &prop, 0) != HGGC_SUCCESS)
        return false;
    HGmemFabricHandle fabric{};
    bool ok = hgMemExportToShareableHandle(
                  &fabric, handle, HG_MEM_HANDLE_TYPE_FABRIC, 0) == HGGC_SUCCESS;
    if (ok) {
        HGmemGenericAllocationHandle imported;
        if (hgMemImportFromShareableHandle(&imported, &fabric,
                                           HG_MEM_HANDLE_TYPE_FABRIC) == HGGC_SUCCESS)
            hgMemRelease(imported);
        else
            ok = false;
    }
    hgMemRelease(handle);
    return ok;
}

// A fabric handle is opaque POD; it is shuttled through Python as int64 words so
// it can go through an ordinary all_gather without a bytes<->str dance.
static_assert(sizeof(HGmemFabricHandle) % sizeof(int64_t) == 0,
              "HGmemFabricHandle must be a whole number of int64 words");
constexpr size_t kFabricHandleWords = sizeof(HGmemFabricHandle) / sizeof(int64_t);

static inline HGmemAllocationHandleType nvl_handle_type(bool use_fabric) {
    return use_fabric ? HG_MEM_HANDLE_TYPE_FABRIC
                      : HG_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
}

static inline std::tuple<size_t, size_t, int> nvl_prepare(
    const std::vector<int64_t> &shape,
    at::ScalarType dtype,
    bool use_fabric
) {
    TORCH_CHECK(!shape.empty(), "Shape must be non-empty");

    int device_id;
    HGGCCHECK(hggcGetDevice(&device_id));

    size_t size = c10::elementSize(dtype);
    for (auto dim : shape) {
        TORCH_CHECK(dim > 0, "Size dimensions must be positive");
        size *= static_cast<size_t>(dim);
    }

    HGmemAllocationProp prop = {};
    prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    // The granularity depends on the requested handle type, so it must be
    // queried with the same prop the allocation will use.
    prop.requestedHandleTypes = nvl_handle_type(use_fabric);

    size_t granularity;
    HGCHECK(hgMemGetAllocationGranularity(
        &granularity, &prop, HG_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    size_t allocated_size = (size + granularity - 1) / granularity * granularity;

    return {size, allocated_size, device_id};
}

static inline at::Tensor make_vmm_tensor(
    void *ptr,
    size_t nbytes,
    size_t allocated_size,
    int device_id,
    const std::vector<int64_t> &shape,
    at::ScalarType dtype
) {
    auto deleter = [device_id, ptr, allocated_size](void *p) {
        if (!p) return;
        c10::cuda::CUDAGuard guard(device_id);
        hggcStreamSynchronize(reinterpret_cast<hggcStream_t>(c10::cuda::getCurrentCUDAStream().stream()));
        hgMemUnmap(reinterpret_cast<HGdeviceptr>(ptr), allocated_size);
        hgMemAddressFree(reinterpret_cast<HGdeviceptr>(ptr), allocated_size);
    };

    auto storage = c10::Storage(
        c10::Storage::use_byte_size_t(),
        static_cast<int64_t>(nbytes),
        at::InefficientStdFunctionContext::makeDataPtr(
            ptr, std::move(deleter), c10::Device(c10::kCUDA, device_id)),
        /*allocator=*/nullptr,
        /*resizable=*/false);

    auto impl = c10::make_intrusive<at::TensorImpl>(
        std::move(storage),
        c10::DispatchKeySet(c10::DispatchKey::CUDA),
        c10::scalarTypeToTypeMeta(dtype));
    impl->set_sizes_contiguous(shape);
    return at::Tensor(std::move(impl));
}

// Allocate this rank's chunk and export a shareable handle for it.
//
// Returns (keepalive VA tensor, POSIX fd or -1, fabric handle words).
// Exactly one of the two handle forms is populated, per `use_fabric`. The owned
// generic handle is released here: the physical memory stays alive through the
// local unicast mapping held by the keepalive tensor, and an already-exported
// handle keeps working after the release.
//
// For the POSIX path the caller must close the returned fd once every peer has
// imported it. The fabric words carry no ownership.
inline std::tuple<at::Tensor, int64_t, std::vector<int64_t>> nvl_dist_alloc(
    const std::vector<int64_t> &chunk_shape,
    at::ScalarType dtype,
    bool use_fabric
) {
    auto [nbytes, allocated_size, device_id] = nvl_prepare(chunk_shape, dtype, use_fabric);

    HGmemAllocationProp prop = {};
    prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    prop.requestedHandleTypes = nvl_handle_type(use_fabric);

    HGmemGenericAllocationHandle mem_handle;
    HGCHECK(hgMemCreate(&mem_handle, allocated_size, &prop, 0));

    HGdeviceptr dptr;
    HGCHECK(hgMemAddressReserve(&dptr, allocated_size, 0, 0, 0));
    HGCHECK(hgMemMap(dptr, allocated_size, 0, mem_handle, 0));

    HGmemAccessDesc access_desc = {};
    access_desc.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
    access_desc.location.id = device_id;
    access_desc.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
    HGCHECK(hgMemSetAccess(dptr, allocated_size, &access_desc, 1));

    int64_t fd_out = -1;
    std::vector<int64_t> fabric_words;
    if (use_fabric) {
        HGmemFabricHandle fabric{};
        HGCHECK(hgMemExportToShareableHandle(
            &fabric, mem_handle, HG_MEM_HANDLE_TYPE_FABRIC, 0));
        fabric_words.resize(kFabricHandleWords);
        std::memcpy(fabric_words.data(), &fabric, sizeof(fabric));
    } else {
        int fd = -1;
        HGCHECK(hgMemExportToShareableHandle(
            &fd, mem_handle, HG_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
        TORCH_CHECK(fd >= 0, "hgMemExportToShareableHandle returned invalid fd");
        fd_out = fd;
    }

    HGCHECK(hgMemRelease(mem_handle));

    auto keepalive = make_vmm_tensor(
        reinterpret_cast<void *>(dptr), nbytes, allocated_size,
        device_id, chunk_shape, dtype);

    return {std::move(keepalive), fd_out, std::move(fabric_words)};
}

/**
 * Map all peers' chunk handles into one contiguous VA region, so kernels can
 * address any rank as `base + rank * chunk`.
 *
 * ALL chunks get RW access (not just the local one) because dispatch writes into
 * remote ranks' regions.
 *
 * `fds` is used when !use_fabric (POSIX fds already valid in this process, the
 * caller may close them afterwards). `fabric_words` is used when use_fabric and
 * holds world_size * kFabricHandleWords int64s, rank-major.
 */
inline at::Tensor nvl_dist_map(
    const std::vector<int64_t> &chunk_shape,
    at::ScalarType dtype,
    const std::vector<int64_t> &fds,
    const std::vector<int64_t> &fabric_words,
    int64_t local_rank,
    int64_t world_size,
    bool use_fabric
) {
    if (use_fabric) {
        TORCH_CHECK((int64_t)fabric_words.size() ==
                        world_size * (int64_t)kFabricHandleWords,
            "fabric_words.size()=", fabric_words.size(), " != world_size*",
            kFabricHandleWords, "=", world_size * (int64_t)kFabricHandleWords);
    } else {
        TORCH_CHECK((int64_t)fds.size() == world_size,
            "fds.size()=", fds.size(), " != world_size=", world_size);
    }

    auto [chunk_nbytes, chunk_allocated_size, device_id] =
        nvl_prepare(chunk_shape, dtype, use_fabric);

    TORCH_CHECK(chunk_allocated_size == chunk_nbytes,
        "Chunk byte size (", chunk_nbytes, ") must be aligned to VMM granularity (",
        chunk_allocated_size, "). Adjust chunk dimensions so that the total bytes "
        "are a multiple of the allocation granularity.");

    size_t total_allocated_size = chunk_allocated_size * world_size;
    size_t total_nbytes = chunk_nbytes * world_size;

    HGdeviceptr dptr;
    HGCHECK(hgMemAddressReserve(&dptr, total_allocated_size, 0, 0, 0));

    for (int64_t i = 0; i < world_size; i++) {
        HGmemGenericAllocationHandle mem_handle;
        if (use_fabric) {
            HGmemFabricHandle fabric{};
            std::memcpy(&fabric, fabric_words.data() + i * kFabricHandleWords,
                        sizeof(fabric));
            HGCHECK(hgMemImportFromShareableHandle(
                &mem_handle, &fabric, HG_MEM_HANDLE_TYPE_FABRIC));
        } else {
            int fd = static_cast<int>(fds[i]);
            HGCHECK(hgMemImportFromShareableHandle(
                &mem_handle,
                reinterpret_cast<void *>(static_cast<intptr_t>(fd)),
                HG_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
        }

        HGdeviceptr chunk_va = dptr + i * chunk_allocated_size;
        HGCHECK(hgMemMap(chunk_va, chunk_allocated_size, 0, mem_handle, 0));

        // All chunks get RW access for dispatch writes
        HGmemAccessDesc access = {};
        access.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device_id;
        access.flags = HG_MEM_ACCESS_FLAGS_PROT_READWRITE;
        HGCHECK(hgMemSetAccess(chunk_va, chunk_allocated_size, &access, 1));

        HGCHECK(hgMemRelease(mem_handle));
    }

    std::vector<int64_t> full_shape = chunk_shape;
    full_shape[0] *= world_size;

    int ws = world_size;
    size_t cas = chunk_allocated_size;
    size_t tas = total_allocated_size;
    auto deleter = [device_id, dptr, cas, ws, tas](void *p) {
        if (!p) return;
        c10::cuda::CUDAGuard guard(device_id);
        hggcStreamSynchronize(reinterpret_cast<hggcStream_t>(c10::cuda::getCurrentCUDAStream().stream()));
        for (int i = 0; i < ws; i++) {
            hgMemUnmap(dptr + i * cas, cas);
        }
        hgMemAddressFree(dptr, tas);
    };

    auto storage = c10::Storage(
        c10::Storage::use_byte_size_t(),
        static_cast<int64_t>(total_nbytes),
        at::InefficientStdFunctionContext::makeDataPtr(
            reinterpret_cast<void *>(dptr), std::move(deleter),
            c10::Device(c10::kCUDA, device_id)),
        /*allocator=*/nullptr,
        /*resizable=*/false);

    auto impl = c10::make_intrusive<at::TensorImpl>(
        std::move(storage),
        c10::DispatchKeySet(c10::DispatchKey::CUDA),
        c10::scalarTypeToTypeMeta(dtype));
    impl->set_sizes_contiguous(full_shape);
    return at::Tensor(std::move(impl));
}
