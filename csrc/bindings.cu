#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "nvl_shared_buffer.cuh"
#include "jit/api.hpp"
#include "kernels/planning.hpp"
#include "kernels/dispatch.hpp"
#include "kernels/combine.hpp"
#include "kernels/grad_reduce.hpp"
#include "kernels/prefetch.hpp"
#include "kernels/inter_rank_sync.hpp"

namespace {

inline HGstream current_stream() {
    return reinterpret_cast<HGstream>(at::cuda::getCurrentCUDAStream().stream());
}

// C++/JIT dispatch entry. Mirrors the argument list of the CuTe DSL
// `moonep.dispatch.launch_dispatch` kernel launch.
void launch_dispatch_cxx(const at::Tensor& hidden_sh, at::Tensor hidden_buf,
                         const at::Tensor& route_weights, const at::Tensor& dst,
                         at::Tensor meta, const at::Tensor& zero_fill_ranges,
                         at::Tensor bar,
                         at::Tensor primary_packed, at::Tensor kmask,
                         at::Tensor kidx_to_loff,
                         at::Tensor dup_groups, at::Tensor dup_loffs,
                         at::Tensor dup_counts, at::Tensor dispatch_counters,
                         int64_t H, int64_t R, int64_t S, int64_t K,
                         int64_t zero_groups, int64_t NvS, int64_t NvS_padded,
                         int64_t meta_stride, int64_t src_info_off,
                         int64_t num_sms, int64_t rank, int64_t weights_off,
                         int64_t order_off, int64_t barrier_off,
                         bool with_weights, bool build_dedup_map, bool pdl_trigger) {
    // Older callers passed a single barrier word or aliased dst on reuse.
    TORCH_CHECK(dispatch_counters.numel() == 2 && !dispatch_counters.is_alias_of(dst),
                "dispatch requires two dedicated counter words");
    moonep::launch_dispatch(
        hidden_sh.data_ptr(), hidden_buf.data_ptr(),
        route_weights.data_ptr(), dst.data_ptr(), meta.data_ptr(),
        zero_fill_ranges.data_ptr(), bar.data_ptr(),
        primary_packed.data_ptr(), kmask.data_ptr(), kidx_to_loff.data_ptr(),
        dup_groups.data_ptr(), dup_loffs.data_ptr(), dup_counts.data_ptr(),
        dispatch_counters.data_ptr(),
        static_cast<int>(H), static_cast<int>(R), static_cast<int>(S),
        static_cast<int>(K), static_cast<int>(zero_groups), static_cast<int>(NvS),
        static_cast<int>(NvS_padded), static_cast<int>(meta_stride),
        static_cast<int>(src_info_off), static_cast<int>(num_sms),
        static_cast<int>(rank), static_cast<int>(weights_off),
        static_cast<int>(order_off), static_cast<int>(barrier_off),
        with_weights, build_dedup_map, pdl_trigger, current_stream());
}

// C++/JIT dispatch epilogue entry.
void launch_dispatch_epilogue_cxx(at::Tensor hidden_local,
                                  const at::Tensor& dup_groups,
                                  const at::Tensor& dup_loffs,
                                  const at::Tensor& dup_counts,
                                  int64_t H, int64_t NvS, int64_t num_sms,
                                  bool pdl_launch) {
    moonep::launch_dispatch_epilogue(
        hidden_local.data_ptr(), dup_groups.data_ptr(), dup_loffs.data_ptr(),
        dup_counts.data_ptr(), static_cast<int>(H), static_cast<int>(NvS),
        static_cast<int>(num_sms), pdl_launch, current_stream());
}

// C++/JIT combine entry.
void launch_combine_cxx(at::Tensor output, at::Tensor output_sk,
                        const at::Tensor& hidden, at::Tensor meta,
                        const at::Tensor& dst, at::Tensor bar,
                        int64_t H, int64_t R, int64_t S, int64_t K,
                        int64_t NvS, int64_t NvS_padded, int64_t meta_stride,
                        int64_t num_sms, int64_t rank, int64_t weights_off,
                        int64_t barrier_off, bool with_weights, bool pdl_launch) {
    TORCH_CHECK(bar.numel() == 2 && bar.scalar_type() == at::kInt && bar.is_contiguous() &&
                bar.device() == output.device(),
                "combine requires two contiguous int32 words for the grid barrier and row counter");
    moonep::launch_combine(
        output.data_ptr(), output_sk.data_ptr(), hidden.data_ptr(),
        meta.data_ptr(), dst.data_ptr(), bar.data_ptr(),
        static_cast<int>(H), static_cast<int>(R), static_cast<int>(S),
        static_cast<int>(K), static_cast<int>(NvS), static_cast<int>(NvS_padded),
        static_cast<int>(meta_stride), static_cast<int>(num_sms),
        static_cast<int>(rank), static_cast<int>(weights_off),
        static_cast<int>(barrier_off), with_weights, pdl_launch, current_stream());
}

// C++/JIT combine prologue entry.
void launch_combine_prologue_cxx(at::Tensor hidden_local,
                                 const at::Tensor& dup_groups,
                                 const at::Tensor& dup_loffs,
                                 const at::Tensor& dup_counts,
                                 int64_t H, int64_t NvS, int64_t num_sms,
                                 bool pdl_trigger) {
    moonep::launch_combine_prologue(
        hidden_local.data_ptr(), dup_groups.data_ptr(), dup_loffs.data_ptr(),
        dup_counts.data_ptr(), static_cast<int>(H), static_cast<int>(NvS),
        static_cast<int>(num_sms), pdl_trigger, current_stream());
}

// C++/JIT grad reduce entry.
void launch_grad_reduce_cxx(at::Tensor local_grad, at::Tensor reduce_buf,
                            const at::Tensor& experts, at::Tensor meta,
                            at::Tensor bar,
                            int64_t epn, int64_t H, int64_t Hp, int64_t R,
                            int64_t rank_stride, int64_t meta_stride,
                            int64_t num_sms, int64_t rank, int64_t barrier_off) {
    const bool bulk_aligned =
        reinterpret_cast<uintptr_t>(local_grad.data_ptr()) % 512 == 0 and
        reinterpret_cast<uintptr_t>(reduce_buf.data_ptr()) % 512 == 0 and
        (rank_stride * static_cast<int64_t>(sizeof(float))) % 512 == 0;
    moonep::launch_grad_reduce(
        local_grad.data_ptr(), reduce_buf.data_ptr(), experts.data_ptr(),
        meta.data_ptr(), bar.data_ptr(),
        static_cast<int>(epn), static_cast<int>(H), static_cast<int>(Hp),
        static_cast<int>(R), rank_stride, static_cast<int>(meta_stride),
        static_cast<int>(num_sms), static_cast<int>(rank),
        static_cast<int>(barrier_off), bulk_aligned, current_stream());
}

// C++/JIT fused owner-push prefetch entry.
void launch_prefetch_cxx(const std::vector<at::Tensor>& local_tensors,
                         const std::vector<at::Tensor>& pools,
                         const at::Tensor& experts, at::Tensor meta,
                         at::Tensor bar, int64_t epn, int64_t R,
                         int64_t meta_stride, int64_t num_sms,
                         int64_t rank, int64_t barrier_off) {
    TORCH_CHECK(local_tensors.size() == pools.size());
    TORCH_CHECK(local_tensors.size() >= 1 and local_tensors.size() <= 6,
                "prefetch supports 1 to 6 tensor pairs, got ", local_tensors.size());

    std::array<const void*, 6> src{};
    std::array<void*, 6> dst{};
    std::array<long long, 6> expert_bytes{};
    std::array<long long, 6> rank_stride_bytes{};
    for (size_t i = 0; i < local_tensors.size(); ++i) {
        src[i] = local_tensors[i].data_ptr();
        dst[i] = pools[i].data_ptr();
        expert_bytes[i] = static_cast<long long>(local_tensors[i][0].numel()) *
                          local_tensors[i].element_size();
        rank_stride_bytes[i] = static_cast<long long>(pools[i].stride(0)) *
                               pools[i].element_size();
    }
    moonep::launch_prefetch(
        src, dst, expert_bytes, rank_stride_bytes,
        static_cast<const int*>(experts.data_ptr()),
        static_cast<int*>(meta.data_ptr()), static_cast<int*>(bar.data_ptr()),
        static_cast<int>(epn), static_cast<int>(R), static_cast<int>(meta_stride),
        static_cast<int>(num_sms), static_cast<int>(local_tensors.size()),
        static_cast<int>(rank), static_cast<int>(barrier_off), current_stream());
}

// C++/JIT planning entry.
void launch_planning_cxx(const at::Tensor& tpe, const at::Tensor& topk,
                         at::Tensor meta, at::Tensor dst,
                         at::Tensor cu_seqlens, at::Tensor experts_to_copy,
                         at::Tensor zfr, at::Tensor remote_stats,
                         at::Tensor alloc, at::Tensor group_tokens, at::Tensor z,
                         at::Tensor local_hist, at::Tensor bar,
                         int64_t R, int64_t E, int64_t S, int64_t K,
                         int64_t NvS_cap, int64_t NvS, int64_t num_vblocks,
                         int64_t meta_stride, int64_t tpe_off, int64_t plan_off,
                         int64_t barrier_off, int64_t topk0_off, int64_t order_off,
                         int64_t order0_off, int64_t token_padding,
                         int64_t num_sms, int64_t rank) {
    moonep::launch_planning(
        tpe.data_ptr(), topk.data_ptr(), meta.data_ptr(),
        dst.data_ptr(), cu_seqlens.data_ptr(), experts_to_copy.data_ptr(),
        zfr.data_ptr(), remote_stats.data_ptr(), alloc.data_ptr(),
        group_tokens.data_ptr(), z.data_ptr(), local_hist.data_ptr(), bar.data_ptr(),
        static_cast<int>(R), static_cast<int>(E), static_cast<int>(S),
        static_cast<int>(K), static_cast<int>(NvS_cap),
        static_cast<int>(NvS), static_cast<int>(num_vblocks),
        static_cast<int>(meta_stride), static_cast<int>(tpe_off),
        static_cast<int>(plan_off), static_cast<int>(barrier_off),
        static_cast<int>(topk0_off), static_cast<int>(order_off),
        static_cast<int>(order0_off), static_cast<int>(token_padding),
        static_cast<int>(num_sms), static_cast<int>(rank), current_stream());
}

// C++/JIT inter-rank sync entry.
void launch_inter_rank_sync_cxx(at::Tensor meta, at::Tensor bar,
                                int64_t R, int64_t meta_stride,
                                int64_t rank, int64_t barrier_off) {
    moonep::launch_inter_rank_sync(
        static_cast<int*>(meta.data_ptr()), static_cast<int*>(bar.data_ptr()),
        static_cast<int>(R), static_cast<int>(meta_stride),
        static_cast<int>(rank), static_cast<int>(barrier_off), current_stream());
}

}  // namespace

/**
 * Return the VMM allocation granularity in bytes for the current device. The
 * granularity depends on the shareable handle type, so callers must pass the
 * same `use_fabric` they will allocate with.
 */
int64_t get_vmm_granularity(bool use_fabric) {
    int device_id;
    HGGCCHECK(hggcGetDevice(&device_id));

    HGdevice cu_device;
    HGCHECK(hgDeviceGet(&cu_device, device_id));

    HGmemAllocationProp prop = {};
    prop.type = HG_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = HG_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    prop.requestedHandleTypes = nvl_handle_type(use_fabric);

    size_t granularity;
    HGCHECK(hgMemGetAllocationGranularity(
        &granularity, &prop, HG_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    return static_cast<int64_t>(granularity);
}

PYBIND11_MODULE(_C, m) {
    m.def("nvl_fabric_supported", &nvl_fabric_supported,
          "Whether the current device can export HG_MEM_HANDLE_TYPE_FABRIC "
          "handles (required for an EP group spanning more than one node).");
    m.def("nvl_dist_alloc", &nvl_dist_alloc,
          pybind11::arg("shape"), pybind11::arg("dtype"),
          pybind11::arg("use_fabric"),
          "Allocate a local chunk and export a shareable handle for it. Returns "
          "(keepalive tensor, posix fd or -1, fabric handle words).");
    m.def("nvl_dist_map", &nvl_dist_map,
          pybind11::arg("chunk_shape"), pybind11::arg("dtype"),
          pybind11::arg("fds"), pybind11::arg("fabric_words"),
          pybind11::arg("local_rank"), pybind11::arg("world_size"),
          pybind11::arg("use_fabric"),
          "Map every rank's chunk into one contiguous VA region (all RW).");
    m.def("get_vmm_granularity", &get_vmm_granularity,
          pybind11::arg("use_fabric"),
          "Return VMM allocation granularity in bytes for the given handle type.");

    // JIT runtime init (library root / PPU home / CUTLASS include).
    moonep::jit::register_apis(m);

    // C++/JIT kernels.
    m.def("launch_dispatch_cxx", &launch_dispatch_cxx,
          "C++/JIT dispatch kernel (validation stays on the Python side).");
    m.def("launch_dispatch_epilogue_cxx", &launch_dispatch_epilogue_cxx,
          "C++/JIT dispatch epilogue kernel (validation stays on the Python side).");
    m.def("launch_combine_cxx", &launch_combine_cxx,
          "C++/JIT combine kernel (validation stays on the Python side).");
    m.def("launch_combine_prologue_cxx", &launch_combine_prologue_cxx,
          "C++/JIT combine prologue kernel (validation stays on the Python side).");
    m.def("launch_grad_reduce_cxx", &launch_grad_reduce_cxx,
          "C++/JIT grad reduce kernel (validation stays on the Python side).");
    m.def("launch_prefetch_cxx", &launch_prefetch_cxx,
          "C++/JIT prefetch kernel (validation stays on the Python side).");
    m.def("launch_planning_cxx", &launch_planning_cxx,
          "C++/JIT planning kernel (validation stays on the Python side).");
    m.def("launch_inter_rank_sync_cxx", &launch_inter_rank_sync_cxx,
          "C++/JIT inter-rank sync kernel.");
}
