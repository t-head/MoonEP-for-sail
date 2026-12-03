# MoonEP-for-sail

## Overview

This repository is a PPU-oriented fork of MoonEP.

MoonEP is an Expert Parallelism communication library that keeps token loads perfectly balanced across ranks via dynamic redundant experts.

**Notation**: `S` = input tokens per rank, `K` = routed top-k per token.

1. **Perfect balance**: every rank receives exactly `S × K` tokens, no matter how skewed the routing is. A small number of redundant experts is planned online from the current router outputs and prefetched before expert computation; their gradients are reduced back to their home ranks in the backward pass.
2. **Online planning**: a near-optimal GPU planning kernel with negligible overhead
3. **Zero copy and static shapes**: fused permute/unpermute — tokens are sent directly to their expert-grouped positions on remote ranks and buffer views are returned to the computation. Only a fixed `S × K` buffer is needed, and statically known shapes eliminate per-layer MoE host synchronization.
4. **PPU-specific extensions and optimizations**:
   - PCCL integration.
   - PPU bulk-copy kernels tuned for low-SM operation and EP64 combine.
   - An ltOki remote-DMA weight-prefetch backend on supported PPU targets.
   - Expert-weight prefetch supports BF16, INT8, FP8 (E4M3/E5M2), and packed MXFP4.
   - Optional block-wise or channel-wise scales for quantized weights.
   - Up to six weight/scale tensor pairs can be fused into a single launch.

## Performance

### Benchmark configuration and metrics

| Parameter | Value |
| :---: | :---: |
| Device | Zhenwu M890 |
| EP ranks | 8, 16, 32, 64 |
| Configured communication SMs | 39 (`--num-sms 39`) |
| Tokens per rank (`S`) | 8192 |
| Hidden size (`H`) | 3584 |
| Expert FFN intermediate size (`H'`) | 3072 |
| Routed experts (`E`) | 896 |
| Top-k (`K`) | 16 |
| Target MaxVio | 0.2, 1, 2, 5, 10, 20 |

Router imbalance is defined as:

$$\text{MaxVio} = \max_e \left( \frac{T_e}{\bar{T}} \right) - 1$$

where $T_e$ is the number of tokens routed to expert $e$, and $\bar{T}$ is the expected number under perfect balance. MaxVio = 0 means perfectly balanced routing. Table columns refer to **target** MaxVio; the realized value can differ slightly because routing is sampled.

- **Planning** is reported in **us**; every other metric is reported in **GB/s**, using the report's bandwidth fields directly. Forward (`fwd`) and backward (`bwd`) measurements are kept separate.
- **Dispatch/combine** bandwidth uses deduplicated logical token payload bytes, not hardware-measured link traffic. Combine excludes its separately timed prologue.
- **Dispatch epilogue / combine prologue** bandwidth uses the benchmark's total HBM read/write byte model, not measured physical traffic. These kernels default to all device SMs unless `MOONEP_NUM_SMS_DEDUP` is set.
- **Weight prefetch / gradient reduction** bandwidth uses logical expert-weight or gradient bytes based on the maximum owner's expert-slot count. Prefetch and gradient reduction include collective completion; ltOki prefetch uses a single block, while the bulk backend uses the configured SM count.
- The 39-SM setting is a configuration value, not a guarantee that every kernel occupies 39 SMs. Each data point is one benchmark run's cross-rank mean, without repeated-run confidence intervals. Since `S` stays fixed per rank, global token count and deduplication ratio change with EP size; these are not fixed-traffic scaling measurements.

### Planning (us)

| EP | MaxVio 0.2 | MaxVio 1 | MaxVio 2 | MaxVio 5 | MaxVio 10 | MaxVio 20 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | 69.70 | 69.70 | 69.94 | 69.56 | 69.27 | 69.53 |
| 16 | 71.97 | 71.64 | 72.22 | 71.66 | 72.36 | 72.43 |
| 32 | 77.79 | 119.90 | 104.20 | 78.07 | 77.89 | 77.79 |
| 64 | 137.60 | 116.00 | 99.57 | 99.71 | 99.30 | 99.93 |

### Dispatch (GB/s)

| EP | Direction | MaxVio 0.2 | MaxVio 1 | MaxVio 2 | MaxVio 5 | MaxVio 10 | MaxVio 20 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | fwd / bwd | 316 / 332 | 315 / 331 | 316 / 333 | 312 / 333 | 316 / 334 | 318 / 330 |
| 16 | fwd / bwd | 306 / 315 | 306 / 315 | 305 / 315 | 306 / 314 | 306 / 314 | 294 / 303 |
| 32 | fwd / bwd | 298 / 305 | 294 / 305 | 297 / 304 | 298 / 301 | 290 / 299 | 262 / 263 |
| 64 | fwd / bwd | 294 / 300 | 293 / 296 | 293 / 299 | 290 / 294 | 285 / 283 | 269 / 269 |

### Combine (GB/s)

| EP | Direction | MaxVio 0.2 | MaxVio 1 | MaxVio 2 | MaxVio 5 | MaxVio 10 | MaxVio 20 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | fwd / bwd | 339 / 336 | 339 / 336 | 338 / 336 | 340 / 337 | 339 / 335 | 340 / 336 |
| 16 | fwd / bwd | 312 / 312 | 315 / 313 | 308 / 312 | 313 / 310 | 311 / 307 | 286 / 279 |
| 32 | fwd / bwd | 295 / 295 | 296 / 295 | 295 / 294 | 295 / 293 | 283 / 280 | 228 / 230 |
| 64 | fwd / bwd | 290 / 289 | 290 / 289 | 290 / 289 | 290 / 289 | 290 / 288 | 289 / 287 |

### Dispatch epilogue / combine prologue (GB/s)

| EP | Kernel | MaxVio 0.2 | MaxVio 1 | MaxVio 2 | MaxVio 5 | MaxVio 10 | MaxVio 20 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | Epilogue fwd / bwd | 2258 / 2254 | 2257 / 2251 | 2256 / 2262 | 2255 / 2264 | 2258 / 2258 | 2247 / 2241 |
| 8 | Prologue fwd / bwd | 2401 / 2401 | 2395 / 2399 | 2399 / 2399 | 2397 / 2394 | 2395 / 2395 | 2399 / 2398 |
| 16 | Epilogue fwd / bwd | 2261 / 2266 | 2263 / 2265 | 2271 / 2274 | 2263 / 2264 | 2271 / 2271 | 2269 / 2271 |
| 16 | Prologue fwd / bwd | 2366 / 2367 | 2363 / 2363 | 2366 / 2365 | 2362 / 2364 | 2364 / 2362 | 2358 / 2357 |
| 32 | Epilogue fwd / bwd | 2268 / 2267 | 2271 / 2267 | 2269 / 2269 | 2277 / 2274 | 2276 / 2277 | 2279 / 2275 |
| 32 | Prologue fwd / bwd | 2312 / 2313 | 2310 / 2310 | 2308 / 2308 | 2309 / 2311 | 2307 / 2303 | 2301 / 2300 |
| 64 | Epilogue fwd / bwd | 2214 / 2223 | 2225 / 2221 | 2226 / 2224 | 2202 / 2222 | 2218 / 2220 | 2205 / 2208 |
| 64 | Prologue fwd / bwd | 2242 / 2238 | 2241 / 2238 | 2240 / 2237 | 2235 / 2237 | 2230 / 2234 | 2218 / 2214 |

### Weight prefetch / gradient reduction (GB/s)

| EP | Kernel | MaxVio 0.2 | MaxVio 1 | MaxVio 2 | MaxVio 5 | MaxVio 10 | MaxVio 20 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 8 | Prefetch | 355 | 353 | 361 | 351 | 359 | 362 |
| 8 | Grad reduce | 325 | 300 | 341 | 300 | 337 | 322 |
| 16 | Prefetch | 361 | 361 | 357 | 360 | 363 | 363 |
| 16 | Grad reduce | 340 | 329 | 293 | 316 | 322 | 324 |
| 32 | Prefetch | 361 | 365 | 359 | 365 | 366 | 361 |
| 32 | Grad reduce | 315 | 343 | 317 | 342 | 328 | 315 |
| 64 | Prefetch | 352 | 367 | 365 | 369 | 367 | 367 |
| 64 | Grad reduce | 317 | 327 | 322 | 346 | 324 | 327 |

## Supported Devices

- Zhenwu 810E / M890

## Usage

### Integration

**Notation**: `S` = input tokens per rank, `K` = routed top-k per token, `E` = total routed experts in the EP group, `R` = number of EP ranks (EP comm size), `epn = E/R` = local experts and prefetch/reduce slots per rank, `NvS` = dispatched token slots per rank (`S × K` real tokens plus per-VM-group padding), `H` = hidden size, `H'` = expert FFN intermediate size.

MoonEP's communication API receives each projection as a local expert tensor `[epn, H, H']` plus an all-rank prefetch-buffer view `[R, epn, H, H']`. The integrating framework exposes this rank's local experts followed by its local prefetch slice as one contiguous `[2*epn, H, H']` compute view for the VM group GEMM; the planner-produced `cu_seqlens[2*epn]` selects the active rows.

#### Weight buffer

<img src="figure/weight_buffer.png" alt="MoonEP weight buffer layout" width="1000">

For each expert projection (gate/up/down), the framework builds two related views:

- **Communication view `[R, epn, H, H']`**: all ranks' prefetch pools mapped directly for `buffer.prefetch_weight`.
- **Compute view `[2*epn, H, H']`**: rows `[0, epn)` alias this rank's local parameter weights; rows `[epn, 2*epn)` alias this rank's prefetch slice. The VM group GEMM and `cu_seqlens` use this compact row order without mapping the other ranks' parameter weights.

Each rank's prefetch pool is process-global and shared by all layers, so the extra physical cost is `epn` expert weights per projection in total, not per layer.

Each rank has `epn` prefetch slots. The planner moves experts from at most one remote home group to each destination rank, so these slots cover every remote expert segment.

#### Gradient buffers (training only)

<img src="figure/grad_buffer.png" alt="MoonEP grad buffer and grad reduce" width="1000">

Training mirrors the compact weight layout in fp32:

- **Local grad `[epn, H, H']`**: this rank's parameter grads.
- **Compute grad view `[2*epn, H, H']`**: the local grad followed by this rank's reduce-buffer slice. The tail contains temporary prefetch-slot grads and stays separate from the framework's own parameter-grad reduction.
- **Reduce buffer**: every rank maps all `R` reduce buffers as one `[R, epn, H, H']` view. `reduce_grad` lets each rank read the slots holding its own experts' grads from every rank's reduce buffer (remote reads over ICNLink), accumulate them into its local parameter grad, then zero its own consumed slots for the next microbatch.

### API walkthrough

```python
from moonep import Buffer

buffer = Buffer(S=4096, H=7168, K=8, E=256, num_ep_ranks=8,
                num_sms=32, token_padding=128)
```

- `num_sms=None` defaults to 32. The current implementation derives `epn = E // num_ep_ranks` internally.
- `dispatch` / `combine` / `prefetch_tensors` / `prefetch_weight` / `reduce_grad` all accept `async_finish=True` to run on the comm stream and return a CUDA event.
- `combine` defaults to `inter_rank_sync=True`, which runs an explicit rank sync before staging. Pass `inter_rank_sync=False` to skip this pre-staging sync; the combine kernel still performs its own entry cross-rank barrier.

#### dispatch fwd

```python
hidden_nvsh, route_weights_nvs, cu_seqlens, plan = buffer.dispatch(
    hidden_sh,          # [S, H] bf16
    route_weights_sk,   # [S, K] fp32
    topk_experts_sk,    # [S, K] int32
    tokens_per_expert,  # [E] int32, local count
)
# hidden_nvsh:       [NvS, H] bf16 — dispatched tokens in physical VM group order
# route_weights_nvs: [NvS] fp32
# cu_seqlens:        [2*epn] int32 — padded token end offset per VM group row
# plan:              MoonEPCommPlan — save it for prefetch/combine and both backward passes

# One fused launch accepts 1–6 source/pool pairs, including mixed weight and
# scale dtypes. The framework still owns physical padding and the contiguous
# [2*epn, ...] compute aliases described above.
buffer.prefetch_tensors(
    plan,
    local_tensors=(local_gate_up_weight, local_down_weight,
                   local_gate_up_scale, local_down_scale),
    prefetch_buffers=(gate_up_prefetch_pool, down_prefetch_pool,
                      gate_up_scale_pool, down_scale_pool),
)

# The three-weight / optional three-scale API remains available.
buffer.prefetch_weight(
    plan=plan,
    local_gate_weight=local_gate_weight,        # [epn, H, H'] bf16
    local_up_weight=local_up_weight,            # [epn, H, H'] bf16
    local_down_weight=local_down_weight,        # [epn, H, H'] bf16
    gate_prefetch_buffer=gate_prefetch_buffer,  # [R, epn, H, H'] bf16
    up_prefetch_buffer=up_prefetch_buffer,      # [R, epn, H, H'] bf16
    down_prefetch_buffer=down_prefetch_buffer,  # [R, epn, H, H'] bf16
)
# The framework's GEMM view aliases local_*_weight followed by this rank's
# *_prefetch_buffer slice as [2*epn, H, H'].
```

#### dispatch bwd

Backward of dispatch: sum each token's K dispatched grad copies back to token-major — a combine — and reduce duplicated experts' weight grads back to their home ranks.

```python
grad_hidden_sh, _, _ = buffer.combine(
    plan=plan,
    hidden_nvsh=grad_hidden_nvsh,    # [NvS, H] bf16
)
# grad_hidden_sh: [S, H] bf16

buffer.reduce_grad(
    plan=plan,
    local_gate_grad=local_gate_grad,          # [epn, H, H'] fp32
    local_up_grad=local_up_grad,              # [epn, H, H'] fp32
    local_down_grad=local_down_grad,          # [epn, H, H'] fp32
    gate_reduce_buffer=gate_reduce_buffer,  # [R, epn, H, H'] fp32
    up_reduce_buffer=up_reduce_buffer,      # [R, epn, H, H'] fp32
    down_reduce_buffer=down_reduce_buffer,  # [R, epn, H, H'] fp32
)
# The framework's GEMM grad view aliases local_*_grad followed by this rank's
# *_reduce_buffer slice as [2*epn, H, H'].
```

#### combine fwd

```python
output_sh, gathered_route_weights_sk, _ = buffer.combine(
    plan=plan,
    hidden_nvsh=expert_output_nvsh,       # [NvS, H] bf16
    route_weights_nvs=route_weights_nvs,  # [NvS] fp32, optional
)
# output_sh:                 [S, H] bf16 — combined token-major output
# gathered_route_weights_sk: [S, K] fp32 or None — routing weights gathered back to token-major
```

#### combine bwd

Backward of combine: scatter the output grad back to VM group order by re-dispatching with the saved plan — planning is skipped and no prefetch is needed.

```python
grad_expert_output_nvsh, _, _, _ = buffer.dispatch(
    grad_output_sh,    # [S, H] bf16
    plan=plan,
)
# grad_expert_output_nvsh: [NvS, H] bf16
```

#### zero_copy

By default `dispatch` returns fresh tensors and `combine` first copies its inputs into the NVL shard. Hidden states and route weights have independent zero-copy controls; enable both only when both outputs can be consumed before the next communication call:

```python
hidden_nvsh, route_weights_nvs, cu_seqlens, plan = buffer.dispatch(
    hidden_sh, route_weights_sk, topk_experts_sk, tokens_per_expert,
    zero_copy=True,
    router_weights_zero_copy=True,
)
# hidden_nvsh / route_weights_nvs are views of the NVL buffer;
# the expert FFN must write its output in place on hidden_nvsh
output_sh, gathered_route_weights_sk, _ = buffer.combine(
    plan=plan,
    hidden_nvsh=hidden_nvsh,
    route_weights_nvs=route_weights_nvs,
    zero_copy=True,
    router_weights_zero_copy=True,
)
```

- The views alias buffer state that the next `dispatch` / `combine` overwrites — do not hold them across communication calls (autograd must not save them for backward; that case requires `zero_copy=False`).

```python
# explicitly release VMM/ICNLink resources held by the Buffer before destroying the process group
buffer.destroy()
```

## Build & Test

```bash
python ./setup.py build_ext --inplace
```

Only the thin host/pybind layer is built ahead of time. CUDA C++ kernels in
`csrc/impls` are specialized and compiled by the runtime JIT, with cubins cached
under `~/.moonep` by default. On PPU hosts the JIT uses `PPU_SDK`/`PPU_PATH` and
its bundled CUDA toolkit and `hgobjdump`. On SM89 PPU hosts with ltOki support,
prefetch selects the ltOki specialization
by default. Set `MOONEP_ENABLE_PREFETCH_LTOKI=0` to force the bulk-store path;
`=1` opts in explicitly on other supported PPU targets.

```bash
# run tests (requires multiple GPUs + ICNLink)
torchrun --nproc_per_node=8 -m pytest tests/test_planning.py
torchrun --nproc_per_node=8 -m pytest tests/test_dispatch.py
torchrun --nproc_per_node=8 -m pytest tests/test_combine.py
torchrun --nproc_per_node=8 -m pytest tests/test_e2e.py
torchrun --nproc_per_node=8 -m pytest tests/test_grad_reduce.py
torchrun --nproc_per_node=8 -m pytest tests/test_prefetch.py

# generic prefetch count/native validation does not require GPUs
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_prefetch.py -k generic_cpu
```

## Acknowledgments

This library is inspired by the following works:

- [DeepEP](https://github.com/deepseek-ai/DeepEP)
- [Echo](https://arxiv.org/abs/2603.07685)
- [UltraEP](https://github.com/Dots-Infra/UltraEP)

## Citation

```bibtex
@misc{moonep2026,
      title={MoonEP: A Perfectly Balanced Expert Parallelism Library via Dynamic Redundant Experts},
      author={Yutian Chen, Cong Li, Yucheng Wang, Ming Wei},
      year={2026},
      publisher = {GitHub},
      howpublished = {\url{https://github.com/MoonshotAI/MoonEP}},
}
```
