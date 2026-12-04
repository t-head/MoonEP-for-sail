# Contributing to MoonEP-for-sail

Thank you for your interest in contributing to MoonEP-for-sail! This repository is a PPU-oriented fork of
[MoonEP](https://github.com/MoonshotAI/MoonEP), an Expert Parallelism communication library that keeps token loads
perfectly balanced across ranks via dynamic redundant experts. This guide describes how to contribute to the fork.

## Before You Start

- **Open an issue first** for significant changes or new features so we can discuss the approach before implementation.
- **Check existing issues and pull requests** to avoid duplicating ongoing work.
- **Ask questions** if you are unsure about the API, supported hardware, or testing requirements.
- **License**: Follow [LICENSE](LICENSE) and preserve existing copyright and third-party notices, including upstream
  MoonEP notices.

## Getting Started

1. **Fork the repository**: Fork this MoonEP-for-sail repository and clone your fork locally.
2. **Create a branch**: Prefer `<type>/<short-description>`, using lowercase letters, digits, and hyphens
   (e.g., `fix/dispatch-buffer`, `perf/ep64-combine`, or `docs/build-command`).

   ```bash
   git checkout -b <my-feature-branch>
   ```

3. **Build and test**: Follow the instructions below and the [README](README.md#build--test).
4. **Commit and push**: Stage only files relevant to your change, include a DCO sign-off, and reference the relevant issue.

   ```bash
   git add <files-to-commit>
   git commit -s -m "Summarize your change" -m "Explain the problem, solution, and relevant limitations." \
     -m "Refs #<issue-number>"
   git push --set-upstream origin <my-feature-branch>
   ```

5. **Open a pull request**: Describe the change, its limitations, and the validation performed.

### External pull request checkin

Fork pull requests do not run on the repository's self-hosted runners automatically. After reviewing the exact head commit, a maintainer can manually dispatch **MoonEP Checkin** with the PR number and full head SHA. The workflow verifies that the PR is still open at that commit, runs the SAIL build and 890P hardware case, and reports the `checkin` status to the PR head.

## What We're Looking For

- **Bug fixes**: Reproducible fixes for planning, dispatch, combine, weight prefetch, and gradient reduction.
- **Performance improvements**: Measured PPU kernel, ICNLink communication, and memory-traffic optimizations.
- **Framework integration**: Improvements to the Python API, static-shape buffers, zero-copy usage, and plan reuse.
- **Expert-weight formats**: Improvements to BF16, INT8, FP8, packed MXFP4, and quantization-scale prefetch.
- **Build and runtime support**: Improvements to SAIL/HGGC integration, runtime JIT compilation, and supported backends.
- **Tests and documentation**: Regression coverage, reproducible benchmarks, and clearer usage examples.

## Building and Testing

### Environment and Build

The supported devices are **Zhenwu 810E / M890**. Set up a compatible T-Head SAIL SDK, SAIL-enabled PyTorch,
PCCL installation, and Python test dependencies such as `pytest`. Distributed kernel tests require multiple devices
with ICNLink connectivity; multi-node runs also require the appropriate fabric configuration.

PCCL is a dependency of this fork, not its public API. The build defaults to `/usr/local/pccl`; set `PCCL_HOME`
if PCCL is installed elsewhere. See [setup.py](setup.py) for SDK and optional ltOki detection.

Build from the repository root:

```bash
python ./setup.py build_ext --inplace
```

This builds the `moonep._C` host/pybind extension and stages device headers. Kernels in `csrc/impls` are specialized
and compiled at runtime by `csrc/jit`, with artifacts cached under `~/.moonep` by default. A successful extension
build alone does not validate the JIT kernels; run the relevant distributed tests.

### Functional Tests

For a single-node, eight-device setup, run the relevant tests from the repository root:

```bash
torchrun --nproc_per_node=8 -m pytest tests/test_planning.py
torchrun --nproc_per_node=8 -m pytest tests/test_dispatch.py
torchrun --nproc_per_node=8 -m pytest tests/test_combine.py
torchrun --nproc_per_node=8 -m pytest tests/test_e2e.py
torchrun --nproc_per_node=8 -m pytest tests/test_grad_reduce.py
torchrun --nproc_per_node=8 -m pytest tests/test_prefetch.py
```

Generic prefetch validation can run without devices after the extension has been built:

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_prefetch.py -k generic_cpu
```

These checks do not replace distributed transfer and kernel tests. For changes affecting multiple nodes, validate
with the corresponding `torchrun` multi-node configuration and EP group sizes.

- Add regression tests that reproduce the bug or exercise the new behavior.
- Cover forward and backward paths, saved-plan reuse, padding, and supported shapes affected by the change.
- Cover stream ordering and zero-copy lifetimes when changing asynchronous or buffer behavior.
- For prefetch changes, verify weight and scale bytes for affected formats and test both ltOki and bulk backends
  where supported. `MOONEP_ENABLE_PREFETCH_LTOKI=0` selects the bulk path; `=1` opts into ltOki on supported PPU targets.
- State exactly which tests ran, the device and EP configuration, and any untested paths or skipped cases.

### Performance Validation

Use [benchmarks/bench_comm.py](benchmarks/bench_comm.py) for operator-level communication measurements. For example,
on an eight-device M890 setup:

```bash
torchrun --nproc_per_node=8 -m benchmarks.bench_comm \
  --ep 8 --experts 896 --hidden 3584 --topk 16 --hp 3072 \
  --num-sms 39 --maxvios 0.2,1,2,5,10,20 --warmup 20 --iters 50
```

- Compare the baseline and modified commits under the same hardware, software, routing, and timing configuration.
- Report the device model, SDK/PyTorch/PCCL versions, topology, EP size, `S`, `H`, `H'`, `E`, `K`, configured SM count,
  backend, dtype, warmup count, iteration count, and relevant environment overrides.
- Distinguish target MaxVio from realized routing imbalance, and report deduplication and expert-copy changes when
  they affect the logical payload.
- Report planning latency in **us** and bandwidth in **GB/s**, preserving the benchmark's byte accounting.
  Dispatch/combine use deduplicated logical payload bytes; prologue/epilogue use modeled HBM read/write traffic;
  prefetch/gradient reduction use logical bytes based on the maximum owner's expert-slot count.
- Keep forward and backward measurements identifiable. Do not present separately timed operators as a measured
  end-to-end total or logical bandwidth as hardware-measured link traffic.
- Configured SM counts do not apply equally to every kernel: prologue/epilogue default to all device SMs, and ltOki
  prefetch uses a single block. Record overrides such as `MOONEP_NUM_SMS_DEDUP`.
- Repeat measurements to assess variability and report regressions as well as improvements. With tokens per rank
  fixed, different EP sizes are not fixed-global-traffic scaling measurements.

## Making Your Contribution Successful

### Scope and Focus

- Keep changes focused on a single issue or feature.
- Break large changes into smaller, reviewable pieces where possible.
- Avoid unrelated formatting, refactoring, or generated files.
- Preserve upstream attribution and distinguish fork-specific changes from upstream behavior.

### Communication Invariants

Changes to communication kernels or buffer layouts must preserve:

- **Perfect balance**: Each rank processes exactly `S × K` real routed tokens, with explicit padding where required.
- **Static shapes and layouts**: Keep buffer extents, alignment, expert-slot mapping, and `cu_seqlens` consistent.
- **Plan reuse**: A saved plan must remain valid for combine and backward paths that reuse it.
- **Collective completion**: All participating ranks must follow the required call sequence, including ranks with no
  local payload. Preserve cross-rank barriers and stream/event ordering.
- **Weight and gradient ownership**: Prefetch the selected remote experts and reduce their gradients back to the
  correct home ranks.
- **Buffer lifetimes**: Zero-copy views alias communication storage and must not outlive its reuse.

### Changes Requiring Discussion

- **Public API changes**: Discuss changes to `Buffer`, argument semantics, tensor layouts, or return values before
  implementation. Describe compatibility, impact on integrating frameworks, and migration where needed.
- **Architecture-specific changes**: This fork targets Zhenwu 810E / M890. Explain hardware assumptions, SDK
  requirements, and maintenance plans for additional targets.
- **New backends or data formats**: Describe collective semantics, byte layout, alignment, and validation coverage.
- **External workarounds**: Explain the root cause and affected driver, SDK, library, or framework versions.

For substantial features, open an issue, discuss the design with maintainers, and agree on the approach before
implementation. Include the proposed API or architecture, correctness tests, and expected performance impact.

## Code Style

### General Guidelines

- Match the surrounding code; use four spaces for indentation in Python and C++/HGGC code, not tabs.
- Prefer lines within 120 characters without reformatting unrelated code.
- Follow the existing C++ brace style and use clear, descriptive names.
- Keep Python APIs in `moonep`, C++ interfaces in the `moonep` namespace, and environment controls under `MOONEP_`.
- Preserve existing SDK and framework API names; do not mechanically rename external symbols for this fork.
- Keep shape suffixes such as `_sh`, `_sk`, and `_nvsh` consistent with tensor layouts.

### PPU Kernels and Runtime JIT

- Minimize register pressure, warp divergence, and unnecessary memory traffic in performance-critical kernels.
- State alignment, shared-memory, warp-role, and occupancy assumptions for architecture-specific optimizations.
- Use the existing kernel launchers in `csrc/kernels` and JIT launch helpers rather than bypassing cooperative launch
  configuration, error checks, or stream selection.
- Keep shared constants and layouts consistent between Python, host launchers, and device kernels.
- Preserve synchronization and memory-ordering semantics when changing PPU bulk-copy or ICNLink operations.
- If changing JIT specialization or source generation, ensure cache inputs reflect the compiled behavior.

### Validation and Resource Management

- Validate Python API inputs using the module's existing validation conventions.
- Use `MOONEP_HOST_ASSERT` for host-side invariants and the existing `MOONEP_LAUNCH_CHECK`, `HGCHECK`, or `HGGCCHECK`
  helpers for the corresponding launch, driver, or runtime errors.
- Use the existing tensor and shared-buffer allocation paths; preserve alignment, mapping, and ownership rules.
- Release resources only after their readers and asynchronous operations have completed. Destroy buffers before
  destroying the distributed process group.

### Comments and Documentation

- Write documentation in English.
- Explain non-obvious constraints and invariants rather than narrating the code.
- Update API documentation and tests together when changing shapes, dtypes, or synchronization contracts.
- Avoid trailing whitespace and keep Markdown examples runnable for the stated environment.

## Pull Request Guidelines

Use a clear, descriptive title and reference the relevant issue in the description. Include:

- The problem, solution, and scope of the change.
- Public API or integration impact, limitations, and hardware assumptions.
- Build and test commands, results, and configurations actually used.
- Reproducible before/after measurements for performance changes.

Consider updating your branch against the latest target branch and resolve relevant integration issues before
merging. For documentation-only changes, check links and command examples and state that hardware tests were not run.

### Commit Messages

Write concise English messages that describe the complete change.

**Required**

- Use a nonempty imperative title and leave the second line blank.
- Explain the problem, solution, and relevant limitations. For breaking changes, include the impact and migration.
- Reference a real, relevant issue. Use `Refs #123` for related or partial work; use `Closes` or `Fixes` only when
  resolving it and intending closure. Cross-repository references (`Refs owner/repo#123`) are also accepted.
- Include an author-matching DCO sign-off as described under [Signed Commits](#signed-commits).

**Recommended**

- Follow recent commit style. A `MoonEP:` prefix or a suitable `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `perf:`,
  or `chore:` prefix can help identify the change.
- Prefer 1–3 short bullet points describing the main changes and their purpose.
- Preserve proper nouns, acronyms, and code identifiers in titles.
- Place the issue reference immediately before the sign-off block, with a blank line before this group.

Example (the issue number and identity are placeholders):

```text
MoonEP: Fix dispatch buffer validation

- Validate input tensor shapes before launching dispatch.
- Add regression coverage for invalid buffer layouts.

Refs #123
Signed-off-by: Your Name <your@email.com>
```

### Signed Commits

All commits must be signed off to certify you have the right to submit the contribution:

```bash
git commit -s -m "Summarize your change" -m "Explain the problem, solution, and relevant limitations." \
  -m "Refs #<issue-number>"
```

This adds: `Signed-off-by: Your Name <your@email.com>`

At least one `Signed-off-by` line must exactly match the commit author name and email.
GitHub noreply addresses are accepted when both fields match.

This certifies your agreement with the Developer Certificate of Origin (DCO).

```
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

## Code Review Process

1. **Maintainer review**: MoonEP-for-sail maintainers review the design, implementation, and validation.
2. **Discussion**: We may ask questions or request changes.
3. **Iteration**: Address feedback and update the pull request.
4. **Approval**: Once approved, the contribution can be merged.

## Communication and Getting Help

- Use this repository's issues for bug reports, feature requests, and design discussions.
- Use pull requests for contribution review and implementation feedback.
- Refer to the [README](README.md), [tests](tests), and [benchmarks](benchmarks) for usage and validation examples.

Thank you for helping improve MoonEP-for-sail!
