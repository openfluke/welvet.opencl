# Welvet OpenCL

**welvet.opencl** is the native OpenCL GPU backend for **Welvet**, the 3D volumetric AI engine. It ports the C++ layer, volume, and training implementation from [welvet.cuda](https://github.com/openfluke/welvet.cuda) and runs device operations using OpenCL C kernels. [Go Welvet](https://github.com/openfluke/welvet) defines the engine semantics. The library and CLI run standalone, without CUDA, Go, or Python.

**GPU backend only.** `welvet.opencl` selects OpenCL GPU devices. If no compatible GPU is available or a GPU operation fails, it returns an error. It never switches to an OpenCL CPU device or a CPU backend. For CPU execution, use [welvet.cpp](https://github.com/openfluke/welvet.cpp).

| | |
|--|--|
| **Version** | [**`0.79`**](https://github.com/openfluke/welvet.opencl/releases/tag/v0.79) — all 29 [training modes](docs/TRAINING_PARITY.md) signed off on the FP64 OpenCL fixture matrix |
| **Engine coverage** | [Verified features and remaining gaps](#engine-coverage) |
| **Compute** | OpenCL C 1.2 GPU kernels; tested on Linux with NVIDIA GTX 1650 SUPER |
| **Parity reference** | [openfluke/welvet](https://github.com/openfluke/welvet) |
| **CUDA comparison** | [CUDA `0.79` (`ce206d0`)](https://github.com/openfluke/welvet.cuda/tree/ce206d0f652862d5ec671b3bc3bac9639faa11be); [parity audit](#cuda-parity-audit) |
| **Interop** | C ABI, [model-session ABI 1](docs/MODEL_ABI.md), CUDA-compatible `w2a` test wires, and opt-in `nativeopencl` in Go Welvet |
| **Validation** | [w2a](https://github.com/openfluke/w2a) via `scripts/test-w2a.sh` |

| Repo | Role |
|------|------|
| [openfluke/welvet](https://github.com/openfluke/welvet) | Go engine — reference for layers, numerical types, quants, training, and ENTITY |
| **welvet.opencl** (this tree) | Standalone C++ engine with OpenCL kernels and a C ABI |
| [openfluke/welvet.cpp](https://github.com/openfluke/welvet.cpp) | C++ CPU/SIMD engine — reference for native interfaces and wire formats |
| [openfluke/welvet.vulkan](https://github.com/openfluke/welvet.vulkan) | Cross-vendor compute sibling — reference for device buffers, capabilities, and parity tooling |
| [openfluke/welvet.cuda](https://github.com/openfluke/welvet.cuda) / [welvet.rocm](https://github.com/openfluke/welvet.rocm) | NVIDIA CUDA / AMD HIP native engines |
| [openfluke/welvet.metal](https://github.com/openfluke/welvet.metal) / [welvet.mlx](https://github.com/openfluke/welvet.mlx) | Apple Metal / Apple MLX native engines |
| [openfluke/welvet.qnn](https://github.com/openfluke/welvet.qnn) | Qualcomm Hexagon HTP engine |
| [openfluke/w2a](https://github.com/openfluke/w2a) | Test harness, Go↔native parity, and timings |

## Architecture: Dense is the shared MatVec microkernel

A `1 × 1 × 1` volume is a single cell with a layer stack. Larger volumes connect cells that each have their own stack. The OpenCL engine owns that topology without a Go process orchestrating individual layers.

As in Go Welvet, Dense provides the shared matrix–vector path for weighted projections. Attention's Q/K/V/O projections and SwiGLU's gate/up/down projections reuse Dense; attention, normalization, Softmax, and other layer-specific math need their own kernels. Dense forward is the first useful parity milestone, not the full engine.

C++ owns device selection, queues, graph scheduling, and host-side storage encoding. Mounted Dense weights stay resident between calls. MSE loss and gradients, and SGD arithmetic for native weights, use OpenCL kernels; decoding and re-encoding weights still happen on the host. Like the CUDA reference, this port still has transfers between layers and fixed host stages such as parts of the recurrent layers and graph composition. It is not an end-to-end GPU-resident graph. A missing GPU or failed OpenCL operation returns an error, never a switch to a CPU backend.

ConvT backward and KMeans assignment/gradients use OpenCL kernels. GDN uses OpenCL projections, forward recurrent state updates, projection gradients, and SGD; its convolution, normalization, gates, and recurrence adjoint still run in the C++ orchestration.

## Snapshot

⬜ Not started · 🚧 Partial coverage · ✅ Verified on the listed GPU.

| Milestone | What proves it | Status |
|-----------|----------------|:------:|
| **M0 — Foundation** | GPU enumeration, OpenCL C compilation, buffer transfers, and SAXPY readback in both precision modes | ✅ |
| **M1 — Dense** | FormatNone device forward/backward with a resident weight mirror; packed quants are not implemented | 🚧 |
| **M2 — Layers and inference** | Norms, Softmax, Embedding, MHA, SwiGLU, and composition; model-session descriptors, not native ENTITY loading | 🚧 |
| **M3 — Backward and training** | All 29 Go training modes pass the [23-layer FormatNone fixture matrix](docs/TRAINING_PARITY.md); wider graph and device coverage remains open | 🚧 |
| **M4 — Delivery** | Go routing and Linux/Android builds; vendor tuning and Android device validation remain open | 🚧 |

Mobile GPUs are a priority, but there are no Adreno, Mali, or PowerVR results yet. The FP32 path avoids requiring hardware FP64; it is not a claim of exact-bit parity or driver compatibility on those GPUs.

## CUDA parity audit

The audit used OpenCL engine revision `56e924d` (before the version bump) and CUDA `0.79` (`ce206d0`) against Go `d0848c0` using `w2a` `90b6842` on Linux, NVIDIA GTX 1650 SUPER, driver `620.73.04`. OpenCL is **not a drop-in CUDA replacement**.

- **Training:** Both stock CLIs passed the same representative Go fixture for each of the **29 training modes**, with OpenCL in FP64 arithmetic. In OpenCL FP32 arithmetic, **12/29** passed; 16 missed the loss check and one missed an exact-bit activation check. Arithmetic precision is separate from weight storage dtype.
- **Forward and NormalBP edge cases:** CUDA passed **20/20** `w2a` groups; OpenCL passed **19/20**. Sparse Softmax and Entmax execute on OpenCL, but their outputs were not bit-exact with Go; CUDA matched. The 68 reported failures are two variants repeated under 34 harness dtype IDs; Softmax has no weights.
- **Dense gradient rounding:** In a `GradWOnly` cancellation case, Go and OpenCL FP64 returned a weight gradient of `1`; CUDA and OpenCL FP32 returned `0`. CUDA equivalence and Go agreement are separate checks.
- **Sparse Mesh:** A mounted Grid with only the center cell enabled and a one-tick budget returned `empty mesh output` in all seven OpenCL Mesh modes. CUDA succeeded by retrying as a feed-forward volume. OpenCL keeps the error and does not change schedules or fall back to CPU.
- **Shared gaps against Go:** Both stock CLIs reproduced the same 40 output-rank failures in CNN2/3 and ConvT2/3 branch-control and CamSync fixtures. Each affected dtype sweep stopped at the first mismatch; this does not establish a failure at every dtype.
- **Integration at audit time:** Both CLIs recognized the same 193 request tags. CUDA had in-process Go routing and packaged Linux and Windows libraries. The [Go OpenCL binding and platform builds](#go-integration) were added separately after the audit.

These are results for the tested fixtures, not every graph permutation, GPU, or driver. See [training parity](docs/TRAINING_PARITY.md) for the broader OpenCL-only coverage against Go.

## What’s left

OpenCL is not yet a drop-in replacement for `welvet.cuda` or `welvet.metal`.

### Training and numerical parity

All **29 Go training modes** are signed off in the [training coverage table](docs/TRAINING_PARITY.md#training-mode-coverage) for **23 tracked layers** at every applicable FormatNone storage dtype (34 where supported; GDN is Float32-only and Softmax has no weights). The [seven Parallel combine rules](docs/TRAINING_PARITY.md#parallel-configurations) also match Go’s native checkpoint bytes for all 34 dtypes in the tested fixtures for every mode.

- **Expand training topology coverage.** Fix the convolution output-rank mismatch in branch-control and CamSync fixtures. Add more nested and heterogeneous compositions, sparse and remote-linked grids, and mixed branch controls. Expand raw checkpoint coverage beyond the current Dense and Parallel fixtures; the `w2a` wire mostly compares decoded Float32 weights.
- **Verify determinism separately from Go agreement.** Run byte-for-byte replay across the wider matrix, document reduction order and comparison tolerances per path, and repeat on more GPUs and drivers. A passing tolerance-based Go fixture is not a bit-exact result, and replay on one driver does not prove cross-driver determinism. See [training parity and test commands](docs/TRAINING_PARITY.md).
- **Close precision and storage gaps.** Bring Sparse Softmax and Entmax forward to bit-exact parity and address the FP32 arithmetic deviations from the audit. Float64 weight updates currently error without GPU FP64. Packed `quant.Format` layouts, packed MatVec/MatVecT kernels, and packed training writeback are not implemented. The current ABI uses Float32 activations; the 34 dtypes refer to **weight storage**.
- **Respect the reference limits.** GDN uses Float32 storage in Go too, Softmax has no trainable weights, Step modes use a line of layers, and Mesh modes require a Grid. The target is every combination Go actually supports, not an unrestricted cross-product.

### Implementation gaps

- **Layer variants:** add MHA cross-attention and the missing attention options such as dropout and QK normalization. Seqmix currently exposes kind metadata, not tensor execution.
- **GPU execution:** move remaining fixed host math to OpenCL, including convolution staging such as CNN `im2col`, parts of recurrent forward/backward, and graph composition. Keep intermediates and training state resident where possible, then benchmark and tune tiled convolution, packed dots, and fused attention/RoPE and decoder paths. These host stages are not fallbacks: unavailable GPUs and failed GPU operations return errors.
- **Training and model APIs:** finish coverage through the public model-session ABI, including topology-specific dispatch and Go training features such as cross-entropy. The native entry points currently expose MSE and supplied-gradient credit. Add native ENTITY and Hugging Face model loading, tokenizer, transformer/decoder model APIs, and sampling; existing model-session descriptors are not native model loaders.
- **Other Welvet systems:** DNA, evolution, TANHI, telemetry, and Lucy/LPD remain unported.

### Integration and delivery

- **Go routing coverage:** extend integration tests beyond the Linux placement fixtures, including more layer and topology combinations through the model-session ABI. CLI parity tests alone do not validate in-process routing.
- **Device and platform coverage:** validate Android runtime execution and additional NVIDIA drivers, AMD and Intel GPUs, and mobile/embedded GPUs. Prioritize Adreno and Mali, then validate PowerVR and tune the shared kernels where drivers differ. Windows packaging remains unverified.
- **Performance and delivery:** collect repeatable correctness and throughput results against Go and the relevant native backends. The `0.79` source release does not certify performance or platform compatibility.

Run `./build/welvet_dense_fwd --gaps` for the native implementation census; use the [parity notes](docs/TRAINING_PARITY.md) for what has actually been verified.

## Engine coverage

**Why `0.79`:** This is the [`StepTweenSplitSparse` milestone in the CUDA training ladder](https://github.com/openfluke/welvet.cuda/tree/ce206d0f652862d5ec671b3bc3bac9639faa11be#training-modes--all-29--cameral), earned here by OpenCL’s own Go comparisons: **29/29 modes**, **23/23 tracked layer types** at all applicable FormatNone weight dtypes, and **7/7 Parallel combine rules** in the native fixtures for every mode. `0.79` names the training milestone; it does not mean 79% of the [Go engine board](https://github.com/openfluke/welvet#version-scorecard) or full CUDA parity.

| Go board area | OpenCL coverage at `0.79` |
|---|---|
| Foundation | GPU device/runtime checks and 34 FormatNone storage dtypes; packed formats and wider driver validation remain open |
| Dense MatVec | FormatNone forward, backward, and SGD; no packed quant path |
| Transformer stack | Self-attention, SwiGLU, norms, Softmax, Embedding, and composition; Sparse/Entmax exact-bit forward, MHA variants, and Seqmix tensors remain open |
| CNN / RNN / LSTM | Forward and training fixtures verified; convolution output rank under some branch controls remains open |
| Extended layers | GDN, ConvT, Mamba, KMeans, Parallel, and Metacognition covered by the training matrix; GDN is Float32-only |
| Runtime and architecture | Standalone Stack, Parallel, Grid, and Line/Step/Mesh fixtures; wider topology coverage remains open |
| Systems | Tween families verified; DNA, evolution, TANHI, and telemetry remain unported |
| Model and IO | Model-session ABI available; native ENTITY/HF loading, tokenizer, decoder, and sampling remain open |
| Training credit | All 29 named modes verified in the OpenCL FP64 fixture matrix; FP32 arithmetic and broader branch control/CamSync parity remain open |
| Fused device paths | Individual OpenCL kernels and some resident weights; no fully GPU-resident graph or fused decoder |

## Numerical types vs. packed quants

**`core.DType`** describes native element storage under `FormatNone`. A packed **`quant.Format`** describes a block or group layout. For example, `none/float16` stores Float16 elements; `Q4_0` stores packed quant blocks. Neither implies a retained Float32 master.

The Go reference has **34 numerical types** and **20 packed formats**. This port uses the CUDA-style **FormatNone** codecs with a Float32 activation wire; it does not yet support packed quant formats. The device program uses FP64 arithmetic where supported by default and FP32 where the device lacks FP64. Use `WELVET_OPENCL_PRECISION=f64` to require FP64 or `f32` to exercise the mobile-oriented path on a desktop GPU. Device precision does not change the declared weight storage type. SGD on Float64 weights returns an error in FP32 mode instead of writing narrowed values back to the Float64 store.

## Non-negotiable rules

1. **No silent fallbacks.** OpenCL kernels run on a GPU or return an explicit error. Never retry a failed GPU operation using host implementations or an OpenCL CPU device.
2. **Preserve storage truth.** No QAT or parallel Float32 master for lower-precision weights. Training must write updates back to the declared dtype or packed format.
3. **Keep the backend independent.** The native engine works without Go; the Go binding is opt-in. Match Go semantics without inheriting sibling kernels or scores.
4. **Use w2a for cross-backend parity.** The sibling harness owns the shared correctness, training, and timing suites. GPU smoke and native ABI checkpoint regressions live here.

## Tree layout

| Path | Purpose |
|------|---------|
| `include/` | Public C++ interfaces and C ABI |
| `src/opencl/` | Platform/device selection, queues, buffers, kernel loading and dispatch |
| `kernels/` | OpenCL C device kernels |
| `src/` | Layers, volumetric execution, training, model IO, and C ABI implementation |
| `examples/` · `tools/` | Device smoke and native CLI runners for w2a |
| `scripts/test-w2a.sh` | Run existing Go↔native wire cases against OpenCL, without a CUDA runtime |

## Build & validate

Use Linux, a C++20 compiler and CMake to build. Linux and Android load the OpenCL driver at runtime; they do not need a link-time OpenCL library. CMake can fetch pinned Khronos headers, or you can set `OpenCL_INCLUDE_DIR` to an existing header directory. A driver that exposes an OpenCL GPU is still required for the smoke and parity tests. From `welvet.opencl/`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/example_opencl_smoke --list
ctest --test-dir build --output-on-failure
./build/welvet_dense_fwd --version
./build/welvet_dense_fwd --gaps
./scripts/test-w2a.sh -v -run '^TestGoVCuda(GDN|GDNTrain)$'
```

Set `WELVET_OPENCL_DEVICE` to a GPU index from `--list` to select a device. On Linux and Android, `WELVET_OPENCL_DRIVER_LIBRARY` can select an alternate driver loader path. The kernel source is embedded in the library and compiled by the selected GPU driver.

The parity runner reuses the CUDA test package's binary protocol and points it at the **OpenCL** executable. Test names and timing fields may still say CUDA. The runner verifies the OpenCL GPU identity before starting and does not run the Go-specific CUDA routing tests. With no `-run` filter it runs the full wire suite, which starts a fresh native process for many cases and can take considerably longer than the smoke tests. It limits native timing repeats to one for correctness checks. For timing runs, set `WELVET_OPENCL_WIRE_BENCH_MAX=0` to remove that cap and `WELVET_CUDA_BENCH_ITERS` for the configurable repeat count. The Go comparison targets FP64-capable devices; FP32 driver smoke tests are separate.

Use the [training parity runner](docs/TRAINING_PARITY.md) to select NormalBP, local Tween/proxy, Step, Mesh, and cameral cases. Optional byte-for-byte replay checks OpenCL determinism separately from Go agreement.

On the GTX 1650 SUPER, GPU smoke passed in FP64 and FP32, and device initialization correctly rejected an invalid GPU index and a missing GPU. Go comparisons include the [training modes in the tracker](docs/TRAINING_PARITY.md#training-mode-coverage), the Dense, CNN, ConvT, LSTM, Mamba, Metacognition, MHA, and GDN forward suites, and selected branch-control and CamSync cases. GDN inference and training passed in both device precision modes. These results do not cover the full `w2a` matrix or performance.

Reference: [w2a test inventory](https://github.com/openfluke/w2a/blob/main/docs/TEST_INVENTORY.md) · [Welvet family test tally](https://github.com/openfluke/w2a/blob/main/docs/WELVET_FAMILY_TEST_TALLY.md).

## Go integration

The [Go engine](https://github.com/openfluke/welvet) provides explicit `nativeopencl.Mount` sessions and opt-in `BackendOpenCL` routing through `runtime/accel`; see `native/opencl/README.md` in the Go checkout. To build and install the Linux x86_64 and Android x86, x86_64, and arm64-v8a artifacts in a sibling Go checkout:

```bash
bash scripts/build_native.sh all --install-go
```

**Windows arm64** (Snapdragon X / llvm-mingw Clang, same pattern as [welvet.qnn](https://github.com/openfluke/welvet.qnn)) installs `libwelvet_opencl.dll` into the sibling Go checkout:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_windows_arm64.ps1 -InstallGo
```

Android builds use the NDK and default to API 28. A compiled library is not proof of GPU functionality on an Android device: the vendor's OpenCL driver must be visible to the app or shell process.

## Release

From a clean checkout with an authenticated `gh` CLI:

```bash
./release.sh --plan               # Show the version, tag, and target repo
./release.sh --dry-run            # Prepare release notes without publishing
./release.sh                      # Push the source tag and publish on GitHub
```

For a new release, use `--package` to also build and attach Linux x86_64 shared and static libraries, headers, the CLI, and a SHA-256 checksum. This option needs a compatible OpenCL GPU for the smoke tests. For non-system headers, set `OpenCL_INCLUDE_DIR` in the environment. Use `--package --dry-run` to prepare a local package under `build-release/dist/` without publishing. Optionally add `--draft` to create a draft release.

## License and provenance

[Apache-2.0](LICENSE). The starting point for the C++ engine and device math was [welvet.cuda at `ce206d0`](https://github.com/openfluke/welvet.cuda/tree/ce206d0f652862d5ec671b3bc3bac9639faa11be); the device runtime, launches, and kernels were ported to OpenCL.
