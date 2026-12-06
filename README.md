# Welvet OpenCL

**welvet.opencl** is the native OpenCL GPU backend for **Welvet**, the 3D volumetric AI engine. It ports the C++ layer, volume, and training implementation from [welvet.cuda](https://github.com/openfluke/welvet.cuda) and runs device operations using OpenCL C kernels. [Go Welvet](https://github.com/openfluke/welvet) defines the engine semantics. The library and CLI run standalone, without CUDA, Go, or Python.

**GPU backend only.** `welvet.opencl` selects OpenCL GPU devices. If no compatible GPU is available or a GPU operation fails, it returns an error. It never switches to an OpenCL CPU device or a CPU backend. For CPU execution, use [welvet.cpp](https://github.com/openfluke/welvet.cpp).

| | |
|--|--|
| **Release state** | `0.0.1` development build; unreleased |
| **Scorecard** | Not scored yet; no inherited credit |
| **Compute** | OpenCL C 1.2 GPU kernels; tested on Linux with NVIDIA GTX 1650 SUPER |
| **Parity reference** | [openfluke/welvet](https://github.com/openfluke/welvet) |
| **Interop** | C ABI, [model-session ABI 1](docs/MODEL_ABI.md), and CUDA-compatible `w2a` test wires; Go routing not integrated |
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
| **M3 — Backward and training** | Dense native checkpoints match Go across 34 dtypes and 27 non-Mesh mode settings; all seven Mesh modes pass single-cell Dense fixtures across 34 dtypes; full layer matrix remains open | 🚧 |
| **M4 — Delivery** | Native Go routing, vendor tuning, and Adreno/Mali/PowerVR device validation remain open | ⬜ |

Mobile GPUs are a priority, but there are no Adreno, Mali, or PowerVR results yet. The FP32 path avoids requiring hardware FP64; it is not a claim of exact-bit parity or driver compatibility on those GPUs.

## What’s left

OpenCL is not yet a drop-in replacement for `welvet.cuda` or `welvet.metal`. The Dense results above are the strongest training evidence so far; a mode working on Dense does not establish that it works on every layer.

### Training and numerical parity

The [training mode coverage table](docs/TRAINING_PARITY.md#training-mode-coverage) tracks dtype sweeps by layer for all 29 Go training modes. NormalBP is the only mode with representative coverage of all 23 tracked layers. [Parallel configurations](docs/TRAINING_PARITY.md#parallel-configurations) are tracked separately.

- **Finish the Go training matrix.** Verify every supported layer and FormatNone dtype across NormalBP, the local Tween and proxy families, Step lines, Mesh grids, and mixed cameral branches. Cover leaf and volume paths, multi-step updates, nested and heterogeneous composition, sparse and remote-linked grids, Freeze/Shadow/Adversarial/Memory branch controls, and CamSync. Compare native checkpoint bytes where possible; the existing `w2a` wire mostly compares decoded Float32 weights.
- **Verify determinism separately from Go agreement.** Run byte-for-byte replay across the wider matrix, document reduction order and comparison tolerances per path, and repeat on more GPUs and drivers. A passing tolerance-based Go fixture is not a bit-exact result, and replay on one driver does not prove cross-driver determinism. See [training parity and test commands](docs/TRAINING_PARITY.md).
- **Close precision and storage gaps.** Validate the FP32 arithmetic path beyond smoke and selected GDN cases. Float64 weight updates currently error without GPU FP64. Packed `quant.Format` layouts, packed MatVec/MatVecT kernels, and packed training writeback are not implemented. The current ABI uses Float32 activations; the 34 dtypes refer to **weight storage**.
- **Respect the reference limits.** GDN uses Float32 storage in Go too, Softmax has no trainable weights, Step modes use a line of layers, and Mesh modes require a Grid. The target is every combination Go actually supports, not an unrestricted cross-product.

### Implementation gaps

- **Layer variants:** add MHA cross-attention and the missing attention options such as dropout and QK normalization. Seqmix currently exposes kind metadata, not tensor execution.
- **GPU execution:** move remaining fixed host math to OpenCL, including convolution staging such as CNN `im2col`, parts of recurrent forward/backward, and graph composition. Keep intermediates and training state resident where possible, then benchmark and tune tiled convolution, packed dots, and fused attention/RoPE and decoder paths. These host stages are not fallbacks: unavailable GPUs and failed GPU operations return errors.
- **Training and model APIs:** finish coverage through the public model-session ABI, including topology-specific dispatch and Go training features such as cross-entropy. The native entry points currently expose MSE and supplied-gradient credit. Add native ENTITY and Hugging Face model loading, tokenizer, transformer/decoder model APIs, and sampling; existing model-session descriptors are not native model loaders.
- **Other Welvet systems:** DNA, evolution, TANHI, telemetry, and Lucy/LPD remain unported.

### Integration and delivery

- **Go routing:** add opt-in Go dispatch to the OpenCL library for model sessions, forward, backward, and training. Reusing the CUDA-compatible `w2a` wire does not integrate the OpenCL backend into Go.
- **Device and platform coverage:** validate additional NVIDIA drivers, AMD and Intel GPUs, and mobile/embedded GPUs. Prioritize Adreno and Mali, then validate PowerVR and tune the shared kernels where drivers differ. Windows and non-Linux builds are not validated; confirm packaging and installation on the supported targets before release.
- **Performance and release:** collect repeatable correctness and throughput results against Go and the relevant native backends before assigning scorecard credit. The current scorecard is unscored and this build is unreleased.

Run `./build/welvet_dense_fwd --gaps` for the native implementation census; use the [parity notes](docs/TRAINING_PARITY.md) for what has actually been verified.

## Version scorecard

Use the [Go engine's 100-point board](https://github.com/openfluke/welvet#version-scorecard). Credit requires OpenCL implementation and matching `w2a` evidence. The board remains unscored during bring-up; 0 below means no points have been assigned yet.

| # | Section | Weight | Earned |
|--:|---------|-------:|-------:|
| 1 | Foundation — numerical types, storage, device runtime, tiling | 15 | 0 |
| 2 | Shared Dense MatVec — forward, backward, and packed paths | 15 | 0 |
| 3 | Transformer stack — MHA, SwiGLU, norms, Softmax, Embedding, composition | 14 | 0 |
| 4 | CNN / RNN / LSTM | 6 | 0 |
| 5 | Extended layers — GDN, ConvT, Mamba, KMeans, Parallel, Metacognition | 7 | 0 |
| 6 | Runtime and architecture — volumetric grid, forward, backward, training, step | 8 | 0 |
| 7 | Systems — DNA, evolution, tween, TANHI, telemetry | 5 | 0 |
| 8 | Model and IO — tokenizer, ENTITY, transformer, sampling, HF | 8 | 0 |
| 9 | Training credit — BP, Tween families, proxy and sparse modes, cameral branches | 8 | 0 |
| 10 | Fused device paths — packed dots, attention/RoPE, tiled convolution, decoder fusion | 14 | 0 |
| | **Total** | **100** | **0** |

## Numerical types vs. packed quants

**`core.DType`** describes native element storage under `FormatNone`. A packed **`quant.Format`** describes a block or group layout. For example, `none/float16` stores Float16 elements; `Q4_0` stores packed quant blocks. Neither implies a retained Float32 master.

The Go reference has **34 numerical types** and **20 packed formats**. This port uses the CUDA-style **FormatNone** codecs with a Float32 activation wire; it does not yet support packed quant formats. The device program uses FP64 arithmetic where supported by default and FP32 where the device lacks FP64. Use `WELVET_OPENCL_PRECISION=f64` to require FP64 or `f32` to exercise the mobile-oriented path on a desktop GPU. Device precision does not change the declared weight storage type. SGD on Float64 weights returns an error in FP32 mode instead of writing narrowed values back to the Float64 store.

## Non-negotiable rules

1. **No silent fallbacks.** OpenCL kernels run on a GPU or return an explicit error. Never retry a failed GPU operation using host implementations or an OpenCL CPU device.
2. **Preserve storage truth.** No QAT or parallel Float32 master for lower-precision weights. Training must write updates back to the declared dtype or packed format.
3. **Keep the backend independent.** The native engine must work without Go; the future Go binding is opt-in. Match Go semantics without inheriting sibling kernels or scores.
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

Use Linux, a C++20 compiler, CMake, OpenCL development headers and loader, and a GPU driver that exposes OpenCL. From `welvet.opencl/`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/example_opencl_smoke --list
ctest --test-dir build --output-on-failure
./build/welvet_dense_fwd --gaps
./scripts/test-w2a.sh -v -run '^TestGoVCuda(GDN|GDNTrain)$'
```

Set `WELVET_OPENCL_DEVICE` to a GPU index from `--list` to select a device. For a manually installed SDK, pass `-DOpenCL_INCLUDE_DIR=/path/to/OpenCL-Headers -DOpenCL_LIBRARY=/path/to/libOpenCL.so.1` at configure time. The kernel source is embedded in the library and compiled by the selected GPU driver.

The parity runner reuses the CUDA test package's binary protocol and points it at the **OpenCL** executable. Test names and timing fields may still say CUDA. The runner verifies the OpenCL GPU identity before starting and does not run the Go-specific CUDA routing tests. With no `-run` filter it runs the full wire suite, which starts a fresh native process for many cases and can take considerably longer than the smoke tests. It limits native timing repeats to one for correctness checks. For timing runs, set `WELVET_OPENCL_WIRE_BENCH_MAX=0` to remove that cap and `WELVET_CUDA_BENCH_ITERS` for the configurable repeat count. The Go comparison targets FP64-capable devices; FP32 driver smoke tests are separate.

Use the [training parity runner](docs/TRAINING_PARITY.md) to select NormalBP, local Tween/proxy, Step, Mesh, and cameral cases. Optional byte-for-byte replay checks OpenCL determinism separately from Go agreement.

On the GTX 1650 SUPER, GPU smoke passed in FP64 and FP32, and device initialization correctly rejected an invalid GPU index and a missing GPU. Completed `w2a` checks include the Dense, CNN, ConvT, LSTM, Mamba, Metacognition, MHA, and GDN forward suites, plus Dense NormalBP across all 34 FormatNone dtypes. Selected Float32-storage NormalBP cases passed for norms, Softmax, Embedding, MHA, SwiGLU, CNN, ConvT, recurrent layers, GDN, KMeans, Sequential, Residual, Stack, and Parallel. Selected StepBP, StepTween, Step proxy, MeshBP, MeshTween, MeshTweenSplit, Cameral, and CamSync cases also passed. GDN inference and training passed in both device precision modes. These results cover selected suites, not the full `w2a` matrix or performance.

Reference: [w2a test inventory](https://github.com/openfluke/w2a/blob/main/docs/TEST_INVENTORY.md) · [Welvet family test tally](https://github.com/openfluke/w2a/blob/main/docs/WELVET_FAMILY_TEST_TALLY.md).

## License and provenance

[Apache-2.0](LICENSE). The starting point for the C++ engine and device math was [welvet.cuda at `ce206d0`](https://github.com/openfluke/welvet.cuda/tree/ce206d0f652862d5ec671b3bc3bac9639faa11be); the device runtime, launches, and kernels were ported to OpenCL.
