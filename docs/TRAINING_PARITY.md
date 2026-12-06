# Training parity against Go

Build the library and wire CLI first, and have `w2a` checked out beside
`welvet.opencl` (or set `W2A_ROOT`). The native backend needs only an OpenCL
GPU; the **test runner** needs Go to run the reference.

```bash
./scripts/test-training-matrix.sh all -v
./scripts/test-training-matrix.sh normalbp -v -run '^TestGoVCudaNormalBP$/^ConvT$/NormalBP_leaf'
WELVET_OPENCL_WIRE_REPLAY=1 ./scripts/test-training-matrix.sh line -v
./scripts/test-native-storage.sh
```

The groups are `normalbp`, `local` (Tween, proxy, and heterogeneous Parallel),
`line` (Step modes), `mesh`, and `cameral` (branch modifiers and CamSync). The
optional `-run` overrides the group's default Go test filter. The tests reuse
the CUDA wire names but only launch the OpenCL CLI. Set
`WELVET_OPENCL_DENSE_FWD` to use a specific build; do not relink it during a run.

There are two different checks:

- **Go agreement:** `w2a` compares the tensors, gradients, losses, and
  post-training weights available in each fixture. Exact-bit cases still
  require exact bits. The harness keeps its own loss, Softmax, and GDN
  tolerances; a passing tolerance check is not bit-exact Go agreement. The
  Float32 wire exposes decoded weights, not a byte-for-byte comparison of
  every native store.
- **Deterministic replay:** `WELVET_OPENCL_WIRE_REPLAY=1` runs each request in
  two fresh GPU processes and compares all response bytes except benchmark
  timing. A replay match does not establish Go agreement or repeatability
  across different GPUs or drivers.

`test-native-storage.sh` is a separate Linux test for the shared library. It
compares the model-session checkpoint bytes against Go after each of three
training calls, using a two-layer Dense Stack and all 34 storage dtypes. An
optional mode regex narrows the run, for example
`./scripts/test-native-storage.sh '^(TweenSplit|StepTweenSplit)$'`.

## Verified on GTX 1650 SUPER

- The two-layer Dense fixture matched Go checkpoint bytes for all 34 dtypes
  under all 27 non-Mesh mode settings. The modifier settings here are tested
  at the Stack root, not with every possible branch configuration.
- The `w2a` single-cell Dense clock fixtures passed for all 34 dtypes across
  the seven Mesh modes. These fixtures compare decoded weights and use the
  harness's own replay and Go comparisons.
- The `w2a` one-hop Dense fixtures passed for all 34 dtypes in StepBP,
  StepTween, StepTweenAlt, StepTweenChain, and StepTweenSplit. Dense MeshBP
  also passed all 34 dtypes in the `2×1×1` volume and `2×2×2` clock fixtures.
- NormalBP dtype sweeps passed for RNN, LSTM, Mamba, Sequential, Residual,
  Metacognition, Stack, Parallel, RMSNorm, Embedding, and self-attention MHA.
  The scope is the layer and topology fixtures provided by `w2a`.
- LayerNorm, SwiGLU, and Softmax passed the NormalBP leaf and volume sweeps
  across all 34 fixture dtype settings. LayerNorm and SwiGLU passed the
  exact-bit tensor checks; the Softmax spectrum passed its declared
  tolerance, with some variants below exact-bit agreement.
- CNN1–3, ConvT1–3, and KMeans passed the NormalBP leaf and volume sweeps,
  including the provided all-34-dtype fixtures. GDN passed its Float32
  leaf and volume cases at the harness's declared tolerances.
- ConvT1, ConvT2, and ConvT3 NormalBP leaf fixtures matched Go bit-for-bit
  for input gradients, weight gradients, and decoded updated weights across
  all 34 dtypes in a separate rerun after the derivative rounding fix.
- Selected multi-hop TweenSplit and StepTweenSplit, Step proxy, MeshBP,
  Shadow, and CamSync fixtures passed Go comparison and byte-for-byte replay.

## Scope and known gaps

- The 34 dtypes are `FormatNone` weight storage types; the activation wire is
  Float32. Packed quant formats are a separate feature. GDN is Float32-only
  in Go too, and Softmax has no trainable weights.
- Step fixtures use a line of layers; Mesh fixtures use a Grid. Modifiers like
  Freeze and Shadow act on branch or stack controls, so the valid combinations
  aren't a simple product of every mode, layer, and dtype.
- MHA cross-attention and Seqmix tensor execution are not implemented. Some
  recurrent and composition math still runs in fixed host stages; no CPU
  backend is used as a fallback. An empty mesh output also returns an error
  without retrying as a feed-forward volume.
- Go comparison uses the FP64 arithmetic path. FP32 driver smoke does not
  establish Go parity; Float64 weight updates require an FP64-capable GPU.
- Verification on the GTX 1650 SUPER does not cover every accepted input,
  every layer–mode–dtype combination, or mobile GPUs.
