# Training parity against Go

## Training mode coverage

Go defines **29 training modes** (IDs 1–29), plus `Inherit` and four controls.
The tracker uses **34 FormatNone storage dtypes** and **23 layer types**.
All **29/29 training modes** are signed off against Go for this baseline.
Graph permutations and unsupported layer variants are outside that sign-off.

A layer counts as swept once a Go fixture has passed at every applicable
dtype: normally `34/34`, `1/1` for Float32-only GDN, and a weightless fixture
for Softmax. These are fixture results on the GTX 1650 SUPER with GPU FP64,
not universal bit-exactness or coverage of all permutations.

| Go ID | Training mode | Layers with dtype sweep | Applicable dtype sweep |
|---:|---|---:|---|
| 1 | **NormalBP — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 2 | **StepBP — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 3 | **Tween — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 4 | **TweenChain — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 5 | **StepTween — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 6 | **StepTweenChain — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 7 | **MeshBP — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 8 | **MeshTween — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 9 | **MeshTweenChain — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 10 | **TweenSplit — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 11 | **StepTweenSplit — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 12 | **TweenAlt — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 13 | **StepTweenAlt — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 14 | **TweenSplitHeadProxy — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 15 | **TweenSplitLinear — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 16 | **TweenSplitFastProxy — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 17 | **TweenSplitLinearCache — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 18 | **TweenSplitHeadProxyAsync — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 19 | **TweenSplitSparse — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 20 | **MeshTweenSplit — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 21 | **MeshTweenAlt — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 22 | **MeshTweenSplitFastProxy — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 23 | **MeshTweenSplitSparse — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 24 | **StepTweenSplitHeadProxy — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 25 | **StepTweenSplitLinear — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 26 | **StepTweenSplitFastProxy — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 27 | **StepTweenSplitLinearCache — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 28 | **StepTweenSplitHeadProxyAsync — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |
| 29 | **StepTweenSplitSparse — Done** | **23/23** | `34/34` where applicable, GDN `1/1`, Softmax weightless |

The **23 tracked layer types** are Dense, RMSNorm, LayerNorm, SwiGLU,
Softmax, Embedding, MHA (self-attention), CNN1/2/3, ConvT1/2/3, RNN, LSTM,
Sequential, Residual, Mamba, Stack, Metacognition, GDN, KMeans, and Parallel.
`View` and `Flatten` are shape adapters, not separate trained layers in this
matrix. Seqmix tensor execution and MHA cross-attention are outside this
baseline because they aren't implemented.

### Inheritance and controls

These are also values in the [TrainMode enum](../include/welvet/train_mode.hpp),
but a Stack-root checkpoint test does not verify how each policy behaves
inside a branch. CamSync is a separate sync operation.

| Go ID | Setting | Stack-root dtype check | Branch evidence |
|---:|---|---:|---|
| 0 | Inherit | 34/34 | Root resolves to NormalBP; no branch inheritance sweep |
| 30 | Freeze | 34/34 | No branch-control sweep |
| 31 | Shadow | 34/34 | Separate Float32 teacher/student volume fixture passed Go comparison and replay |
| 32 | Adversarial | 34/34 | No adversarial branch sweep |
| 33 | Memory | 34/34 | No sleep/wake branch sweep |

### Parallel configurations

Count combine rules separately from layer coverage. Go has seven: Add, Avg,
Concat, Filter, Max, SparseK, and Disagree.

| Scope | Native fixture | Combine rules at all 34 dtypes |
|---|---|---:|
| 11 local / non-Step modes | Parallel root; TweenChain uses a two-hop Stack | **7/7 per mode** |
| 11 Step modes | Two-hop Line with Parallel and Dense | **7/7 per mode** |
| 7 Mesh modes | Three-node Grid with Parallel between two Dense nodes | **7/7 per mode** |

The NormalBP rank-3 `w2a` fixtures compare outputs, gradients, loss, and
decoded updated weights against Go and pass byte-for-byte OpenCL replay.
The native test compares checkpoint bytes after each of three training
calls. Both checks include Filter's trainable gate. StepTweenSplitLinearCache separately
passed Go comparison and fresh-process replay in a 26-tick Float32 Filter
Line covering cache refresh.

Those counts are for the listed fixtures, not a percentage of all Parallel
configurations. Branch count, ordered child kinds and dtypes, mixed training
controls, gates, nesting, shapes, and placement are separate test dimensions.
Track new results by those settings as fixtures are added.

## Run the checks

Build the library and wire CLI first, and have `w2a` checked out beside
`welvet.opencl` (or set `W2A_ROOT`). The native backend needs only an OpenCL
GPU; the **test runner** needs Go to run the reference.

```bash
./scripts/test-training-matrix.sh all -v
./scripts/test-training-matrix.sh normalbp -v -run '^TestGoVCudaNormalBP$'
WELVET_OPENCL_WIRE_REPLAY=1 ./scripts/test-training-matrix.sh normalbp -v -run '^TestGoVCudaNormalBPEdges$'
./scripts/test-training-matrix.sh normalbp -v -run '^TestGoVCudaNormalBP$/^ConvT$/NormalBP_leaf'
./scripts/test-training-matrix.sh line -v -run '^TestGoVCudaStepBPTrain$'
./scripts/test-training-matrix.sh local -v -run '^TestGoVCudaTweenTrain$'
./scripts/test-training-matrix.sh local -v -run '^TestGoVCudaTweenChainTrain$'
./scripts/test-training-matrix.sh line -v -run '^TestGoVCudaStep(Tween(Chain|Alt|Split)?|Proxy)Train$'
./scripts/test-training-matrix.sh mesh -v
./scripts/test-training-matrix.sh local -v -run '^TestGoVCuda(Tween(Alt|Split)|Proxy(Volume)?)Train$'
WELVET_OPENCL_WIRE_REPLAY=1 ./scripts/test-training-matrix.sh line -v
./scripts/test-native-storage.sh
```

The groups are `normalbp`, `local` (Tween variants, proxy, and heterogeneous
Parallel), `line` (Step modes), `mesh`, and `cameral` (branch modifiers and
CamSync). The optional `-run` overrides the group's default Go test filter.
The tests reuse the CUDA wire names but only launch the OpenCL CLI. Set
`WELVET_OPENCL_DENSE_FWD` to use a specific build; do not relink it during a run.
`StepTweenSplitHeadProxy` (mode 24) is in `TestGoVCudaProxyTrain`; the five
later Step proxy modes are in `TestGoVCudaStepProxyTrain`.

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
compares model-session checkpoint bytes against Go after each of three
training calls at all 34 storage dtypes. All 29 modes and the five
inheritance/control settings run two-Dense fixtures; Mesh uses a two-cell
Grid clock instead of a Stack. Each training mode also checks the seven
Parallel rules, including branch, Filter gate, and adjacent node stores.
The Step fixtures check the first call before a sample completes the line.
The TweenChain tail changes width so credit must follow the input gradient.
The Mesh fixture places an ingress node before Parallel so the tail sees
the correct width even under Concat. An optional mode regex selects subsets:
`./scripts/test-native-storage.sh '^(TweenSplit|StepTweenSplit)$'`.

## Verified on GTX 1650 SUPER

- All 219 `w2a` NormalBP fixtures passed against Go across the baseline run
  and the targeted Softmax rerun after the rounding fix.
- All 134 `w2a` StepBP suite fixtures passed: 79 Line checks and 55 companion
  grid and mesh regressions. The Line sign-off includes both KMeans output
  modes, all seven Parallel combines, and Float32 polymorphic Parallel
  branches. The companion regressions do not sign off MeshBP.
- Fresh-process replay passed for selected StepBP fixtures, including
  Float32 multi-hop cases for all seven combines, both KMeans output modes,
  and Filter with stateful Metacognition branches.
- All 130 `w2a` Tween fixtures passed, covering projected local updates at
  `lr × 0.5` in leaf and volume cases, both KMeans output modes, and all
  seven Parallel combines. Selected multi-hop and volume cases passed
  fresh-process replay. The native Parallel-root regression matched Go's
  checkpoint bytes for every combine and all 34 dtypes after each of
  three calls.
- All 130 `w2a` TweenChain fixtures passed against Go, covering full learning
  rate chain-rule updates in layer and volume fixtures, both KMeans output
  modes, and all seven Parallel combines. The full sweep reused a GPU context
  with the same OpenCL wire handlers. Fresh CLI processes passed byte-for-byte
  replay for selected Float32 multi-hop and volume fixtures and the `2×1×1`
  Dense volume across all 34 dtypes. The native two-hop regression matched
  Go's checkpoint bytes for every combine and all 34 dtypes after each of
  three calls.
- All seven `w2a` Mesh modes passed against Go on their actual Grid clocks,
  including remote links, both KMeans outputs, and all seven Parallel
  combines. The Tween variants also passed the related volume checks,
  including the shared FastProxy and Sparse volume cases.
- The `w2a` TweenSplit and TweenAlt layer and volume suites passed, along
  with StepTween, StepTweenChain, StepTweenSplit, and StepTweenAlt. The Step
  suites check credit when samples leave the Line and include the shared
  volume regressions.
- All six local proxy variants passed `w2a` leaf, multi-hop, and typed
  volume checks, including the LinearCache refresh cases. Their six Step
  counterparts passed the actual Line checks, including pop timing and
  cache refresh. Both sets cover all tracked layers, both KMeans outputs,
  and every Parallel rule.
- Native checkpoints matched Go on all 34 dtypes for all 29 modes, plus
  the five inheritance/control settings, in the two-Dense fixtures. All
  29 modes also matched native bytes across all seven Parallel combine
  rules. The modifier settings are tested at Stack root, not in every
  branch configuration.
- Selected `w2a` fixtures passed Go comparison and fresh-process replay for
  each of modes 5–29, including true Mesh clock requests and the Line cache
  refresh. This is separate from the full layer and dtype sweeps above.
- NormalBP dtype sweeps passed for RNN, LSTM, Mamba, Sequential, Residual,
  Metacognition, Stack, Parallel, RMSNorm, Embedding, and self-attention MHA.
  The scope is the layer and topology fixtures provided by `w2a`.
- NormalBP Parallel matched native Go checkpoint bytes for all 34 dtypes
  under each of the seven combine rules, across three consecutive updates.
  Add and Avg also passed the all-dtype single-cell, chain, and two-cell
  volume fixtures.
- LayerNorm, SwiGLU, and Softmax passed the NormalBP leaf and volume sweeps
  across all 34 fixture dtype settings. LayerNorm and SwiGLU passed the
  exact-bit tensor checks; the Softmax spectrum passed its declared
  tolerance, with some variants below exact-bit agreement. The polymorphic
  Parallel Softmax fixture passed its stricter loss check after making the
  GPU Float32 rounding points explicit.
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
- Verification on the GTX 1650 SUPER covers the baseline fixtures, not
  every valid input, graph permutation, layer variant, or mobile GPU.
