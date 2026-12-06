# Native model sessions

`libwelvet_opencl` exports the model-session C ABI declared in
[`welvet_c.h`](../include/welvet_c.h). Version `1` accepts the same model
descriptor layout as the CUDA sibling. The runtime initializes an OpenCL
GPU at mount; it never loads a CPU backend.

## Mount, execute, and release

1. Check `welvet_model_abi_version()` and mount a `WMN1` descriptor with
   `welvet_model_mount`.
2. Use `welvet_model_forward` for inference or `welvet_model_train_mse`
   for training. In a larger graph, Stack/Parallel segments can instead use
   `welvet_model_forward_pair`, `welvet_model_backward`, and
   `welvet_model_apply_sgd`.
3. Use `welvet_model_export_weights` to pull an `NWS1` snapshot. Updates stay
   in the session until explicitly exported.
4. Free each returned blob with `welvet_opencl_blob_free`. End the session
   with `welvet_model_release`. Do not release a session during a call.

The session copies caller data and does not retain caller-owned pointers.
Calls on one session serialize. A training error is not a transactional
rollback. The standalone library has no ENTITY file loader. Opt-in Go
placement is provided by `nativeopencl` in the [Go engine](https://github.com/openfluke/welvet).

## Wire formats

The model descriptor (`WMN1`, `0x314e4d57`) is little-endian: root kind
(Stack `0`, Parallel `1`, Grid `2`), child count, four Grid dimensions,
recursive child descriptors, root and recursive child cameral controls,
and the FormatNone stores. Grid roots then carry each cell's enabled flag
and remote-link targets. Stores carry dtype, rows, columns, scale, and
length-prefixed Float32, native byte, and Float64 bias payloads. The
`NWS1` (`0x3153574e`) snapshot writes these stores and the supported
operation-specific extra parameters.

An input tensor is a 32-bit rank (`1..5`), followed by that many 32-bit
dimensions and their product in Float32 elements. An output tensor also
includes a 32-bit element count before its Float32 elements. For the
precise child, cameral, and operation-specific layouts see
[`child_wire.hpp`](../include/welvet/interop/child_wire.hpp),
[`model_wire.hpp`](../include/welvet/interop/model_wire.hpp), and
[`model_session.cpp`](../src/interop/model_session.cpp).
