#include "mse.hpp"
#include "runtime.hpp"
#include "welvet/opencl/device.hpp"

#include <limits>

namespace welvet::opencl {
namespace {
struct Scratch {
  DeviceBuffer value = nullptr;
  ~Scratch() { release(value); }
};
}

Status launch_mse(const float* pred, const float* target, std::size_t n, double* loss,
                  float* gradient, bool divide_gradient_by_count) {
  if (!pred || !target || !n || n > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
      bool(loss) == bool(gradient))
    return Status::Err(StatusCode::InvalidArgument, "MSE requires matching nonempty input and one output");
  if (auto st = init_default_device(); !st) return st;
  Scratch p, t, out;
  const auto bytes = n * sizeof(float);
  if (auto st = opencl_status(allocate(&p.value, bytes), "MSE allocate prediction"); !st) return st;
  if (auto st = opencl_status(allocate(&t.value, bytes), "MSE allocate target"); !st) return st;
  if (auto st = opencl_status(copy(p.value, pred, bytes, Transfer::Upload), "MSE upload prediction"); !st) return st;
  if (auto st = opencl_status(copy(t.value, target, bytes, Transfer::Upload), "MSE upload target"); !st) return st;
  if (loss) {
    if (auto st = opencl_status(allocate_real(&out.value, sizeof(double)), "MSE allocate loss"); !st) return st;
    if (auto st = opencl_status(enqueue("mse_loss", 1, p.value, t.value, out.value,
                                      static_cast<cl_ulong>(n)), "MSE loss"); !st) return st;
    return opencl_status(read_real(loss, out.value, sizeof(double)), "MSE download loss");
  }
  if (auto st = opencl_status(allocate(&out.value, bytes), "MSE allocate gradient"); !st) return st;
  if (auto st = opencl_status(enqueue("mse_gradient", n, p.value, t.value, out.value,
                                    2.0 / static_cast<double>(n),
                                    divide_gradient_by_count ? static_cast<cl_ulong>(n) : cl_ulong{0}),
                              "MSE gradient"); !st) return st;
  return opencl_status(copy(gradient, out.value, bytes, Transfer::Download), "MSE download gradient");
}

Status launch_sgd(double* weights, const double* gradient, std::size_t n, double rate,
                  bool round_step_f32, bool require_fp64) {
  if (!weights || !gradient || !n || n > std::numeric_limits<std::size_t>::max() / sizeof(double))
    return Status::Err(StatusCode::InvalidArgument, "invalid SGD buffers");
  if (auto st = init_default_device(); !st) return st;
  if (require_fp64 && !use_fp64())
    return Status::Err(StatusCode::Unsupported, "updating Float64 weights requires OpenCL FP64 arithmetic");
  Scratch w, dw;
  const auto bytes = n * sizeof(double);
  if (auto st = opencl_status(allocate_real(&w.value, bytes), "SGD allocate weights"); !st) return st;
  if (auto st = opencl_status(allocate_real(&dw.value, bytes), "SGD allocate gradient"); !st) return st;
  if (auto st = opencl_status(write_real(w.value, weights, bytes), "SGD upload weights"); !st) return st;
  if (auto st = opencl_status(write_real(dw.value, gradient, bytes), "SGD upload gradient"); !st) return st;
  if (auto st = opencl_status(enqueue("sgd_update", n, w.value, dw.value, rate,
                                    int(round_step_f32)), "SGD update"); !st) return st;
  return opencl_status(read_real(weights, w.value, bytes), "SGD download updated weights");
}

} // namespace welvet::opencl
