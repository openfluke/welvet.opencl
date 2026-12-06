#include "welvet/opencl/device.hpp"
#include "welvet/opencl/matvec.hpp"
#include "runtime.hpp"

#include <limits>

namespace welvet::opencl {
namespace {
struct Scratch {
  DeviceBuffer value = nullptr;
  ~Scratch() { release(value); }
};

Status upload(Scratch& buf, const float* data, std::size_t n) {
  const auto bytes = n * sizeof(float);
  if (auto st = opencl_status(allocate(&buf.value, bytes), "GradWOnly allocate input"); !st)
    return st;
  return opencl_status(copy(buf.value, data, bytes, Transfer::Upload), "GradWOnly upload input");
}
} // namespace

Status launch_dense_grad_w_only(const float* grad_out, const float* input, const float* pre,
                                float* grad_w, int batch, int out, int in, Activation act) {
  constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(double);
  if (!grad_out || !input || !grad_w || batch <= 0 || out <= 0 || in <= 0 ||
      std::size_t(batch) > limit / in || std::size_t(batch) > limit / out ||
      std::size_t(out) > limit / in)
    return Status::Err(StatusCode::InvalidArgument, "invalid GradWOnly buffers or dimensions");
  if (auto st = init_default_device(); !st) return st;
  const auto nx = std::size_t(batch) * in, ny = std::size_t(batch) * out;
  const auto nw = std::size_t(out) * in, w_bytes = nw * sizeof(float);
  Scratch x, gy, p, dp, dw;
  if (auto st = upload(x, input, nx); !st) return st;
  if (auto st = upload(gy, grad_out, ny); !st) return st;
  const bool use_act = pre && act != Activation::Linear;
  if (use_act) {
    if (auto st = upload(p, pre, ny); !st) return st;
  }
  if (auto st = opencl_status(allocate_real(&dp.value, ny * sizeof(double)), "GradWOnly allocate dPre"); !st)
    return st;
  if (auto st = opencl_status(allocate(&dw.value, w_bytes), "GradWOnly allocate dW"); !st) return st;
  if (auto st = opencl_status(enqueue("dense_proxy_pre_grad", ny, gy.value, use_act ? p.value : gy.value,
                                    dp.value, int(use_act ? act : Activation::Linear)),
                              "GradWOnly dPre"); !st) return st;
  if (auto st = opencl_status(enqueue("dense_proxy_outer", nw, dp.value, x.value, dw.value,
                                    batch, out, in), "GradWOnly outer"); !st) return st;
  return opencl_status(copy(grad_w, dw.value, w_bytes, Transfer::Download), "GradWOnly download dW");
}

} // namespace welvet::opencl
