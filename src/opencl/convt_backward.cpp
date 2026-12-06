#include "welvet/opencl/conv.hpp"
#include "welvet/opencl/device.hpp"
#include "runtime.hpp"

#include <initializer_list>
#include <limits>

namespace welvet::opencl {
namespace {
struct Scratch {
  DeviceBuffer value = nullptr;
  ~Scratch() { release(value); }
};

std::size_t elements(std::initializer_list<int> dims) {
  std::size_t count = 1;
  for (int d : dims) {
    if (d <= 0 || count > std::size_t(std::numeric_limits<int>::max()) / d) return 0;
    count *= d;
  }
  return count;
}
} // namespace

Status launch_convt_backward(const float* x, const float* w, const float* gy, const float* pre,
                             float* dx, float* dw, ConvTShape s, Activation act) {
  const auto nx = elements({s.batch, s.channels, s.in_d, s.in_h, s.in_w});
  const auto ny = elements({s.batch, s.filters, s.out_d, s.out_h, s.out_w});
  const auto nw = elements({s.filters, s.channels, s.kernel, s.rank >= 2 ? s.kernel : 1,
                            s.rank == 3 ? s.kernel : 1});
  if (!x || !w || !gy || !pre || !dx || !dw || !nx || !ny || !nw || s.stride < 1 ||
      s.padding < 0 || s.rank < 1 || s.rank > 3 ||
      (s.rank < 3 && (s.in_d != 1 || s.out_d != 1)) ||
      (s.rank == 1 && (s.in_h != 1 || s.out_h != 1)))
    return Status::Err(StatusCode::InvalidArgument, "invalid ConvT backward arguments");
  if (auto st = init_default_device(); !st) return st;
  Scratch x_dev, w_dev, gy_dev, pre_dev, dp_dev, dx_dev, dw_dev;
  const auto upload = [](Scratch& dst, const float* data, std::size_t elements) {
    const std::size_t bytes = elements * sizeof(float);
    if (auto st = opencl_status(allocate(&dst.value, bytes), "ConvT allocate input"); !st) return st;
    return opencl_status(copy(dst.value, data, bytes, Transfer::Upload), "ConvT upload input");
  };
  if (auto st = upload(x_dev, x, nx); !st) return st;
  if (auto st = upload(w_dev, w, nw); !st) return st;
  if (auto st = upload(gy_dev, gy, ny); !st) return st;
  if (auto st = upload(pre_dev, pre, ny); !st) return st;
  if (auto st = opencl_status(allocate_real(&dp_dev.value, ny * sizeof(double)), "ConvT allocate dPre"); !st) return st;
  if (auto st = opencl_status(allocate(&dx_dev.value, nx * sizeof(float)), "ConvT allocate dX"); !st) return st;
  if (auto st = opencl_status(allocate(&dw_dev.value, nw * sizeof(float)), "ConvT allocate dW"); !st) return st;
  if (auto st = opencl_status(enqueue("convt_pre_grad", ny, gy_dev.value, pre_dev.value,
                                    dp_dev.value, static_cast<int>(act)), "ConvT dPre"); !st) return st;
  if (auto st = opencl_status(enqueue("convt_backward", nx + nw, x_dev.value, w_dev.value,
                                    dp_dev.value, dx_dev.value, dw_dev.value, s.batch, s.channels,
                                    s.filters, s.rank, s.stride, s.padding, s.in_d, s.in_h,
                                    s.in_w, s.out_d, s.out_h, s.out_w, s.kernel), "ConvT dX/dW"); !st) return st;
  if (auto st = opencl_status(copy(dx, dx_dev.value, nx * sizeof(float), Transfer::Download), "ConvT download dX"); !st) return st;
  return opencl_status(copy(dw, dw_dev.value, nw * sizeof(float), Transfer::Download), "ConvT download dW");
}

} // namespace welvet::opencl
