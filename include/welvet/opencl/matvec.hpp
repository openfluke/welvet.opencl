#pragma once

#include <cstddef>
#include <cstdint>

#include "welvet/opencl/buffer.hpp"
#include "welvet/activate.hpp"
#include "welvet/status.hpp"

namespace welvet::opencl {

// Resident Dense: decode FormatNone on mount and upload the GPU weight mirror.
// Warm execute uploads x, runs MatVec and bias/activation, and downloads pre/post.
// The mirror and accumulation use the selected device precision (FP64 or FP32).
struct ResidentDense {
  DeviceBuffer W = nullptr;     // device real[out*in]
  DeviceBuffer bias = nullptr;  // device real[out] or null
  DeviceBuffer x = nullptr;     // device f32[batch*in]
  DeviceBuffer pre = nullptr;   // device f32[batch*out]
  DeviceBuffer post = nullptr;  // device f32[batch*out]
  int batch = 0;
  int out = 0;
  int in = 0;
  int bias_len = 0;
  Activation act = Activation::Linear;
};

Status resident_mount(ResidentDense* r, const double* W_f64, const double* bias_f64, int bias_len,
                      int batch, int out, int in, Activation act);
Status resident_execute(ResidentDense* r, const float* x_host, float* pre_host, float* post_host);
// Dense NormalBP: act′ → MatVecᵀ → outer, with FP32 activation/gradient storage.
Status resident_backward(ResidentDense* r, const float* grad_out, const float* input,
                         const float* pre, float* grad_in, float* grad_w, bool linear = false);
// Go Dense GradWOnly proxy: use the wide accumulator and skip dX entirely.
// A null pre bypasses the activation derivative.
Status launch_dense_grad_w_only(const float* grad_out, const float* input, const float* pre,
                                float* grad_w, int batch, int out, int in, Activation act);
void resident_release(ResidentDense* r);

} // namespace welvet::opencl

