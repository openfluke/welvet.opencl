#include "welvet/opencl/kernels.hpp"
#include "welvet/opencl/device.hpp"
#include "welvet/opencl/matvec.hpp"
#include "welvet/opencl/mha.hpp"
#include "welvet/opencl/norm.hpp"
#include "welvet/opencl/softmax.hpp"
#include "welvet/opencl/swiglu.hpp"
#include "welvet/opencl/embedding.hpp"
#include "welvet/opencl/conv.hpp"
#include "welvet/opencl/tween.hpp"
#include "welvet/opencl/cameral.hpp"
#include "welvet/activate.hpp"

#include "runtime.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace welvet::opencl {

Status launch_smoke_saxpy(DeviceBuffer x_dev, DeviceBuffer y_dev, float a, float b, std::size_t n) {
  if (!x_dev || !y_dev) return Status::Err(StatusCode::InvalidArgument, "null device ptr");
  if (n == 0) return Status::Err(StatusCode::InvalidArgument, "empty saxpy");
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
  auto st = opencl_status(enqueue("welvet_smoke_saxpy_kernel", std::size_t(blocks) * (kThreads), x_dev, y_dev, a, b,
                                                  static_cast<cl_ulong>(n)), "welvet_smoke_saxpy launch");
  if (!st) return st;
  return opencl_status(finish(), "welvet_smoke_saxpy sync");
}

Status resident_mount(ResidentDense* r, const double* W_f64, const double* bias_f64, int bias_len,
                      int batch, int out, int in, Activation act) {
  if (!r || !W_f64) return Status::Err(StatusCode::InvalidArgument, "null mount");
  const int limit = std::numeric_limits<int>::max() - 255;
  if (batch <= 0 || out <= 0 || in <= 0 || out > limit / in || batch > limit / in ||
      batch > limit / out || bias_len < 0 || bias_len > out || (bias_len && !bias_f64)) {
    return Status::Err(StatusCode::InvalidArgument, "bad dims");
  }
  if (auto st = init_default_device(); !st) return st;
  resident_release(r);
  r->batch = batch;
  r->out = out;
  r->in = in;
  r->bias_len = bias_len;
  r->act = act;

  const std::size_t w_bytes = static_cast<std::size_t>(out) * static_cast<std::size_t>(in) * sizeof(double);
  const std::size_t x_bytes = static_cast<std::size_t>(batch) * static_cast<std::size_t>(in) * sizeof(float);
  const std::size_t y_bytes = static_cast<std::size_t>(batch) * static_cast<std::size_t>(out) * sizeof(float);

  auto st = opencl_status(allocate_real(&r->W, w_bytes), "allocate W");
  if (!st) return st;
  st = opencl_status(write_real(r->W, W_f64, w_bytes), "upload W");
  if (!st) {
    resident_release(r);
    return st;
  }
  if (bias_f64 && bias_len > 0) {
    st = opencl_status(allocate_real(&r->bias, static_cast<std::size_t>(bias_len) * sizeof(double)),
                     "allocate bias");
    if (!st) {
      resident_release(r);
      return st;
    }
    st = opencl_status(write_real(r->bias, bias_f64, static_cast<std::size_t>(bias_len) * sizeof(double)),
                     "upload bias");
    if (!st) {
      resident_release(r);
      return st;
    }
  }
  st = opencl_status(allocate(&r->x, x_bytes), "allocate x");
  if (!st) {
    resident_release(r);
    return st;
  }
  st = opencl_status(allocate(&r->pre, y_bytes), "allocate pre");
  if (!st) {
    resident_release(r);
    return st;
  }
  st = opencl_status(allocate(&r->post, y_bytes), "allocate post");
  if (!st) {
    resident_release(r);
    return st;
  }
  return Status::Ok();
}

Status resident_execute(ResidentDense* r, const float* x_host, float* pre_host, float* post_host) {
  if (!r || !r->W || !x_host || !pre_host || !post_host) {
    return Status::Err(StatusCode::InvalidArgument, "null execute");
  }
  const std::size_t x_bytes =
      static_cast<std::size_t>(r->batch) * static_cast<std::size_t>(r->in) * sizeof(float);
  const std::size_t y_bytes =
      static_cast<std::size_t>(r->batch) * static_cast<std::size_t>(r->out) * sizeof(float);

  auto st = opencl_status(copy(r->x, x_host, x_bytes, Transfer::Upload), "upload x");
  if (!st) return st;

  const int n = r->batch * r->out;
  constexpr int kThreads = 256;
  const int blocks = (n + kThreads - 1) / kThreads;

  st = opencl_status(enqueue("dense_matvec_f64_batch", std::size_t(blocks) * (kThreads), r->W,
                                               r->x,
                                               r->pre, r->batch, r->out, r->in), "matvec launch");
  if (!st) return st;

  const bool need_bias_act =
      r->act != Activation::Linear || (r->bias != nullptr && r->bias_len > 0);
  if (need_bias_act) {
    st = opencl_status(enqueue("dense_bias_act", std::size_t(blocks) * (kThreads), r->pre, r->post,
                                         r->bias, r->bias_len,
                                         static_cast<int>(r->act), r->batch, r->out), "bias_act launch");
    if (!st) return st;
  } else {
    st = opencl_status(copy(r->post, r->pre, y_bytes, Transfer::Device), "post=pre");
    if (!st) return st;
  }

  st = opencl_status(finish(), "dense sync");
  if (!st) return st;

  st = opencl_status(copy(pre_host, r->pre, y_bytes, Transfer::Download), "download pre");
  if (!st) return st;
  return opencl_status(copy(post_host, r->post, y_bytes, Transfer::Download),
                     "download post");
}

Status resident_backward(ResidentDense* r, const float* grad_out, const float* input,
                         const float* pre, float* grad_in, float* grad_w, bool linear) {
  if (!r || !r->W || !grad_out || !input || !pre || !grad_in || !grad_w) {
    return Status::Err(StatusCode::InvalidArgument, "null resident backward");
  }
  const std::size_t y_bytes =
      static_cast<std::size_t>(r->batch) * static_cast<std::size_t>(r->out) * sizeof(float);
  const std::size_t x_bytes =
      static_cast<std::size_t>(r->batch) * static_cast<std::size_t>(r->in) * sizeof(float);
  const std::size_t dw_bytes =
      static_cast<std::size_t>(r->out) * static_cast<std::size_t>(r->in) * sizeof(float);

  DeviceBuffer d_gy = nullptr;
  DeviceBuffer d_pre = nullptr;
  DeviceBuffer d_dpre = nullptr;
  DeviceBuffer d_x = nullptr;
  DeviceBuffer d_gx = nullptr;
  DeviceBuffer d_dw = nullptr;
  auto cleanup = [&]() {
    if (d_gy) release(d_gy);
    if (d_pre) release(d_pre);
    if (d_dpre) release(d_dpre);
    if (d_x) release(d_x);
    if (d_gx) release(d_gx);
    if (d_dw) release(d_dw);
  };

  auto st = opencl_status(allocate(&d_gy, y_bytes), "bwd allocate gy");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&d_pre, y_bytes), "bwd allocate pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&d_dpre, y_bytes), "bwd allocate dpre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&d_x, x_bytes), "bwd allocate x");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&d_gx, x_bytes), "bwd allocate gx");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&d_dw, dw_bytes), "bwd allocate dw");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(copy(d_gy, grad_out, y_bytes, Transfer::Upload), "upload gy");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(d_pre, pre, y_bytes, Transfer::Upload), "upload pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(d_x, input, x_bytes, Transfer::Upload), "upload x");
  if (!st) {
    cleanup();
    return st;
  }

  constexpr int kThreads = 256;
  const int n_y = r->batch * r->out;
  const int n_x = r->batch * r->in;
  const int n_w = r->out * r->in;
  const int act_i = static_cast<int>(linear ? Activation::Linear : r->act);

  st = opencl_status(enqueue("dense_act_deriv", std::size_t((n_y + kThreads - 1) / kThreads) * (kThreads), d_gy, d_pre, d_dpre, act_i, n_y), "act_deriv launch");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(enqueue("dense_matvect_f64_batch", std::size_t((n_x + kThreads - 1) / kThreads) * (kThreads), r->W, d_dpre, d_gx, r->batch, r->out, r->in), "matvect launch");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(enqueue("dense_outer_f64_batch", std::size_t((n_w + kThreads - 1) / kThreads) * (kThreads), d_dpre, d_x, d_dw, r->batch,
                                                                       r->out, r->in), "outer launch");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(finish(), "bwd sync");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(copy(grad_in, d_gx, x_bytes, Transfer::Download), "download gx");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(grad_w, d_dw, dw_bytes, Transfer::Download), "download dw");
  cleanup();
  return st;
}

void resident_release(ResidentDense* r) {
  if (!r) return;
  if (r->W) release(r->W);
  if (r->bias) release(r->bias);
  if (r->x) release(r->x);
  if (r->pre) release(r->pre);
  if (r->post) release(r->post);
  *r = {};
}

Status launch_norm_forward(const float* x_host, const double* gamma_f64, const double* beta_f64,
                           float* pre_host, float* post_host, int n_tok, int dim, double eps,
                           int center) {
  if (!x_host || !gamma_f64 || !pre_host || !post_host) {
    return Status::Err(StatusCode::InvalidArgument, "norm: null ptr");
  }
  if (n_tok <= 0 || dim <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "norm: bad dims");
  }
  if (center && !beta_f64) {
    return Status::Err(StatusCode::InvalidArgument, "norm: LayerNorm needs beta");
  }

  const std::size_t x_bytes =
      static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(dim) * sizeof(float);
  const std::size_t g_bytes = static_cast<std::size_t>(dim) * sizeof(double);

  DeviceBuffer x_dev = nullptr, pre_dev = nullptr, post_dev = nullptr;
  DeviceBuffer g_dev = nullptr, b_dev = nullptr;

  auto cleanup = [&]() {
    if (x_dev) release(x_dev);
    if (pre_dev) release(pre_dev);
    if (post_dev) release(post_dev);
    if (g_dev) release(g_dev);
    if (b_dev) release(b_dev);
  };

  auto st = opencl_status(allocate(&x_dev, x_bytes), "norm allocate x");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&pre_dev, x_bytes), "norm allocate pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&post_dev, x_bytes), "norm allocate post");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&g_dev, g_bytes), "norm allocate gamma");
  if (!st) {
    cleanup();
    return st;
  }
  if (center) {
    st = opencl_status(allocate_real(&b_dev, g_bytes), "norm allocate beta");
    if (!st) {
      cleanup();
      return st;
    }
  }

  st = opencl_status(copy(x_dev, x_host, x_bytes, Transfer::Upload), "norm upload x");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(write_real(g_dev, gamma_f64, g_bytes), "norm upload γ");
  if (!st) {
    cleanup();
    return st;
  }
  if (center) {
    st = opencl_status(write_real(b_dev, beta_f64, g_bytes), "norm upload β");
    if (!st) {
      cleanup();
      return st;
    }
  }

  constexpr int kThreads = 256;
  const int blocks = (n_tok + kThreads - 1) / kThreads;
  st = opencl_status(enqueue("norm_forward_f64", std::size_t(blocks) * (kThreads), x_dev, g_dev, b_dev, pre_dev, post_dev, n_tok, dim, eps,
                                         center), "norm launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "norm sync");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(copy(pre_host, pre_dev, x_bytes, Transfer::Download), "norm download pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(post_host, post_dev, x_bytes, Transfer::Download),
                   "norm download post");
  cleanup();
  return st;
}

Status launch_norm_backward(const float* x_host, const double* gamma_f64, const float* pre_host,
                            const float* grad_out_host, float* grad_in_host, float* dW_host,
                            int n_tok, int dim, double eps, int center) {
  if (!x_host || !gamma_f64 || !pre_host || !grad_out_host || !grad_in_host || !dW_host) {
    return Status::Err(StatusCode::InvalidArgument, "norm bwd: null ptr");
  }
  if (n_tok <= 0 || dim <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "norm bwd: bad dims");
  }

  const std::size_t x_bytes =
      static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(dim) * sizeof(float);
  const std::size_t g_bytes = static_cast<std::size_t>(dim) * sizeof(double);
  const int dW_n = center ? 2 * dim : dim;
  const std::size_t dw_bytes = static_cast<std::size_t>(dW_n) * sizeof(float);

  DeviceBuffer x_dev = nullptr, pre_dev = nullptr, gy_dev = nullptr, gx_dev = nullptr, dw_dev = nullptr;
  DeviceBuffer g_dev = nullptr;

  auto cleanup = [&]() {
    if (x_dev) release(x_dev);
    if (pre_dev) release(pre_dev);
    if (gy_dev) release(gy_dev);
    if (gx_dev) release(gx_dev);
    if (dw_dev) release(dw_dev);
    if (g_dev) release(g_dev);
  };

  auto st = opencl_status(allocate(&x_dev, x_bytes), "norm bwd allocate x");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&pre_dev, x_bytes), "norm bwd allocate pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&gy_dev, x_bytes), "norm bwd allocate gy");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&gx_dev, x_bytes), "norm bwd allocate gx");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&dw_dev, dw_bytes), "norm bwd allocate dW");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&g_dev, g_bytes), "norm bwd allocate gamma");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(copy(x_dev, x_host, x_bytes, Transfer::Upload), "norm bwd upload x");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(pre_dev, pre_host, x_bytes, Transfer::Upload),
                   "norm bwd upload pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(gy_dev, grad_out_host, x_bytes, Transfer::Upload),
                   "norm bwd upload gy");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(write_real(g_dev, gamma_f64, g_bytes),
                   "norm bwd upload γ");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(fill(dw_dev, 0, dw_bytes), "norm bwd zero dW");
  if (!st) {
    cleanup();
    return st;
  }

  constexpr int kThreads = 256;
  const int tok_blocks = (n_tok + kThreads - 1) / kThreads;
  st = opencl_status(enqueue("norm_backward_f64", std::size_t(tok_blocks) * (kThreads), x_dev, g_dev, pre_dev, gy_dev, gx_dev, n_tok, dim, eps,
                                              center), "norm bwd launch");
  if (!st) {
    cleanup();
    return st;
  }

  const int dim_blocks = (dim + kThreads - 1) / kThreads;
  st = opencl_status(enqueue("norm_param_grad_f64", std::size_t(dim_blocks) * (kThreads), pre_dev, gy_dev, dw_dev, n_tok, dim, center), "norm param launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "norm bwd sync");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(copy(grad_in_host, gx_dev, x_bytes, Transfer::Download),
                   "norm bwd download gx");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(dW_host, dw_dev, dw_bytes, Transfer::Download),
                   "norm bwd download dW");
  cleanup();
  return st;
}

Status launch_softmax_forward(const float* x_host, float* out_host, int rows, int cols, int n,
                              int kind, double temperature, double entmax_alpha,
                              uint32_t gumbel_seed, const int32_t* mask_host, int mask_len) {
  if (!x_host || !out_host) {
    return Status::Err(StatusCode::InvalidArgument, "softmax: null ptr");
  }
  if (rows <= 0 || cols <= 0 || n <= 0 || rows * cols > n) {
    return Status::Err(StatusCode::InvalidArgument, "softmax: bad dims");
  }

  const std::size_t x_bytes = static_cast<std::size_t>(n) * sizeof(float);
  const std::size_t work_bytes =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(float);

  DeviceBuffer x_dev = nullptr, out_dev = nullptr, logits_dev = nullptr, sorted_dev = nullptr;
  DeviceBuffer mask_dev = nullptr;

  auto cleanup = [&]() {
    if (x_dev) release(x_dev);
    if (out_dev) release(out_dev);
    if (logits_dev) release(logits_dev);
    if (sorted_dev) release(sorted_dev);
    if (mask_dev) release(mask_dev);
  };

  auto st = opencl_status(allocate(&x_dev, x_bytes), "softmax allocate x");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&out_dev, x_bytes), "softmax allocate out");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&logits_dev, work_bytes), "softmax allocate logits");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&sorted_dev, work_bytes), "softmax allocate sorted");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(copy(x_dev, x_host, x_bytes, Transfer::Upload), "softmax upload x");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(fill(out_dev, 0, x_bytes), "softmax zero out");
  if (!st) {
    cleanup();
    return st;
  }

  if (mask_host && mask_len > 0) {
    const std::size_t m_bytes = static_cast<std::size_t>(mask_len) * sizeof(int);
    st = opencl_status(allocate(&mask_dev, m_bytes), "softmax allocate mask");
    if (!st) {
      cleanup();
      return st;
    }
    st = opencl_status(copy(mask_dev, mask_host, m_bytes, Transfer::Upload),
                     "softmax upload mask");
    if (!st) {
      cleanup();
      return st;
    }
  }

  constexpr int kThreads = 256;
  const int blocks = (rows + kThreads - 1) / kThreads;
  st = opencl_status(enqueue("softmax_forward_row", std::size_t(blocks) * (kThreads), x_dev, out_dev, logits_dev, sorted_dev, mask_dev, rows, cols, kind, mask_len, gumbel_seed,
      temperature, static_cast<float>(entmax_alpha)), "softmax launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "softmax sync");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(copy(out_host, out_dev, x_bytes, Transfer::Download),
                   "softmax download");
  cleanup();
  return st;
}

Status launch_softmax_backward(const float* pre_host, const float* grad_out_host, float* grad_in_host,
                               int rows, int cols, int n, int kind, double temperature,
                               const int32_t* mask_host, int mask_len) {
  if (!pre_host || !grad_out_host || !grad_in_host) {
    return Status::Err(StatusCode::InvalidArgument, "softmax bwd: null ptr");
  }
  if (rows <= 0 || cols <= 0 || n <= 0 || rows * cols > n) {
    return Status::Err(StatusCode::InvalidArgument, "softmax bwd: bad dims");
  }

  const std::size_t x_bytes = static_cast<std::size_t>(n) * sizeof(float);
  DeviceBuffer pre_dev = nullptr, gy_dev = nullptr, gx_dev = nullptr;
  DeviceBuffer mask_dev = nullptr;

  auto cleanup = [&]() {
    if (pre_dev) release(pre_dev);
    if (gy_dev) release(gy_dev);
    if (gx_dev) release(gx_dev);
    if (mask_dev) release(mask_dev);
  };

  auto st = opencl_status(allocate(&pre_dev, x_bytes), "softmax bwd allocate pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&gy_dev, x_bytes), "softmax bwd allocate gy");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&gx_dev, x_bytes), "softmax bwd allocate gx");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(copy(pre_dev, pre_host, x_bytes, Transfer::Upload),
                   "softmax bwd upload pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(gy_dev, grad_out_host, x_bytes, Transfer::Upload),
                   "softmax bwd upload gy");
  if (!st) {
    cleanup();
    return st;
  }

  if (mask_host && mask_len > 0) {
    const std::size_t m_bytes = static_cast<std::size_t>(mask_len) * sizeof(int);
    st = opencl_status(allocate(&mask_dev, m_bytes), "softmax bwd allocate mask");
    if (!st) {
      cleanup();
      return st;
    }
    st = opencl_status(copy(mask_dev, mask_host, m_bytes, Transfer::Upload),
                     "softmax bwd upload mask");
    if (!st) {
      cleanup();
      return st;
    }
  }

  constexpr int kThreads = 256;
  const int blocks = (rows + kThreads - 1) / kThreads;
  st = opencl_status(enqueue("softmax_backward_row", std::size_t(blocks) * (kThreads), pre_dev, gy_dev, gx_dev, mask_dev, rows, cols, kind,
                                             mask_len, temperature), "softmax bwd launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "softmax bwd sync");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(copy(grad_in_host, gx_dev, x_bytes, Transfer::Download),
                   "softmax bwd download");
  cleanup();
  return st;
}

Status launch_swiglu_product(const float* gate_pre_host, const float* up_post_host, float* h_host,
                             int n) {
  if (!gate_pre_host || !up_post_host || !h_host) {
    return Status::Err(StatusCode::InvalidArgument, "swiglu: null ptr");
  }
  if (n <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "swiglu: bad n");
  }

  const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
  DeviceBuffer g_dev = nullptr, u_dev = nullptr, h_dev = nullptr;
  auto cleanup = [&]() {
    if (g_dev) release(g_dev);
    if (u_dev) release(u_dev);
    if (h_dev) release(h_dev);
  };

  auto st = opencl_status(allocate(&g_dev, bytes), "swiglu allocate gate");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&u_dev, bytes), "swiglu allocate up");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&h_dev, bytes), "swiglu allocate h");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(g_dev, gate_pre_host, bytes, Transfer::Upload),
                   "swiglu upload gate");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(u_dev, up_post_host, bytes, Transfer::Upload),
                   "swiglu upload up");
  if (!st) {
    cleanup();
    return st;
  }

  constexpr int kThreads = 256;
  const int blocks = (n + kThreads - 1) / kThreads;
  st = opencl_status(enqueue("swiglu_product_f64", std::size_t(blocks) * (kThreads), g_dev, u_dev, h_dev, n), "swiglu launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "swiglu sync");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(h_host, h_dev, bytes, Transfer::Download), "swiglu download");
  cleanup();
  return st;
}

Status launch_swiglu_bwd_product(const float* gate_pre_host, const float* up_post_host,
                                 const float* grad_h_host, float* d_up_host, float* d_gate_host,
                                 int n) {
  if (!gate_pre_host || !up_post_host || !grad_h_host || !d_up_host || !d_gate_host) {
    return Status::Err(StatusCode::InvalidArgument, "swiglu bwd: null ptr");
  }
  if (n <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "swiglu bwd: bad n");
  }

  const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
  DeviceBuffer g_dev = nullptr, u_dev = nullptr, h_dev = nullptr, dup_dev = nullptr,
        dg_dev = nullptr;
  auto cleanup = [&]() {
    if (g_dev) release(g_dev);
    if (u_dev) release(u_dev);
    if (h_dev) release(h_dev);
    if (dup_dev) release(dup_dev);
    if (dg_dev) release(dg_dev);
  };

  auto st = opencl_status(allocate(&g_dev, bytes), "swiglu bwd allocate gate");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&u_dev, bytes), "swiglu bwd allocate up");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&h_dev, bytes), "swiglu bwd allocate dh");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&dup_dev, bytes), "swiglu bwd allocate d_up");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&dg_dev, bytes), "swiglu bwd allocate d_gate");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(g_dev, gate_pre_host, bytes, Transfer::Upload),
                   "swiglu bwd upload gate");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(u_dev, up_post_host, bytes, Transfer::Upload),
                   "swiglu bwd upload up");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(h_dev, grad_h_host, bytes, Transfer::Upload),
                   "swiglu bwd upload dh");
  if (!st) {
    cleanup();
    return st;
  }

  constexpr int kThreads = 256;
  const int blocks = (n + kThreads - 1) / kThreads;
  st = opencl_status(enqueue("swiglu_bwd_product_f64", std::size_t(blocks) * (kThreads), g_dev, u_dev, h_dev, dup_dev, dg_dev, n), "swiglu bwd launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "swiglu bwd sync");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(d_up_host, dup_dev, bytes, Transfer::Download),
                   "swiglu bwd download d_up");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(d_gate_host, dg_dev, bytes, Transfer::Download),
                   "swiglu bwd download d_gate");
  cleanup();
  return st;
}

Status launch_embedding_gather(const float* tokens_host, const float* W_f32, float* out_host,
                               int n_tok, int emb, int vocab, int in_last, Activation act) {
  if (!tokens_host || !W_f32 || !out_host) {
    return Status::Err(StatusCode::InvalidArgument, "embedding: null ptr");
  }
  if (n_tok <= 0 || emb <= 0 || vocab <= 0 || in_last <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "embedding: bad dims");
  }

  const int out_n = n_tok * emb;
  const std::size_t tok_bytes =
      static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(in_last) * sizeof(float);
  const std::size_t w_bytes =
      static_cast<std::size_t>(vocab) * static_cast<std::size_t>(emb) * sizeof(float);
  const std::size_t out_bytes = static_cast<std::size_t>(out_n) * sizeof(float);

  DeviceBuffer tok_dev = nullptr, w_dev = nullptr, out_dev = nullptr;
  auto cleanup = [&]() {
    if (tok_dev) release(tok_dev);
    if (w_dev) release(w_dev);
    if (out_dev) release(out_dev);
  };

  auto st = opencl_status(allocate(&tok_dev, tok_bytes), "embedding allocate tokens");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&w_dev, w_bytes), "embedding allocate W");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&out_dev, out_bytes), "embedding allocate out");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(tok_dev, tokens_host, tok_bytes, Transfer::Upload),
                   "embedding upload tokens");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(w_dev, W_f32, w_bytes, Transfer::Upload), "embedding upload W");
  if (!st) {
    cleanup();
    return st;
  }

  constexpr int kThreads = 256;
  const int blocks = (out_n + kThreads - 1) / kThreads;
  st = opencl_status(enqueue("embedding_gather_f32", std::size_t(blocks) * (kThreads), tok_dev, w_dev, out_dev, n_tok, emb, vocab, in_last,
                                             static_cast<int>(act)), "embedding launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "embedding sync");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(out_host, out_dev, out_bytes, Transfer::Download),
                   "embedding download");
  cleanup();
  return st;
}

Status launch_embedding_scatter(const float* tokens_host, const float* grad_out_host,
                                float* dW_host, int n_tok, int emb, int vocab, int in_last) {
  if (!tokens_host || !grad_out_host || !dW_host) {
    return Status::Err(StatusCode::InvalidArgument, "embedding scatter: null ptr");
  }
  if (n_tok <= 0 || emb <= 0 || vocab <= 0 || in_last <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "embedding scatter: bad dims");
  }

  const int nw = vocab * emb;
  const std::size_t tok_bytes =
      static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(in_last) * sizeof(float);
  const std::size_t go_bytes =
      static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(emb) * sizeof(float);
  const std::size_t dw_bytes = static_cast<std::size_t>(nw) * sizeof(float);

  DeviceBuffer tok_dev = nullptr, go_dev = nullptr, dw_dev = nullptr;
  auto cleanup = [&]() {
    if (tok_dev) release(tok_dev);
    if (go_dev) release(go_dev);
    if (dw_dev) release(dw_dev);
  };

  auto st = opencl_status(allocate(&tok_dev, tok_bytes), "embedding scatter allocate tokens");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&go_dev, go_bytes), "embedding scatter allocate grad");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&dw_dev, dw_bytes), "embedding scatter allocate dW");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(tok_dev, tokens_host, tok_bytes, Transfer::Upload),
                   "embedding scatter upload tokens");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(go_dev, grad_out_host, go_bytes, Transfer::Upload),
                   "embedding scatter upload grad");
  if (!st) {
    cleanup();
    return st;
  }

  constexpr int kThreads = 256;
  const int blocks = (nw + kThreads - 1) / kThreads;
  st = opencl_status(enqueue("embedding_scatter_f32", std::size_t(blocks) * (kThreads), tok_dev, go_dev, dw_dev, n_tok, emb, vocab, in_last), "embedding scatter launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "embedding scatter sync");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(dW_host, dw_dev, dw_bytes, Transfer::Download),
                   "embedding scatter download");
  cleanup();
  return st;
}

Status launch_mha_attention_forward(const float* q_host, const float* k_host, const float* v_host,
                                    float* attn_host, int batch, int seq, int num_heads,
                                    int num_kv_heads, int head_dim, int max_seq_len, int mask,
                                    int pos, int softmax, int window, int prefix_len,
                                    int window_causal, double rope_theta, double scale_override) {
  if (!q_host || !k_host || !v_host || !attn_host) {
    return Status::Err(StatusCode::InvalidArgument, "mha attn: null ptr");
  }
  if (batch <= 0 || seq <= 0 || num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
      max_seq_len <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "mha attn: bad dims");
  }
  if (num_heads % num_kv_heads != 0) {
    return Status::Err(StatusCode::InvalidArgument, "mha attn: heads%kv!=0");
  }

  const int q_dim = num_heads * head_dim;
  const int kv_dim = num_kv_heads * head_dim;
  const int bs = batch * seq;
  const int kv_len_max = batch * seq; // ModeSelf seq_base+seq peak

  const std::size_t q_bytes = static_cast<std::size_t>(bs) * static_cast<std::size_t>(q_dim) * sizeof(float);
  const std::size_t k_bytes =
      static_cast<std::size_t>(bs) * static_cast<std::size_t>(kv_dim) * sizeof(float);
  const std::size_t cache_bytes =
      static_cast<std::size_t>(max_seq_len) * static_cast<std::size_t>(kv_dim) * sizeof(double);
  const std::size_t Q_bytes =
      static_cast<std::size_t>(seq) * static_cast<std::size_t>(q_dim) * sizeof(double);
  const std::size_t scores_bytes = static_cast<std::size_t>(kv_len_max) * sizeof(double);
  const std::size_t kpos_bytes = static_cast<std::size_t>(kv_len_max) * sizeof(int);

  DeviceBuffer q_dev = nullptr, k_dev = nullptr, v_dev = nullptr, attn_dev = nullptr;
  DeviceBuffer cache_k = nullptr, cache_v = nullptr, Q = nullptr, scores = nullptr;
  DeviceBuffer k_positions = nullptr;

  auto cleanup = [&]() {
    if (q_dev) release(q_dev);
    if (k_dev) release(k_dev);
    if (v_dev) release(v_dev);
    if (attn_dev) release(attn_dev);
    if (cache_k) release(cache_k);
    if (cache_v) release(cache_v);
    if (Q) release(Q);
    if (scores) release(scores);
    if (k_positions) release(k_positions);
  };

  auto st = opencl_status(allocate(&q_dev, q_bytes), "mha allocate q");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&k_dev, k_bytes), "mha allocate k");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&v_dev, k_bytes), "mha allocate v");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&attn_dev, q_bytes), "mha allocate attn");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&cache_k, cache_bytes), "mha allocate cache_k");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&cache_v, cache_bytes), "mha allocate cache_v");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&Q, Q_bytes), "mha allocate Q");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&scores, scores_bytes), "mha allocate scores");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&k_positions, kpos_bytes), "mha allocate kpos");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(copy(q_dev, q_host, q_bytes, Transfer::Upload), "mha upload q");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(k_dev, k_host, k_bytes, Transfer::Upload), "mha upload k");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(v_dev, v_host, k_bytes, Transfer::Upload), "mha upload v");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(enqueue("mha_attention_forward_f64", std::size_t(1) * (1), q_dev, k_dev, v_dev, attn_dev, cache_k, cache_v, Q, scores, k_positions, batch, seq,
      num_heads, num_kv_heads, head_dim, max_seq_len, mask, pos, softmax, window, prefix_len,
      window_causal, rope_theta, scale_override), "mha attn launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "mha attn sync");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(attn_host, attn_dev, q_bytes, Transfer::Download),
                   "mha download attn");
  cleanup();
  return st;
}

Status launch_mha_attention_backward(const float* q_host, const float* k_host, const float* v_host,
                                     const float* grad_attn_host, float* gQ_host, float* gK_host,
                                     float* gV_host, int batch, int seq, int num_heads,
                                     int num_kv_heads, int head_dim, int max_seq_len, int mask,
                                     int pos, int softmax, int window, int prefix_len,
                                     int window_causal, double rope_theta, double scale_override) {
  if (!q_host || !k_host || !v_host || !grad_attn_host || !gQ_host || !gK_host || !gV_host) {
    return Status::Err(StatusCode::InvalidArgument, "mha attn bwd: null ptr");
  }
  if (batch <= 0 || seq <= 0 || num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 ||
      max_seq_len <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "mha attn bwd: bad dims");
  }
  if (num_heads % num_kv_heads != 0) {
    return Status::Err(StatusCode::InvalidArgument, "mha attn bwd: heads%kv!=0");
  }

  const int q_dim = num_heads * head_dim;
  const int kv_dim = num_kv_heads * head_dim;
  const int bs = batch * seq;
  const int kv_len_max = batch * seq;

  const std::size_t q_bytes =
      static_cast<std::size_t>(bs) * static_cast<std::size_t>(q_dim) * sizeof(float);
  const std::size_t k_bytes =
      static_cast<std::size_t>(bs) * static_cast<std::size_t>(kv_dim) * sizeof(float);
  const std::size_t cache_bytes =
      static_cast<std::size_t>(max_seq_len) * static_cast<std::size_t>(kv_dim) * sizeof(double);
  const std::size_t Q_bytes =
      static_cast<std::size_t>(seq) * static_cast<std::size_t>(q_dim) * sizeof(double);
  const std::size_t gQ_work_bytes = Q_bytes;
  const std::size_t scores_bytes = static_cast<std::size_t>(kv_len_max) * sizeof(double);
  const std::size_t kpos_bytes = static_cast<std::size_t>(kv_len_max) * sizeof(int);

  DeviceBuffer q_dev = nullptr, k_dev = nullptr, v_dev = nullptr, gy_dev = nullptr;
  DeviceBuffer gq_dev = nullptr, gk_dev = nullptr, gv_dev = nullptr;
  DeviceBuffer cache_k = nullptr, cache_v = nullptr, Q = nullptr, gQ = nullptr, gK = nullptr,
         gV = nullptr, scores = nullptr, dW = nullptr, d_score = nullptr;
  DeviceBuffer k_positions = nullptr;

  auto cleanup = [&]() {
    if (q_dev) release(q_dev);
    if (k_dev) release(k_dev);
    if (v_dev) release(v_dev);
    if (gy_dev) release(gy_dev);
    if (gq_dev) release(gq_dev);
    if (gk_dev) release(gk_dev);
    if (gv_dev) release(gv_dev);
    if (cache_k) release(cache_k);
    if (cache_v) release(cache_v);
    if (Q) release(Q);
    if (gQ) release(gQ);
    if (gK) release(gK);
    if (gV) release(gV);
    if (scores) release(scores);
    if (dW) release(dW);
    if (d_score) release(d_score);
    if (k_positions) release(k_positions);
  };

  auto st = opencl_status(allocate(&q_dev, q_bytes), "mha bwd allocate q");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&k_dev, k_bytes), "mha bwd allocate k");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&v_dev, k_bytes), "mha bwd allocate v");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&gy_dev, q_bytes), "mha bwd allocate gy");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&gq_dev, q_bytes), "mha bwd allocate gq");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&gk_dev, k_bytes), "mha bwd allocate gk");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&gv_dev, k_bytes), "mha bwd allocate gv");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&cache_k, cache_bytes), "mha bwd allocate cache_k");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&cache_v, cache_bytes), "mha bwd allocate cache_v");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&Q, Q_bytes), "mha bwd allocate Q");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&gQ, gQ_work_bytes), "mha bwd allocate gQ work");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&gK, cache_bytes), "mha bwd allocate gK");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&gV, cache_bytes), "mha bwd allocate gV");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&scores, scores_bytes), "mha bwd allocate scores");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&dW, scores_bytes), "mha bwd allocate dW");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate_real(&d_score, scores_bytes), "mha bwd allocate d_score");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&k_positions, kpos_bytes), "mha bwd allocate kpos");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(copy(q_dev, q_host, q_bytes, Transfer::Upload), "mha bwd upload q");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(k_dev, k_host, k_bytes, Transfer::Upload), "mha bwd upload k");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(v_dev, v_host, k_bytes, Transfer::Upload), "mha bwd upload v");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(gy_dev, grad_attn_host, q_bytes, Transfer::Upload),
                   "mha bwd upload gy");
  if (!st) {
    cleanup();
    return st;
  }

  st = opencl_status(enqueue("mha_attention_backward_f64", std::size_t(1) * (1), q_dev, k_dev, v_dev, gy_dev, gq_dev, gk_dev, gv_dev, cache_k, cache_v, Q, gQ, gK, gV, scores,
      dW, d_score, k_positions, batch, seq, num_heads, num_kv_heads, head_dim, max_seq_len, mask,
      pos, softmax, window, prefix_len, window_causal, rope_theta, scale_override), "mha attn bwd launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "mha attn bwd sync");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(gQ_host, gq_dev, q_bytes, Transfer::Download), "mha bwd download gQ");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(gK_host, gk_dev, k_bytes, Transfer::Download), "mha bwd download gK");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(gV_host, gv_dev, k_bytes, Transfer::Download), "mha bwd download gV");
  cleanup();
  return st;
}

// ConvT: one thread per loom output. Gather in Go scatter contribution order
// (ic → spatial_in → kernel) so f64 sum matches exact_bit vs Go/cpp.

Status launch_convt1_forward(const float* x_host, const float* W_f32, float* pre_host,
                             float* post_host, int batch, int in_c, int filters, int seq,
                             int out_len, int kernel, int stride, int padding, Activation act) {
  if (!x_host || !W_f32 || !pre_host || !post_host) {
    return Status::Err(StatusCode::InvalidArgument, "convt1: null ptr");
  }
  if (batch <= 0 || in_c <= 0 || filters <= 0 || seq <= 0 || out_len <= 0 || kernel <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "convt1: bad dims");
  }
  const int n_out = batch * filters * out_len;
  const int n_in = batch * in_c * seq;
  const int n_w = filters * in_c * kernel;
  const std::size_t x_bytes = static_cast<std::size_t>(n_in) * sizeof(float);
  const std::size_t w_bytes = static_cast<std::size_t>(n_w) * sizeof(float);
  const std::size_t out_bytes = static_cast<std::size_t>(n_out) * sizeof(float);

  DeviceBuffer x_dev = nullptr, w_dev = nullptr, pre_dev = nullptr, post_dev = nullptr;
  auto cleanup = [&]() {
    if (x_dev) release(x_dev);
    if (w_dev) release(w_dev);
    if (pre_dev) release(pre_dev);
    if (post_dev) release(post_dev);
  };

  auto st = opencl_status(allocate(&x_dev, x_bytes), "convt1 allocate x");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&w_dev, w_bytes), "convt1 allocate w");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&pre_dev, out_bytes), "convt1 allocate pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&post_dev, out_bytes), "convt1 allocate post");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(x_dev, x_host, x_bytes, Transfer::Upload), "convt1 upload x");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(w_dev, W_f32, w_bytes, Transfer::Upload), "convt1 upload w");
  if (!st) {
    cleanup();
    return st;
  }

  constexpr int kThreads = 256;
  const int blocks = (n_out + kThreads - 1) / kThreads;
  st = opencl_status(enqueue("convt1_gather_fwd", std::size_t(blocks) * (kThreads), x_dev, w_dev, pre_dev, post_dev, batch, in_c, filters,
                                          seq, out_len, kernel, stride, padding,
                                          static_cast<int>(act)), "convt1 gather launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "convt1 sync");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(pre_host, pre_dev, out_bytes, Transfer::Download),
                   "convt1 download pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(post_host, post_dev, out_bytes, Transfer::Download),
                   "convt1 download post");
  cleanup();
  return st;
}

Status launch_convt2_forward(const float* x_host, const float* W_f32, float* pre_host,
                             float* post_host, int batch, int in_c, int filters, int in_h, int in_w,
                             int out_h, int out_w, int kernel, int stride, int padding,
                             Activation act) {
  if (!x_host || !W_f32 || !pre_host || !post_host) {
    return Status::Err(StatusCode::InvalidArgument, "convt2: null ptr");
  }
  if (batch <= 0 || in_c <= 0 || filters <= 0 || in_h <= 0 || in_w <= 0 || out_h <= 0 ||
      out_w <= 0 || kernel <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "convt2: bad dims");
  }
  const int sp_in = in_h * in_w;
  const int sp_out = out_h * out_w;
  const int n_out = batch * filters * sp_out;
  const int n_in = batch * in_c * sp_in;
  const int n_w = filters * in_c * kernel * kernel;
  const std::size_t x_bytes = static_cast<std::size_t>(n_in) * sizeof(float);
  const std::size_t w_bytes = static_cast<std::size_t>(n_w) * sizeof(float);
  const std::size_t out_bytes = static_cast<std::size_t>(n_out) * sizeof(float);

  DeviceBuffer x_dev = nullptr, w_dev = nullptr, pre_dev = nullptr, post_dev = nullptr;
  auto cleanup = [&]() {
    if (x_dev) release(x_dev);
    if (w_dev) release(w_dev);
    if (pre_dev) release(pre_dev);
    if (post_dev) release(post_dev);
  };

  auto st = opencl_status(allocate(&x_dev, x_bytes), "convt2 allocate x");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&w_dev, w_bytes), "convt2 allocate w");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&pre_dev, out_bytes), "convt2 allocate pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&post_dev, out_bytes), "convt2 allocate post");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(x_dev, x_host, x_bytes, Transfer::Upload), "convt2 upload x");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(w_dev, W_f32, w_bytes, Transfer::Upload), "convt2 upload w");
  if (!st) {
    cleanup();
    return st;
  }

  constexpr int kThreads = 256;
  const int blocks = (n_out + kThreads - 1) / kThreads;
  st = opencl_status(enqueue("convt2_gather_fwd", std::size_t(blocks) * (kThreads), x_dev, w_dev, pre_dev, post_dev, batch, in_c, filters,
                                          in_h, in_w, out_h, out_w, kernel, stride, padding,
                                          static_cast<int>(act)), "convt2 gather launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "convt2 sync");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(pre_host, pre_dev, out_bytes, Transfer::Download),
                   "convt2 download pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(post_host, post_dev, out_bytes, Transfer::Download),
                   "convt2 download post");
  cleanup();
  return st;
}

Status launch_convt3_forward(const float* x_host, const float* W_f32, float* pre_host,
                             float* post_host, int batch, int in_c, int filters, int in_d, int in_h,
                             int in_w, int out_d, int out_h, int out_w, int kernel, int stride,
                             int padding, Activation act) {
  if (!x_host || !W_f32 || !pre_host || !post_host) {
    return Status::Err(StatusCode::InvalidArgument, "convt3: null ptr");
  }
  if (batch <= 0 || in_c <= 0 || filters <= 0 || in_d <= 0 || in_h <= 0 || in_w <= 0 || out_d <= 0 ||
      out_h <= 0 || out_w <= 0 || kernel <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "convt3: bad dims");
  }
  const int sp_in = in_d * in_h * in_w;
  const int sp_out = out_d * out_h * out_w;
  const int n_out = batch * filters * sp_out;
  const int n_in = batch * in_c * sp_in;
  const int n_w = filters * in_c * kernel * kernel * kernel;
  const std::size_t x_bytes = static_cast<std::size_t>(n_in) * sizeof(float);
  const std::size_t w_bytes = static_cast<std::size_t>(n_w) * sizeof(float);
  const std::size_t out_bytes = static_cast<std::size_t>(n_out) * sizeof(float);

  DeviceBuffer x_dev = nullptr, w_dev = nullptr, pre_dev = nullptr, post_dev = nullptr;
  auto cleanup = [&]() {
    if (x_dev) release(x_dev);
    if (w_dev) release(w_dev);
    if (pre_dev) release(pre_dev);
    if (post_dev) release(post_dev);
  };

  auto st = opencl_status(allocate(&x_dev, x_bytes), "convt3 allocate x");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&w_dev, w_bytes), "convt3 allocate w");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&pre_dev, out_bytes), "convt3 allocate pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(allocate(&post_dev, out_bytes), "convt3 allocate post");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(x_dev, x_host, x_bytes, Transfer::Upload), "convt3 upload x");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(w_dev, W_f32, w_bytes, Transfer::Upload), "convt3 upload w");
  if (!st) {
    cleanup();
    return st;
  }

  constexpr int kThreads = 256;
  const int blocks = (n_out + kThreads - 1) / kThreads;
  st = opencl_status(enqueue("convt3_gather_fwd", std::size_t(blocks) * (kThreads), x_dev, w_dev, pre_dev, post_dev, batch, in_c, filters,
                                          in_d, in_h, in_w, out_d, out_h, out_w, kernel, stride,
                                          padding, static_cast<int>(act)), "convt3 gather launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "convt3 sync");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(pre_host, pre_dev, out_bytes, Transfer::Download),
                   "convt3 download pre");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(post_host, post_dev, out_bytes, Transfer::Download),
                   "convt3 download post");
  cleanup();
  return st;
}

// Go parallel.projectGap — block average with f64 sums (matches Go float64 path).

Status launch_project_gap(const float* src_host, float* dst_host, std::int32_t sn, std::int32_t dn) {
  if (!src_host || !dst_host) {
    return Status::Err(StatusCode::InvalidArgument, "project_gap: null host ptr");
  }
  if (sn <= 0 || dn <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "project_gap: empty");
  }
  if (sn == dn) {
    std::memcpy(dst_host, src_host, static_cast<std::size_t>(dn) * sizeof(float));
    return Status::Ok();
  }
  DeviceBuffer src_dev = nullptr, dst_dev = nullptr;
  auto cleanup = [&]() {
    if (src_dev) release(src_dev);
    if (dst_dev) release(dst_dev);
  };
  auto st = opencl_status(allocate(&src_dev, static_cast<std::size_t>(sn) * sizeof(float)),
                        "project_gap malloc src");
  if (!st) return st;
  st = opencl_status(allocate(&dst_dev, static_cast<std::size_t>(dn) * sizeof(float)),
                   "project_gap malloc dst");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(src_dev, src_host, static_cast<std::size_t>(sn) * sizeof(float),
                              Transfer::Upload),
                   "project_gap upload");
  if (!st) {
    cleanup();
    return st;
  }
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((static_cast<std::size_t>(dn) + kThreads - 1) / kThreads);
  st = opencl_status(enqueue("project_gap_f64", std::size_t(blocks) * (kThreads), src_dev, dst_dev, static_cast<cl_ulong>(sn),
                                        static_cast<cl_ulong>(dn)), "project_gap launch");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(finish(), "project_gap sync");
  if (!st) {
    cleanup();
    return st;
  }
  st = opencl_status(copy(dst_host, dst_dev, static_cast<std::size_t>(dn) * sizeof(float),
                              Transfer::Download),
                   "project_gap download");
  cleanup();
  return st;
}

// --- Cameral (Freeze/Shadow/CamSync) ---

Status launch_cam_shadow(float* gy, const float* student, const float* teacher, std::int32_t n,
                         double coef) {
  if (!gy || !student || !teacher || n <= 0) return Status::Err(StatusCode::InvalidArgument, "cam_shadow args");
  DeviceBuffer d_gy = nullptr, d_st = nullptr, d_te = nullptr;
  size_t bytes = size_t(n) * sizeof(float);
  auto cleanup = [&] {
    if (d_gy) release(d_gy);
    if (d_st) release(d_st);
    if (d_te) release(d_te);
  };
  auto ok = opencl_status(allocate(&d_gy, bytes), "cam_shadow gy");
  if (!ok) return ok;
  ok = opencl_status(allocate(&d_st, bytes), "cam_shadow st");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(allocate(&d_te, bytes), "cam_shadow te");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(copy(d_gy, gy, bytes, Transfer::Upload), "cam_shadow up gy");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(copy(d_st, student, bytes, Transfer::Upload), "cam_shadow up st");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(copy(d_te, teacher, bytes, Transfer::Upload), "cam_shadow up te");
  if (!ok) { cleanup(); return ok; }
  constexpr int kT = 256;
  int blocks = int((size_t(n) + kT - 1) / kT);
  ok = opencl_status(enqueue("cam_shadow_f64", std::size_t(blocks) * (kT), d_gy, d_st, d_te, (cl_ulong)n, coef), "cam_shadow launch");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(finish(), "cam_shadow sync");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(copy(gy, d_gy, bytes, Transfer::Download), "cam_shadow down");
  cleanup();
  return ok;
}

Status launch_cam_gate_gap(const float* gy, std::int32_t n, float* out, std::int32_t out_n) {
  if (!gy || !out || n <= 0 || out_n <= 0)
    return Status::Err(StatusCode::InvalidArgument, "cam_gate_gap args");
  DeviceBuffer d_gy = nullptr, d_out = nullptr;
  auto cleanup = [&] {
    if (d_gy) release(d_gy);
    if (d_out) release(d_out);
  };
  auto ok = opencl_status(allocate(&d_gy, size_t(n) * sizeof(float)), "cam_gate gy");
  if (!ok) return ok;
  ok = opencl_status(allocate(&d_out, size_t(out_n) * sizeof(float)), "cam_gate out");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(copy(d_gy, gy, size_t(n) * sizeof(float), Transfer::Upload), "cam_gate up");
  if (!ok) { cleanup(); return ok; }
  constexpr int kT = 256;
  int blocks = int((size_t(out_n) + kT - 1) / kT);
  ok = opencl_status(enqueue("cam_gate_gap_f64", std::size_t(blocks) * (kT), d_gy, d_out, (cl_ulong)n, (cl_ulong)out_n), "cam_gate launch");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(finish(), "cam_gate sync");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(copy(out, d_out, size_t(out_n) * sizeof(float), Transfer::Download),
                   "cam_gate down");
  cleanup();
  return ok;
}

Status launch_cam_blend(const float* packed_host, const double* alphas_host, float* blended_host,
                        std::int32_t n, std::int32_t nb) {
  if (!packed_host || !alphas_host || !blended_host || n <= 0 || nb < 2)
    return Status::Err(StatusCode::InvalidArgument, "cam_blend args");
  DeviceBuffer pack = nullptr, out = nullptr;
  DeviceBuffer alphas = nullptr;
  size_t pbytes = size_t(n) * size_t(nb) * sizeof(float);
  size_t abytes = size_t(nb) * sizeof(double);
  auto cleanup = [&] {
    if (pack) release(pack);
    if (out) release(out);
    if (alphas) release(alphas);
  };
  auto ok = opencl_status(allocate(&pack, pbytes), "cam_blend pack");
  if (!ok) return ok;
  ok = opencl_status(allocate(&out, pbytes), "cam_blend out");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(allocate_real(&alphas, abytes), "cam_blend alpha");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(copy(pack, packed_host, pbytes, Transfer::Upload), "cam_blend up p");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(write_real(alphas, alphas_host, abytes), "cam_blend up a");
  if (!ok) { cleanup(); return ok; }
  constexpr int kT = 256;
  int blocks = int((size_t(n) + kT - 1) / kT);
  ok = opencl_status(enqueue("cam_blend_f64", std::size_t(blocks) * (kT), pack, alphas, out, (cl_ulong)n, (cl_ulong)nb), "cam_blend launch");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(finish(), "cam_blend sync");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(copy(blended_host, out, pbytes, Transfer::Download), "cam_blend down");
  cleanup();
  return ok;
}

Status launch_cam_bias_blend(const double* biases_host, const double* alphas_host,
                             double* blended_host, std::int32_t n, std::int32_t nb) {
  if (!biases_host || !alphas_host || !blended_host || n <= 0 || nb < 2)
    return Status::Err(StatusCode::InvalidArgument, "cam_bias_blend args");
  DeviceBuffer bias = nullptr, out = nullptr, alphas = nullptr;
  size_t bbytes = size_t(n) * size_t(nb) * sizeof(double);
  size_t abytes = size_t(nb) * sizeof(double);
  auto cleanup = [&] {
    if (bias) release(bias);
    if (out) release(out);
    if (alphas) release(alphas);
  };
  auto ok = opencl_status(allocate_real(&bias, bbytes), "cam_bias bias");
  if (!ok) return ok;
  ok = opencl_status(allocate_real(&out, bbytes), "cam_bias out");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(allocate_real(&alphas, abytes), "cam_bias alpha");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(write_real(bias, biases_host, bbytes), "cam_bias up b");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(write_real(alphas, alphas_host, abytes), "cam_bias up a");
  if (!ok) { cleanup(); return ok; }
  constexpr int kT = 256;
  int blocks = int((size_t(n) + kT - 1) / kT);
  ok = opencl_status(enqueue("cam_bias_blend_f64", std::size_t(blocks) * (kT), bias, alphas, out, (cl_ulong)n,
                                     (cl_ulong)nb), "cam_bias launch");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(finish(), "cam_bias sync");
  if (!ok) { cleanup(); return ok; }
  ok = opencl_status(read_real(blended_host, out, bbytes), "cam_bias down");
  cleanup();
  return ok;
}

} // namespace welvet::opencl
