#include "welvet/gdn.hpp"

#include "opencl/runtime.hpp"
#include "welvet/opencl/device.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace welvet::gdn {
namespace {

using opencl::DeviceBuffer;
using opencl::Transfer;
using opencl::opencl_status;

Status require_gpu_f32() {
  if (auto st = opencl::init_default_device(); !st) return st;
  const auto& cl = opencl::cl_api();
  cl_device_id device = nullptr;
  auto err = cl.clGetCommandQueueInfo(opencl::queue(), CL_QUEUE_DEVICE, sizeof(device), &device, nullptr);
  if (err != CL_SUCCESS) return opencl_status(err, "gdn: query queue device");
  cl_device_fp_config fp = 0;
  err = cl.clGetDeviceInfo(device, CL_DEVICE_SINGLE_FP_CONFIG, sizeof(fp), &fp, nullptr);
  if (err != CL_SUCCESS) return opencl_status(err, "gdn: query device float32 support");
  constexpr auto required = CL_FP_ROUND_TO_NEAREST | CL_FP_DENORM | CL_FP_INF_NAN;
  if ((fp & required) != required) {
    return Status::Err(StatusCode::Unsupported,
                       "gdn: GPU must support float32 round-to-nearest, subnormals, and Inf/NaN");
  }
  return Status::Ok();
}

struct GpuFloats {
  DeviceBuffer mem = nullptr;

  GpuFloats() = default;
  GpuFloats(const GpuFloats&) = delete;
  GpuFloats& operator=(const GpuFloats&) = delete;
  ~GpuFloats() { opencl::release(mem); }

  Status alloc(std::size_t n) {
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
      return Status::Err(StatusCode::InvalidArgument, "gdn: OpenCL buffer size overflow");
    }
    return opencl_status(opencl::allocate(&mem, n * sizeof(float)), "gdn: allocate OpenCL buffer");
  }
  Status upload(const float* src, std::size_t n) const {
    return opencl_status(opencl::copy(mem, src, n * sizeof(float), Transfer::Upload), "gdn: upload");
  }
  Status download(float* dst, std::size_t n) const {
    return opencl_status(opencl::copy(dst, mem, n * sizeof(float), Transfer::Download), "gdn: download");
  }
  Status zero(std::size_t n) const {
    return opencl_status(opencl::fill(mem, 0, n * sizeof(float)), "gdn: zero OpenCL buffer");
  }
};

struct Projection {
  int rows = 0, cols = 0;
  GpuFloats weight, result, grad;

  std::size_t count() const { return static_cast<std::size_t>(rows) * cols; }

  Status init(const std::vector<float>& w, int r, int c, bool training) {
    rows = r;
    cols = c;
    if (auto st = weight.alloc(count()); !st) return st;
    if (auto st = weight.upload(w.data(), count()); !st) return st;
    if (auto st = result.alloc(rows); !st) return st;
    if (!training) return Status::Ok();
    if (auto st = grad.alloc(count()); !st) return st;
    return grad.zero(count());
  }

  Status project(DeviceBuffer x) const {
    return opencl_status(opencl::enqueue("gdn_matvec_f32", rows, weight.mem, x, result.mem,
                                         static_cast<cl_int>(cols)), "gdn: launch projection");
  }

  Status accumulate(DeviceBuffer gy, DeviceBuffer x, DeviceBuffer gx) const {
    if (auto st = opencl_status(opencl::enqueue("gdn_matvec_t_f32", cols, weight.mem, gy, gx,
                                                static_cast<cl_int>(rows), static_cast<cl_int>(cols)),
                                "gdn: launch transpose projection"); !st) return st;
    return opencl_status(opencl::enqueue("gdn_outer_f32", count(), gy, x, grad.mem,
                                         static_cast<cl_int>(cols)), "gdn: launch outer gradient");
  }
};

// Projection weights/gradient accumulators and the forward state stay on-device.
// The host handles convolution, normalization, gates, and the recurrence adjoint;
// training downloads snapshots of the forward state for that adjoint.
struct GpuWorkspace {
  Projection qkv, z, b, a, out;
  GpuFloats x, gy, gx, state, state_after_decay, recur_in, recur_out;
  std::vector<float> recur_inputs, recur_outputs;
  std::size_t key_count = 0, val_count = 0, state_count = 0;

  Status init(const Layer& layer, bool training) {
    const Config& cfg = layer.cfg;
    const int h = cfg.hidden_size;
    const int cd = conv_dim(cfg);
    const int vd = value_dim(cfg);
    const int nh = cfg.num_value_heads;
    if (auto st = require_gpu_f32(); !st) return st;
    if (auto st = qkv.init(layer.in_qkv, cd, h, training); !st) return st;
    if (auto st = z.init(layer.in_z, vd, h, training); !st) return st;
    if (auto st = b.init(layer.in_b, nh, h, training); !st) return st;
    if (auto st = a.init(layer.in_a, nh, h, training); !st) return st;
    if (auto st = out.init(layer.out, h, vd, training); !st) return st;
    if (auto st = x.alloc(std::max(h, vd)); !st) return st;
    if (training) {
      if (auto st = gy.alloc(std::max(h, cd)); !st) return st;
      if (auto st = gx.alloc(std::max(h, vd)); !st) return st;
    }
    key_count = static_cast<std::size_t>(nh) * cfg.key_head_dim;
    val_count = vd;
    state_count = key_count * cfg.value_head_dim;
    if (auto st = state.alloc(state_count); !st) return st;
    if (training) {
      if (auto st = state_after_decay.alloc(state_count); !st) return st;
    }
    const std::size_t inputs = 2 * key_count + val_count + 2 * static_cast<std::size_t>(nh);
    const std::size_t outputs = training ? 3 * val_count : val_count;
    if (auto st = recur_in.alloc(inputs); !st) return st;
    if (auto st = recur_out.alloc(outputs); !st) return st;
    recur_inputs.resize(inputs);
    recur_outputs.resize(outputs);
    return Status::Ok();
  }

  Status project_input(const float* src, float* qkv_dst, float* z_dst, float* b_dst,
                       float* a_dst) const {
    if (auto st = x.upload(src, qkv.cols); !st) return st;
    if (auto st = qkv.project(x.mem); !st) return st;
    if (auto st = z.project(x.mem); !st) return st;
    if (auto st = b.project(x.mem); !st) return st;
    if (auto st = a.project(x.mem); !st) return st;
    if (auto st = opencl_status(opencl::finish(), "gdn: finish input projections"); !st) return st;
    if (auto st = qkv.result.download(qkv_dst, qkv.rows); !st) return st;
    if (auto st = z.result.download(z_dst, z.rows); !st) return st;
    if (auto st = b.result.download(b_dst, b.rows); !st) return st;
    return a.result.download(a_dst, a.rows);
  }

  Status project_output(const float* src, float* dst) const {
    if (auto st = x.upload(src, out.cols); !st) return st;
    if (auto st = out.project(x.mem); !st) return st;
    if (auto st = opencl_status(opencl::finish(), "gdn: finish output projection"); !st) return st;
    return out.result.download(dst, out.rows);
  }

  Status accumulate_projection(const Projection& p, const float* dy) const {
    if (auto st = gy.upload(dy, p.rows); !st) return st;
    return p.accumulate(gy.mem, x.mem, gx.mem);
  }

  Status read_dx(float* dst, std::size_t n) const {
    if (auto st = opencl_status(opencl::finish(), "gdn: finish projection gradients"); !st) return st;
    return gx.download(dst, n);
  }

  Status recur(const Config& cfg, const float* q, const float* k, const float* v, const float* beta,
               const float* gate, float* core, float* old = nullptr, float* decayed = nullptr,
               float* kv_mem = nullptr, float* delta = nullptr) {
    const int nh = cfg.num_value_heads;
    auto* p = std::copy_n(q, key_count, recur_inputs.data());
    p = std::copy_n(k, key_count, p);
    p = std::copy_n(v, val_count, p);
    p = std::copy_n(beta, nh, p);
    for (int i = 0; i < nh; ++i) {
      p[i] = static_cast<float>(std::exp(static_cast<double>(gate[i])));
    }
    const cl_int record = old != nullptr;
    if (record) {
      if (auto st = state.download(old, state_count); !st) return st;
    }
    if (auto st = recur_in.upload(recur_inputs.data(), recur_inputs.size()); !st) return st;
    if (auto st = opencl_status(
            opencl::enqueue("gdn_recurrence_f32", val_count, recur_in.mem, state.mem,
                            record ? state_after_decay.mem : state.mem, recur_out.mem,
                            static_cast<cl_int>(nh), static_cast<cl_int>(cfg.key_head_dim),
                            static_cast<cl_int>(cfg.value_head_dim), record),
            "gdn: launch forward recurrence"); !st) return st;
    if (auto st = opencl_status(opencl::finish(), "gdn: finish forward recurrence"); !st) return st;
    if (!record) return recur_out.download(core, val_count);
    if (auto st = state_after_decay.download(decayed, state_count); !st) return st;
    if (auto st = recur_out.download(recur_outputs.data(), recur_outputs.size()); !st) return st;
    p = recur_outputs.data();
    std::copy_n(p, val_count, core);
    std::copy_n(p + val_count, val_count, kv_mem);
    std::copy_n(p + 2 * val_count, val_count, delta);
    return Status::Ok();
  }
};

float silu(float x) {
  return x / (1.0f + static_cast<float>(std::exp(static_cast<double>(-x))));
}

float silu_deriv(float x) {
  const float s = 1.0f / (1.0f + static_cast<float>(std::exp(static_cast<double>(-x))));
  return s + x * s * (1.0f - s);
}

double softplus(double x) {
  if (x > 20.0) return x;
  return std::log1p(std::exp(x));
}

void l2norm_inplace(float* x, int n, double eps) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) {
    const double v = static_cast<double>(x[i]);
    s += v * v;
  }
  const float inv = static_cast<float>(1.0 / std::sqrt(s + eps));
  for (int i = 0; i < n; ++i) x[i] *= inv;
}

void rms_norm_gated(float* x, const float* z, const float* gamma, int n, float eps) {
  float mean = 0.0f;
  for (int i = 0; i < n; ++i) mean += x[i] * x[i];
  mean /= static_cast<float>(n);
  const float inv = 1.0f / static_cast<float>(std::sqrt(static_cast<double>(mean + eps)));
  for (int i = 0; i < n; ++i) {
    const float g = (gamma) ? gamma[i] : 1.0f;
    x[i] = x[i] * inv * g * silu(z[i]);
  }
}

// Match Go l2normBackward (float64 round-trip on sum).
void l2norm_backward(const float* x_raw, int n, float inv, const float* dy, float* dx) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) {
    const float y = x_raw[i] * inv;
    s += static_cast<double>(dy[i]) * static_cast<double>(y);
  }
  const float sf = static_cast<float>(s);
  for (int j = 0; j < n; ++j) {
    const float y = x_raw[j] * inv;
    dx[j] = inv * (dy[j] - y * sf);
  }
}

struct Scratch {
  std::vector<float> qkv, z, beta_raw, a_raw;
  std::vector<float> mixed, q_rep, k_rep;
  std::vector<float> beta, g, core;
  std::vector<float> conv_state;
};

void ensure_scratch(Scratch& s, const Config& c) {
  const int cd = conv_dim(c);
  const int vd = value_dim(c);
  const int nh = c.num_value_heads;
  const int hd_k = c.key_head_dim;
  const int hd_v = c.value_head_dim;
  const int k = c.conv_kernel < 1 ? 1 : c.conv_kernel;
  s.qkv.assign(static_cast<std::size_t>(cd), 0.0f);
  s.z.assign(static_cast<std::size_t>(vd), 0.0f);
  s.beta_raw.assign(static_cast<std::size_t>(nh), 0.0f);
  s.a_raw.assign(static_cast<std::size_t>(nh), 0.0f);
  s.mixed.assign(static_cast<std::size_t>(cd), 0.0f);
  s.q_rep.assign(static_cast<std::size_t>(nh * hd_k), 0.0f);
  s.k_rep.assign(static_cast<std::size_t>(nh * hd_k), 0.0f);
  s.beta.assign(static_cast<std::size_t>(nh), 0.0f);
  s.g.assign(static_cast<std::size_t>(nh), 0.0f);
  s.core.assign(static_cast<std::size_t>(nh * hd_v), 0.0f);
  s.conv_state.assign(static_cast<std::size_t>(cd * (k - 1)), 0.0f);
}

struct GdnStep {
  std::vector<float> x;                 // H
  std::vector<float> qkv;               // convDim
  std::vector<float> conv_hist;         // convDim*(k-1)
  std::vector<float> acc;               // convDim
  std::vector<float> mixed;             // convDim
  std::vector<float> q_inv, k_inv;      // nk
  std::vector<float> q_rep, k_rep;      // nh*hdK
  std::vector<float> beta_raw, a_raw;   // nh
  std::vector<float> beta, g;           // nh
  std::vector<float> state_old;         // nh*hdK*hdV
  std::vector<float> state_after_decay; // nh*hdK*hdV
  std::vector<float> kv_mem;            // valDim
  std::vector<float> delta;             // valDim
  std::vector<float> core_pre;          // valDim
  std::vector<float> z;                 // valDim
  std::vector<float> core_normed;       // valDim
};

struct GdnGrads {
  std::vector<float> d_conv_weight, d_a_log, d_dt_bias, d_norm_gamma;
};

GdnGrads new_grads(const Config& cfg) {
  const int cd = conv_dim(cfg);
  const int nh = cfg.num_value_heads;
  const int k = cfg.conv_kernel < 1 ? 1 : cfg.conv_kernel;
  GdnGrads g;
  g.d_conv_weight.assign(static_cast<std::size_t>(cd * k), 0.0f);
  g.d_a_log.assign(static_cast<std::size_t>(nh), 0.0f);
  g.d_dt_bias.assign(static_cast<std::size_t>(nh), 0.0f);
  g.d_norm_gamma.assign(static_cast<std::size_t>(cfg.value_head_dim), 0.0f);
  return g;
}

Status flatten_grads(const GpuWorkspace& gpu, const GdnGrads& g, float* out) {
  for (const Projection* p : {&gpu.qkv, &gpu.z, &gpu.b, &gpu.a, &gpu.out}) {
    if (auto st = p->grad.download(out, p->count()); !st) return st;
    out += p->count();
  }
  auto put = [&](const std::vector<float>& s) {
    out = std::copy(s.begin(), s.end(), out);
  };
  put(g.d_conv_weight);
  put(g.d_a_log);
  put(g.d_dt_bias);
  put(g.d_norm_gamma);
  return Status::Ok();
}

Status forward_decode(const Layer& layer, GpuWorkspace& gpu, Scratch& s, const float* x, float* y) {
  const Config& c = layer.cfg;
  const int key_d = key_dim(c);
  const int conv_d = conv_dim(c);
  const int k = c.conv_kernel < 1 ? 1 : c.conv_kernel;
  const int nh = c.num_value_heads;
  const int nk = c.num_key_heads;
  const int hd_k = c.key_head_dim;
  const int hd_v = c.value_head_dim;
  const int rep = nh / nk;

  if (auto st = gpu.project_input(x, s.qkv.data(), s.z.data(), s.beta_raw.data(), s.a_raw.data());
      !st) return st;

  for (int ch = 0; ch < conv_d; ++ch) {
    float acc = 0.0f;
    for (int t = 0; t < k - 1; ++t) {
      acc += layer.conv_weight[static_cast<std::size_t>(ch * k + t)] *
             s.conv_state[static_cast<std::size_t>(ch * (k - 1) + t)];
    }
    acc += layer.conv_weight[static_cast<std::size_t>(ch * k + (k - 1))] * s.qkv[static_cast<std::size_t>(ch)];
    s.mixed[static_cast<std::size_t>(ch)] = silu(acc);
  }
  for (int ch = 0; ch < conv_d; ++ch) {
    const int base = ch * (k - 1);
    if (k > 2) {
      std::memmove(s.conv_state.data() + base, s.conv_state.data() + base + 1,
                   static_cast<std::size_t>(k - 2) * sizeof(float));
    }
    if (k > 1) {
      s.conv_state[static_cast<std::size_t>(base + k - 2)] = s.qkv[static_cast<std::size_t>(ch)];
    }
  }

  float* q = s.mixed.data();
  float* key = s.mixed.data() + key_d;
  float* v = s.mixed.data() + key_d * 2;

  for (int hi = 0; hi < nk; ++hi) {
    l2norm_inplace(q + hi * hd_k, hd_k, 1e-6);
    l2norm_inplace(key + hi * hd_k, hd_k, 1e-6);
    for (int r = 0; r < rep; ++r) {
      const int dst = (hi * rep + r) * hd_k;
      std::memcpy(s.q_rep.data() + dst, q + hi * hd_k, static_cast<std::size_t>(hd_k) * sizeof(float));
      std::memcpy(s.k_rep.data() + dst, key + hi * hd_k, static_cast<std::size_t>(hd_k) * sizeof(float));
    }
  }
  const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd_k)));
  for (float& vq : s.q_rep) vq *= scale;

  for (int i = 0; i < nh; ++i) {
    s.beta[static_cast<std::size_t>(i)] =
        1.0f / (1.0f + static_cast<float>(std::exp(static_cast<double>(-s.beta_raw[static_cast<std::size_t>(i)]))));
    const double al = static_cast<double>(layer.a_log[static_cast<std::size_t>(i)]);
    const double dt = static_cast<double>(s.a_raw[static_cast<std::size_t>(i)] +
                                          layer.dt_bias[static_cast<std::size_t>(i)]);
    s.g[static_cast<std::size_t>(i)] = static_cast<float>(-std::exp(al) * softplus(dt));
  }

  if (auto st = gpu.recur(c, s.q_rep.data(), s.k_rep.data(), v, s.beta.data(), s.g.data(),
                          s.core.data()); !st) return st;

  const float* gamma = layer.norm_gamma.empty() ? nullptr : layer.norm_gamma.data();
  for (int h_idx = 0; h_idx < nh; ++h_idx) {
    float* o = s.core.data() + h_idx * hd_v;
    const float* zz = s.z.data() + h_idx * hd_v;
    rms_norm_gated(o, zz, gamma, hd_v, static_cast<float>(c.eps));
  }

  return gpu.project_output(s.core.data(), y);
}

// Mirrors ForwardDecode while recording tape for truncated-BPTT (Go forwardDecodeTape).
Status forward_decode_tape(const Layer& layer, GpuWorkspace& gpu, Scratch& s, const float* x,
                           GdnStep* step) {
  if (!step) return Status::Err(StatusCode::InvalidArgument, "gdn: nil step");
  const Config& c = layer.cfg;
  const int h = c.hidden_size;
  const int key_d = key_dim(c);
  const int val_d = value_dim(c);
  const int conv_d = conv_dim(c);
  const int k = c.conv_kernel < 1 ? 1 : c.conv_kernel;
  const int nh = c.num_value_heads;
  const int nk = c.num_key_heads;
  const int hd_k = c.key_head_dim;
  const int hd_v = c.value_head_dim;
  const int rep = nh / nk;

  GdnStep tp;
  tp.x.assign(x, x + h);
  tp.qkv.assign(static_cast<std::size_t>(conv_d), 0.0f);
  tp.z.assign(static_cast<std::size_t>(val_d), 0.0f);
  tp.beta_raw.assign(static_cast<std::size_t>(nh), 0.0f);
  tp.a_raw.assign(static_cast<std::size_t>(nh), 0.0f);

  if (auto st = gpu.project_input(x, tp.qkv.data(), tp.z.data(), tp.beta_raw.data(),
                                  tp.a_raw.data()); !st) return st;

  tp.conv_hist = s.conv_state;
  tp.acc.assign(static_cast<std::size_t>(conv_d), 0.0f);
  tp.mixed.assign(static_cast<std::size_t>(conv_d), 0.0f);
  for (int ch = 0; ch < conv_d; ++ch) {
    float a = 0.0f;
    for (int t = 0; t < k - 1; ++t) {
      a += layer.conv_weight[static_cast<std::size_t>(ch * k + t)] *
           s.conv_state[static_cast<std::size_t>(ch * (k - 1) + t)];
    }
    a += layer.conv_weight[static_cast<std::size_t>(ch * k + (k - 1))] * tp.qkv[static_cast<std::size_t>(ch)];
    tp.acc[static_cast<std::size_t>(ch)] = a;
    tp.mixed[static_cast<std::size_t>(ch)] = silu(a);
  }
  for (int ch = 0; ch < conv_d; ++ch) {
    const int base = ch * (k - 1);
    if (k > 2) {
      std::memmove(s.conv_state.data() + base, s.conv_state.data() + base + 1,
                   static_cast<std::size_t>(k - 2) * sizeof(float));
    }
    if (k > 1) {
      s.conv_state[static_cast<std::size_t>(base + k - 2)] = tp.qkv[static_cast<std::size_t>(ch)];
    }
  }

  const float* q = tp.mixed.data();
  const float* key = tp.mixed.data() + key_d;
  const float* v = tp.mixed.data() + key_d * 2;

  tp.q_rep.assign(static_cast<std::size_t>(nh * hd_k), 0.0f);
  tp.k_rep.assign(static_cast<std::size_t>(nh * hd_k), 0.0f);
  tp.q_inv.assign(static_cast<std::size_t>(nk), 0.0f);
  tp.k_inv.assign(static_cast<std::size_t>(nk), 0.0f);
  const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd_k)));
  for (int hi = 0; hi < nk; ++hi) {
    const float* qs = q + hi * hd_k;
    const float* ks = key + hi * hd_k;
    double sq = 0.0, sk = 0.0;
    for (int j = 0; j < hd_k; ++j) {
      const double vq = static_cast<double>(qs[j]);
      sq += vq * vq;
    }
    for (int j = 0; j < hd_k; ++j) {
      const double vk = static_cast<double>(ks[j]);
      sk += vk * vk;
    }
    const float invq = static_cast<float>(1.0 / std::sqrt(sq + 1e-6));
    const float invk = static_cast<float>(1.0 / std::sqrt(sk + 1e-6));
    tp.q_inv[static_cast<std::size_t>(hi)] = invq;
    tp.k_inv[static_cast<std::size_t>(hi)] = invk;
    for (int r = 0; r < rep; ++r) {
      const int dst = (hi * rep + r) * hd_k;
      for (int j = 0; j < hd_k; ++j) {
        tp.q_rep[static_cast<std::size_t>(dst + j)] = qs[j] * invq * scale;
        tp.k_rep[static_cast<std::size_t>(dst + j)] = ks[j] * invk;
      }
    }
  }

  tp.beta.assign(static_cast<std::size_t>(nh), 0.0f);
  tp.g.assign(static_cast<std::size_t>(nh), 0.0f);
  for (int i = 0; i < nh; ++i) {
    tp.beta[static_cast<std::size_t>(i)] =
        1.0f / (1.0f + static_cast<float>(std::exp(static_cast<double>(-tp.beta_raw[static_cast<std::size_t>(i)]))));
    const double al = static_cast<double>(layer.a_log[static_cast<std::size_t>(i)]);
    const double dt = static_cast<double>(tp.a_raw[static_cast<std::size_t>(i)] +
                                          layer.dt_bias[static_cast<std::size_t>(i)]);
    tp.g[static_cast<std::size_t>(i)] = static_cast<float>(-std::exp(al) * softplus(dt));
  }

  tp.state_old.resize(gpu.state_count);
  tp.state_after_decay.resize(gpu.state_count);
  tp.kv_mem.resize(val_d);
  tp.delta.resize(val_d);
  tp.core_pre.resize(val_d);
  if (auto st = gpu.recur(c, tp.q_rep.data(), tp.k_rep.data(), v, tp.beta.data(), tp.g.data(),
                          tp.core_pre.data(), tp.state_old.data(), tp.state_after_decay.data(),
                          tp.kv_mem.data(), tp.delta.data()); !st) return st;

  tp.core_normed = tp.core_pre;
  const float* gamma = layer.norm_gamma.empty() ? nullptr : layer.norm_gamma.data();
  for (int h_idx = 0; h_idx < nh; ++h_idx) {
    float* o = tp.core_normed.data() + h_idx * hd_v;
    const float* zz = tp.z.data() + h_idx * hd_v;
    rms_norm_gated(o, zz, gamma, hd_v, static_cast<float>(c.eps));
  }

  *step = std::move(tp);
  return Status::Ok();
}

Status backward_step(const Layer& layer, GpuWorkspace& gpu, const GdnStep& tp, const float* dy,
                     GdnGrads* g, float* dx) {
  if (!g || !dx) return Status::Err(StatusCode::InvalidArgument, "gdn: nil bwd buffers");
  const Config& c = layer.cfg;
  const int h = c.hidden_size;
  const int key_d = key_dim(c);
  const int val_d = value_dim(c);
  const int conv_d = conv_dim(c);
  const int nh = c.num_value_heads;
  const int nk = c.num_key_heads;
  const int rep = nh / nk;
  const int hd_k = c.key_head_dim;
  const int hd_v = c.value_head_dim;
  const int k = c.conv_kernel < 1 ? 1 : c.conv_kernel;

  std::vector<float> d_core_normed(static_cast<std::size_t>(val_d), 0.0f);
  if (auto st = gpu.x.upload(tp.core_normed.data(), val_d); !st) return st;
  if (auto st = gpu.gx.zero(val_d); !st) return st;
  if (auto st = gpu.accumulate_projection(gpu.out, dy); !st) return st;
  if (auto st = gpu.read_dx(d_core_normed.data(), val_d); !st) return st;

  std::vector<float> d_core_pre(static_cast<std::size_t>(val_d), 0.0f);
  std::vector<float> d_z(static_cast<std::size_t>(val_d), 0.0f);
  for (int h_idx = 0; h_idx < nh; ++h_idx) {
    const float* xr = tp.core_pre.data() + h_idx * hd_v;
    const float* zz = tp.z.data() + h_idx * hd_v;
    const float* dyh = d_core_normed.data() + h_idx * hd_v;
    const int n = hd_v;
    float mean = 0.0f;
    for (int i = 0; i < n; ++i) mean += xr[i] * xr[i];
    mean /= static_cast<float>(n);
    const float inv = 1.0f / static_cast<float>(std::sqrt(static_cast<double>(mean + static_cast<float>(c.eps))));
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
      const float gamma = (i < static_cast<int>(layer.norm_gamma.size())) ? layer.norm_gamma[static_cast<std::size_t>(i)] : 1.0f;
      const float sz = silu(zz[i]);
      const float ci = gamma * sz;
      s += static_cast<double>(dyh[i]) * static_cast<double>(ci) * static_cast<double>(xr[i]);
    }
    const float sf = static_cast<float>(s);
    for (int i = 0; i < n; ++i) {
      const float gamma = (i < static_cast<int>(layer.norm_gamma.size())) ? layer.norm_gamma[static_cast<std::size_t>(i)] : 1.0f;
      const float sz = silu(zz[i]);
      const float ci = gamma * sz;
      d_core_pre[static_cast<std::size_t>(h_idx * hd_v + i)] =
          inv * ci * dyh[i] - inv * inv * inv / static_cast<float>(n) * xr[i] * sf;
      d_z[static_cast<std::size_t>(h_idx * hd_v + i)] =
          dyh[i] * xr[i] * inv * gamma * silu_deriv(zz[i]);
      if (i < static_cast<int>(g->d_norm_gamma.size())) {
        g->d_norm_gamma[static_cast<std::size_t>(i)] += dyh[i] * xr[i] * inv * sz;
      }
    }
  }

  std::vector<float> d_mixed(static_cast<std::size_t>(conv_d), 0.0f);
  std::vector<float> d_beta_raw(static_cast<std::size_t>(nh), 0.0f);
  std::vector<float> d_a_raw(static_cast<std::size_t>(nh), 0.0f);
  std::vector<float> d_q_rep(static_cast<std::size_t>(nh * hd_k), 0.0f);
  std::vector<float> d_k_rep(static_cast<std::size_t>(nh * hd_k), 0.0f);

  for (int h_idx = 0; h_idx < nh; ++h_idx) {
    const float* dout_h = d_core_pre.data() + h_idx * hd_v;
    const float* st_after = tp.state_after_decay.data() + h_idx * hd_k * hd_v;
    const float* st_old = tp.state_old.data() + h_idx * hd_k * hd_v;
    const float* dl = tp.delta.data() + h_idx * hd_v;
    const float* qt = tp.q_rep.data() + h_idx * hd_k;
    const float* kt = tp.k_rep.data() + h_idx * hd_k;
    const float* v = tp.mixed.data() + key_d * 2 + h_idx * hd_v;

    std::vector<float> d_state_final(static_cast<std::size_t>(hd_k * hd_v), 0.0f);
    std::vector<float> dqt(static_cast<std::size_t>(hd_k), 0.0f);
    for (int j = 0; j < hd_k; ++j) {
      float sum = 0.0f;
      for (int d = 0; d < hd_v; ++d) {
        const float st_final = st_after[j * hd_v + d] + kt[j] * dl[d];
        d_state_final[static_cast<std::size_t>(j * hd_v + d)] = dout_h[d] * qt[j];
        sum += st_final * dout_h[d];
      }
      dqt[static_cast<std::size_t>(j)] = sum;
    }
    std::vector<float> dkt(static_cast<std::size_t>(hd_k), 0.0f);
    std::vector<float> ddelta(static_cast<std::size_t>(hd_v), 0.0f);
    std::vector<float> d_state_after(static_cast<std::size_t>(hd_k * hd_v), 0.0f);
    for (int j = 0; j < hd_k; ++j) {
      float dktj = 0.0f;
      for (int d = 0; d < hd_v; ++d) {
        const float dsf = d_state_final[static_cast<std::size_t>(j * hd_v + d)];
        d_state_after[static_cast<std::size_t>(j * hd_v + d)] += dsf;
        dktj += dl[d] * dsf;
        ddelta[static_cast<std::size_t>(d)] += kt[j] * dsf;
      }
      dkt[static_cast<std::size_t>(j)] += dktj;
    }
    const float bt = tp.beta[static_cast<std::size_t>(h_idx)];
    const float* kvm = tp.kv_mem.data() + h_idx * hd_v;
    float dbt = 0.0f;
    std::vector<float> d_kv_mem(static_cast<std::size_t>(hd_v), 0.0f);
    for (int d = 0; d < hd_v; ++d) {
      const float ddl = ddelta[static_cast<std::size_t>(d)];
      dbt += ddl * (v[d] - kvm[d]);
      d_kv_mem[static_cast<std::size_t>(d)] = -ddl * bt;
      d_mixed[static_cast<std::size_t>(key_d * 2 + h_idx * hd_v + d)] += ddl * bt;
    }
    for (int j = 0; j < hd_k; ++j) {
      float dktj = 0.0f;
      for (int d = 0; d < hd_v; ++d) {
        d_state_after[static_cast<std::size_t>(j * hd_v + d)] +=
            d_kv_mem[static_cast<std::size_t>(d)] * kt[j];
        dktj += d_kv_mem[static_cast<std::size_t>(d)] * st_after[j * hd_v + d];
      }
      dkt[static_cast<std::size_t>(j)] += dktj;
    }

    const float gt = static_cast<float>(std::exp(static_cast<double>(tp.g[static_cast<std::size_t>(h_idx)])));
    float dgt = 0.0f;
    for (int j = 0; j < hd_k; ++j) {
      for (int d = 0; d < hd_v; ++d) {
        dgt += d_state_after[static_cast<std::size_t>(j * hd_v + d)] * st_old[j * hd_v + d];
      }
    }
    const float d_gate = dgt * gt;
    const double al = static_cast<double>(layer.a_log[static_cast<std::size_t>(h_idx)]);
    const double dt_raw = static_cast<double>(tp.a_raw[static_cast<std::size_t>(h_idx)] +
                                              layer.dt_bias[static_cast<std::size_t>(h_idx)]);
    const float sig = static_cast<float>(1.0 / (1.0 + std::exp(-dt_raw)));
    const float d_dt_raw = d_gate * static_cast<float>(-std::exp(al)) * sig;
    d_a_raw[static_cast<std::size_t>(h_idx)] += d_dt_raw;
    g->d_dt_bias[static_cast<std::size_t>(h_idx)] += d_dt_raw;
    g->d_a_log[static_cast<std::size_t>(h_idx)] += d_gate * tp.g[static_cast<std::size_t>(h_idx)];

    d_beta_raw[static_cast<std::size_t>(h_idx)] += dbt * bt * (1.0f - bt);

    for (int j = 0; j < hd_k; ++j) {
      d_q_rep[static_cast<std::size_t>(h_idx * hd_k + j)] = dqt[static_cast<std::size_t>(j)];
      d_k_rep[static_cast<std::size_t>(h_idx * hd_k + j)] = dkt[static_cast<std::size_t>(j)];
    }
  }

  const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(hd_k)));
  std::vector<float> dq(static_cast<std::size_t>(key_d), 0.0f);
  std::vector<float> dk(static_cast<std::size_t>(key_d), 0.0f);
  for (int hi = 0; hi < nk; ++hi) {
    std::vector<float> dq_norm(static_cast<std::size_t>(hd_k), 0.0f);
    std::vector<float> dk_norm(static_cast<std::size_t>(hd_k), 0.0f);
    for (int r = 0; r < rep; ++r) {
      const int h_idx = hi * rep + r;
      for (int j = 0; j < hd_k; ++j) {
        dq_norm[static_cast<std::size_t>(j)] +=
            d_q_rep[static_cast<std::size_t>(h_idx * hd_k + j)] * scale;
        dk_norm[static_cast<std::size_t>(j)] += d_k_rep[static_cast<std::size_t>(h_idx * hd_k + j)];
      }
    }
    const float* q_raw = tp.mixed.data() + hi * hd_k;
    const float* k_raw = tp.mixed.data() + key_d + hi * hd_k;
    std::vector<float> dq_raw(static_cast<std::size_t>(hd_k), 0.0f);
    std::vector<float> dk_raw(static_cast<std::size_t>(hd_k), 0.0f);
    l2norm_backward(q_raw, hd_k, tp.q_inv[static_cast<std::size_t>(hi)], dq_norm.data(),
                    dq_raw.data());
    l2norm_backward(k_raw, hd_k, tp.k_inv[static_cast<std::size_t>(hi)], dk_norm.data(),
                    dk_raw.data());
    std::memcpy(dq.data() + hi * hd_k, dq_raw.data(), static_cast<std::size_t>(hd_k) * sizeof(float));
    std::memcpy(dk.data() + hi * hd_k, dk_raw.data(), static_cast<std::size_t>(hd_k) * sizeof(float));
  }
  std::memcpy(d_mixed.data(), dq.data(), static_cast<std::size_t>(key_d) * sizeof(float));
  for (int i = 0; i < key_d; ++i) {
    d_mixed[static_cast<std::size_t>(key_d + i)] += dk[static_cast<std::size_t>(i)];
  }

  std::vector<float> d_qkv(static_cast<std::size_t>(conv_d), 0.0f);
  for (int ch = 0; ch < conv_d; ++ch) {
    const float d_acc = d_mixed[static_cast<std::size_t>(ch)] * silu_deriv(tp.acc[static_cast<std::size_t>(ch)]);
    for (int t = 0; t < k - 1; ++t) {
      g->d_conv_weight[static_cast<std::size_t>(ch * k + t)] +=
          d_acc * tp.conv_hist[static_cast<std::size_t>(ch * (k - 1) + t)];
    }
    g->d_conv_weight[static_cast<std::size_t>(ch * k + (k - 1))] +=
        d_acc * tp.qkv[static_cast<std::size_t>(ch)];
    d_qkv[static_cast<std::size_t>(ch)] +=
        d_acc * layer.conv_weight[static_cast<std::size_t>(ch * k + (k - 1))];
  }

  if (auto st = gpu.x.upload(tp.x.data(), h); !st) return st;
  if (auto st = gpu.gx.zero(h); !st) return st;
  if (auto st = gpu.accumulate_projection(gpu.qkv, d_qkv.data()); !st) return st;
  if (auto st = gpu.accumulate_projection(gpu.z, d_z.data()); !st) return st;
  if (auto st = gpu.accumulate_projection(gpu.b, d_beta_raw.data()); !st) return st;
  if (auto st = gpu.accumulate_projection(gpu.a, d_a_raw.data()); !st) return st;
  return gpu.read_dx(dx, h);
}

constexpr std::int64_t max_elements = std::min<std::uint64_t>(
    std::numeric_limits<int>::max(), std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float));

Status tensor_layout(const TensorF32& input, int h, int& b, int& t, int& count) {
  if (input.shape.size() != 3 || input.shape[2] != h) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: need [B,T,H]");
  }
  const auto batch = input.shape[0];
  const auto seq = input.shape[1];
  if (batch <= 0 || seq <= 0 || batch > max_elements / h / seq) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: bad batch/seq size");
  }
  b = static_cast<int>(batch);
  t = static_cast<int>(seq);
  count = b * t * h;
  if (input.data.size() < static_cast<std::size_t>(count)) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: data short");
  }
  return Status::Ok();
}

using WeightSlice = std::pair<std::vector<float>*, std::size_t>;

std::array<WeightSlice, 9> weight_slices(Layer& layer, const Config& cfg) {
  const auto cd = static_cast<std::size_t>(conv_dim(cfg));
  const auto vd = static_cast<std::size_t>(value_dim(cfg));
  const auto nh = static_cast<std::size_t>(cfg.num_value_heads);
  const int h = cfg.hidden_size;
  return {{{&layer.in_qkv, cd * h}, {&layer.in_z, vd * h},
           {&layer.in_b, nh * h}, {&layer.in_a, nh * h}, {&layer.out, h * vd},
           {&layer.conv_weight, cd * cfg.conv_kernel}, {&layer.a_log, nh},
           {&layer.dt_bias, nh}, {&layer.norm_gamma, cfg.value_head_dim}}};
}

Status check_weights(Layer& layer, const Config& cfg, bool allow_missing_gamma) {
  for (const auto& [w, count] : weight_slices(layer, cfg)) {
    if (w->size() < count && !(allow_missing_gamma && w == &layer.norm_gamma && w->empty())) {
      return Status::Err(StatusCode::InvalidArgument, "gdn: layer weight buffer too short");
    }
  }
  return Status::Ok();
}

} // namespace

int key_dim(const Config& cfg) { return cfg.num_key_heads * cfg.key_head_dim; }
int value_dim(const Config& cfg) { return cfg.num_value_heads * cfg.value_head_dim; }
int conv_dim(const Config& cfg) { return key_dim(cfg) * 2 + value_dim(cfg); }

int weight_count(const Config& cfg) {
  Config c = cfg;
  if (c.conv_kernel < 1) c.conv_kernel = 4;
  const int cd = conv_dim(c);
  const int vd = value_dim(c);
  const int h = c.hidden_size;
  const int nh = c.num_value_heads;
  return cd * h + vd * h + nh * h + nh * h + h * vd + cd * c.conv_kernel + nh + nh + c.value_head_dim;
}

Status validate(Config* cfg) {
  if (!cfg) return Status::Err(StatusCode::InvalidArgument, "gdn: nil config");
  if (cfg->hidden_size <= 0 || cfg->num_key_heads <= 0 || cfg->num_value_heads <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: need positive HiddenSize/heads");
  }
  if (cfg->key_head_dim <= 0 || cfg->value_head_dim <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: need positive head dims");
  }
  if (cfg->num_value_heads % cfg->num_key_heads != 0) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: NumValueHeads must divide by NumKeyHeads");
  }
  if (cfg->conv_kernel < 1) cfg->conv_kernel = 4;
  const auto nh = static_cast<std::int64_t>(cfg->num_value_heads);
  const auto kd = static_cast<std::int64_t>(cfg->num_key_heads) * cfg->key_head_dim;
  const auto vd = nh * cfg->value_head_dim;
  const auto q_rep = nh * cfg->key_head_dim;
  if (kd > max_elements || vd > max_elements || q_rep > max_elements / cfg->value_head_dim) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: head dimensions are too large");
  }
  const auto cd = 2 * kd + vd;
  const auto projection_rows = cd + 2 * vd + 2 * nh;
  if (projection_rows > max_elements / cfg->hidden_size ||
      cd > max_elements / cfg->conv_kernel ||
      projection_rows * cfg->hidden_size + cd * cfg->conv_kernel + 2 * nh + cfg->value_head_dim >
          max_elements ||
      2 * q_rep + vd + 2 * nh > max_elements || 3 * vd > max_elements) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: weight or scratch dimensions are too large");
  }
  if (cfg->eps <= 0) cfg->eps = 1e-6;
  return Status::Ok();
}

Status new_configured(const Config& cfg_in, const float* packed_or_null, Layer* out) {
  if (!out) return Status::Err(StatusCode::InvalidArgument, "gdn: nil out");
  Config cfg = cfg_in;
  if (auto st = validate(&cfg); !st) return st;

  const int h = cfg.hidden_size;
  const int cd = conv_dim(cfg);
  const int vd = value_dim(cfg);
  const int nh = cfg.num_value_heads;
  const int k = cfg.conv_kernel;
  const int hd_v = cfg.value_head_dim;

  const int n_qkv = cd * h;
  const int n_z = vd * h;
  const int n_b = nh * h;
  const int n_a = nh * h;
  const int n_out = h * vd;
  const int n_conv = cd * k;

  Layer layer;
  layer.cfg = cfg;
  layer.in_qkv.assign(static_cast<std::size_t>(n_qkv), 0.0f);
  layer.in_z.assign(static_cast<std::size_t>(n_z), 0.0f);
  layer.in_b.assign(static_cast<std::size_t>(n_b), 0.0f);
  layer.in_a.assign(static_cast<std::size_t>(n_a), 0.0f);
  layer.out.assign(static_cast<std::size_t>(n_out), 0.0f);
  layer.conv_weight.assign(static_cast<std::size_t>(n_conv), 0.0f);
  layer.a_log.assign(static_cast<std::size_t>(nh), -1.0f);
  layer.dt_bias.assign(static_cast<std::size_t>(nh), 0.0f);
  layer.norm_gamma.assign(static_cast<std::size_t>(hd_v), 1.0f);

  if (packed_or_null) {
    const float* p = packed_or_null;
    std::memcpy(layer.in_qkv.data(), p, static_cast<std::size_t>(n_qkv) * sizeof(float));
    p += n_qkv;
    std::memcpy(layer.in_z.data(), p, static_cast<std::size_t>(n_z) * sizeof(float));
    p += n_z;
    std::memcpy(layer.in_b.data(), p, static_cast<std::size_t>(n_b) * sizeof(float));
    p += n_b;
    std::memcpy(layer.in_a.data(), p, static_cast<std::size_t>(n_a) * sizeof(float));
    p += n_a;
    std::memcpy(layer.out.data(), p, static_cast<std::size_t>(n_out) * sizeof(float));
    p += n_out;
    std::memcpy(layer.conv_weight.data(), p, static_cast<std::size_t>(n_conv) * sizeof(float));
    p += n_conv;
    std::memcpy(layer.a_log.data(), p, static_cast<std::size_t>(nh) * sizeof(float));
    p += nh;
    std::memcpy(layer.dt_bias.data(), p, static_cast<std::size_t>(nh) * sizeof(float));
    p += nh;
    std::memcpy(layer.norm_gamma.data(), p, static_cast<std::size_t>(hd_v) * sizeof(float));
  }

  *out = std::move(layer);
  return Status::Ok();
}

Status forward(Layer& layer, const TensorF32& input, TensorF32* pre, TensorF32* post) {
  if (!pre || !post) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: nil pre/post");
  }
  Config cfg = layer.cfg;
  if (auto st = validate(&cfg); !st) return st;
  if (auto st = check_weights(layer, cfg, true); !st) return st;
  const int h = cfg.hidden_size;
  int batch, t, want;
  if (auto st = tensor_layout(input, h, batch, t, want); !st) return st;
  layer.cfg = cfg;
  GpuWorkspace gpu;
  if (auto st = gpu.init(layer, false); !st) return st;

  TensorF32 out;
  out.shape = {batch, t, h};
  out.data.assign(static_cast<std::size_t>(want), 0.0f);

  Scratch scratch;
  for (int bi = 0; bi < batch; ++bi) {
    ensure_scratch(scratch, cfg); // Reset state per batch
    if (auto st = gpu.state.zero(gpu.state_count); !st) return st;
    for (int ti = 0; ti < t; ++ti) {
      const int base = (bi * t + ti) * h;
      if (auto st = forward_decode(layer, gpu, scratch, input.data.data() + base, out.data.data() + base);
          !st) {
        return st;
      }
    }
  }

  *pre = out;
  *post = out;
  return Status::Ok();
}


int grad_w_size(const Layer& layer) { return weight_count(layer.cfg); }

Status backward_f32(Layer& layer, const TensorF32& grad_out, const TensorF32& input,
                    const TensorF32& /*pre*/, TensorF32* grad_in, TensorF32* grad_w) {
  if (!grad_in || !grad_w) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: Backward nil");
  }
  Config cfg = layer.cfg;
  if (auto st = validate(&cfg); !st) return st;
  if (auto st = check_weights(layer, cfg, true); !st) return st;
  const int h = cfg.hidden_size;
  int b, t, want;
  if (auto st = tensor_layout(input, h, b, t, want); !st) return st;
  if (grad_out.shape != input.shape) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: gradOut shape != input");
  }
  if (grad_out.data.size() < static_cast<std::size_t>(want)) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: gradOut data short");
  }
  layer.cfg = cfg;

  GpuWorkspace gpu;
  if (auto st = gpu.init(layer, true); !st) return st;
  GdnGrads grads = new_grads(cfg);
  TensorF32 dx, dw;
  dx.shape = input.shape;
  dx.data.resize(want);

  Scratch scratch;
  std::vector<GdnStep> steps;
  steps.resize(static_cast<std::size_t>(t));

  for (int bi = 0; bi < b; ++bi) {
    ensure_scratch(scratch, cfg);
    if (auto st = gpu.state.zero(gpu.state_count); !st) return st;
    for (int ti = 0; ti < t; ++ti) {
      const int base = (bi * t + ti) * h;
      if (auto st = forward_decode_tape(layer, gpu, scratch, input.data.data() + base,
                                        &steps[static_cast<std::size_t>(ti)]);
          !st) {
        return st;
      }
    }
    for (int ti = t - 1; ti >= 0; --ti) {
      const int base = (bi * t + ti) * h;
      if (auto st = backward_step(layer, gpu, steps[static_cast<std::size_t>(ti)],
                                  grad_out.data.data() + base, &grads, dx.data.data() + base);
          !st) {
        return st;
      }
    }
  }

  const int need = grad_w_size(layer);
  dw.shape = {need};
  dw.data.resize(need);
  if (auto st = flatten_grads(gpu, grads, dw.data.data()); !st) return st;
  *grad_in = std::move(dx);
  *grad_w = std::move(dw);
  return Status::Ok();
}

Status apply_grad_sgd(Layer* layer, const TensorF32& dW, double lr) {
  if (!layer) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: ApplyGradSGD nil");
  }
  if (lr == 0.0 || dW.data.empty()) return Status::Ok();
  auto cfg = layer->cfg;
  if (auto st = validate(&cfg); !st) return st;
  if (auto st = check_weights(*layer, cfg, false); !st) return st;
  const auto need = static_cast<std::size_t>(weight_count(cfg));
  if (dW.data.size() < need) {
    return Status::Err(StatusCode::InvalidArgument, "gdn: dW short");
  }
  if (auto st = require_gpu_f32(); !st) return st;
  const auto slices = weight_slices(*layer, cfg);
  std::vector<float> packed(need);
  auto* p = packed.data();
  for (const auto& [w, n] : slices) p = std::copy_n(w->data(), n, p);

  GpuFloats w_dev, dw_dev;
  if (auto st = w_dev.alloc(need); !st) return st;
  if (auto st = dw_dev.alloc(need); !st) return st;
  if (auto st = w_dev.upload(packed.data(), need); !st) return st;
  if (auto st = dw_dev.upload(dW.data.data(), need); !st) return st;
  if (auto st = opencl_status(opencl::enqueue("gdn_sgd_f32", need, w_dev.mem, dw_dev.mem,
                                              static_cast<cl_float>(lr)),
                              "gdn: launch SGD"); !st) return st;
  if (auto st = opencl_status(opencl::finish(), "gdn: finish SGD"); !st) return st;
  if (auto st = w_dev.download(packed.data(), need); !st) return st;
  p = packed.data();
  for (const auto& [w, n] : slices) {
    std::copy_n(p, n, w->data());
    p += n;
  }
  return Status::Ok();
}

Status export_packed_f32(const Layer& layer, float* dst) {
  if (!dst) return Status::Err(StatusCode::InvalidArgument, "gdn: nil export dst");
  const Config& c = layer.cfg;
  const int cd = conv_dim(c);
  const int vd = value_dim(c);
  const int nh = c.num_value_heads;
  const int h = c.hidden_size;
  const int k = c.conv_kernel < 1 ? 1 : c.conv_kernel;
  int off = 0;
  auto put = [&](const std::vector<float>& w) {
    if (!w.empty()) {
      std::memcpy(dst + off, w.data(), w.size() * sizeof(float));
      off += static_cast<int>(w.size());
    }
  };
  put(layer.in_qkv);
  put(layer.in_z);
  put(layer.in_b);
  put(layer.in_a);
  put(layer.out);
  put(layer.conv_weight);
  put(layer.a_log);
  put(layer.dt_bias);
  put(layer.norm_gamma);
  (void)cd;
  (void)vd;
  (void)nh;
  (void)h;
  (void)k;
  return Status::Ok();
}

} // namespace welvet::gdn
