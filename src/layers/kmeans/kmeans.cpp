#include "welvet/kmeans.hpp"

#include "opencl/runtime.hpp"
#include "welvet/opencl/device.hpp"

#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace welvet::kmeans {
namespace {

using opencl::enqueue;
using opencl::opencl_status;
using opencl::Transfer;

struct LayInfo {
  int batch = 0;
  int d = 0;
  int k = 0;

  std::size_t input_n() const { return static_cast<std::size_t>(batch) * d; }
  std::size_t centers_n() const { return static_cast<std::size_t>(k) * d; }
  std::size_t assignments_n() const { return static_cast<std::size_t>(batch) * k; }
};

struct DeviceMem {
  opencl::DeviceBuffer mem = nullptr;

  DeviceMem() = default;
  DeviceMem(const DeviceMem&) = delete;
  DeviceMem& operator=(const DeviceMem&) = delete;
  ~DeviceMem() { opencl::release(mem); }

  Status alloc_f32(std::size_t n, const char* action) {
    return opencl_status(opencl::allocate(&mem, n * sizeof(float)), action);
  }
  Status alloc_real(std::size_t n, const char* action) {
    return opencl_status(opencl::allocate_real(&mem, n * sizeof(double)), action);
  }
  Status upload(const float* data, std::size_t n, const char* action) const {
    return opencl_status(opencl::copy(mem, data, n * sizeof(float), Transfer::Upload), action);
  }
  Status download(float* data, std::size_t n, const char* action) const {
    return opencl_status(opencl::copy(data, mem, n * sizeof(float), Transfer::Download), action);
  }
};

Status parse_in(const Config& cfg, const TensorF32& input, LayInfo* lay) {
  if (input.data.empty()) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: empty input");
  }
  if (input.shape.empty() || input.shape.back() != cfg.feature_dim) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: last dim want FeatureDim");
  }
  int batch = 1;
  for (std::size_t i = 0; i + 1 < input.shape.size(); ++i) {
    const auto dim = input.shape[i];
    if (dim <= 0 || dim > std::numeric_limits<int>::max() / batch) {
      return Status::Err(StatusCode::InvalidArgument, "kmeans: invalid batch");
    }
    batch *= static_cast<int>(dim);
  }

  const int d = cfg.feature_dim;
  const int k = cfg.num_clusters;
  constexpr auto max_n = std::numeric_limits<std::size_t>::max() / sizeof(double);
  if (static_cast<std::size_t>(batch) > max_n / std::max(d, k) ||
      static_cast<std::size_t>(k) > max_n / d) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: tensor size overflow");
  }
  const LayInfo info{batch, d, k};
  if (input.numel() < info.input_n()) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: data short");
  }
  *lay = info;
  return Status::Ok();
}

double temp_of(const Config& cfg) { return cfg.temperature == 0.0 ? 1.0 : cfg.temperature; }

Status enqueue_assignments(const Layer& layer, const TensorF32& input, const LayInfo& lay,
                           double temp, DeviceMem& x, DeviceMem& centers, DeviceMem& assignments) {
  const auto& weights = layer.centers.weights;
  if (weights.rows != lay.k || weights.cols != lay.d) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: weights shape mismatch");
  }
  if (auto st = opencl::init_default_device(); !st) return st;

  // The wire materializes native center storage as Float32 before computing distances.
  std::vector<float> w(lay.centers_n());
  if (auto st = weights.export_f32(w.data()); !st) {
    return Status::Err(st.code, std::string("kmeans weights: ") + st.message);
  }

  if (auto st = x.alloc_f32(lay.input_n(), "kmeans allocate input"); !st) return st;
  if (auto st = centers.alloc_f32(w.size(), "kmeans allocate centers"); !st) return st;
  if (auto st = assignments.alloc_real(lay.assignments_n(), "kmeans allocate assignments"); !st)
    return st;
  if (auto st = x.upload(input.data.data(), lay.input_n(), "kmeans upload input"); !st) return st;
  if (auto st = centers.upload(w.data(), w.size(), "kmeans upload centers"); !st) return st;

  if (auto st = opencl_status(enqueue("kmeans_logits", lay.assignments_n(), x.mem, centers.mem,
                                     assignments.mem, lay.d, lay.k, temp),
                              "kmeans logits"); !st) return st;
  return opencl_status(enqueue("kmeans_softmax", lay.batch, assignments.mem, lay.k),
                       "kmeans softmax");
}

} // namespace

int out_dim(const Config& cfg) {
  return cfg.output_mode == OutputMode::Features ? cfg.feature_dim : cfg.num_clusters;
}

Status validate(Config* cfg) {
  if (!cfg) return Status::Err(StatusCode::InvalidArgument, "kmeans: nil config");
  if (cfg->num_clusters <= 0 || cfg->feature_dim <= 0) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: need positive NumClusters/FeatureDim");
  }
  // WeightStore and grad_w_size use an int element count.
  if (cfg->num_clusters > std::numeric_limits<int>::max() / cfg->feature_dim) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: weights size overflow");
  }
  if (cfg->temperature < 0.0) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: Temperature < 0");
  }
  if (cfg->output_mode != OutputMode::Probabilities && cfg->output_mode != OutputMode::Features) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: unknown OutputMode");
  }
  return Status::Ok();
}

Status new_configured(const Config& cfg_in, DType dt, const float* init_or_null, Layer* out) {
  if (!out) return Status::Err(StatusCode::InvalidArgument, "kmeans: nil out");
  Config cfg = cfg_in;
  if (auto st = validate(&cfg); !st) return st;

  Layer layer;
  layer.cfg = cfg;
  if (auto st = dense::new_layer(cfg.feature_dim, cfg.num_clusters, Activation::Linear, dt,
                                 init_or_null, &layer.centers);
      !st) {
    return Status::Err(st.code, std::string("kmeans centers: ") + st.message);
  }
  *out = std::move(layer);
  return Status::Ok();
}

Status forward(const Layer& layer, const TensorF32& input, TensorF32* pre, TensorF32* post) {
  if (!pre || !post) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: nil pre/post");
  }
  Config cfg = layer.cfg;
  if (auto st = validate(&cfg); !st) return st;

  LayInfo lay;
  if (auto st = parse_in(cfg, input, &lay); !st) return st;

  const int features = cfg.output_mode == OutputMode::Features;
  const int od = out_dim(cfg);
  const std::size_t out_n = static_cast<std::size_t>(lay.batch) * od;
  DeviceMem x, centers, assignments, pre_dev, post_dev;
  if (auto st = enqueue_assignments(layer, input, lay, temp_of(cfg), x, centers, assignments); !st)
    return st;
  if (auto st = pre_dev.alloc_f32(out_n, "kmeans allocate pre"); !st) return st;
  if (auto st = post_dev.alloc_f32(out_n, "kmeans allocate post"); !st) return st;
  if (auto st = opencl_status(enqueue("kmeans_output", out_n, assignments.mem, centers.mem,
                                     pre_dev.mem, post_dev.mem, lay.d, lay.k, features,
                                     static_cast<int>(cfg.activation)), "kmeans output"); !st)
    return st;

  TensorF32 pre_result{input.shape, std::vector<float>(out_n)};
  pre_result.shape.back() = od;
  TensorF32 post_result{pre_result.shape, std::vector<float>(out_n)};
  if (auto st = pre_dev.download(pre_result.data.data(), out_n, "kmeans download pre"); !st)
    return st;
  if (auto st = post_dev.download(post_result.data.data(), out_n, "kmeans download post"); !st)
    return st;
  *pre = std::move(pre_result);
  *post = std::move(post_result);
  return Status::Ok();
}

int grad_w_size(const Layer& layer) {
  return layer.cfg.num_clusters * layer.cfg.feature_dim;
}

Status backward_f32(Layer& layer, const TensorF32& grad_out, const TensorF32& input,
                    const TensorF32& pre, TensorF32* grad_in, TensorF32* grad_w) {
  if (!grad_in || !grad_w) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: nil grad out");
  }
  Config cfg = layer.cfg;
  if (auto st = validate(&cfg); !st) return st;

  LayInfo lay;
  if (auto st = parse_in(cfg, input, &lay); !st) return st;
  const int features = cfg.output_mode == OutputMode::Features;
  const std::size_t out_n = static_cast<std::size_t>(lay.batch) * out_dim(cfg);
  if (grad_out.numel() < out_n || pre.numel() < out_n) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: gradOut/pre data short");
  }

  const double temp = temp_of(cfg);
  DeviceMem x, centers, assignments, pre_dev, grad_out_dev, gy, gy_a, grad_in_dev, grad_w_dev;
  if (auto st = enqueue_assignments(layer, input, lay, temp, x, centers, assignments); !st)
    return st;
  if (auto st = pre_dev.alloc_f32(out_n, "kmeans allocate pre"); !st) return st;
  if (auto st = grad_out_dev.alloc_f32(out_n, "kmeans allocate gradOut"); !st) return st;
  if (auto st = gy.alloc_real(out_n, "kmeans allocate output gradient"); !st) return st;
  if (auto st = grad_in_dev.alloc_f32(lay.input_n(), "kmeans allocate gradIn"); !st) return st;
  if (auto st = grad_w_dev.alloc_f32(lay.centers_n(), "kmeans allocate gradW"); !st) return st;
  if (auto st = pre_dev.upload(pre.data.data(), out_n, "kmeans upload pre"); !st) return st;
  if (auto st = grad_out_dev.upload(grad_out.data.data(), out_n, "kmeans upload gradOut"); !st)
    return st;
  if (auto st = opencl_status(enqueue("kmeans_output_gradient", out_n, grad_out_dev.mem,
                                     pre_dev.mem, gy.mem, static_cast<int>(cfg.activation)),
                              "kmeans output gradient"); !st) return st;

  // Probability mode can reuse gy for the logits; feature mode still needs gy for dW.
  auto grad_logits = gy.mem;
  if (features) {
    if (auto st = gy_a.alloc_real(lay.assignments_n(), "kmeans allocate assignment gradient"); !st)
      return st;
    if (auto st = opencl_status(enqueue("kmeans_feature_gradient", lay.assignments_n(), gy.mem,
                                       centers.mem, gy_a.mem, lay.d, lay.k),
                                "kmeans feature gradient"); !st) return st;
    grad_logits = gy_a.mem;
  }
  if (auto st = opencl_status(enqueue("kmeans_softmax_backward", lay.batch, assignments.mem,
                                     grad_logits, lay.k), "kmeans softmax backward"); !st)
    return st;
  if (auto st = opencl_status(enqueue("kmeans_input_gradient", lay.input_n(), x.mem, centers.mem,
                                     grad_logits, grad_in_dev.mem, lay.d, lay.k, temp),
                              "kmeans input gradient"); !st) return st;
  if (auto st = opencl_status(enqueue("kmeans_center_gradient", lay.centers_n(), x.mem, centers.mem,
                                     assignments.mem, gy.mem, grad_logits, grad_w_dev.mem,
                                     lay.batch, lay.d, lay.k, features, temp),
                              "kmeans center gradient"); !st) return st;

  TensorF32 in_result{input.shape, std::vector<float>(lay.input_n())};
  TensorF32 w_result{{lay.k, lay.d}, std::vector<float>(lay.centers_n())};
  if (auto st = grad_in_dev.download(in_result.data.data(), lay.input_n(), "kmeans download gradIn");
      !st) return st;
  if (auto st = grad_w_dev.download(w_result.data.data(), lay.centers_n(), "kmeans download gradW");
      !st) return st;
  *grad_in = std::move(in_result);
  *grad_w = std::move(w_result);
  return Status::Ok();
}

Status apply_grad_sgd(Layer* layer, const TensorF32& dW, double lr) {
  if (!layer) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: ApplyGradSGD nil");
  }
  return dense::apply_grad_sgd(&layer->centers, dW, lr);
}

Status export_packed_f32(const Layer& layer, float* dst) {
  if (!dst) {
    return Status::Err(StatusCode::InvalidArgument, "kmeans: nil dst");
  }
  return layer.centers.weights.export_f32(dst);
}

} // namespace welvet::kmeans
