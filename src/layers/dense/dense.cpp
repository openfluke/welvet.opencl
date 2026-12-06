#include "welvet/dense.hpp"

#include <limits>
#include <string>
#include <vector>

namespace welvet::dense {

bool dtype_supported_opencl_forward(DType dt) { return dtype_implemented_forward(dt); }

Status new_layer(int in_h, int out_h, Activation act, DType dt, const float* init_or_null,
                 Layer* layer) {
  if (!layer) return Status::Err(StatusCode::InvalidArgument, "null Layer");
  if (in_h <= 0 || out_h <= 0) return Status::Err(StatusCode::InvalidArgument, "bad dims");
  if (!dtype_supported_opencl_forward(dt)) {
    return Status::Err(StatusCode::Unsupported,
                       std::string("dense OpenCL unsupported dtype ") + std::string(dtype_name(dt)));
  }

  Layer L;
  L.input_height = in_h;
  L.output_height = out_h;
  L.activation = act;
  if (auto st = WeightStore::make(out_h, in_h, dt, init_or_null, &L.weights); !st) return st;
  *layer = std::move(L);
  return Status::Ok();
}

static Status decode_W_f64(const WeightStore& W, std::vector<double>* out) {
  out->resize(static_cast<std::size_t>(W.rows) * static_cast<std::size_t>(W.cols));
  std::vector<double> row(static_cast<std::size_t>(W.cols));
  for (int r = 0; r < W.rows; ++r) {
    if (auto st = W.decode_row_f64(r, row.data()); !st) return st;
    for (int c = 0; c < W.cols; ++c) {
      (*out)[static_cast<std::size_t>(r) * static_cast<std::size_t>(W.cols) +
             static_cast<std::size_t>(c)] = row[static_cast<std::size_t>(c)];
    }
  }
  return Status::Ok();
}

Status sync_gpu_from_weights(const Layer& layer, int batch) {
  if (batch <= 0) return Status::Err(StatusCode::InvalidArgument, "bad batch");
  std::vector<double> W64;
  if (auto st = decode_W_f64(layer.weights, &W64); !st) return st;
  const int bl = static_cast<int>(layer.weights.bias.size());
  const double* bias = bl > 0 ? layer.weights.bias.data() : nullptr;
  layer.invalidate_gpu();
  if (auto st = opencl::resident_mount(const_cast<opencl::ResidentDense*>(&layer.gpu), W64.data(), bias,
                                     bl, batch, layer.output_height, layer.input_height,
                                     layer.activation);
      !st) {
    return st;
  }
  layer.gpu_valid = true;
  layer.gpu_batch = batch;
  return Status::Ok();
}

Status forward_f32(const Layer& layer, const TensorF32& input, TensorF32* pre, TensorF32* post) {
  if (!pre || !post) return Status::Err(StatusCode::InvalidArgument, "dense: nil out");
  if (!dtype_supported_opencl_forward(layer.weights.dtype)) {
    return Status::Err(StatusCode::Unsupported, std::string("dense OpenCL unsupported dtype ") +
                                                    std::string(dtype_name(layer.weights.dtype)));
  }
  if (input.shape.size() != 2) {
    return Status::Err(StatusCode::InvalidArgument, "dense: input shape need [batch,in]");
  }
  const int batch = static_cast<int>(input.shape[0]);
  const int in = layer.input_height;
  const int out = layer.output_height;
  if (batch <= 0 || input.data.size() != static_cast<std::size_t>(batch) * static_cast<std::size_t>(in) ||
      static_cast<int>(input.shape[1]) != in) {
    return Status::Err(StatusCode::InvalidArgument, "dense: input width mismatch");
  }
  if (layer.weights.rows != out || layer.weights.cols != in) {
    return Status::Err(StatusCode::InvalidArgument, "dense: weight shape mismatch");
  }

  if (!layer.gpu_valid || layer.gpu_batch != batch) {
    if (auto st = sync_gpu_from_weights(layer, batch); !st) return st;
  }

  *pre = TensorF32::zeros(batch, out);
  *post = TensorF32::zeros(batch, out);
  return opencl::resident_execute(const_cast<opencl::ResidentDense*>(&layer.gpu), input.data.data(),
                                pre->data.data(), post->data.data());
}

Status backward_f32(const Layer& layer, const TensorF32& grad_out, const TensorF32& input,
                    const TensorF32& pre, TensorF32* grad_in, TensorF32* grad_w) {
  if (!grad_in || !grad_w) {
    return Status::Err(StatusCode::InvalidArgument, "dense: nil grad out");
  }
  if (input.shape.size() != 2 || grad_out.shape.size() != 2 || pre.shape.size() != 2) {
    return Status::Err(StatusCode::InvalidArgument, "dense: bad shapes");
  }
  const int batch = static_cast<int>(input.shape[0]);
  const int in = layer.input_height;
  const int out = layer.output_height;
  if (batch <= 0 || input.data.size() != static_cast<std::size_t>(batch) * static_cast<std::size_t>(in) ||
      pre.data.size() != static_cast<std::size_t>(batch) * static_cast<std::size_t>(out) ||
      grad_out.data.size() != static_cast<std::size_t>(batch) * static_cast<std::size_t>(out) ||
      static_cast<int>(input.shape[1]) != in || static_cast<int>(grad_out.shape[0]) != batch ||
      static_cast<int>(grad_out.shape[1]) != out || static_cast<int>(pre.shape[0]) != batch ||
      static_cast<int>(pre.shape[1]) != out) {
    return Status::Err(StatusCode::InvalidArgument, "dense: bwd shape mismatch");
  }
  if (layer.weights.rows != out || layer.weights.cols != in) {
    return Status::Err(StatusCode::InvalidArgument, "dense: weight shape mismatch");
  }

  if (!layer.gpu_valid || layer.gpu_batch != batch) {
    if (auto st = sync_gpu_from_weights(layer, batch); !st) return st;
  }

  *grad_in = TensorF32::zeros(batch, in);
  *grad_w = TensorF32::zeros(out, in);
  return opencl::resident_backward(const_cast<opencl::ResidentDense*>(&layer.gpu), grad_out.data.data(),
                                 input.data.data(), pre.data.data(), grad_in->data.data(),
                                 grad_w->data.data());
}

static void remap_gap_len(const TensorF32& src, int need, std::vector<float>* out) {
  out->assign(static_cast<std::size_t>(need), 0.0f);
  const int sn = static_cast<int>(src.data.size());
  if (sn <= 0 || need <= 0) return;
  if (sn == need) {
    out->assign(src.data.begin(), src.data.end());
    return;
  }
  for (int i = 0; i < need; ++i) {
    const int lo = static_cast<int>(std::int64_t(i) * sn / need);
    int hi = static_cast<int>((std::int64_t(i) + 1) * sn / need);
    if (hi <= lo) hi = lo + 1;
    if (hi > sn) hi = sn;
    double sum = 0.0;
    for (int j = lo; j < hi; ++j) sum += static_cast<double>(src.data[static_cast<std::size_t>(j)]);
    (*out)[static_cast<std::size_t>(i)] = static_cast<float>(sum / static_cast<double>(hi - lo));
  }
}

Status linear_grad_in(const Layer& layer, const TensorF32& gy, const TensorF32& input,
                      TensorF32* gx) {
  if (!gx || input.shape.size() != 2 || input.data.empty() || gy.data.empty()) {
    return Status::Err(StatusCode::InvalidArgument, "dense: LinearGradIn input");
  }
  const int batch = static_cast<int>(input.shape[0]);
  const int in = layer.input_height;
  const int out = layer.output_height;
  if (batch <= 0 ||
      input.data.size() != static_cast<std::size_t>(batch) * static_cast<std::size_t>(in) ||
      static_cast<int>(input.shape[1]) != in) {
    return Status::Err(StatusCode::InvalidArgument, "dense: LinearGradIn shape");
  }
  TensorF32 projected;
  projected.shape = {batch, out};
  remap_gap_len(gy, batch * out, &projected.data);
  if (!layer.gpu_valid || layer.gpu_batch != batch) {
    if (auto st = sync_gpu_from_weights(layer, batch); !st) return st;
  }
  TensorF32 pre = TensorF32::zeros(batch, out);
  TensorF32 dw = TensorF32::zeros(out, in);
  *gx = TensorF32::zeros(batch, in);
  return opencl::resident_backward(const_cast<opencl::ResidentDense*>(&layer.gpu),
                                 projected.data.data(), input.data.data(), pre.data.data(),
                                 gx->data.data(), dw.data.data(), /*linear=*/true);
}

Status grad_w_only(const Layer& layer, const TensorF32& gy, const TensorF32& input,
                   const TensorF32& pre, TensorF32* dw) {
  constexpr auto limit = std::numeric_limits<int>::max();
  if (!dw || input.shape.size() != 2 || gy.data.empty() || gy.data.size() > limit ||
      input.shape[0] <= 0 || input.shape[0] > limit) {
    return Status::Err(StatusCode::InvalidArgument, "dense: GradWOnly input");
  }
  const int batch = static_cast<int>(input.shape[0]);
  const int in = layer.input_height;
  const int out = layer.output_height;
  if (in <= 0 || out <= 0 || input.shape[1] != in || batch > limit / out || out > limit / in ||
      layer.weights.rows != out || layer.weights.cols != in ||
      input.data.size() != static_cast<std::size_t>(batch) * static_cast<std::size_t>(in)) {
    return Status::Err(StatusCode::InvalidArgument, "dense: GradWOnly shape");
  }
  std::vector<float> projected;
  remap_gap_len(gy, batch * out, &projected);
  const float* p = pre.data.size() >= std::size_t(batch) * out ? pre.data.data() : nullptr;
  TensorF32 result = TensorF32::zeros(out, in);
  if (auto st = opencl::launch_dense_grad_w_only(projected.data(), input.data.data(), p,
                                                result.data.data(), batch, out, in, layer.activation); !st)
    return st;
  *dw = std::move(result);
  return Status::Ok();
}

Status apply_grad_sgd(Layer* layer, const TensorF32& dW, double lr) {
  if (!layer) {
    return Status::Err(StatusCode::InvalidArgument, "dense: nil SGD layer");
  }
  const int n = layer->weights.rows * layer->weights.cols;
  if (static_cast<int>(dW.data.size()) < n) {
    return Status::Err(StatusCode::InvalidArgument, "dense: dW short");
  }
  std::vector<double> buf(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    buf[static_cast<std::size_t>(i)] = static_cast<double>(dW.data[static_cast<std::size_t>(i)]);
  }
  if (auto st = layer->weights.apply_sgd(buf.data(), lr); !st) return st;
  layer->invalidate_gpu();
  return Status::Ok();
}

} // namespace welvet::dense
