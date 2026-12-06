// KMeans soft assignment. The real type and activation helpers come from engine.cl.
// Keep the FP64 reduction order and Float32 storage boundaries of the wire.
#pragma OPENCL FP_CONTRACT OFF

__kernel void kmeans_logits(__global const float* x, __global const float* centers,
                            __global real* assignments, int d, int k, real temperature) {
  const size_t idx = get_global_id(0);
  const size_t x_off = (idx / k) * d;
  const size_t c_off = (idx % k) * d;
  const real temp_sq = temperature * temperature;
  real sq = 0;
  for (int j = 0; j < d; ++j) {
    const real diff = (real)x[x_off + j] - (real)centers[c_off + j];
    sq += diff * diff;
  }
  assignments[idx] = -sq / ((real)2 * temp_sq);
}

__kernel void kmeans_softmax(__global real* assignments, int k) {
  __global real* row = assignments + get_global_id(0) * k;
  real max_z = row[0];
  for (int c = 1; c < k; ++c) {
    if (row[c] > max_z) max_z = row[c];
  }

  real sum = 0;
  for (int c = 0; c < k; ++c) {
    const real e = exp(row[c] - max_z);
    row[c] = e;
    sum += e;
  }
  for (int c = 0; c < k; ++c) {
    row[c] /= sum;
  }
}

__kernel void kmeans_output(__global const real* assignments, __global const float* centers,
                            __global float* pre, __global float* post,
                            int d, int k, int features, int act) {
  const size_t idx = get_global_id(0);
  real value;
  if (features) {
    const size_t a_off = (idx / d) * k;
    const size_t j = idx % d;
    value = 0;
    for (int c = 0; c < k; ++c) {
      value += assignments[a_off + c] * (real)centers[(size_t)c * d + j];
    }
  } else {
    value = assignments[idx];
  }
  const float stored = (float)value;
  pre[idx] = stored;
  post[idx] = (float)activate_dev(act, (real)stored);
}

__kernel void kmeans_output_gradient(__global const float* grad_out, __global const float* pre,
                                     __global real* gy, int act) {
  const size_t idx = get_global_id(0);
  const float deriv = (float)activate_deriv_dev(act, (real)pre[idx]);
  gy[idx] = (real)grad_out[idx] * (real)deriv;
}

__kernel void kmeans_feature_gradient(__global const real* gy, __global const float* centers,
                                      __global real* grad_assignments, int d, int k) {
  const size_t idx = get_global_id(0);
  const size_t gy_off = (idx / k) * d;
  const size_t c_off = (idx % k) * d;
  real dot = 0;
  for (int j = 0; j < d; ++j) {
    dot += gy[gy_off + j] * (real)centers[c_off + j];
  }
  grad_assignments[idx] = dot;
}

// Convert assignment gradients to logit gradients in place.
__kernel void kmeans_softmax_backward(__global const real* assignments, __global real* grad, int k) {
  const size_t a_off = get_global_id(0) * k;
  real dot = 0;
  for (int c = 0; c < k; ++c) {
    dot += grad[a_off + c] * assignments[a_off + c];
  }
  for (int c = 0; c < k; ++c) {
    grad[a_off + c] = assignments[a_off + c] * (grad[a_off + c] - dot);
  }
}

static inline real kmeans_distance_gradient(real grad, float x, float center, real temp_sq) {
  const real diff = (real)x - (real)center;
  return (grad * diff) / temp_sq;
}

__kernel void kmeans_input_gradient(__global const float* x, __global const float* centers,
                                    __global const real* grad_logits, __global float* grad_in,
                                    int d, int k, real temperature) {
  const size_t idx = get_global_id(0);
  const size_t a_off = (idx / d) * k;
  const size_t j = idx % d;
  const real temp_sq = temperature * temperature;
  real acc = 0;
  for (int c = 0; c < k; ++c) {
    acc -= kmeans_distance_gradient(grad_logits[a_off + c], x[idx], centers[(size_t)c * d + j],
                                     temp_sq);
  }
  grad_in[idx] = (float)acc;
}

__kernel void kmeans_center_gradient(__global const float* x, __global const float* centers,
                                     __global const real* assignments, __global const real* gy,
                                     __global const real* grad_logits, __global float* grad_centers,
                                     int batch, int d, int k, int features, real temperature) {
  const size_t idx = get_global_id(0);
  const size_t c = idx / d;
  const size_t j = idx % d;
  const real temp_sq = temperature * temperature;
  real acc = 0;
  for (int b = 0; b < batch; ++b) {
    const size_t a_idx = (size_t)b * k + c;
    const size_t x_idx = (size_t)b * d + j;
    // Match the reference: add the feature term, then the distance term, for each batch.
    if (features) acc += assignments[a_idx] * gy[x_idx];
    acc += kmeans_distance_gradient(grad_logits[a_idx], x[x_idx], centers[idx], temp_sq);
  }
  grad_centers[idx] = (float)acc;
}
