// Use the original reference order for the FP64 loss reduction.
__kernel void mse_loss(__global const float* pred, __global const float* target,
                       __global real* loss, ulong count) {
  real sum = 0;
  for (ulong i = 0; i < count; ++i) {
    const real d = (real)pred[i] - (real)target[i];
    sum += d * d;
  }
  loss[0] = sum / (real)count;
}

__kernel void mse_gradient(__global const float* pred, __global const float* target,
                           __global float* grad, real scale, ulong divide_count) {
  const size_t i = get_global_id(0);
  const real diff = (real)pred[i] - (real)target[i];
  grad[i] = (float)(divide_count ? ((real)2 * diff) / (real)divide_count : scale * diff);
}

__kernel void sgd_update(__global real* weights, __global const real* grad,
                         real rate, int round_step_f32) {
  const size_t i = get_global_id(0);
  const real delta = rate * grad[i];
  if (round_step_f32) {
    weights[i] = (real)((float)weights[i] - (float)delta);
  } else {
    weights[i] -= delta;
  }
}
