// GDN FormatNone weights and accumulators are float even in the FP64 program.
#pragma OPENCL FP_CONTRACT OFF

__kernel void gdn_matvec_f32(__global const float* w, __global const float* x,
                             __global float* y, int cols) {
  const size_t r = get_global_id(0);
  __global const float* row = w + r * (size_t)cols;
  float sum = 0.0f;
  for (int c = 0; c < cols; ++c) {
    sum += row[c] * x[c];
  }
  y[r] = sum;
}

__kernel void gdn_matvec_t_f32(__global const float* w, __global const float* gy,
                               __global float* gx, int rows, int cols) {
  const size_t c = get_global_id(0);
  float sum = gx[c];
  for (int r = 0; r < rows; ++r) {
    sum += w[(size_t)r * (size_t)cols + c] * gy[r];
  }
  gx[c] = sum;
}

__kernel void gdn_outer_f32(__global const float* gy, __global const float* x,
                            __global float* dw, int cols) {
  const size_t i = get_global_id(0);
  const float g = gy[i / (size_t)cols];
  // Keep the host behavior even when x contains NaN/Inf or dw is signed zero.
  if (g != 0.0f) dw[i] += g * x[i % (size_t)cols];
}

// Each lane owns a (head, value column) of the recurrent state. Walk the key
// dimension in the original order; there is no cross-lane reduction.
__kernel void gdn_recurrence_f32(__global const float* inputs, __global float* state,
                                 __global float* state_after_decay, __global float* output,
                                 int heads, int key_width, int value_width, int record) {
  const size_t i = get_global_id(0);
  const size_t head = i / (size_t)value_width;
  const size_t key_count = (size_t)heads * (size_t)key_width;
  const size_t val_count = (size_t)heads * (size_t)value_width;
  __global const float* q = inputs + head * (size_t)key_width;
  __global const float* k = q + key_count;
  const float v = inputs[2 * key_count + i];
  const float beta = inputs[2 * key_count + val_count + head];
  const float decay = inputs[2 * key_count + val_count + (size_t)heads + head];
  const size_t base = head * (size_t)key_width * (size_t)value_width + i % (size_t)value_width;

  float mem = 0.0f;
  for (int j = 0; j < key_width; ++j) {
    const size_t at = base + (size_t)j * (size_t)value_width;
    const float s = state[at] * decay;
    state[at] = s;
    if (record) state_after_decay[at] = s;
    mem += s * k[j];
  }
  const float delta = (v - mem) * beta;
  float core = 0.0f;
  for (int j = 0; j < key_width; ++j) {
    const size_t at = base + (size_t)j * (size_t)value_width;
    const float s = state[at] + k[j] * delta;
    state[at] = s;
    core += s * q[j];
  }
  output[i] = core;
  if (record) {
    output[val_count + i] = mem;
    output[2 * val_count + i] = delta;
  }
}

__kernel void gdn_sgd_f32(__global float* w, __global const float* dw, float lr) {
  const size_t i = get_global_id(0);
  w[i] -= lr * dw[i];
}
