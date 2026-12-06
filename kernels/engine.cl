// Port of the Welvet CUDA math to OpenCL C.
#if WELVET_FP64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double real;
#else
typedef float real;
#endif
#pragma OPENCL FP_CONTRACT OFF

static inline real activate_dev(int act, real x) {
  switch (act) {
  case -1: // Linear
    return x;
  case 0: // ReLU
    return x < 0.0 ? 0.0 : x;
  case 6: // ReLU2
    return x < 0.0 ? 0.0 : x * x;
  case 5: // LeakyReLU
    return x < 0.0 ? 0.01 * x : x;
  case 1: { // Silu
    return x / (1.0 + exp(-x));
  }
  case 2: { // GELU approx (matches Go / welvet.cpp)
    const real k = 0.7978845608028654;
    return 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x)));
  }
  case 3: // Tanh
    return tanh(x);
  case 4: // Sigmoid
    return 1.0 / (1.0 + exp(-x));
  default:
    return x;
  }
}

static inline real activate_deriv_dev(int act, real x) {
  switch (act) {
  case -1: // Linear
    return 1.0;
  case 0: // ReLU
    return x > 0.0 ? 1.0 : 0.0;
  case 6: // ReLU2
    return x > 0.0 ? 2.0 * x : 0.0;
  case 5: // LeakyReLU
    return x > 0.0 ? 1.0 : 0.01;
  case 1: { // Silu
    const real sig = 1.0 / (1.0 + exp(-x));
    return sig * (1.0 + x * (1.0 - sig));
  }
  case 2: { // GELU approx
    const real k = 0.7978845608028654;
    const real u = k * (x + 0.044715 * x * x * x);
    const real th = tanh(u);
    const real du = k * (1.0 + 3.0 * 0.044715 * x * x);
    return 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * du;
  }
  case 3: { // Tanh
    const real t = tanh(x);
    return 1.0 - t * t;
  }
  case 4: { // Sigmoid
    const real s = 1.0 / (1.0 + exp(-x));
    return s * (1.0 - s);
  }
  default:
    return 1.0;
  }
}

__kernel void dense_act_deriv(__global const float* restrict gy, __global const float* restrict pre,
                                __global float* restrict d_pre, int act, int n) {
  const int idx = get_global_id(0);
  if (idx >= n) return;
  const float deriv = (float)activate_deriv_dev(act, (real)pre[idx]);
  const real g = (real)gy[idx] * (real)deriv;
  d_pre[idx] = (float)(g);
}

__kernel void dense_matvect_f64_batch(__global const real* restrict W, __global const float* restrict d_pre,
                                        __global float* restrict gx, int batch, int out, int in) {
  const int idx = get_global_id(0);
  const int n = batch * in;
  if (idx >= n) return;
  const int b = idx / in;
  const int i = idx - b * in;
  __global const float* gyb = d_pre + (size_t)(b) * (size_t)(out);
  real sum = 0.0;
  for (int o = 0; o < out; ++o) {
    sum += W[(size_t)(o) * (size_t)(in) + (size_t)(i)] *
           (real)(gyb[o]);
  }
  gx[idx] = (float)(sum);
}

__kernel void dense_outer_f64_batch(__global const float* restrict d_pre, __global const float* restrict x,
                                      __global float* restrict dW, int batch, int out, int in) {
  const int idx = get_global_id(0);
  const int n = out * in;
  if (idx >= n) return;
  const int o = idx / in;
  const int i = idx - o * in;
  float acc = 0.0f;
  for (int b = 0; b < batch; ++b) {
    const real g = (real)(
        d_pre[(size_t)(b) * (size_t)(out) + (size_t)(o)]);
    const real xv = (real)(
        x[(size_t)(b) * (size_t)(in) + (size_t)(i)]);
    acc = (float)((real)(acc) + g * xv);
  }
  dW[idx] = acc;
}

__kernel void dense_matvec_f64_batch(__global const real* restrict W, __global const float* restrict x,
                                       __global float* restrict y, int batch, int out, int in) {
  const int idx = get_global_id(0);
  const int n = batch * out;
  if (idx >= n) return;
  const int b = idx / out;
  const int o = idx - b * out;
  __global const real* wrow = W + (size_t)(o) * (size_t)(in);
  __global const float* xb = x + (size_t)(b) * (size_t)(in);
  real sum = 0.0;
  for (int k = 0; k < in; ++k) {
    sum += wrow[k] * (real)(xb[k]);
  }
  y[idx] = (float)(sum);
}

__kernel void dense_bias_act(__global float* restrict pre, __global float* restrict post,
                               __global const real* restrict bias, int bias_len, int act, int batch,
                               int out) {
  const int idx = get_global_id(0);
  const int n = batch * out;
  if (idx >= n) return;
  const int o = idx % out;
  real v = (real)(pre[idx]);
  if (bias && o < bias_len) {
    v += bias[o];
    pre[idx] = (float)(v);
  }
  const real a = activate_dev(act, (real)pre[idx]);
  post[idx] = (float)(a);
}

__kernel void welvet_smoke_saxpy_kernel(__global const float* x, __global float* y, float a, float b,
                                          ulong n) {
  const ulong gid =
      get_global_id(0);
  if (gid >= n) return;
  y[gid] = a * x[gid] + b;
}

__kernel void norm_forward_f64(__global const float* restrict x, __global const real* restrict gamma,
                                 __global const real* restrict beta, __global float* restrict pre,
                                 __global float* restrict post, int n_tok, int dim, real eps,
                                 int center) {
  const int t = get_global_id(0);
  if (t >= n_tok) return;
  const int base = t * dim;
  real sum = 0.0;
  real sum_sq = 0.0;
  for (int i = 0; i < dim; ++i) {
    const real v = (real)(x[base + i]);
    sum += v;
    sum_sq += v * v;
  }
  real inv;
  real mean = 0.0;
  if (center) {
    mean = sum / (real)(dim);
    const real var_ = sum_sq / (real)(dim) - mean * mean;
    inv = 1.0 / sqrt(var_ + eps);
  } else {
    inv = 1.0 / sqrt(sum_sq / (real)(dim) + eps);
  }
  for (int i = 0; i < dim; ++i) {
    const real xv = (real)(x[base + i]);
    const real xh = center ? (xv - mean) * inv : xv * inv;
    pre[base + i] = (float)(xh);
    real y = xh * gamma[i];
    if (center && beta) y += beta[i];
    post[base + i] = (float)(y);
  }
}

__kernel void norm_backward_f64(__global const float* restrict x, __global const real* restrict gamma,
                                  __global const float* restrict pre, __global const float* restrict gy,
                                  __global float* restrict gx, int n_tok, int dim, real eps,
                                  int center) {
  const int t = get_global_id(0);
  if (t >= n_tok) return;
  const int base = t * dim;
  real sum = 0.0;
  real sum_sq = 0.0;
  for (int i = 0; i < dim; ++i) {
    const real v = (real)(x[base + i]);
    sum += v;
    sum_sq += v * v;
  }
  real inv;
  if (center) {
    const real mean = sum / (real)(dim);
    const real var_ = sum_sq / (real)(dim) - mean * mean;
    inv = 1.0 / sqrt(var_ + eps);
  } else {
    inv = 1.0 / sqrt(sum_sq / (real)(dim) + eps);
  }

  // Keep γ*dy in registers / per-thread scratch — never round-trip through f32
  // (Go/cpp exact_bit requires full f64 intermediates).
  real sum_dxh = 0.0;
  real sum_dxh_xh = 0.0;
  for (int i = 0; i < dim; ++i) {
    const real u = gamma[i] * (real)(gy[base + i]);
    const real xh = (real)(pre[base + i]);
    sum_dxh += u;
    sum_dxh_xh += u * xh;
  }
  const real n = (real)(dim);
  if (center) {
    for (int i = 0; i < dim; ++i) {
      const real xh = (real)(pre[base + i]);
      const real dxh = gamma[i] * (real)(gy[base + i]);
      gx[base + i] = (float)(inv / n * (n * dxh - sum_dxh - xh * sum_dxh_xh));
    }
  } else {
    const real mean = sum_dxh_xh / n;
    for (int i = 0; i < dim; ++i) {
      const real xh = (real)(pre[base + i]);
      const real u = gamma[i] * (real)(gy[base + i]);
      gx[base + i] = (float)(inv * (u - xh * mean));
    }
  }
}

__kernel void norm_param_grad_f64(__global const float* restrict pre, __global const float* restrict gy,
                                    __global float* restrict dW, int n_tok, int dim, int center) {
  const int i = get_global_id(0);
  if (i >= dim) return;
  real dg = 0.0;
  real db = 0.0;
  for (int t = 0; t < n_tok; ++t) {
    const int idx = t * dim + i;
    const real d = (real)(gy[idx]);
    dg += d * (real)(pre[idx]);
    db += d;
  }
  dW[i] = (float)(dg);
  if (center) dW[dim + i] = (float)(db);
}

__kernel void softmax_backward_row(__global const float* restrict pre, __global const float* restrict gy,
                                     __global float* restrict gx, __global const int* restrict mask, int rows,
                                     int cols, int kind, int mask_len, real temperature) {
  const int tid = get_global_id(0);
  if (tid >= rows) return;
  const int start = tid * cols;
  const real inv_t = 1.0 / (temperature == 0.0 ? 1.0 : temperature);
  float dot = 0.0f;
  for (int i = 0; i < cols; ++i) {
    float g = gy[start + i];
    if (kind == 3 && start + i < mask_len && mask && !mask[start + i]) g = 0.0f;
    dot += g * pre[start + i];
  }
  for (int j = 0; j < cols; ++j) {
    float g = gy[start + j];
    if (kind == 3 && start + j < mask_len && mask && !mask[start + j]) g = 0.0f;
    const float gl = pre[start + j] * (g - dot);
    gx[start + j] = (float)((real)(gl) * inv_t);
  }
}

__kernel void swiglu_product_f64(__global const float* restrict gate_pre,
                                   __global const float* restrict up_post, __global float* restrict h,
                                   int n) {
  const int i = get_global_id(0);
  if (i >= n) return;
  const real silu = activate_dev(1 /* Silu */, (real)(gate_pre[i]));
  const float g_f = (float)(silu);
  h[i] = (float)((real)(g_f) * (real)(up_post[i]));
}

__kernel void swiglu_bwd_product_f64(__global const float* restrict gate_pre,
                                       __global const float* restrict up_post,
                                       __global const float* restrict grad_h, __global float* restrict d_up,
                                       __global float* restrict d_gate, int n) {
  const int i = get_global_id(0);
  if (i >= n) return;
  const real gp = (real)(gate_pre[i]);
  const float silu_f = (float)(activate_dev(1 /* Silu */, gp));
  const float dsilu_f = (float)(activate_deriv_dev(1 /* Silu */, gp));
  const real dh = (real)(grad_h[i]);
  const real up = (real)(up_post[i]);
  d_up[i] = (float)(dh * (real)(silu_f));
  d_gate[i] = (float)(dh * up * (real)(dsilu_f));
}

__kernel void embedding_gather_f32(__global const float* restrict tokens, __global const float* restrict W,
                                     __global float* restrict out, int n_tok, int emb, int vocab,
                                     int in_last, int act) {
  const int tid = get_global_id(0);
  const int n = n_tok * emb;
  if (tid >= n) return;
  const int tok = tid / emb;
  const int col = tid - tok * emb;
  int id = (int)(tokens[tok * in_last]);
  if (id < 0) id = -id;
  if (vocab > 0) id = id % vocab;
  const float v = W[(size_t)(id) * (size_t)(emb) + (size_t)(col)];
  if (act == -1) {
    out[tid] = v;
  } else {
    out[tid] = (float)(activate_dev(act, (real)(v)));
  }
}

__kernel void embedding_scatter_f32(__global const float* restrict tokens,
                                      __global const float* restrict grad_out, __global float* restrict dW,
                                      int n_tok, int emb, int vocab, int in_last) {
  const int tid = get_global_id(0);
  const int n = vocab * emb;
  if (tid >= n) return;
  const int row = tid / emb;
  const int col = tid - row * emb;
  float sum = 0.0f;
  for (int t = 0; t < n_tok; ++t) {
    int id = (int)(tokens[t * in_last]);
    if (id < 0) id = -id;
    if (vocab > 0) id = id % vocab;
    if (id == row) {
      sum += grad_out[(size_t)(t) * (size_t)(emb) +
                      (size_t)(col)];
    }
  }
  dW[tid] = sum;
}

__kernel void softmax_forward_row(__global const float* restrict x, __global float* restrict out,
                                    __global float* restrict logits, __global float* restrict sorted,
                                    __global const int* restrict mask, int rows, int cols, int kind,
                                    int mask_len, unsigned gumbel_seed, real temperature,
                                    float entmax_alpha) {
  const int tid = get_global_id(0);
  if (tid >= rows) return;

  const int start = tid * cols;
  __global float* row_logits = logits + start;
  __global float* row_sorted = sorted + start;
  __global float* result = out + start;

  const real inv_t = 1.0 / (temperature == 0.0 ? 1.0 : temperature);
  unsigned state = gumbel_seed;
  if (!state) state = 0xC0FFEEu;
  if (kind == 2) {
    for (int i = 0; i < start; ++i) {
      state = state * 1664525u + 1013904223u;
    }
  }

  float mx = -INFINITY;
  for (int i = 0; i < cols; ++i) {
    float v = (float)((real)(x[start + i]) * inv_t);
    if (kind == 3 && start + i < mask_len && mask && !mask[start + i]) {
      v = -1e9f;
    }
    if (kind == 2) {
      state = state * 1664525u + 1013904223u;
      float u = (float)(state >> 8) * (1.0f / 16777216.0f);
      if (u < 1e-10f) u = 1e-10f;
      v += -(float)(log(-log((real)(u))));
    }
    row_logits[i] = v;
    row_sorted[i] = v;
    if (v > mx) mx = v;
  }

  float se = 0.0f;
  for (int i = 0; i < cols; ++i) {
    // Go rounds the subtraction, exponential, and each left-to-right
    // addition to Float32 before consuming them in the next operation.
    const float shifted = convert_float_rte((real)row_logits[i] - (real)mx);
    result[i] = convert_float_rte(exp((real)shifted));
    se = convert_float_rte((real)se + (real)result[i]);
  }
  for (int i = 0; i < cols; ++i) {
    // OpenCL Float32 division may use an approximate reciprocal. In the
    // FP64 parity path, widen the two rounded Float32 operands before dividing.
    result[i] = convert_float_rte((real)result[i] / (real)se);
  }

  float alpha = entmax_alpha;
  if (alpha == 0.0f) alpha = 1.5f;
  if (kind == 4 || (kind == 5 && alpha > 1.0f)) {
    for (int i = 0; i < cols; ++i) {
      for (int k = i + 1; k < cols; ++k) {
        if (row_sorted[i] < row_sorted[k]) {
          const float tmp = row_sorted[i];
          row_sorted[i] = row_sorted[k];
          row_sorted[k] = tmp;
        }
      }
    }
    float cum = 0.0f;
    int count = 0;
    for (int i = 0; i < cols; ++i) {
      cum += row_sorted[i];
      if (row_sorted[i] - (cum - 1.0f) / (float)(i + 1) > 0.0f) {
        count = i + 1;
      } else {
        break;
      }
    }
    float tau = 0.0f;
    if (count) {
      cum = 0.0f;
      for (int i = 0; i < count; ++i) {
        cum += row_sorted[i];
      }
      tau = (cum - 1.0f) / (float)(count);
    }
    float sum = 0.0f;
    for (int i = 0; i < cols; ++i) {
      const float sp = fmax(0.0f, row_logits[i] - tau);
      if (kind == 4 || alpha >= 2.0f) {
        result[i] = sp;
      } else {
        result[i] = (2.0f - alpha) * result[i] + (alpha - 1.0f) * sp;
      }
      sum += result[i];
    }
    if (kind == 5 && alpha < 2.0f) {
      for (int i = 0; i < cols; ++i) {
        result[i] /= sum;
      }
    }
  }
}

static inline bool mha_attn_allow(int q_pos, int k_pos, int mask, int window, int msl, int prefix_len,
                               int window_causal) {
  if (mask == 2) return true; // Bidirectional
  if (mask == 3) {            // SlidingWindow
    const int w = window > 0 ? window : msl;
    if (window_causal) return k_pos <= q_pos && k_pos >= q_pos - w + 1;
    int d = q_pos - k_pos;
    if (d < 0) d = -d;
    return d < w;
  }
  if (mask == 4) { // PrefixLM
    if (q_pos < prefix_len && k_pos < prefix_len) return true;
    return k_pos <= q_pos;
  }
  return k_pos <= q_pos; // Causal / default
}

static inline void mha_apply_rope(__global real* vec, int pos, int num_heads, int head_dim, real theta) {
  const int half_dim = head_dim / 2;
  if (half_dim <= 0 || theta <= 0.0) return;
  for (int h = 0; h < num_heads; ++h) {
    const int base = h * head_dim;
    for (int d = 0; d < half_dim; ++d) {
      const real angle =
          (real)(pos) /
          pow(theta, (real)(2 * d) / (real)(head_dim));
      const real c = cos(angle);
      const real s = sin(angle);
      const real v0 = vec[base + d];
      const real v1 = vec[base + d + half_dim];
      vec[base + d] = v0 * c - v1 * s;
      vec[base + d + half_dim] = v0 * s + v1 * c;
    }
  }
}

static inline void mha_apply_rope_backward(__global real* grad, int pos, int num_heads, int head_dim,
                                        real theta) {
  const int half_dim = head_dim / 2;
  if (half_dim <= 0 || theta <= 0.0) return;
  for (int h = 0; h < num_heads; ++h) {
    const int base = h * head_dim;
    for (int d = 0; d < half_dim; ++d) {
      const real angle =
          (real)(pos) /
          pow(theta, (real)(2 * d) / (real)(head_dim));
      const real c = cos(angle);
      const real s = sin(angle);
      const real v0 = grad[base + d];
      const real v1 = grad[base + d + half_dim];
      grad[base + d] = v0 * c + v1 * s;
      grad[base + d + half_dim] = -v0 * s + v1 * c;
    }
  }
}

static inline real mha_alibi_bias(int head, int num_heads, int q_pos, int k_pos, int use_alibi) {
  if (!use_alibi) return 0.0;
  int n = num_heads;
  if (n <= 0) n = 1;
  const real slope = pow(2.0, -(real)(head + 1) * 8.0 / (real)(n));
  const int diff = q_pos - k_pos;
  return -slope * (real)(diff < 0 ? -diff : diff);
}

__kernel void mha_attention_forward_f64(
    __global const float* restrict q_proj, __global const float* restrict k_proj,
    __global const float* restrict v_proj, __global float* restrict attn_out, __global real* restrict cache_k,
    __global real* restrict cache_v, __global real* restrict Q, __global real* restrict scores,
    __global int* restrict k_positions, int batch, int seq, int num_heads, int num_kv, int head_dim,
    int msl, int mask, int pos_kind, int softmax_kind, int window, int prefix_len,
    int window_causal, real rope_theta, real scale_override) {
  if (get_group_id(0) != 0 || get_local_id(0) != 0) return;

  const int q_dim = num_heads * head_dim;
  const int kv_dim = num_kv * head_dim;
  const int heads_per_kv = num_heads / num_kv;
  real scale = scale_override;
  if (scale <= 0.0) scale = 1.0 / sqrt((real)(head_dim));
  const bool use_rope = (pos_kind == 0 || pos_kind == 3);
  const bool use_alibi = (pos_kind == 2 || pos_kind == 3);
  const bool use_sigmoid = (softmax_kind == 1);

  for (int i = 0; i < msl * kv_dim; ++i) {
    cache_k[i] = 0.0;
    cache_v[i] = 0.0;
  }

  for (int b = 0; b < batch; ++b) {
    const int seq_base = b * seq;
    for (int s = 0; s < seq; ++s) {
      const int pos = seq_base + s;
      const int tok = b * seq + s;
      for (int i = 0; i < q_dim; ++i) {
        Q[s * q_dim + i] = (real)(q_proj[tok * q_dim + i]);
      }
      __global real* k_row = cache_k + (pos % msl) * kv_dim;
      __global real* v_row = cache_v + (pos % msl) * kv_dim;
      for (int i = 0; i < kv_dim; ++i) {
        k_row[i] = (real)(k_proj[tok * kv_dim + i]);
        v_row[i] = (real)(v_proj[tok * kv_dim + i]);
      }
      if (use_rope) {
        mha_apply_rope(Q + s * q_dim, pos, num_heads, head_dim, rope_theta);
        mha_apply_rope(k_row, pos, num_kv, head_dim, rope_theta);
      }
    }

    const int kv_len = seq_base + seq;
    for (int s = 0; s < seq; ++s) {
      const int q_pos = seq_base + s;
      for (int h = 0; h < num_heads; ++h) {
        const int kv_head = h / heads_per_kv;
        const int q_off = s * q_dim + h * head_dim;
        const int a_off = (b * seq + s) * q_dim + h * head_dim;
        int n = 0;
        real max_score = -1e9;
        for (int k_pos = 0; k_pos < kv_len; ++k_pos) {
          if (!mha_attn_allow(q_pos, k_pos, mask, window, msl, prefix_len, window_causal)) continue;
          const int k_idx = k_pos % msl;
          real dot = 0.0;
          const int k_base = k_idx * kv_dim + kv_head * head_dim;
          for (int d = 0; d < head_dim; ++d) {
            dot += Q[q_off + d] * cache_k[k_base + d];
          }
          const real score =
              dot * scale + mha_alibi_bias(h, num_heads, q_pos, k_pos, use_alibi ? 1 : 0);
          scores[n] = score;
          k_positions[n] = k_pos;
          if (score > max_score) max_score = score;
          ++n;
        }
        if (n == 0) {
          for (int d = 0; d < head_dim; ++d) attn_out[a_off + d] = 0.0f;
          continue;
        }
        if (use_sigmoid) {
          for (int i = 0; i < n; ++i) {
            scores[i] = 1.0 / (1.0 + exp(-scores[i]));
          }
        } else {
          real exp_sum = 0.0;
          for (int i = 0; i < n; ++i) {
            scores[i] = exp(scores[i] - max_score);
            exp_sum += scores[i];
          }
          const real inv = 1.0 / exp_sum;
          for (int i = 0; i < n; ++i) scores[i] *= inv;
        }
        for (int d = 0; d < head_dim; ++d) {
          real sum = 0.0;
          for (int i = 0; i < n; ++i) {
            const int v_idx = k_positions[i] % msl;
            sum += scores[i] * cache_v[v_idx * kv_dim + kv_head * head_dim + d];
          }
          attn_out[a_off + d] = (float)(sum);
        }
      }
    }
  }
}

__kernel void mha_attention_backward_f64(
    __global const float* restrict q_proj, __global const float* restrict k_proj,
    __global const float* restrict v_proj, __global const float* restrict grad_attn,
    __global float* restrict gQ_out, __global float* restrict gK_out, __global float* restrict gV_out,
    __global real* restrict cache_k, __global real* restrict cache_v, __global real* restrict Q,
    __global real* restrict gQ, __global real* restrict gK, __global real* restrict gV,
    __global real* restrict scores, __global real* restrict dW, __global real* restrict d_score,
    __global int* restrict k_positions, int batch, int seq, int num_heads, int num_kv, int head_dim,
    int msl, int mask, int pos_kind, int softmax_kind, int window, int prefix_len,
    int window_causal, real rope_theta, real scale_override) {
  if (get_group_id(0) != 0 || get_local_id(0) != 0) return;

  const int q_dim = num_heads * head_dim;
  const int kv_dim = num_kv * head_dim;
  const int heads_per_kv = num_heads / num_kv;
  const int bs = batch * seq;
  real scale = scale_override;
  if (scale <= 0.0) scale = 1.0 / sqrt((real)(head_dim));
  const bool use_rope = (pos_kind == 0 || pos_kind == 3);
  const bool use_alibi = (pos_kind == 2 || pos_kind == 3);
  const bool use_sigmoid = (softmax_kind == 1);

  for (int i = 0; i < msl * kv_dim; ++i) {
    gK[i] = 0.0;
    gV[i] = 0.0;
  }
  for (int i = 0; i < bs * q_dim; ++i) gQ_out[i] = 0.0f;
  for (int i = 0; i < bs * kv_dim; ++i) {
    gK_out[i] = 0.0f;
    gV_out[i] = 0.0f;
  }

  for (int b = 0; b < batch; ++b) {
    const int seq_base = b * seq;
    for (int i = 0; i < msl * kv_dim; ++i) {
      cache_k[i] = 0.0;
      cache_v[i] = 0.0;
    }
    for (int i = 0; i < seq * q_dim; ++i) gQ[i] = 0.0;

    for (int s = 0; s < seq; ++s) {
      const int pos = seq_base + s;
      const int tok = b * seq + s;
      for (int i = 0; i < q_dim; ++i) {
        Q[s * q_dim + i] = (real)(q_proj[tok * q_dim + i]);
      }
      __global real* k_row = cache_k + (pos % msl) * kv_dim;
      __global real* v_row = cache_v + (pos % msl) * kv_dim;
      for (int i = 0; i < kv_dim; ++i) {
        k_row[i] = (real)(k_proj[tok * kv_dim + i]);
        v_row[i] = (real)(v_proj[tok * kv_dim + i]);
      }
      if (use_rope) {
        mha_apply_rope(Q + s * q_dim, pos, num_heads, head_dim, rope_theta);
        mha_apply_rope(k_row, pos, num_kv, head_dim, rope_theta);
      }
    }

    const int kv_len = seq_base + seq;
    for (int h = 0; h < num_heads; ++h) {
      const int kv_head = h / heads_per_kv;
      for (int q_pos_rel = 0; q_pos_rel < seq; ++q_pos_rel) {
        const int q_pos = seq_base + q_pos_rel;
        const int q_off = q_pos_rel * q_dim + h * head_dim;
        const int g_off_tok = (b * seq + q_pos_rel) * q_dim + h * head_dim;
        int n = 0;
        real max_score = -1e9;
        for (int k_pos = 0; k_pos < kv_len; ++k_pos) {
          if (!mha_attn_allow(q_pos, k_pos, mask, window, msl, prefix_len, window_causal)) continue;
          const int k_idx = k_pos % msl;
          real dot = 0.0;
          const int k_base = k_idx * kv_dim + kv_head * head_dim;
          for (int d = 0; d < head_dim; ++d) {
            dot += Q[q_off + d] * cache_k[k_base + d];
          }
          const real score =
              dot * scale + mha_alibi_bias(h, num_heads, q_pos, k_pos, use_alibi ? 1 : 0);
          scores[n] = score;
          k_positions[n] = k_pos;
          if (score > max_score) max_score = score;
          ++n;
        }
        if (n == 0) continue;

        if (use_sigmoid) {
          for (int i = 0; i < n; ++i) {
            scores[i] = 1.0 / (1.0 + exp(-scores[i]));
          }
        } else {
          real exp_sum = 0.0;
          for (int i = 0; i < n; ++i) {
            scores[i] = exp(scores[i] - max_score);
            exp_sum += scores[i];
          }
          const real inv = 1.0 / exp_sum;
          for (int i = 0; i < n; ++i) scores[i] *= inv;
        }

        for (int i = 0; i < n; ++i) dW[i] = 0.0;
        for (int d = 0; d < head_dim; ++d) {
          const real dy = (real)(grad_attn[g_off_tok + d]);
          for (int i = 0; i < n; ++i) {
            const int v_idx = k_positions[i] % msl;
            const real v = cache_v[v_idx * kv_dim + kv_head * head_dim + d];
            gV[v_idx * kv_dim + kv_head * head_dim + d] += scores[i] * dy;
            dW[i] += v * dy;
          }
        }

        if (use_sigmoid) {
          for (int i = 0; i < n; ++i) {
            const real sig = scores[i];
            d_score[i] = dW[i] * sig * (1.0 - sig) * scale;
          }
        } else {
          real sum = 0.0;
          for (int i = 0; i < n; ++i) sum += dW[i] * scores[i];
          for (int i = 0; i < n; ++i) {
            d_score[i] = scores[i] * (dW[i] - sum) * scale;
          }
        }

        for (int i = 0; i < n; ++i) {
          const int k_idx = k_positions[i] % msl;
          const int k_base = k_idx * kv_dim + kv_head * head_dim;
          const real ds = d_score[i];
          for (int d = 0; d < head_dim; ++d) {
            gQ[q_off + d] += ds * cache_k[k_base + d];
            gK[k_base + d] += ds * Q[q_off + d];
          }
        }
      }
    }

    for (int s = 0; s < seq; ++s) {
      const int pos = seq_base + s;
      if (use_rope) {
        mha_apply_rope_backward(gQ + s * q_dim, pos, num_heads, head_dim, rope_theta);
      }
      const int tok = b * seq + s;
      for (int i = 0; i < q_dim; ++i) {
        gQ_out[tok * q_dim + i] = (float)(gQ[s * q_dim + i]);
      }
    }
    if (use_rope) {
      for (int s = 0; s < seq; ++s) {
        const int pos = seq_base + s;
        const int k_idx = pos % msl;
        mha_apply_rope_backward(gK + k_idx * kv_dim, pos, num_kv, head_dim, rope_theta);
      }
    }
  }

  for (int tok = 0; tok < bs; ++tok) {
    const int k_idx = tok % msl;
    for (int i = 0; i < kv_dim; ++i) {
      gK_out[tok * kv_dim + i] = (float)(gK[k_idx * kv_dim + i]);
      gV_out[tok * kv_dim + i] = (float)(gV[k_idx * kv_dim + i]);
    }
  }
}

__kernel void convt1_gather_fwd(__global const float* restrict x, __global const float* restrict w,
                                  __global float* restrict pre, __global float* restrict post, int batch,
                                  int in_c, int filters, int seq, int out_len, int k, int stride,
                                  int padding, int act) {
  const int tid = get_global_id(0);
  const int n_out = batch * filters * out_len;
  if (tid >= n_out) return;
  const int b = tid / (filters * out_len);
  const int rem = tid - b * filters * out_len;
  const int f = rem / out_len;
  const int ow = rem - f * out_len;
  real sum = 0.0;
  for (int ic = 0; ic < in_c; ++ic) {
    for (int iw = 0; iw < seq; ++iw) {
      const real xv =
          (real)(x[(size_t)(b * in_c * seq + ic * seq + iw)]);
      for (int kk = 0; kk < k; ++kk) {
        if (iw * stride - padding + kk != ow) continue;
        const int kw_idx = f * in_c * k + ic * k + kk;
        sum += xv * (real)(w[kw_idx]);
      }
    }
  }
  const float p = (float)(sum);
  pre[tid] = p;
  post[tid] = (float)(activate_dev(act, (real)(p)));
}

__kernel void convt2_gather_fwd(__global const float* restrict x, __global const float* restrict w,
                                  __global float* restrict pre, __global float* restrict post, int batch,
                                  int in_c, int filters, int in_h, int in_w, int out_h, int out_w,
                                  int k, int stride, int padding, int act) {
  const int tid = get_global_id(0);
  const int sp_out = out_h * out_w;
  const int n_out = batch * filters * sp_out;
  if (tid >= n_out) return;
  const int sp_in = in_h * in_w;
  const int kk = k * k;
  const int b = tid / (filters * sp_out);
  const int rem = tid - b * filters * sp_out;
  const int f = rem / sp_out;
  const int o = rem - f * sp_out;
  const int oh = o / out_w;
  const int ow = o - oh * out_w;
  real sum = 0.0;
  for (int ic = 0; ic < in_c; ++ic) {
    for (int ih = 0; ih < in_h; ++ih) {
      for (int iw = 0; iw < in_w; ++iw) {
        const real xv = (real)(
            x[(size_t)(b * in_c * sp_in + ic * sp_in + ih * in_w + iw)]);
        for (int kh = 0; kh < k; ++kh) {
          for (int kw = 0; kw < k; ++kw) {
            if (ih * stride - padding + kh != oh || iw * stride - padding + kw != ow) continue;
            const int kw_idx = f * in_c * kk + ic * kk + kh * k + kw;
            sum += xv * (real)(w[kw_idx]);
          }
        }
      }
    }
  }
  const float p = (float)(sum);
  pre[tid] = p;
  post[tid] = (float)(activate_dev(act, (real)(p)));
}

__kernel void convt3_gather_fwd(__global const float* restrict x, __global const float* restrict w,
                                  __global float* restrict pre, __global float* restrict post, int batch,
                                  int in_c, int filters, int in_d, int in_h, int in_w, int out_d,
                                  int out_h, int out_w, int k, int stride, int padding, int act) {
  const int tid = get_global_id(0);
  const int sp_out = out_d * out_h * out_w;
  const int n_out = batch * filters * sp_out;
  if (tid >= n_out) return;
  const int sp_in = in_d * in_h * in_w;
  const int kkk = k * k * k;
  const int b = tid / (filters * sp_out);
  const int rem = tid - b * filters * sp_out;
  const int f = rem / sp_out;
  const int o = rem - f * sp_out;
  const int od = o / (out_h * out_w);
  const int o2 = o - od * out_h * out_w;
  const int oh = o2 / out_w;
  const int ow = o2 - oh * out_w;
  real sum = 0.0;
  for (int ic = 0; ic < in_c; ++ic) {
    for (int id = 0; id < in_d; ++id) {
      for (int ih = 0; ih < in_h; ++ih) {
        for (int iw = 0; iw < in_w; ++iw) {
          const real xv = (real)(
              x[(size_t)(b * in_c * sp_in + ic * sp_in + id * in_h * in_w + ih * in_w +
                                    iw)]);
          for (int kd = 0; kd < k; ++kd) {
            for (int kh = 0; kh < k; ++kh) {
              for (int kw = 0; kw < k; ++kw) {
                if (id * stride - padding + kd != od || ih * stride - padding + kh != oh ||
                    iw * stride - padding + kw != ow) {
                  continue;
                }
                const int kw_idx = f * in_c * kkk + ic * kkk + kd * k * k + kh * k + kw;
                sum += xv * (real)(w[kw_idx]);
              }
            }
          }
        }
      }
    }
  }
  const float p = (float)(sum);
  pre[tid] = p;
  post[tid] = (float)(activate_dev(act, (real)(p)));
}

__kernel void project_gap_f64(__global const float* restrict src, __global float* restrict dst,
                                ulong sn, ulong dn) {
  const ulong i = get_global_id(0);
  if (i >= dn) return;
  ulong lo = i * sn / dn;
  ulong hi = (i + 1) * sn / dn;
  if (hi <= lo) hi = lo + 1;
  if (hi > sn) hi = sn;
  real sum = 0.0;
  for (ulong j = lo; j < hi; ++j) {
    sum += (real)(src[j]);
  }
  dst[i] = (float)(sum / (real)(hi - lo));
}

__kernel void cam_shadow_f64(__global float* gy, __global const float* student, __global const float* teacher,
                               ulong n, real coef) {
  ulong i = get_global_id(0);
  if (i >= n) return;
  real term = coef * 2.0 * ((real)(student[i]) - (real)(teacher[i])) /
                (real)(n);
  // Go casts the teacher correction to the tensor element type before +=.
  gy[i] += (float)term;
}

__kernel void cam_gate_gap_f64(__global const float* gy, __global float* out, ulong n,
                                 ulong out_n) {
  ulong tid = get_global_id(0);
  if (tid >= out_n) return;
  real sum = 0;
  for (ulong i = 0; i < n; ++i) sum += (real)(gy[i]);
  out[tid] = (float)((sum / (real)(n)) * 0.1);
}

__kernel void cam_blend_f64(__global const float* pack, __global const real* alphas, __global float* out,
                              ulong n, ulong nb) {
  ulong tid = get_global_id(0);
  if (tid >= n) return;
  const real inv = (real)1 / (real)nb;
  // Match BlendStoresWeighted: each contribution and each addition round
  // to float32 before the blend; only the reciprocal is computed in real.
  float mean = 0.0f;
  for (ulong k = 0; k < nb; ++k)
    mean += (float)((real)pack[k * n + tid] * inv);
  for (ulong k = 0; k < nb; ++k) {
    real a = alphas[k];
    float old = pack[k * n + tid];
    if (a <= 0) {
      out[k * n + tid] = old;
      continue;
    }
    if (a > 1) a = 1;
    out[k * n + tid] = (float)(1.0 - a) * old + (float)a * mean;
  }
}

__kernel void cam_bias_blend_f64(__global const real* bias, __global const real* alphas, __global real* out,
                                   ulong n, ulong nb) {
  ulong tid = get_global_id(0);
  if (tid >= n) return;
  const real inv = (real)1 / (real)nb;
  real mean = 0;
  for (ulong k = 0; k < nb; ++k) mean += bias[k * n + tid] * inv;
  for (ulong k = 0; k < nb; ++k) {
    real a = alphas[k];
    real old = bias[k * n + tid];
    if (a <= 0) {
      out[k * n + tid] = old;
      continue;
    }
    if (a > 1) a = 1;
    out[k * n + tid] = (1.0 - a) * old + a * mean;
  }
}
