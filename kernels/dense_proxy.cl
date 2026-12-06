// Go Dense GradWOnly keeps dPre and the outer-product accumulator wide;
// ordinary Dense backward rounds both dPre and each dW update to Float32.
__kernel void dense_proxy_pre_grad(__global const float* gy, __global const float* pre,
                                   __global real* dp, int act) {
  const size_t i = get_global_id(0);
  const float deriv = (float)activate_deriv_dev(act, (real)pre[i]);
  dp[i] = (real)gy[i] * (real)deriv;
}

__kernel void dense_proxy_outer(__global const real* dp, __global const float* x,
                                __global float* dw, int batch, int out, int in) {
  const size_t i = get_global_id(0);
  const size_t o = i / in;
  const size_t k = i % in;
  real sum = 0;
  for (int b = 0; b < batch; ++b) {
    const real g = dp[(size_t)b * out + o];
    if (g != (real)0)
      sum += g * (real)x[(size_t)b * in + k];
  }
  dw[i] = (float)sum;
}
