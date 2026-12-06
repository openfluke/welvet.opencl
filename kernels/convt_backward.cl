static inline int convt_project_index(int in_pos, int kernel_pos, int rank, int stride, int pad,
                                     int ih, int iw, int od, int oh, int ow, int kh, int kw) {
  const int ix = in_pos % iw;
  const int iy = in_pos / iw % ih;
  const int iz = in_pos / iw / ih;
  const int x = ix * stride - pad + kernel_pos % kw;
  const int y = rank >= 2 ? iy * stride - pad + kernel_pos / kw % kh : 0;
  const int z = rank == 3 ? iz * stride - pad + kernel_pos / kw / kh : 0;
  if (x < 0 || x >= ow || y < 0 || y >= oh || z < 0 || z >= od) return -1;
  return (z * oh + y) * ow + x;
}

__kernel void convt_pre_grad(__global const float* gy, __global const float* pre,
                             __global real* dp, int act) {
  const size_t i = get_global_id(0);
  const float deriv = (float)activate_deriv_dev(act, (real)pre[i]);
  dp[i] = (real)gy[i] * (real)deriv;
}

__kernel void convt_backward(__global const float* x, __global const float* w,
                             __global const real* dp, __global float* dx, __global float* dw,
                             int batch, int channels, int filters, int rank, int stride, int pad,
                             int id, int ih, int iw, int od, int oh, int ow, int k) {
  const size_t idx = get_global_id(0);
  const int np = id * ih * iw, op = od * oh * ow;
  const int kh = rank >= 2 ? k : 1, kd = rank == 3 ? k : 1;
  const int kp = kd * kh * k;
  const size_t nx = (size_t)batch * channels * np;
  real sum = 0;
  if (idx < nx) {
    const int ip = idx % np, c = idx / np % channels, b = idx / np / channels;
    for (int f = 0; f < filters; ++f) {
      for (int ki = 0; ki < kp; ++ki) {
        const int pos = convt_project_index(ip, ki, rank, stride, pad, ih, iw, od, oh, ow, kh, k);
        if (pos >= 0)
          sum += (real)w[(f * channels + c) * kp + ki] * dp[(b * filters + f) * op + pos];
      }
    }
    dx[idx] = (float)sum;
  } else {
    const size_t wi = idx - nx;
    const int ki = wi % kp, c = wi / kp % channels, f = wi / kp / channels;
    for (int b = 0; b < batch; ++b) {
      for (int ip = 0; ip < np; ++ip) {
        const int pos = convt_project_index(ip, ki, rank, stride, pad, ih, iw, od, oh, ow, kh, k);
        if (pos >= 0)
          sum += (real)x[(b * channels + c) * np + ip] * dp[(b * filters + f) * op + pos];
      }
    }
    dw[wi] = (float)sum;
  }
}
