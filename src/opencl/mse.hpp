#pragma once

#include "welvet/status.hpp"

#include <cstddef>

namespace welvet::opencl {

// Exactly one of loss/gradient is requested.
Status launch_mse(const float* pred, const float* target, std::size_t n, double* loss,
                  float* gradient, bool divide_gradient_by_count = false);

Status launch_sgd(double* weights, const double* gradient, std::size_t n, double rate,
                  bool round_step_f32, bool require_fp64 = false);

} // namespace welvet::opencl
