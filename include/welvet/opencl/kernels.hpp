#pragma once

#include "welvet/opencl/buffer.hpp"

namespace welvet::opencl {

Status launch_smoke_saxpy(DeviceBuffer x, DeviceBuffer y, float a, float b, std::size_t n);

} // namespace welvet::opencl
