#pragma once

#include <cstddef>
#include "welvet/status.hpp"

struct _cl_mem;

namespace welvet::opencl {

using DeviceBuffer = ::_cl_mem*;

struct Buffer {
  DeviceBuffer device = nullptr;
  std::size_t bytes = 0;
};

Status buffer_alloc(std::size_t bytes, Buffer* out);
Status buffer_upload(Buffer* buf, const void* host, std::size_t bytes);
Status buffer_download(const Buffer& buf, void* host, std::size_t bytes);
void buffer_release(Buffer* buf);

} // namespace welvet::opencl
