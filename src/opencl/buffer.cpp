#include "runtime.hpp"
#include "welvet/opencl/device.hpp"

#include <algorithm>
#include <new>
#include <vector>

namespace welvet::opencl {

cl_int allocate(DeviceBuffer* buf, std::size_t size) {
  const auto ctx = context();
  if (!ctx) return CL_INVALID_CONTEXT;
  cl_int result;
  *buf = cl_api().clCreateBuffer(ctx, CL_MEM_READ_WRITE, size, nullptr, &result);
  return result;
}

void release(DeviceBuffer buf) {
  if (buf) cl_api().clReleaseMemObject(buf);
}

cl_int copy(void* dst, const void* src, std::size_t size, Transfer direction) {
  const auto q = queue();
  if (!q) return CL_INVALID_COMMAND_QUEUE;
  if (!size) return CL_SUCCESS;
  const auto& cl = cl_api();
  switch (direction) {
  case Transfer::Upload:
    return cl.clEnqueueWriteBuffer(q, static_cast<DeviceBuffer>(dst), CL_TRUE, 0, size, src, 0, nullptr, nullptr);
  case Transfer::Download:
    return cl.clEnqueueReadBuffer(q, static_cast<DeviceBuffer>(const_cast<void*>(src)), CL_TRUE,
                                  0, size, dst, 0, nullptr, nullptr);
  case Transfer::Device:
    return cl.clEnqueueCopyBuffer(q, static_cast<DeviceBuffer>(const_cast<void*>(src)),
                                  static_cast<DeviceBuffer>(dst), 0, 0, size, 0, nullptr, nullptr);
  }
  return CL_INVALID_VALUE;
}

cl_int fill(DeviceBuffer dst, unsigned char byte, std::size_t size) {
  const auto q = queue();
  if (!q) return CL_INVALID_COMMAND_QUEUE;
  return cl_api().clEnqueueFillBuffer(q, dst, &byte, sizeof(byte), 0, size, 0, nullptr, nullptr);
}

cl_int finish() {
  const auto q = queue();
  return q ? cl_api().clFinish(q) : CL_INVALID_COMMAND_QUEUE;
}

cl_int allocate_real(DeviceBuffer* buf, std::size_t n) {
  return allocate(buf, use_fp64() ? n : n / sizeof(double) * sizeof(float));
}

cl_int write_real(DeviceBuffer dst, const double* src, std::size_t n) {
  if (use_fp64()) return copy(dst, src, n, Transfer::Upload);
  try {
    std::vector<float> wire(src, src + n / sizeof(double));
    return copy(dst, wire.data(), wire.size() * sizeof(float), Transfer::Upload);
  } catch (const std::bad_alloc&) {
    return CL_OUT_OF_HOST_MEMORY;
  }
}

cl_int read_real(double* dst, DeviceBuffer src, std::size_t n) {
  if (use_fp64()) return copy(dst, src, n, Transfer::Download);
  try {
    std::vector<float> wire(n / sizeof(double));
    const auto result = copy(wire.data(), src, wire.size() * sizeof(float), Transfer::Download);
    if (result == CL_SUCCESS) std::copy(wire.begin(), wire.end(), dst);
    return result;
  } catch (const std::bad_alloc&) {
    return CL_OUT_OF_HOST_MEMORY;
  }
}

Status buffer_alloc(std::size_t bytes, Buffer* out) {
  if (!out || out->device || !bytes)
    return Status::Err(StatusCode::InvalidArgument, "buffer_alloc requires an empty Buffer and nonzero size");
  if (auto st = init_default_device(); !st) return st;
  auto st = opencl_status(allocate(&out->device, bytes), "clCreateBuffer");
  if (st) out->bytes = bytes;
  return st;
}

Status buffer_upload(Buffer* buf, const void* host, std::size_t bytes) {
  if (!buf || !buf->device || !host || bytes > buf->bytes)
    return Status::Err(StatusCode::InvalidArgument, "invalid buffer upload");
  return opencl_status(copy(buf->device, host, bytes, Transfer::Upload), "clEnqueueWriteBuffer");
}

Status buffer_download(const Buffer& buf, void* host, std::size_t bytes) {
  if (!buf.device || !host || bytes > buf.bytes)
    return Status::Err(StatusCode::InvalidArgument, "invalid buffer download");
  return opencl_status(copy(host, buf.device, bytes, Transfer::Download), "clEnqueueReadBuffer");
}

void buffer_release(Buffer* buf) {
  if (!buf) return;
  release(buf->device);
  *buf = {};
}

} // namespace welvet::opencl
