#pragma once

#include "api.hpp"
#include "welvet/opencl/buffer.hpp"

namespace welvet::opencl {

Status opencl_status(cl_int err, const char* action);
bool use_fp64();
cl_context context();
cl_command_queue queue();
cl_program program();

enum class Transfer { Upload, Download, Device };
cl_int allocate(DeviceBuffer* buf, std::size_t size);
void release(DeviceBuffer buf);
cl_int copy(void* dst, const void* src, std::size_t size, Transfer direction);
cl_int fill(DeviceBuffer dst, unsigned char byte, std::size_t size);
cl_int finish();

// Host wide buffers carry doubles. On a GPU without FP64, convert only the
// device wire; the C++ engine keeps its original storage codec and ABI.
cl_int allocate_real(DeviceBuffer* buf, std::size_t double_bytes);
cl_int write_real(DeviceBuffer dst, const double* src, std::size_t double_bytes);
cl_int read_real(double* dst, DeviceBuffer src, std::size_t double_bytes);

template <typename T>
cl_int set_arg(cl_kernel kernel, cl_uint index, const T& value) {
  return cl_api().clSetKernelArg(kernel, index, sizeof(value), &value);
}

inline cl_int set_arg(cl_kernel kernel, cl_uint index, const double& value) {
  if (use_fp64()) return cl_api().clSetKernelArg(kernel, index, sizeof(value), &value);
  const cl_float narrow = static_cast<cl_float>(value);
  return cl_api().clSetKernelArg(kernel, index, sizeof(narrow), &narrow);
}

template <typename... Args>
cl_int enqueue(const char* name, std::size_t work, const Args&... args) {
  const auto compiled = program();
  if (!compiled) return CL_INVALID_PROGRAM;
  if (work == 0) return CL_INVALID_GLOBAL_WORK_SIZE;
  const auto& cl = cl_api();
  cl_int result;
  cl_kernel kernel = cl.clCreateKernel(compiled, name, &result);
  if (result != CL_SUCCESS) return result;
  cl_uint i = 0;
  ((result == CL_SUCCESS ? result = set_arg(kernel, i++, args) : result), ...);
  if (result == CL_SUCCESS) {
    // Let each driver choose a valid work-group size; the kernels don't rely on
    // shared local storage or a fixed group size.
    result = cl.clEnqueueNDRangeKernel(queue(), kernel, 1, nullptr, &work, nullptr, 0, nullptr, nullptr);
  }
  cl.clReleaseKernel(kernel);
  return result;
}

} // namespace welvet::opencl
