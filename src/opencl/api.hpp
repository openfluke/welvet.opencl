#pragma once

#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include "welvet/status.hpp"

namespace welvet::opencl {

// Required OpenCL 1.2 entry points; use the Khronos prototypes for calling
// conventions and platform-specific types.
#define WELVET_OPENCL_FUNCTIONS(X) \
  X(clGetPlatformIDs)             \
  X(clGetDeviceIDs)               \
  X(clGetDeviceInfo)              \
  X(clCreateContext)              \
  X(clReleaseContext)             \
  X(clCreateCommandQueue)         \
  X(clGetCommandQueueInfo)        \
  X(clReleaseCommandQueue)        \
  X(clCreateProgramWithSource)    \
  X(clBuildProgram)               \
  X(clGetProgramBuildInfo)        \
  X(clReleaseProgram)             \
  X(clCreateKernel)               \
  X(clSetKernelArg)               \
  X(clEnqueueNDRangeKernel)        \
  X(clReleaseKernel)              \
  X(clCreateBuffer)               \
  X(clReleaseMemObject)           \
  X(clEnqueueWriteBuffer)         \
  X(clEnqueueReadBuffer)          \
  X(clEnqueueCopyBuffer)          \
  X(clEnqueueFillBuffer)          \
  X(clFinish)

struct OpenCLFunctions {
#define WELVET_DECLARE_CL(name) decltype(&::name) name = nullptr;
  WELVET_OPENCL_FUNCTIONS(WELVET_DECLARE_CL)
#undef WELVET_DECLARE_CL
};

struct OpenCLApi {
  OpenCLFunctions calls;
  Status status;
};

const OpenCLApi& opencl_api();

inline const OpenCLFunctions& cl_api() { return opencl_api().calls; }

} // namespace welvet::opencl
