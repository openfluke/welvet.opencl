#include "welvet/opencl/device.hpp"
#include "runtime.hpp"
#include "embedded_opencl.hpp"

#include <charconv>
#include <cstdlib>
#include <string_view>

namespace welvet::opencl {
namespace {
struct GPU {
  cl_platform_id platform;
  cl_device_id device;
  DeviceInfo info;
};

std::string info_string(cl_device_id gpu, cl_device_info field) {
  const auto& cl = cl_api();
  std::size_t n = 0;
  if (cl.clGetDeviceInfo(gpu, field, 0, nullptr, &n) != CL_SUCCESS || !n) return {};
  std::string text(n, '\0');
  if (cl.clGetDeviceInfo(gpu, field, n, text.data(), nullptr) != CL_SUCCESS) return {};
  if (text.back() == '\0') text.pop_back();
  return text;
}

template <typename T>
T info_value(cl_device_id gpu, cl_device_info field) {
  T value{};
  if (cl_api().clGetDeviceInfo(gpu, field, sizeof(value), &value, nullptr) != CL_SUCCESS)
    return {};
  return value;
}

std::vector<GPU> enumerate_gpus() {
  const auto& cl = cl_api();
  cl_uint n = 0;
  if (cl.clGetPlatformIDs(0, nullptr, &n) != CL_SUCCESS || !n) return {};
  std::vector<cl_platform_id> platforms(n);
  if (cl.clGetPlatformIDs(n, platforms.data(), nullptr) != CL_SUCCESS) return {};
  std::vector<GPU> result;
  for (auto platform : platforms) {
    n = 0;
    if (cl.clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &n) != CL_SUCCESS || !n) continue;
    std::vector<cl_device_id> devices(n);
    if (cl.clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, n, devices.data(), nullptr) != CL_SUCCESS) continue;
    for (auto gpu : devices) {
      if (!(info_value<cl_device_type>(gpu, CL_DEVICE_TYPE) & CL_DEVICE_TYPE_GPU) ||
          !info_value<cl_bool>(gpu, CL_DEVICE_AVAILABLE) ||
          !info_value<cl_bool>(gpu, CL_DEVICE_COMPILER_AVAILABLE)) continue;
      result.push_back({platform, gpu, {
        static_cast<int>(result.size()), info_string(gpu, CL_DEVICE_NAME),
        info_string(gpu, CL_DEVICE_VENDOR), info_string(gpu, CL_DRIVER_VERSION),
        info_string(gpu, CL_DEVICE_VERSION), info_value<cl_ulong>(gpu, CL_DEVICE_GLOBAL_MEM_SIZE),
        info_value<cl_uint>(gpu, CL_DEVICE_MAX_COMPUTE_UNITS),
        info_value<cl_device_fp_config>(gpu, CL_DEVICE_DOUBLE_FP_CONFIG) != 0,
      }});
    }
  }
  return result;
}

struct Runtime {
  cl_context context = nullptr;
  cl_command_queue commands = nullptr;
  cl_program kernels = nullptr;
  DeviceInfo info;
  bool fp64 = false;
  Status status = initialize();
  Status initialize();
  ~Runtime() {
    const auto& cl = cl_api();
    if (kernels) cl.clReleaseProgram(kernels);
    if (commands) cl.clReleaseCommandQueue(commands);
    if (context) cl.clReleaseContext(context);
  }
};

Runtime& runtime() {
  static Runtime gpu;
  return gpu;
}

Status Runtime::initialize() {
  const auto& api = opencl_api();
  if (!api.status) return api.status;
  const auto& cl = api.calls;
  const auto devices = enumerate_gpus();
  if (devices.empty())
    return Status::Err(StatusCode::Unsupported, "no available OpenCL GPU with a kernel compiler");
  unsigned index = 0;
  if (const char* arg = std::getenv("WELVET_OPENCL_DEVICE")) {
    const std::string_view text(arg);
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, index);
    if (parsed.ec != std::errc{} || parsed.ptr != end || index >= devices.size())
      return Status::Err(StatusCode::InvalidArgument, "WELVET_OPENCL_DEVICE is not an available GPU index");
  }
  const auto& gpu = devices[index];
  info = gpu.info;
  fp64 = info.fp64;
  if (const char* arg = std::getenv("WELVET_OPENCL_PRECISION")) {
    const std::string_view mode(arg);
    if (mode == "f32") fp64 = false;
    else if (mode == "f64" && !info.fp64)
      return Status::Err(StatusCode::Unsupported, "selected OpenCL GPU does not support FP64");
    else if (mode != "f64" && mode != "auto")
      return Status::Err(StatusCode::InvalidArgument, "WELVET_OPENCL_PRECISION must be auto, f32, or f64");
  }
  cl_int err;
  const cl_context_properties props[] = {
      CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(gpu.platform), 0};
  context = cl.clCreateContext(props, 1, &gpu.device, nullptr, nullptr, &err);
  if (err != CL_SUCCESS) return opencl_status(err, "clCreateContext");
  commands = cl.clCreateCommandQueue(context, gpu.device, 0, &err);
  if (err != CL_SUCCESS) return opencl_status(err, "clCreateCommandQueue");
  const std::string& embedded = embedded_opencl_source();
  const char* source = embedded.c_str();
  kernels = cl.clCreateProgramWithSource(context, 1, &source, nullptr, &err);
  if (err != CL_SUCCESS) return opencl_status(err, "clCreateProgramWithSource");
  const char* options = fp64 ? "-cl-std=CL1.2 -DWELVET_FP64=1"
                             : "-cl-std=CL1.2 -DWELVET_FP64=0 -cl-single-precision-constant";
  err = cl.clBuildProgram(kernels, 1, &gpu.device, options, nullptr, nullptr);
  if (err == CL_SUCCESS) return Status::Ok();
  std::size_t n = 0;
  cl.clGetProgramBuildInfo(kernels, gpu.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
  std::string log(n, '\0');
  if (n) {
    cl.clGetProgramBuildInfo(kernels, gpu.device, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
    if (log.back() == '\0') log.pop_back();
  }
  return Status::Err(StatusCode::Internal, "clBuildProgram on " + info.name + ": " + log);
}
} // namespace

Status opencl_status(cl_int err, const char* action) {
  if (err == CL_SUCCESS) return Status::Ok();
  return Status::Err(StatusCode::Internal, std::string(action) + ": OpenCL error " + std::to_string(err));
}

Status init_default_device() { return runtime().status; }
bool available() { return static_cast<bool>(runtime().status); }
bool use_fp64() { return runtime().fp64; }
cl_command_queue queue() { return available() ? runtime().commands : nullptr; }
cl_program program() { return available() ? runtime().kernels : nullptr; }
cl_context context() { return available() ? runtime().context : nullptr; }

Status default_device_info(DeviceInfo* out) {
  if (!out) return Status::Err(StatusCode::InvalidArgument, "null DeviceInfo");
  if (!available()) return runtime().status;
  *out = runtime().info;
  return Status::Ok();
}

std::vector<DeviceInfo> list_devices() {
  if (!opencl_api().status) return {};
  std::vector<DeviceInfo> info;
  for (const auto& gpu : enumerate_gpus()) info.push_back(gpu.info);
  return info;
}

std::string runtime_identity() {
  if (!available()) return "opencl:unavailable:" + runtime().status.message;
  const auto& d = runtime().info;
  return "opencl:" + d.vendor + ":" + d.name + ":gpu=" + std::to_string(d.index) +
         ":driver=" + d.driver + ":precision=" + (use_fp64() ? "f64" : "f32");
}
} // namespace welvet::opencl
