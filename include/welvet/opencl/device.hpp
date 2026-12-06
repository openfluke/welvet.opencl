#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "welvet/status.hpp"

namespace welvet::opencl {

struct DeviceInfo {
  int index = -1;
  std::string name;
  std::string vendor;
  std::string driver;
  std::string version;
  std::uint64_t total_global_mem = 0;
  unsigned compute_units = 0;
  bool fp64 = false;
};

// GPU devices only. The first call selects a process-wide device.
Status init_default_device();
bool available();
Status default_device_info(DeviceInfo* out);
std::vector<DeviceInfo> list_devices();
std::string runtime_identity();

} // namespace welvet::opencl
