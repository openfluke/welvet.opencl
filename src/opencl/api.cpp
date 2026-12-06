#include "api.hpp"

#ifdef WELVET_OPENCL_DYNAMIC
#include <cstdlib>
#include <dlfcn.h>
#include <initializer_list>
#include <string>
#endif

namespace welvet::opencl {
namespace {

#ifdef WELVET_OPENCL_DYNAMIC
struct Library {
  void* handle = nullptr;
  OpenCLApi api = load();

  Library() = default;
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
  ~Library() { if (handle) dlclose(handle); }

  OpenCLApi load() {
    OpenCLApi result;
    const char* name = nullptr;
    std::string errors;
    const auto try_open = [&](const char* path) {
      handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
      if (handle) {
        name = path;
        return true;
      }
      const char* error = dlerror();
      if (!errors.empty()) errors += "; ";
      errors += std::string(path) + ": " + (error ? error : "dlopen failed");
      return false;
    };

    if (const char* path = std::getenv("WELVET_OPENCL_DRIVER_LIBRARY"); path && *path) {
      try_open(path);
    } else {
#ifdef __ANDROID__
      try_open("libOpenCL.so");
#else
      for (const char* candidate : {"libOpenCL.so.1", "libOpenCL.so"})
        if (try_open(candidate)) break;
#endif
    }
    if (!handle) {
      result.status = Status::Err(StatusCode::Unsupported, "cannot load OpenCL: " + errors);
      return result;
    }

#define WELVET_LOAD_CL(symbol)                                                           \
    result.calls.symbol = reinterpret_cast<decltype(result.calls.symbol)>(dlsym(handle, #symbol)); \
    if (!result.calls.symbol)                                                           \
      return {{}, Status::Err(StatusCode::Unsupported,                                    \
                              std::string(name) + ": missing OpenCL symbol " #symbol)};
    WELVET_OPENCL_FUNCTIONS(WELVET_LOAD_CL)
#undef WELVET_LOAD_CL
    result.status = Status::Ok();
    return result;
  }
};
#endif

} // namespace

const OpenCLApi& opencl_api() {
#ifdef WELVET_OPENCL_DYNAMIC
  // Runtime initialization accesses this singleton before a context is created,
  // keeping the loaded driver alive through teardown of queues and programs.
  static const Library library;
  return library.api;
#else
#define WELVET_LINK_CL(name) &::name,
  static const OpenCLApi api{{WELVET_OPENCL_FUNCTIONS(WELVET_LINK_CL)}, Status::Ok()};
#undef WELVET_LINK_CL
  return api;
#endif
}

} // namespace welvet::opencl
