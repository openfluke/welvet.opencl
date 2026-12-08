cmake_minimum_required(VERSION 3.20)
project(welvet_opencl VERSION 0.79 LANGUAGES CXX)

include(GNUInstallDirs)
include(CTest)

if(CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android)$")
  # Khronos C headers are architecture-independent. Neither the host nor the
  # NDK needs a link-time OpenCL library for these targets.
  find_path(OpenCL_INCLUDE_DIR NAMES CL/cl.h
    HINTS "${CMAKE_CURRENT_SOURCE_DIR}/.deps/OpenCL-Headers"
    NO_CMAKE_FIND_ROOT_PATH)
  if(NOT OpenCL_INCLUDE_DIR)
    include(FetchContent)
    if(POLICY CMP0135)
      cmake_policy(SET CMP0135 NEW)
    endif()
    FetchContent_Declare(welvet_opencl_headers
      URL https://codeload.github.com/KhronosGroup/OpenCL-Headers/tar.gz/refs/tags/v2025.07.22
      URL_HASH SHA256=98f0a3ea26b4aec051e533cb1750db2998ab8e82eda97269ed6efe66ec94a240
      SOURCE_SUBDIR CL)
    FetchContent_MakeAvailable(welvet_opencl_headers)
    set(OpenCL_INCLUDE_DIR "${welvet_opencl_headers_SOURCE_DIR}")
  endif()
  set(welvet_opencl_dynamic ON)
else()
  find_package(OpenCL 1.2 REQUIRED)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(WELVET_BUILD_SHARED "Build the native C ABI as a shared library" ON)
option(WELVET_BUILD_TOOLS "Build the parity wire tool" ON)
option(WELVET_BUILD_EXAMPLES "Build the OpenCL GPU smoke example" ON)

file(GLOB kernel_files CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cl")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${kernel_files})
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/kernels/engine.cl" kernel_source)
list(REMOVE_ITEM kernel_files "${CMAKE_CURRENT_SOURCE_DIR}/kernels/engine.cl")
foreach(kernel IN LISTS kernel_files)
  file(READ "${kernel}" kernel_part)
  string(APPEND kernel_source "\n${kernel_part}\n")
endforeach()
set(_embedded_opencl_hpp "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_opencl.hpp")
if(MSVC)
  # MSVC rejects a single >16 KiB raw string; chunk with the small helper script.
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_kernels.cl" "${kernel_source}")
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_opencl_kernels.py"
      "${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_kernels.cl"
      "${_embedded_opencl_hpp}"
    COMMAND_ERROR_IS_FATAL ANY)
else()
  file(CONFIGURE OUTPUT "${_embedded_opencl_hpp}" CONTENT
    "#pragma once\n#include <string>\n\ninline const std::string& embedded_opencl_source() {\n  static const std::string source = R\"welvetcl(\n@kernel_source@\n)welvetcl\";\n  return source;\n}\n"
    @ONLY)
endif()

file(GLOB_RECURSE engine_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
add_library(welvet_opencl_objects OBJECT ${engine_sources})
target_compile_definitions(welvet_opencl_objects PRIVATE
  CL_TARGET_OPENCL_VERSION=120 WELVET_VERSION="${PROJECT_VERSION}")
if(WELVET_BUILD_SHARED)
  target_compile_definitions(welvet_opencl_objects PRIVATE WELVET_BUILD_SHARED WELVET_EXPORTS)
endif()
target_include_directories(welvet_opencl_objects PUBLIC include PRIVATE src "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(welvet_opencl_dynamic)
  target_include_directories(welvet_opencl_objects SYSTEM PRIVATE "${OpenCL_INCLUDE_DIR}")
  target_compile_definitions(welvet_opencl_objects PRIVATE WELVET_OPENCL_DYNAMIC)
  target_link_libraries(welvet_opencl_objects PUBLIC ${CMAKE_DL_LIBS})
else()
  target_link_libraries(welvet_opencl_objects PUBLIC OpenCL::OpenCL)
endif()
set_target_properties(welvet_opencl_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)

function(welvet_fp_options target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -ffp-contract=off)
  elseif(MSVC)
    target_compile_options(${target} PRIVATE /fp:strict)
  endif()
endfunction()
welvet_fp_options(welvet_opencl_objects)

if(WELVET_BUILD_SHARED)
  add_library(welvet_opencl SHARED)
  target_compile_definitions(welvet_opencl INTERFACE WELVET_BUILD_SHARED)
  if(WIN32)
    set_target_properties(welvet_opencl PROPERTIES PREFIX "lib" OUTPUT_NAME "welvet_opencl")
  endif()
else()
  add_library(welvet_opencl STATIC)
endif()
target_link_libraries(welvet_opencl PRIVATE welvet_opencl_objects)
target_include_directories(welvet_opencl PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
add_library(welvet::opencl ALIAS welvet_opencl)

function(welvet_link_tool target)
  # Link the C++ object API directly where a shared DLL only exports C symbols.
  if(WIN32)
    target_link_libraries(${target} PRIVATE welvet_opencl_objects)
  else()
    target_link_libraries(${target} PRIVATE welvet_opencl)
    if(UNIX AND NOT APPLE)
      set_target_properties(${target} PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
    endif()
  endif()
  welvet_fp_options(${target})
endfunction()

if(WELVET_BUILD_TOOLS)
  add_executable(welvet_dense_fwd tools/dense_fwd/main.cpp tools/dense_fwd/volume_fwd.cpp
                 tools/dense_fwd/stepbp_wires.cpp)
  welvet_link_tool(welvet_dense_fwd)
  install(TARGETS welvet_dense_fwd RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
if(WELVET_BUILD_EXAMPLES)
  add_executable(example_opencl_smoke examples/opencl_smoke/main.cpp)
  welvet_link_tool(example_opencl_smoke)
  if(BUILD_TESTING)
    add_test(NAME opencl_gpu_auto COMMAND example_opencl_smoke)
    set_tests_properties(opencl_gpu_auto PROPERTIES ENVIRONMENT "WELVET_OPENCL_PRECISION=auto")
    add_test(NAME opencl_gpu_fp32 COMMAND example_opencl_smoke)
    set_tests_properties(opencl_gpu_fp32 PROPERTIES ENVIRONMENT "WELVET_OPENCL_PRECISION=f32")
    add_test(NAME opencl_invalid_device COMMAND example_opencl_smoke)
    set_tests_properties(opencl_invalid_device PROPERTIES
      ENVIRONMENT "WELVET_OPENCL_DEVICE=invalid" WILL_FAIL TRUE)
    if(welvet_opencl_dynamic AND NOT CMAKE_CROSSCOMPILING)
      set(expect_init_error "${CMAKE_CURRENT_SOURCE_DIR}/tests/expect_opencl_init_error.cmake")
      add_test(NAME opencl_missing_library COMMAND "${CMAKE_COMMAND}"
        "-Dsmoke=$<TARGET_FILE:example_opencl_smoke>"
        "-Ddriver=${CMAKE_CURRENT_BINARY_DIR}/not-a-driver/libOpenCL.so"
        "-Dexpected=cannot load OpenCL" -P "${expect_init_error}")
      if(WELVET_BUILD_SHARED)
        add_test(NAME opencl_missing_symbol COMMAND "${CMAKE_COMMAND}"
          "-Dsmoke=$<TARGET_FILE:example_opencl_smoke>"
          "-Ddriver=$<TARGET_FILE:welvet_opencl>"
          "-Dexpected=missing OpenCL symbol clGetPlatformIDs" -P "${expect_init_error}")
      endif()
    endif()
  endif()
endif()

install(TARGETS welvet_opencl ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
