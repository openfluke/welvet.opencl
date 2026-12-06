execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env "WELVET_OPENCL_DRIVER_LIBRARY=${driver}" "${smoke}"
  RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
string(FIND "${error}" "${expected}" match)
if(NOT result STREQUAL "1" OR match EQUAL -1)
  message(FATAL_ERROR "Expected exit 1 and '${expected}', got '${result}':\n${output}${error}")
endif()
