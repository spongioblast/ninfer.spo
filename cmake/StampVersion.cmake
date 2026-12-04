# Build-time version stamp. Run with:
#   cmake -DOUT=<file> -DSRC=<repo> -DNINFER_VERSION=<x.y.z> -P cmake/StampVersion.cmake
# Rewrites the generated source only when its text changed, so a clean tree does not relink.

if(NOT DEFINED OUT OR NOT DEFINED SRC OR NOT DEFINED NINFER_VERSION)
  message(FATAL_ERROR "StampVersion.cmake requires -DOUT, -DSRC, and -DNINFER_VERSION")
endif()

set(sha "unknown")
execute_process(
  COMMAND git rev-parse --short HEAD
  WORKING_DIRECTORY "${SRC}"
  OUTPUT_VARIABLE sha_out
  ERROR_VARIABLE git_error
  RESULT_VARIABLE git_rc
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_STRIP_TRAILING_WHITESPACE)
if(git_rc EQUAL 0 AND NOT sha_out STREQUAL "")
  set(sha "${sha_out}")
  execute_process(
    COMMAND git status --porcelain --untracked-files=no
    WORKING_DIRECTORY "${SRC}"
    OUTPUT_VARIABLE dirty_out
    RESULT_VARIABLE dirty_rc
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(dirty_rc EQUAL 0 AND NOT dirty_out STREQUAL "")
    string(APPEND sha "-dirty")
  endif()
endif()

set(version_text "${NINFER_VERSION}")
string(REPLACE "\\" "\\\\" version_text "${version_text}")
string(REPLACE "\"" "\\\"" version_text "${version_text}")
set(sha_text "${sha}")
string(REPLACE "\\" "\\\\" sha_text "${sha_text}")
string(REPLACE "\"" "\\\"" sha_text "${sha_text}")

set(content "#include \"ninfer_spo/version.h\"

namespace ninfer::app {

const char* version_string() {
    return \"ninfer-spo ${version_text} (${sha_text})\";
}

} // namespace ninfer::app
")

get_filename_component(out_dir "${OUT}" DIRECTORY)
file(MAKE_DIRECTORY "${out_dir}")
set(staged "${OUT}.tmp")
file(WRITE "${staged}" "${content}")
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${staged}" "${OUT}"
  RESULT_VARIABLE copy_rc)
file(REMOVE "${staged}")
if(NOT copy_rc EQUAL 0)
  message(FATAL_ERROR "StampVersion.cmake could not update ${OUT}")
endif()
