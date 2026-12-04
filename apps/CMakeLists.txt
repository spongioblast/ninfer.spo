# One executable. The git sha is read on every build, not only at configure time.
# The script rewrites the generated source only when the text changed.
set(NINFER_VERSION_CPP "${CMAKE_BINARY_DIR}/generated/ninfer_version.cpp")
if(NOT EXISTS "${NINFER_VERSION_CPP}")
  file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/generated")
  file(WRITE "${NINFER_VERSION_CPP}"
"#include \"ninfer_spo/version.h\"

namespace ninfer::app {

const char* version_string() {
    return \"ninfer-spo ${PROJECT_VERSION} (unknown)\";
}

} // namespace ninfer::app
")
endif()

add_custom_target(ninfer_stamp_version ALL
  COMMAND ${CMAKE_COMMAND}
          -DOUT=${NINFER_VERSION_CPP}
          -DSRC=${CMAKE_SOURCE_DIR}
          -DNINFER_VERSION=${PROJECT_VERSION}
          -P ${CMAKE_SOURCE_DIR}/cmake/StampVersion.cmake
  BYPRODUCTS ${NINFER_VERSION_CPP}
  COMMENT "Stamping ninfer version"
  VERBATIM)
set_source_files_properties("${NINFER_VERSION_CPP}" PROPERTIES GENERATED TRUE)

add_executable(ninfer-spo
  ninfer_spo/main.cpp
  ${NINFER_VERSION_CPP}
  cli/main.cpp
  cli/options.cpp
  serve/main.cpp
  perplexity/main.cpp
  perplexity/corpus.cpp
  perplexity/evaluation.cpp)
ninfer_internal_includes(ninfer-spo)
target_include_directories(ninfer-spo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ninfer-spo PRIVATE
  ninfer_engine
  ninfer_product_logging
  ninfer_product_prompt_input
  ninfer_serve
  ninfer::json)
add_dependencies(ninfer-spo ninfer_stamp_version)
