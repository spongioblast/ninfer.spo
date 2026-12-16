file(TO_CMAKE_PATH
  "${PROJECT_SOURCE_DIR}/../../tmp/refs/deepseek-official"
  DEEPSEEK_OFFICIAL_ROOT)

set(DEEPSEEK_FRONTEND_TESTS
  ninfer_deepseek_v41_tokenizer_test
  ninfer_deepseek_v41_prompt_test
  ninfer_deepseek_v41_output_test
  ninfer_deepseek_v41_constraint_test
  ninfer_deepseek_v41_images_test
)

foreach(test IN LISTS DEEPSEEK_FRONTEND_TESTS)
  string(REPLACE "ninfer_deepseek_v41_" "" stem ${test})
  string(REPLACE "_test" "" stem ${stem})
  ninfer_add_test(${test}
    NEEDS_SOURCE_DIR
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/frontend/test_${stem}.cpp"
    LIBRARIES ninfer_model_runtime ninfer::json)
  target_compile_definitions(${test} PRIVATE
    NINFER_DEEPSEEK_OFFICIAL="${DEEPSEEK_OFFICIAL_ROOT}")
  # The official tokenizer and config are a local checkout, not part of the repository (CI has none).
  if(NOT EXISTS "${DEEPSEEK_OFFICIAL_ROOT}/tokenizer.json")
    set_tests_properties(${test} PROPERTIES DISABLED TRUE)
  endif()
endforeach()
