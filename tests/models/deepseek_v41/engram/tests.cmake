ninfer_add_test(ninfer_ds41_engram_hash_test
  SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/test_hash.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram/hash.cpp"
    "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/engram/gather.cpp")
set_tests_properties(ninfer_ds41_engram_hash_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_op_test(ninfer_ds41_engram_gpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram_gpu.cpp"
  LIBRARIES ninfer_ds41_w4a)
