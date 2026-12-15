ninfer_add_op_test(ninfer_ds41_attention_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attention.cpp"
  LIBRARIES ninfer_model_runtime)
target_include_directories(ninfer_ds41_attention_kernels_test PRIVATE ${CUDAToolkit_INCLUDE_DIRS})

ninfer_add_op_test(ninfer_ds41_attention_perf_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_perf.cpp"
  LIBRARIES ninfer_model_runtime)
target_include_directories(ninfer_ds41_attention_perf_test PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
