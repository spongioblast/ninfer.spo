set(DS41_CORE_DIR "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/kernels/core")

add_library(ninfer_ds41_w4a STATIC
  "${DS41_CORE_DIR}/rmsnorm.cu"
  "${DS41_CORE_DIR}/hc.cu"
  "${DS41_CORE_DIR}/router.cu"
  "${DS41_CORE_DIR}/head.cu"
  "${DS41_CORE_DIR}/engram.cu")
ninfer_internal_includes(ninfer_ds41_w4a)
ninfer_cuda_archive(ninfer_ds41_w4a)
target_link_libraries(ninfer_ds41_w4a PUBLIC ninfer_core)

ninfer_add_op_test(ninfer_ds41_core_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_core.cpp"
  LIBRARIES ninfer_ds41_w4a)
