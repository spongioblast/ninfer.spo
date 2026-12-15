set(DS41_ROOT "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41")
set(DS41_ATTN "${DS41_ROOT}/kernels/attention")

add_library(ninfer_ds41_w4c STATIC
  "${DS41_ROOT}/config.cpp"
  "${DS41_ROOT}/load/load.cpp"
  "${DS41_ROOT}/execution/state.cpp"
  "${DS41_ROOT}/execution/elem.cu"
  "${DS41_ROOT}/execution/gemm.cu"
  "${DS41_ROOT}/execution/experts.cu"
  "${DS41_ROOT}/execution/rollback.cu"
  "${DS41_ROOT}/execution/cold_slab.cpp"
  "${DS41_ROOT}/execution/hybrid.cu"
  "${DS41_ROOT}/execution/hybrid_prefill.cu"
  "${DS41_ROOT}/execution/hybrid_lift.cu"
  "${DS41_ROOT}/execution/hybrid_swap.cu"
  "${DS41_ROOT}/execution/routing_stats.cpp"
  "${DS41_ROOT}/execution/placement.cpp"
  "${DS41_ROOT}/execution/embed_host.cpp"
  "${DS41_ROOT}/execution/image_span.cu"
  "${DS41_ROOT}/execution/attention_step.cu"
  "${DS41_ROOT}/execution/forward.cu"
  "${DS41_ROOT}/execution/dspark.cu"
  "${DS41_ROOT}/engram/hash.cpp"
  "${DS41_ROOT}/engram/gather.cpp"
  "${DS41_ROOT}/engram/disk.cpp"
  "${DS41_ROOT}/vision/encode.cpp"
  "${DS41_ROOT}/vision/kernels.cu"
  "${DS41_ROOT}/vision/flash.cu"
  "${DS41_ROOT}/kernels/core/rmsnorm.cu"
  "${DS41_ATTN}/rope.cu"
  "${DS41_ATTN}/window.cu"
  "${DS41_ATTN}/compressor.cu"
  "${DS41_ATTN}/indexer_score.cu"
  "${DS41_ATTN}/indexer_select.cu"
  "${DS41_ATTN}/sparse.cu"
  "${DS41_ATTN}/sparse_prefill.cu"
  "${DS41_ATTN}/dspark.cu")
ninfer_internal_includes(ninfer_ds41_w4c)
ninfer_cuda_archive(ninfer_ds41_w4c)
target_link_libraries(ninfer_ds41_w4c PUBLIC ninfer_ds41_w4a ninfer_ops_mx ninfer_ops_mx_cpu ninfer_artifact ninfer_core CUDA::cublas)

ninfer_add_op_test(ninfer_ds41_tiny_parity_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tiny_parity.cpp"
  LIBRARIES ninfer_ds41_w4c)
target_include_directories(ninfer_ds41_tiny_parity_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/models/deepseek_v41/support")

ninfer_add_op_test(ninfer_ds41_hybrid_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_hybrid.cpp"
  LIBRARIES ninfer_ds41_w4c)
target_include_directories(ninfer_ds41_hybrid_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/models/deepseek_v41/support")

ninfer_add_op_test(ninfer_ds41_moe_perf_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_perf.cpp"
  LIBRARIES ninfer_ds41_w4c)

ninfer_add_op_test(ninfer_ds41_vision_span_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_span.cpp"
  LIBRARIES ninfer_ds41_w4c)

ninfer_add_op_test(ninfer_ds41_engram_disk_test
  SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/test_engram_disk.cpp"
    "${DS41_ROOT}/engram/disk.cpp"
    "${DS41_ROOT}/engram/gather.cpp"
  LIBRARIES ninfer_artifact ninfer_core)

ninfer_add_op_test(ninfer_ds41_placement_test
  SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/test_placement.cpp"
    "${DS41_ROOT}/execution/placement.cpp"
    "${DS41_ROOT}/execution/routing_stats.cpp"
  LIBRARIES ninfer_artifact ninfer_core)
