add_library(ninfer_ops_mx STATIC
  "${CMAKE_CURRENT_LIST_DIR}/mx_act_quant.cu"
  "${CMAKE_CURRENT_LIST_DIR}/mx_gemv.cu"
  "${CMAKE_CURRENT_LIST_DIR}/mx_gemm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/mx_prefill_gemm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/mx_moe_decode.cu"
  "${CMAKE_CURRENT_LIST_DIR}/mx_moe_prefill.cu"
  "${CMAKE_CURRENT_LIST_DIR}/mx_moe.cu")
ninfer_internal_includes(ninfer_ops_mx)
ninfer_cuda_archive(ninfer_ops_mx)
target_link_libraries(ninfer_ops_mx PUBLIC ninfer_core CUDA::cuda_driver)
target_link_libraries(ninfer_ops PUBLIC ninfer_ops_mx)
