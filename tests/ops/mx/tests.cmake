ninfer_add_op_test(ninfer_mx_gpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mx_gpu.cpp"
  LIBRARIES ninfer_ops_mx)
ninfer_add_op_test(ninfer_mx_prefill_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mx_prefill.cpp"
  LIBRARIES ninfer_ops_mx)
ninfer_add_op_test(ninfer_mx_moe_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mx_moe.cpp"
  LIBRARIES ninfer_ops_mx)
ninfer_add_op_test(ninfer_mx_moe_prefill_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mx_moe_prefill.cu"
  LIBRARIES ninfer_ops_mx)
