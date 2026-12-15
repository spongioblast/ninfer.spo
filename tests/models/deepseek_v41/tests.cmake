ninfer_add_op_test(ninfer_ds41_engine_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine.cpp"
  LIBRARIES ninfer_serve ninfer_product_logging ws2_32)
target_include_directories(ninfer_ds41_engine_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/models/deepseek_v41/support")

foreach(deepseek_part kernels_core kernels_attention engram execution vision)
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/${deepseek_part}/tests.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/${deepseek_part}/tests.cmake")
  endif()
endforeach()
