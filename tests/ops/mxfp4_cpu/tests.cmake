ninfer_add_test(ninfer_mxfp4_cpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mxfp4_cpu.cpp"
  LIBRARIES ninfer_ops_mx_cpu)

add_executable(ninfer_mxfp4_cpu_bench "${CMAKE_CURRENT_LIST_DIR}/bench_mxfp4_cpu.cpp")
ninfer_test_includes(ninfer_mxfp4_cpu_bench)
target_link_libraries(ninfer_mxfp4_cpu_bench PRIVATE ninfer_ops_mx_cpu)
if(WIN32)
    target_link_libraries(ninfer_mxfp4_cpu_bench PRIVATE advapi32)
endif()
