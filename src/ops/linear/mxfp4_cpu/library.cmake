set(mx_cpu_dir "${CMAKE_CURRENT_LIST_DIR}")
add_library(ninfer_ops_mx_cpu STATIC
  "${mx_cpu_dir}/mxfp4_cpu_ref.cpp"
  "${mx_cpu_dir}/mxfp4_cpu_dispatch.cpp"
  "${mx_cpu_dir}/mxfp4_cpu_avx2.cpp"
  "${mx_cpu_dir}/mxfp4_cpu_avx512.cpp"
  "${mx_cpu_dir}/mxfp4_cpu_quant_avx512.cpp"
  "${mx_cpu_dir}/mxfp4_cpu_amx.cpp"
  "${mx_cpu_dir}/mxfp4_cpu_pool.cpp")
ninfer_internal_includes(ninfer_ops_mx_cpu)
target_link_libraries(ninfer_ops_mx_cpu PUBLIC ninfer_core)
target_link_libraries(ninfer_ops PUBLIC ninfer_ops_mx_cpu)

if(MSVC)
  set_source_files_properties("${mx_cpu_dir}/mxfp4_cpu_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(
    "${mx_cpu_dir}/mxfp4_cpu_avx512.cpp"
    "${mx_cpu_dir}/mxfp4_cpu_quant_avx512.cpp"
    "${mx_cpu_dir}/mxfp4_cpu_amx.cpp"
    PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
else()
  set_source_files_properties("${mx_cpu_dir}/mxfp4_cpu_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties("${mx_cpu_dir}/mxfp4_cpu_avx512.cpp"
    "${mx_cpu_dir}/mxfp4_cpu_quant_avx512.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vbmi;-mavx512bf16")
  set_source_files_properties("${mx_cpu_dir}/mxfp4_cpu_amx.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vbmi;-mavx512bf16;-mamx-tile;-mamx-bf16")
endif()
