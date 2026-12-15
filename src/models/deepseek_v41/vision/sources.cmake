target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/preprocess.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/encode.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/flash.cu")

target_link_libraries(ninfer_model_runtime PRIVATE CUDA::cublas)
