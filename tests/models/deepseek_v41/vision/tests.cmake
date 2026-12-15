set(DS41_VISION_DIR "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/vision")
set(DS41_CORE_DIR "${PROJECT_SOURCE_DIR}/src/models/deepseek_v41/kernels/core")

add_library(ninfer_ds41_vision STATIC
  "${DS41_VISION_DIR}/preprocess.cpp"
  "${DS41_VISION_DIR}/encode.cpp"
  "${DS41_VISION_DIR}/kernels.cu"
  "${DS41_VISION_DIR}/flash.cu"
  "${DS41_CORE_DIR}/rmsnorm.cu")
ninfer_internal_includes(ninfer_ds41_vision)
ninfer_cuda_archive(ninfer_ds41_vision)
target_link_libraries(ninfer_ds41_vision PUBLIC ninfer_core CUDA::cublas)

# Windows still images go through WIC. Linking ninfer_media_decode also pulls the FFmpeg
# import libraries, and ctest then fails to start (0xC0000135) unless those DLLs are on PATH.
# This CPU test decodes PNG/JPEG only, so it links WIC and the video stub and no CUDA.
if(WIN32)
  ninfer_add_op_test(ninfer_ds41_vision_preprocess_test
    SOURCES
      "${CMAKE_CURRENT_LIST_DIR}/test_preprocess.cpp"
      "${DS41_VISION_DIR}/preprocess.cpp"
      "${PROJECT_SOURCE_DIR}/src/media/decode/decode.cpp"
      "${PROJECT_SOURCE_DIR}/src/media/decode/netpbm.cpp"
      "${PROJECT_SOURCE_DIR}/src/media/decode/orient.cpp"
      "${PROJECT_SOURCE_DIR}/src/media/decode/platform/wic_image.cpp"
      "${PROJECT_SOURCE_DIR}/src/media/decode/video_stub.cpp")
  target_compile_definitions(ninfer_ds41_vision_preprocess_test PRIVATE NINFER_IMAGE_WIC=1)
  target_link_libraries(ninfer_ds41_vision_preprocess_test PRIVATE windowscodecs ole32 oleaut32)
else()
  ninfer_add_op_test(ninfer_ds41_vision_preprocess_test
    SOURCES
      "${CMAKE_CURRENT_LIST_DIR}/test_preprocess.cpp"
      "${DS41_VISION_DIR}/preprocess.cpp"
    LIBRARIES ninfer_media_decode)
endif()

ninfer_add_op_test(ninfer_ds41_vision_encode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_encode.cpp"
  LIBRARIES ninfer_ds41_vision)
