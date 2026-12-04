add_library(ninfer_media_decode STATIC
  decode/decode.cpp
  decode/netpbm.cpp
  decode/orient.cpp
)
ninfer_internal_includes(ninfer_media_decode)

if(WIN32)
  target_sources(ninfer_media_decode PRIVATE decode/platform/wic_image.cpp)
  target_link_libraries(ninfer_media_decode PRIVATE windowscodecs ole32 oleaut32)
  target_compile_definitions(ninfer_media_decode PUBLIC NINFER_IMAGE_WIC=1)
endif()

# Linux links FFmpeg for still images even when video is disabled.
if(NINFER_ENABLE_VIDEO OR NOT WIN32)
  target_sources(ninfer_media_decode PRIVATE decode/ffmpeg_media.cpp)
  target_link_libraries(ninfer_media_decode PRIVATE PkgConfig::FFMPEG)
endif()
if(NINFER_ENABLE_VIDEO)
  target_compile_definitions(ninfer_media_decode PUBLIC NINFER_HAVE_FFMPEG=1)
else()
  target_sources(ninfer_media_decode PRIVATE decode/video_stub.cpp)
endif()
