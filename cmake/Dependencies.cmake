find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Windows still images use WIC and do not need FFmpeg. Video does. Linux still
# images keep using FFmpeg, so those libraries stay required there even when
# NINFER_ENABLE_VIDEO is OFF.
if(WIN32)
  set(_ninfer_ffmpeg_libs_present OFF)
  if(EXISTS "${PROJECT_SOURCE_DIR}/ffmpeg/include/libavcodec/avcodec.h")
    set(_ninfer_ffmpeg_libs_present ON)
  endif()
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FFMPEG IMPORTED_TARGET
    libavformat libavcodec libavutil libswscale)
  if(NOT FFMPEG_FOUND)
    message(FATAL_ERROR
      "Linux image decoding requires FFmpeg (libavformat libavcodec libavutil libswscale)")
  endif()
  set(_ninfer_ffmpeg_libs_present ON)
endif()
option(NINFER_ENABLE_VIDEO
  "Decode video with FFmpeg. Windows still images use WIC either way."
  ${_ninfer_ffmpeg_libs_present})
if(NINFER_ENABLE_VIDEO AND NOT _ninfer_ffmpeg_libs_present)
  message(FATAL_ERROR
    "NINFER_ENABLE_VIDEO=ON requires FFmpeg. On Windows, place the shared LGPL build in ffmpeg/.")
endif()
message(STATUS "NINFER_ENABLE_VIDEO=${NINFER_ENABLE_VIDEO}")
if(WIN32 AND NINFER_ENABLE_VIDEO)
  # FFmpeg LGPL shared binaries live in ffmpeg/ (see scripts/build.cmd).
  add_library(PkgConfig::FFMPEG INTERFACE IMPORTED GLOBAL)
  target_include_directories(PkgConfig::FFMPEG INTERFACE
    "${PROJECT_SOURCE_DIR}/ffmpeg/include")
  target_link_directories(PkgConfig::FFMPEG INTERFACE
    "${PROJECT_SOURCE_DIR}/ffmpeg/lib")
  target_link_libraries(PkgConfig::FFMPEG INTERFACE
    avcodec avformat avutil swscale swresample)
endif()

# Repository-pinned header dependencies. No configure-time downloads.
add_library(ninfer::json INTERFACE IMPORTED GLOBAL)
target_include_directories(ninfer::json INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party)

# Source base for the custom-template frontend; consumers will link it explicitly.
add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)

# CPU grammar source base; consumers will link it explicitly.
add_subdirectory(third_party/xgrammar EXCLUDE_FROM_ALL)

if(NINFER_BUILD_PRODUCT_SUPPORT)
  # Media acquisition uses CURLOPT_PROTOCOLS_STR and CURLOPT_REDIR_PROTOCOLS_STR,
  # introduced in libcurl 7.85 (not merely the version of the maintainer environment).
  # Optional. Windows without libcurl fetches remote media with WinHTTP. Linux requires libcurl.
  # Data-URL images work in either case.
  if(NOT MSVC)
    pkg_check_modules(LIBCURL REQUIRED IMPORTED_TARGET libcurl>=7.85)
  else()
    find_package(CURL 7.85)
  endif()
  add_library(ninfer::httplib INTERFACE IMPORTED GLOBAL)
  target_include_directories(ninfer::httplib INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
  add_subdirectory(third_party/spdlog)
endif()
