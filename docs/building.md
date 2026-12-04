# Building

The build compiles SASS for `sm_120a` only (`CMAKE_CUDA_ARCHITECTURES=120a-real`, no PTX). CMake is 3.28 or newer, the host language is C++20, and the CUDA language standard is C++20. CMake does not pin a CUDA toolkit version. Ninja is the generator. There is no install step. Run the binaries from the build tree. Release CUDA fatbins are size-compressed. `-lineinfo` is off unless `NINFER_CUDA_LINEINFO` is ON.

Windows decodes still images with the Windows Imaging Component and does not ship FFmpeg DLLs for that. Binary PPM and PGM are read by ninfer itself on every platform. Video decoding is `NINFER_ENABLE_VIDEO` (default ON when `ffmpeg/` is present on Windows, or when pkg-config finds FFmpeg on Linux). That option links `avcodec`, `avformat`, `avutil`, `swscale`, and `swresample`, and the Windows build copies those DLLs from `ffmpeg/bin` next to the binaries. Linux still images keep using FFmpeg, so Linux always needs those libraries. `-DNINFER_ENABLE_VIDEO=ON` without FFmpeg is a configure error. A build with video off rejects video input.

## Windows

`scripts/build.cmd` loads the Visual Studio 2022 x64 environment, configures, and builds. The build directory is `build-spo-dev` or `build-spo-release` next to this repo, not inside it.

```bat
scripts\build.cmd dev
scripts\build.cmd release
scripts\build.cmd dev --target ninfer-spo
```

`dev` turns on tests and benchmarks. `trace` is `dev` plus `NINFER_PERFORMANCE_TRACE`. `release` builds `ninfer-spo` only. A later argument is passed to `cmake --build`, which is how `--target` works.

The compiler database is written into the build directory (`CMAKE_EXPORT_COMPILE_COMMANDS`).

## GitHub

`.github/workflows/build.yml` runs on each push to `main` and on `v*` tags. It runs `tools/repo_health/health.py all`, installs CUDA 13.3, and configures the same way as `scripts/build.cmd release`, with `NINFER_ENABLE_VIDEO=OFF` so the release needs no FFmpeg DLLs. The runner has no GPU, so it builds `ninfer-spo` plus the `ninfer_cpu_tests` target and runs `ctest -L cpu` (the list is `tests/cmake/CpuTests.cmake`; a new test belongs there when it passes with `CUDA_VISIBLE_DEVICES=-1` and makes no CUDA call, because the runner has no NVIDIA driver). A `vX.Y.Z` tag also publishes the release `vX.Y.Z` with `ninfer-spo.exe`; the tag must match the `project()` version in `CMakeLists.txt`, and the notes come from the `## X.Y.Z` section of `CHANGELOG.md`. Still images use WIC. Remote image URLs use WinHTTP. Video input needs a build configured with FFmpeg.

## Linux

`scripts/build.sh` configures the same way. `CUDA_ARCH` overrides the architecture and must stay `120a-real` or CMake rejects it. `JOBS` is the parallel level (default 8).

```sh
scripts/build.sh dev
scripts/build.sh release
```

Linux here is compile and unit-test coverage. GPU runs stay on the Windows machine with the Blackwell GPU.

## CMake presets

`CMakePresets.json` has `dev` and `release`. Those presets write to `build/` inside the source tree. The scripts above are the ones this tree uses, because they keep the build beside the repo and pass `120a-real` explicitly.
