@echo off
setlocal
rem DeepSeek-V4.1-Flash-1214 on one RTX PRO 6000 plus a Xeon with two NUMA nodes: hot experts in
rem VRAM, cold experts and the Engram tables in host RAM (about 417 GiB). 512k context costs about
rem 22 GiB of expert VRAM against 64k; --max-context 65536 trades it back. Extra arguments override.
set "ROOT=%~dp0.."
if not defined NINFER_BUILD set "NINFER_BUILD=..\build-spo-release"
set "BUILD_DIR=%ROOT%\%NINFER_BUILD%"
if "%NINFER_BUILD:~1,1%"==":" set "BUILD_DIR=%NINFER_BUILD%"
if "%NINFER_BUILD:~0,2%"=="\\" set "BUILD_DIR=%NINFER_BUILD%"
set "SERVE=%BUILD_DIR%\apps\ninfer-spo.exe"
if not defined NINFER_MODEL (
  echo [ERROR] set NINFER_MODEL to deepseek_v41.ninfer
  exit /b 1
)
rem NINFER_EXPERT_PLACEMENT (a DS41RTS1 route-count file or knapsack.safetensors) picks the VRAM-resident experts.
if not defined NINFER_ENGRAM_RESIDENCY set "NINFER_ENGRAM_RESIDENCY=ram"
rem 28 CPU expert workers per node leave four cores per node to the engine and driver threads.
if not defined NINFER_EXPERT_CPU_THREADS set "NINFER_EXPERT_CPU_THREADS=28"
set "CUDA_DEVICE_ORDER=PCI_BUS_ID"
if not defined CUDA_VISIBLE_DEVICES set "CUDA_VISIBLE_DEVICES=1"
if not defined NINFER_PORT set "NINFER_PORT=8014"
if not exist "%SERVE%" (echo [ERROR] %SERVE% not found. Build with scripts\build.cmd release & exit /b 1)
if not exist "%NINFER_MODEL%" (echo [ERROR] model not found: %NINFER_MODEL% & exit /b 1)
netstat -ano | findstr /r /c:":%NINFER_PORT% .*LISTENING" >nul && (echo [ERROR] port %NINFER_PORT% is in use & exit /b 1)
"%SERVE%" serve "%NINFER_MODEL%" --host 127.0.0.1 --port %NINFER_PORT% ^
  --model-id deepseek-ai/DeepSeek-V4.1-Flash-1214 --device 0 --experts hybrid ^
  --spec dspark --draft-tokens auto --draft-confidence 0.5 --vision --stream-tool-calls ^
  --keep-awake-after-ms 120000 --max-context 524288 --prefill-chunk 4096 --max-concurrency 1 %*
exit /b %ERRORLEVEL%
