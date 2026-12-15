# Configuration

Serve flags win over the environment for the switches in `src/core/runtime_options.h`. The engine reads `NINFER_*` in `src/core/runtime_options.cpp`. The variables scripts and gates read are listed at the end. Diagnostics have no flag.

## Environment

| Variable | Effect |
|---|---|
| `NINFER_CUDA_SYNC` | CUDA sync mode: `spin`, `blocking`, `yield`, or `auto`. Any other value fails startup. Unset means spin. |
| `NINFER_NUMA_NODE` | NUMA node, `-1` through `63`. Also the default for `--numa-node`. |
| `NINFER_PRIORITY` | `normal` lowers process priority. Anything else, including unset, stays high. Windows only. |
| `NINFER_THREAD_TUNING` | `0` turns thread tuning off. Windows only. Tuning pins the engine thread to the process NUMA node at the highest thread priority, minus the physical cores that pinned CPU expert workers own (DeepSeek-V4.1 hybrid). Before that exclusion the engine thread could sit on a worker's core and hold it for about 120 ms per prefill layer. |
| `NINFER_PIN_CEILING_GIB` | Cap on pinned host memory in GiB. `0` or unset means no cap. A sign or a value that does not fit is ignored with a warning. |
| `NINFER_DECODE_WAIT` | `spin`, `sleep`, `block`, or `stock`. Empty keeps the platform default: spin on Windows, sleep elsewhere. Any other value is ignored with a warning. |
| `NINFER_WAKE_MARGIN_US` | Wake margin, clamped to 0..5000. Default 250 µs, or 1000 µs on Windows in sleep mode. |
| `NINFER_FLASH_NEXT_PREFILL_GRAPH_MAX_TOKENS` | Largest prefill graph, clamped to 0..512. Default 64. |
| `NINFER_FLASH_NEXT_PREFILL_GRAPH_CACHE` | How many prefill graphs to keep, at least 1. Default 64. |
| `NINFER_FLASH_NEXT_PREFILL_GRAPHS` | `0` turns prefill graphs off. |
| `NINFER_Q4_EXACT` | Present means `q4_g32_fp16` trunk projections never round their codes to E4M3: 128 tokens and more take the exact W4A8 GEMM (one FP32 scale per group), shorter prefills the A16 routes. Lower KL, slower prefill. |
| `NINFER_EXPERT_VRAM_GIB` | Flash-Next only. GiB of VRAM for the hottest routed experts. Decode computes a miss on the CPU. Prefill copies the misses a layer needs into a VRAM scratch, then runs the GPU kernels. `0` or unset keeps every expert in VRAM. The cold copy is pinned and counts toward `NINFER_PIN_CEILING_GIB`. |
| `NINFER_EXPERT_PROFILE` | Path of a JSON file whose integers are `[layer, expert]` pairs, hottest first. Used only with `NINFER_EXPERT_VRAM_GIB`. Missing or empty falls back to expert-id order. |
| `NINFER_EXPERT_VRAM_MIB` | DeepSeek-V4.1 hybrid mode (`--experts hybrid`). MiB of VRAM for hot routed experts. `0` or unset uses all free VRAM minus the 6 GiB safety margin. |
| `NINFER_EXPERT_PLACEMENT` | DeepSeek-V4.1 hybrid mode. Path to a placement file ranking experts per layer: a `DS41RTS1` route-count file or a Hyperflare `knapsack.safetensors`. Unset keeps the lowest expert ids in VRAM. |
| `NINFER_ENGRAM_RESIDENCY` | DeepSeek-V4.1. `ram` (default) locks the Engram tables across NUMA nodes; `disk` streams rows on demand with an LRU cache. |
| `NINFER_ENGRAM_CACHE_MIB` | DeepSeek-V4.1 disk Engram cache size in MiB. |
| `NINFER_DRAFTER` | DeepSeek-V4.1 optional external drafter safetensors overlay. |
| `NINFER_EXPERT_CPU_THREADS` | Workers for the CPU experts (Flash-Next default 8; DeepSeek-V4.1 hybrid defaults to cores per NUMA node minus one). |
| `NINFER_EXPERT_ADAPT` | `0` keeps the profile's hot set fixed. Otherwise, after each round, up to four experts are swapped so the recent routes stay in VRAM. DeepSeek-V4.1 hybrid swaps at prefill chunks and the turn boundary, up to one expert per 32 chunk tokens (4 to 64), largest decayed route-count gain first, and only when the cold expert leads the hot one by at least 8 uses and 1.5×. Decode steps swap up to `NINFER_DS41_DECODE_SWAPS` experts each. |
| `NINFER_DS41_DECODE_SWAPS` | DeepSeek-V4.1 hybrid. Experts swapped into VRAM per decode step, clamped to 0..64, default 2. The copies run during the step into spare VRAM and take effect at the next step; when the landing buffers do not fit, swaps stay synchronous. `0` turns decode swaps off. |
| `NINFER_DS41_SWAP_POLICY` | DeepSeek-V4.1 hybrid. `counts` (default) is the decayed route-count rule; `slru` protects the recent 80% of each layer's hot set and inserts the previous step's misses, heaviest first. Any other value is ignored with a warning. |
| `NINFER_DS41_PREFILL_LIFT` | DeepSeek-V4.1 hybrid. Most cold experts per prefill layer copied to the GPU and run there while the CPU pool runs the rest, heaviest first, as long as the copy stays shorter than the CPU side. Clamped to 0..256, default 64; capped by free VRAM at the first prefill. |
| `NINFER_ROUTING_DUMP` | Appends one line per MoE call to that path. Flash-Next writes `call router_address tokens id id ...` and needs CUDA graphs off (`--no-cuda-graph`); `tools/bench/expert_tier_model.py` turns it into an `NINFER_EXPERT_PROFILE`. DeepSeek-V4.1 writes `layer rows id id ...` with graphs left on; `tools/ds41_placement/` builds a `DS41RTS1` placement from it. |
| `NINFER_DEBUG_PLANNER_TRACE` | Present means trace the planner. |
| `NINFER_DEBUG_LOGITS_DIR` | Directory for logit dumps. |
| `NINFER_DEBUG_STATE_DIR` | Directory for state dumps. Setting it also turns prefill graphs off. |
| `NINFER_DEBUG_STATE_FRONTIER` | Frontier filter for the state dump. |
| `NINFER_DEBUG_PREFILL_GRAPH_AUDIT` | `1` audits prefill graphs. |
| `NINFER_DEBUG_PREFILL_GRAPH_MEMLOG` | `1` logs prefill-graph memory. |
| `NINFER_DEBUG_ROUND_STATS` | How many rounds to print, clamped to 0..10000. |
| `NINFER_DEBUG_DS41_PROFILE` | DeepSeek-V4.1. Every N decode rounds (0..10000, 0 is off), prints two `ds41 profile:` lines to stderr: draft, seed, and verify milliseconds per round, then per layer the cold experts, CPU time, and the GPU gap between handshakes, plus `on_step` and swap time. Each prefill chunk (also each causal scoring chunk) prints its rate, the cold CPU time, and the host wait; the prompt end prints the checkpoint copy time and size. It also times every CPU pool worker (one `lfence` per work item) and prints, per layer, the busiest and the mean worker's GEMM time, the longest barrier wait, and when the last worker started and finished after the batch was published. The first 24 batches whose last worker started more than 20 ms late print a `ds41 pool:` line naming that worker, its node, the longest gap in its spin loop (a long one means the OS ran another thread on its core), and whether it parked. |
| `NINFER_DEBUG_DS41_DUMP` | DeepSeek-V4.1. Directory that receives every layer's activations for every forward call as raw little-endian files `<call>_<name>.f32` (embedding, Engram input, attention input and output, routed expert ids as int32, MoE output, layer output, final hidden state), the first 64 token rows of each. Slow; for comparing against a reference forward. |

A numeric variable that is not a whole number is ignored with a warning and keeps its default.

The matching serve flags are `--cuda-sync`, `--priority`, `--no-thread-tuning`, `--pin-ceiling-gib`, `--decode-wait`, `--wake-margin-us`, `--prefill-graph-max-tokens`, `--prefill-graph-cache`, `--no-prefill-graphs`, and `--expert-vram-gib`.

## Scripts, tests, and gates

The engine does not read these. The scripts, tests, and probes that do are named in each row.

| Variable | Read by | Effect |
|---|---|---|
| `NINFER_MODEL` | `serve.cmd`, `serve.sh`, perf probes, `ppl_ab.cmd` | The `.ninfer` artifact. |
| `NINFER_PORT` | `serve.cmd`, `serve.sh`, probes | Server port. 8003 when unset; `run.py perf` and `soak` default it to 8013. |
| `NINFER_BUILD` | `serve.cmd`, `serve_ctl.py` | Build folder, relative to the repo root or absolute. Default `..\build-spo-release`. |
| `NINFER_LM_HEAD_DRAFT` | `serve.cmd` | `0` leaves out `--lm-head-draft`. |
| `NINFER_ALLOW_DEBUG_HEAP` | `serve.cmd` | Start even when the exe has an Image File Execution Options entry. |
| `NINFER_PRESETS`, `NINFER_MODEL_ID` | `serve.sh` | Cost presets file and public model id. |
| `NINFER_BUILD_TEMP` | `build.cmd` | Compiler temp folder. Default `<build>\.tmp`. |
| `NINFER_PERFORMANCE_TRACE` | CMake option (`build.cmd trace`) | Compiles the performance trace in. |
| `NINFER_QWEN38_FLASH_NEXT_WEIGHTS` | Flash-Next real tests | Artifact for the real tests. Unset skips them. |
| `NINFER_GEMMA4_WEIGHTS` | Gemma 4 real tests | bf16 artifact. Unset skips them. |
| `NINFER_GEMMA4_HF` | Gemma 4 tokenizer, template, fixture, and France tests | Hugging Face model folder (`tokenizer.json`, `chat_template.jinja`). Unset skips them. |
| `NINFER_GEMMA4_PARITY` | Gemma 4 parity test, engine test greedy check | Folder of Hugging Face logits and greedy dumps. Each prompt needs `<name>.logits_bf16` and `<name>.greedy_bf16` (the bf16 references). Without them the test uses the looser fp32 floors. Unset skips them. |
| `NINFER_GEMMA4_FIXTURES` | Gemma 4 fixture test | Overrides `tests/models/gemma4/fixtures`. |
| `NINFER_GEMMA4_MTP_WEIGHTS` | Gemma 4 engine MTP equality | Artifact with the `mtp` component. Unset skips that check. |
| `NINFER_GEMMA4_VISION_WEIGHTS` | Gemma 4 vision encode and engine image chat | Artifact with the `vision` component. Unset skips those checks. |
| `NINFER_GEMMA4_VISION_DUMPS` | Gemma 4 vision encode cosine | Folder of `image{0,1,2}.{patches,pos,mask,tokens,json}`. Unset skips the encode test. |
| `NINFER_TEST_ARTIFACT` | qwen3_5 artifact tests | Artifact for those tests. Unset skips them. |
| `NINFER_GATE_OUT` | `run.py`, `serve_ctl.py` | Gate output folder. Default `<workspace>/tmp/ninfer`. |
| `NINFER_TOKENIZER` | `p8_probe.py`, `cross_path.py` | Tokenizer directory. |
| `NINFER_SRC` | `p8_probe.py` | Tree that has `eval/corpora/perplexity-1m`. Default this repo. |
| `NINFER_CORPUS` | `mtp_ab.cmd`, `prof_decode.cmd` | `common_mix.ids` for the benchmark runs. |
| `NINFER_PPL_CORPUS` | `ppl_ab.cmd` | Perplexity manifest. |
| `NINFER_NSYS` | `prof_decode.cmd` | `nsys.exe` path. |
| `NINFER_SOAK_MEDIA` | `soak.py` | Folder of images for the image turns. |

## Server

`ninfer-spo serve` takes the artifact path first. Defaults are in `src/serve/serve_options.h`.

| Flag | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | Bind address. |
| `--port` | `8080` | Bind port. `scripts/serve.cmd` passes `NINFER_PORT`, or 8003. |
| `--api-key` | empty | Empty means no authentication. The value is redacted in the startup record. |
| `--model-id` | artifact name | Public model id. |
| `--request-log-jsonl` | empty | Request log path. Empty disables it. |
| `--max-context` | 8192 | Per-request context ceiling. |
| `--kv-capacity` | `--max-context` | KV pool in tokens, or `auto`. It must be at least `--max-context`. |
| `--kv-headroom-mib` | | Device memory `auto` leaves free. Requires `--kv-capacity auto`. |
| `--max-concurrency` | 1 | Resident lanes. The engine caps this at 8. `scripts/serve.cmd` passes 3. |
| `--max-pending-requests` | 16 | Queue length. |
| `--pending-timeout-ms` | 30000 | How long a queued request waits. |
| `--prefill-chunk` | 1024 | Prefill unit size, a multiple of 128. `scripts/serve.cmd` passes 8192. DeepSeek-V4.1 hybrid runs each cold expert once per chunk on the CPU, so a larger chunk (4096) spreads that cost over more tokens; its buffers come out of the hot-expert VRAM budget. |
| `--capture-path` | | Directory for activation captures. A request records only when its JSON sets `capture.record` to true. The record id comes back as `capture.record_id` on the chat completion, the responses object, the last streamed chat chunk, and the Anthropic message. Capture turns do not reuse another request's prefix. |
| `--capture-sites` | `prompt_last,completion_last` | Which positions to record. Each site is `prompt_last` or `completion_last`. |
| `--steering-pack` | | Steering pack to load at startup. A request may set `steering.strength` in `[0,1]`. |
| `--context-cost-presets` | | JSON cost presets. |
| `--log-stats-interval-ms` | 5000 | `0` disables the throughput log. |
| `--max-request-mib` | 384 | Request body cap. |
| `--media-cache-mib` | 1024 | Encoded media cache. |
| `--media-live-mib` | 2048 | Decoded media residency. |
| `--media-preprocess-threads` | 0 | `0` picks a bounded pool from the host. |
| `--device-state-slots` | `--max-concurrency` | Extra device state slots beyond the live lanes. Each cached checkpoint holds one. `scripts/serve.cmd` passes 16 (see [serving](serving.md#flash-next-checkpoint-slots)). |
| `--host-context-mib` | 8192 plus eight StateImages | Host context budget. |
| `--response-store-max-records` | 1024 | Stored responses. |
| `--response-store-max-mib` | 256 | Stored response bytes. |
| `--device` | 0 | CUDA device. |
| `--kv-dtype` | bf16 | KV storage: `bf16`, `int8`, `fp8`, `nvfp4`, or `k8v4`. Flash-Next accepts `bf16`, `fp8`, and `int8`. `scripts/serve.cmd` passes `int8`. |
| `--experts` | gpu | Routed expert placement: `gpu` or `hybrid` (DeepSeek-V4.1: hottest experts in VRAM, remaining MXFP4 experts in 2 MB NUMA RAM computed on Xeon CPU). |
| `--expert-vram-mib` | 0 (auto) | DeepSeek-V4.1 hybrid hot-expert VRAM budget in MiB (`0` leaves 6 GiB headroom). |
| `--expert-placement` | empty | DeepSeek-V4.1 hybrid `knapsack.safetensors` expert priority file. |
| `--expert-cpu-threads` | auto | CPU worker threads per NUMA node for cold experts. |
| `--engram-residency` | ram | DeepSeek-V4.1 Engram table residency: `ram` or `disk`. |
| `--engram-cache-mib` | 0 | DeepSeek-V4.1 disk Engram LRU cache in MiB. |
| `--drafter` | empty | DeepSeek-V4.1 external drafter overlay path. |
| `--spec` | | Speculative backend: `mtp`, `dspark` (DeepSeek-V4.1), `dflash`, or `dflash2`. Flash-Next accepts only `mtp`, which `scripts/serve.cmd` uses. |
| `--draft-tokens` | | Draft length: `auto` or digits. MTP takes `auto` or 1..15. A model may allow less: Qwen3.5 MTP is 1..5. Gemma 4 `auto` is a fixed 6 drafts per round. Flash-Next `auto` is a confidence window whose default widest count is 7. |
| `--draft-confidence` | 0.25 for `--spec mtp --draft-tokens auto` | 0, or a value in (0, 1). 0 turns confidence windows off. Rejected with a fixed `--draft-tokens`. The gate is captured in CUDA graphs. `--no-cuda-graph`, or `NINFER_MTP_BATCH_GRAPHS=0` when the batch is larger than one, leaves rounds on the statistics window. |
| `--draft-window` | 7 | Flash-Next only, with `--spec mtp --draft-tokens auto` and `--draft-confidence` above 0. Widest window a lone round verifies, 7..15. Batched rounds stay at 7. Unset keeps 7. |
| `--keep-awake-after-ms` | 0 | After each request, read weights for this many milliseconds so the GPU clocks stay up. Gemma 4 and Flash-Next implement it. Qwen3.5 does not: startup prints `warning: --keep-awake-after-ms has no effect for qwen3_5; ignored` and leaves the flag unused. 0 does not arm a schedule and does not cancel a manual `POST /v1/keep_awake`. A non-zero value re-arms when a request finishes, replacing a POST. 0..600000. |
| `--keep-awake-every-ms` | 500 | Idle gap between keep-awake bursts, 10..60000. Same families as `--keep-awake-after-ms`. A non-default value on Qwen3.5 warns at startup and is ignored. |
| `--keep-awake-burst-ms` | 30 | Length of one keep-awake burst, 1..1000. Same families as `--keep-awake-after-ms`. A non-default value on Qwen3.5 warns at startup and is ignored. |
| `--rewrite-tail` | 0 | Flash-Next prefill splits at every rewrite frontier, or only the last N (1..4096). 0 is every frontier. A positive N is faster and not bit-identical to the passes the live session ran. A warm prefill is unchanged only when the uncached new turn has at most N rewrite frontiers; a small N can also speed that turn up (tail 1 was about 40 ms faster). Gemma 4 and Qwen3.5 warn at startup and ignore a non-zero value. |
| `--default-max-tokens` | 8192 | Used when the client omits `max_tokens`. |
| `--default-thinking-budget` | | Thinking token budget. |
| `--vision` | off | Enable vision. |
| `--no-cuda-graph` | graphs on | Disable CUDA graphs. |
| `--no-prefix-reuse` | reuse on | Disable prefix reuse. |
| `--lm-head-draft` | off | Draft from the language-model head. |
| `--chat-template` | artifact | Override the chat template. |
| `--no-thinking` | | Disable thinking. |
| `--preserve-thinking` | | Keep reasoning for the next turn. |
| `--stream-tool-calls` | off | Flash-Next and DeepSeek-V4.1 Chat Completions stream each tool-call name, then argument JSON fragments. Off holds the tool region until the call is complete. Responses, Anthropic Messages, and grammar-constrained calls stay unchanged. Gemma 4 and Qwen3.5 warn at startup and ignore the flag. |
| `--cors` | off | Permissive CORS. |
| `--temperature` | | 0..2. |
| `--top-p` | | 0..1. |
| `--top-k` | | 0..20. |
| `--min-p` | | 0..1. |
| `--presence-penalty` | | -2..2. |
| `--frequency-penalty` | | -2..2. |
| `--seed` | fresh per request | |
| `--greedy` | off | Temperature 0, exact argmax. |
| `--log-level` | info | |
| `--ple-residency` | resident on Windows, mapped elsewhere | `mapped` or `resident`. |
| `--ple-large-pages` | off | Falls back to locked normal pages without the lock right. |
| `--numa-node` | `NINFER_NUMA_NODE`, else the GPU's node | `N` or `off`. |
| `--host-ram-budget-gib` | 200 | `0` skips the host RAM check. |

`ninfer-spo` and `ninfer_bench` resolve the NUMA node the same way and tune the process before loading. `ninfer-spo run` and `ninfer_bench` also take the four host flags above.

## CLI

`ninfer-spo` takes the artifact path first. Flags that also exist on the server mean the same thing. The CLI-only flags are `--prompt`, `--messages`, `--max-new` (default 128), `--grammar-file`, `--json-object`, `--json-schema-file`, `--regex`, `--choice`, `--raw-output`, `--print-token-ids`, `--thinking-budget`, `--reasoning-effort`, `--stop`, `--reasoning-stop`, and `--stop-token-id`. Its context and KV defaults are 2048, and its prefill chunk default is 1024. The definitions are in `apps/cli/options.h`.
