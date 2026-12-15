# ninfer.spo

**A low-latency CUDA inference engine for Blackwell, on Windows and Linux.**
One process, one GPU, one resident model, tuned for a single user who wants the first token now and the rest fast.

[Performance](#performance) · [Precision and accuracy](#precision-and-accuracy) · [Quick start](#quick-start) · [Models](#models) · [Documentation](#documentation)

---

## Highlights

- **Very low latency.** First token in about 30 ms on Qwen3.8 Flash-Next and 27 ms on Gemma 4 for a short prompt. Warm Pi turns stay in the 40–140 ms band; a recorded Gemma voice session has a 67 ms median at the server. Exact repeats of a cached prompt answer in tens of milliseconds.
- **Fast single-stream decode.** Speculative decoding with each model's own drafter (MTP for Qwen and Gemma, DSpark for DeepSeek) and hand-written `sm_120` kernels: up to 400 tok/s on Qwen3.8 Flash-Next and 250 tok/s on Gemma 4 31B.
- **Long context.** 262,144 tokens on Flash-Next with int8 KV, around 11,000 tok/s prefill over the whole window, and prompt checkpoints, so an agent turn that extends a 256k history answers in 0.3–0.4 s.
- **Models larger than the GPU.** DeepSeek-V4.1-Flash keeps its hottest experts in VRAM and runs the rest on the CPU from NUMA-local RAM (AMX for prefill, AVX-512 for decode). Flash-Next can do the same on a 32 GB card.
- **Checkpoint precision.** NVFP4, MXFP4, MXFP8, and FP8 weights run on native kernels. DeepSeek is served exactly as published, with nothing requantized.
- **Drop-in APIs.** OpenAI- and Anthropic-compatible HTTP, streamed tool calls, vision, thinking, and Prometheus metrics. There is also a one-shot CLI.
- **Windows is first-class.** It is built and measured on Windows. GitHub Actions publishes a Windows build for every push to `main`.

## Performance

One RTX PRO 6000 Blackwell Max-Q (96 GB, 300 W cap, PCIe 5.0 x4) on Windows, one request at a time. DeepSeek also uses a 64-core Xeon with two NUMA nodes and 512 GB of DDR5-5600. Decode is generated tokens per second with the model's drafter on. TTFT is the time to the first token.

| Model | Weights as served | Accuracy | Prefill | Decode | TTFT, short prompt |
|---|---|---|---:|---:|---:|
| **DeepSeek-V4.1-Flash-1214** | MXFP4 experts, MXFP8 dense, FP8 Engram (as published) | KL 0.014, 97.2% top-1 vs native logits | 1,905 tok/s at 16k | 40–68 tok/s (64k context) | 0.41 s |
| **Qwen3.8 Flash-Next 125B-A6B** | NVFP4 experts, FP8 projections | Perplexity 3.554 (quick gate) | 12,200 tok/s at 8k, 10,800 at 262k | 229–398 tok/s | 30 ms |
| **Gemma 4 31B** | FP8 (A8 prefill) | KL 0.019 vs BF16 | 6,300 tok/s at 4k | 220–252 tok/s | 27 ms |

The decode range runs from long prose (the slow end) to code (the fast end); code accepts more drafts per step. Each model's section has the full tables: long prompts, Pi-style agent chats, voice sessions, and the smaller-card mode.

## Precision and accuracy

| Model | What runs | How close to the original |
|---|---|---|
| DeepSeek-V4.1-Flash | The checkpoint's own MXFP4 routed experts, MXFP8 dense weights, and FP8 Engram tables. Nothing is requantized. | Effectively the official model. On 100 short cases against native logits: KL 0.014 and 97.2% top-1 agreement. The native model's own prefill against its own decode differs by 0.009 and 92.2%; a Q2 GGUF scores 0.13 and 90.0%. |
| Qwen3.8 Flash-Next | RadixArk's calibrated NVFP4 checkpoint. The routed experts and the FP8 PLE table stay as published, attention and GDN projections are FP8 E4M3 with one BF16 scale per row, and the MTP drafter's experts are NVFP4. | Quick-gate perplexity 3.554. It has not been compared against BF16 logits here. |
| Gemma 4 31B | FP8 row-scaled projections, one FP8 vocabulary table, and an FP8 MTP head. Prompts of 33 tokens and more use FP8 activations (A8). | KL 0.0193 against BF16 at context 96 (0.0106 with A8 off). The NVFP4 recipes missed the quality gate and are not the served setup. |

The DeepSeek accuracy figures were measured on the 1017 release, which has the same formats and code path. On 1214, the needles at 2k, 8k, and 16k tokens, the streamed DSML tool calls, and the image questions pass. `ninfer-spo perplexity --dump-topk` produces these comparisons ([docs/perplexity.md](docs/perplexity.md)).

## Quick start

**Build** for `sm_120` (CI uses CUDA 13.3). The details, including the optional FFmpeg video support, are in [docs/building.md](docs/building.md).

```bash
scripts/build.cmd release   # Windows
scripts/build.sh release    # Linux
```

You can also download `ninfer-spo.exe` from the latest `windows-<short sha>` GitHub release.

**Run one request:**

```bash
ninfer-spo <artifact> --prompt "Hello"
```

**Serve.** OpenAI and Anthropic routes share one port:

```bash
ninfer-spo serve <artifact> --port 8080 --model-id local

curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "local", "messages": [{"role": "user", "content": "Hello"}]}'
```

The artifact is a V3 `.ninfer` file built by the converters below. Each model has a launcher with the settings measured here: `scripts/serve.cmd` for Flash-Next and `scripts/serve_deepseek41.cmd` for DeepSeek. The binary is `ninfer-spo`, with the commands `run`, `serve`, and `perplexity`. The namespace stays `ninfer`.

## Models

| Architecture (`src/models/registry.h`) | Model | Status |
|---|---|---|
| `DeepseekV41ForCausalLM` | DeepSeek-V4.1-Flash-1214 | Text, DSpark drafts, vision, DSML tool calls; GPU and CPU hybrid |
| `Qwen3_8FlashNextForCausalLM` | Qwen3.8 Flash-Next 125B-A6B | Text, MTP plus proposal head, vision; the Pi server |
| `Gemma4ForCausalLM` | Gemma 4 31B-it | Text, MTP assistant, vision tower; the voice setup |
| `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM` | Qwen3.5 dense and MoE | Supported, not benchmarked above |

### DeepSeek-V4.1-Flash

[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) does not fit one GPU, so `--experts hybrid` splits the routed experts. The hottest ones live in VRAM, and the CPU computes the rest from NUMA-local RAM: AMX for prefill, AVX-512 for decode. During a prefill chunk, part of the cold work is copied to the GPU while the CPU runs the rest. During decode, a few experts are swapped in per step, and the copies run alongside the step.

**Convert.** The converter streams the weights and writes two artifacts as 32 GB parts, `deepseek_v41.ninfer` (307.5 GB) and `deepseek_v41.engram.ninfer` (202.8 GB). Keep them together.

```
python -m tools.convert --recipe deepseek_v41 --model /path/to/DeepSeek-V4.1-Flash-1214 --out deepseek_v41.ninfer
```

**Serve.** Set `NINFER_MODEL` to `deepseek_v41.ninfer` and start `scripts/serve_deepseek41.cmd`. It runs on port 8014 with 512k context, DSpark drafts at `auto`, vision, streamed tool calls, 4096-token prefill chunks, and 28 CPU workers per NUMA node. 3,613 experts (63.3 GiB) sit in VRAM and 12,131 (212.4 GiB) in RAM, next to the 189 GiB Engram tables, so the process holds about 402 GiB of host memory. The 512k context state takes about 9 GiB of VRAM that 64k leaves to experts; `--max-context 65536` gives it back. Loading takes about 7 minutes from NVMe and about 40 minutes from a hard disk.

**Placement.** `NINFER_EXPERT_PLACEMENT` decides which experts live in VRAM. It takes a `DS41RTS1` route-count file or a Hyperflare `knapsack.safetensors` ranking (the published one is for the 1017 weights). The figures below use a 1214 placement built from about 2,100 decode steps of captured code, prose, and agent sessions. On held-out sessions it halves the cold experts per step. The 512k column uses a later one from about 5,200 decode steps, adding tool-calling turns cut from long agent sessions. Build one with [`tools/ds41_placement/`](tools/ds41_placement/README.md) (`capture_routes.py`, then `make_placement.py`); that README has the full command. Without a placement, the lowest expert ids stay in VRAM and decode drops to 36 / 27 / 33 tok/s for code / prose / agent.

**Speed** with the launcher's flags at 64k context and that placement, measured 2026-12-15 (two runs, identical replies). Decode at the launcher's 512k is in the last column (two runs):

| Case | 64k | 512k |
|---|---|---|
| First token, 17-token prompt | 0.41 s | |
| First token, image plus question (225 tokens) | 1.3 s | |
| Prefill, 2k / 8k / 16k prompt | 1,078 / 1,535 / 1,905 tok/s (1.9 / 5.4 / 8.9 s) | |
| Decode, code | 68.4 tok/s | 53.0 / 56.4 tok/s |
| Decode, agent turn | 50.9 tok/s | 46.6 / 46.8 tok/s |
| Decode, prose | 40.3 tok/s | 33.9 / 36.2 tok/s |

Decode is 256 greedy tokens, the median of three runs per prompt. A single decode step takes 28.8 ms and a DSpark verify step 37.7 ms, and DSpark accepts 1.4 to 3.8 tokens per round depending on the text. With the placement, each MoE layer sends about 2.6 experts per step to the CPU, against 8.7 without it.

Quality: see [Precision and accuracy](#precision-and-accuracy). Against the brandonmusic teacher logits on a 2,048-token window, KL is 0.21; two official runs over the same tokens differ from each other by 0.23.

### Qwen3.8 Flash-Next, the Pi server

`scripts/serve.cmd` starts the server from the release build beside this repo. It loads the artifact in `NINFER_MODEL` and listens on `NINFER_PORT` (8003 if unset). It serves 262,144 context with int8 KV, three concurrent requests, MTP with `auto` drafts and the proposal head, vision, preserve-thinking, and 16 device state slots. Set `NINFER_MODEL` to `qwen3_8_flash_next_125b_a6b_nvfp4_fp8proj_nvfp4mtp.ninfer`. The Pi wiring is in [docs/pi.md](docs/pi.md). The engine is ready in 45 to 60 s, with 70.5 GiB of weights on the GPU and the 47.7 GiB PLE table locked in host RAM.

#### Build the artifact

That file is not published. Build it from [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/tree/7b719225242aacd3dbd3f9407468c2ee9a9d2594) at revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594`:

```bash
hf download RadixArk/Qwen3.8-Flash-Next-NVFP4 \
  --revision 7b719225242aacd3dbd3f9407468c2ee9a9d2594 \
  --local-dir /path/to/Qwen3.8-Flash-Next-NVFP4
```

The converter is in the NInfer 6000 tree (`ninfer`, beside this repo), not in this one. Run it from that tree with Python 3.11 and PyTorch. The output name is fixed; any other name is rejected. RadixArk's PLE table is already FP8, so leave `--ple-format` unset. The routed experts stay the checkpoint's NVFP4 words. `--projection-format` stores the attention and GDN projections as FP8 E4M3 with one BF16 scale per row, and `--mtp-expert-format nvfp4` quantizes the drafter's experts. The result is 126,890,325,248 bytes; on the 3090 the conversion took about 13 minutes. Keep the entry file and every `.part-NNNN` file together.

```bash
python -m tools.convert.qwen3_8_flash_next_125b_a6b.convert \
  --model /path/to/Qwen3.8-Flash-Next-NVFP4 \
  --projection-format fp8_e4m3fn_row_bf16 \
  --mtp-expert-format nvfp4 \
  --device cuda \
  --out qwen3_8_flash_next_125b_a6b_nvfp4_fp8proj_nvfp4mtp.ninfer
```

#### Speed

Replies by kind, from the release server (MTP `auto`). "Pi sampling" means what Pi sends: no temperature, top_k, or top_p.

| Reply | Greedy | Pi sampling | TTFT |
|---|---:|---:|---|
| Short Pi-style turns | 286 | 266 | 40–140 ms warm |
| Long code edit (up to 12k tokens) | 398 (358–483) | 291 | about 1.2 s cold, 50 ms on a repeat |
| Long English prose | 229 | 180 | |
| Long Japanese prose | 228 | 184 | |
| Long agent loop | 265 | 211 | |

Cold prefill of a short prompt, MTP `auto`: 30 ms at 32 tokens, 48 ms at 128, 80 ms at 512, 187 ms at 2,048, and 354 ms at 4,096.

<details>
<summary>Long prompts up to 262k</summary>

`ninfer_bench` on a mixed corpus of books, Wikipedia, and code, 256 new tokens, measured 2026-10-29:

| Prompt | Prefill | Prefill time | Decode, MTP off | Decode, MTP `auto` |
|---:|---:|---:|---:|---:|
| 512 | 6,400 tok/s | 80 ms | 162 | 244 |
| 8,192 | 12,200 tok/s | 0.67 s | 162 | 274 |
| 32,768 | 11,900 tok/s | 2.8 s | 146 | 211 |
| 65,536 | 11,600 tok/s | 5.6 s | 145 | 316 |
| 131,072 | 11,100 tok/s | 12 s | 140 | 251 |
| 261,632 | 10,800 tok/s | 24 s | 139 | 413 |

Long greedy continuations start repeating the corpus, so MTP accepts more drafts there: 5.9 tokens per step at 262k, against 2.3 at 512 and 2.8 at 8k.

</details>

<details>
<summary>Pi-shaped agent chats and session switching</summary>

Chats with a system prompt, tools, and tool results, on the server. "Cold" is a new history, "warm extend" adds a few hundred new tokens, and "exact repeat" sends the same request again:

| Prompt | Cold TTFT | Warm extend | Exact repeat |
|---:|---|---|---|
| 22k | 2.9 s | 0.19–0.21 s | 44 ms |
| 63k | 9.0 s | 0.21–0.35 s | 127 ms |
| 124k | 17 s | 0.25–0.34 s | 106 ms |
| 256k | 36 s | 0.29–0.41 s | 131 ms |

Four 60k sessions switched round-robin stay on their checkpoints: 0 of 12 turns were recomputed, and switch TTFT is 0.22–0.31 s. Three 240k sessions do not fit together in the 447,040-token KV, so every switch recomputes the prompt (33–40 s).

Code gets the most tokens per verify step (5.3 on the edit prompts) and prose the fewest (2.4). A short request that arrives during a 117k prefill gets its first token in about 0.75 s instead of 0.11 s. A Pi history with many tool calls prefills more slowly than the bench, because every earlier assistant message adds a rewrite boundary (about 70 ms each).

</details>

#### Smaller cards

The weights alone take 70.5 GiB of VRAM, so the normal setup needs the 96 GB card. With `--expert-vram-gib N`, only the hottest routed experts live in N GiB of VRAM. The rest stay pinned in host RAM: decode computes those misses on the CPU, and prefill copies them into VRAM first. The artifact is the same file.

- **VRAM:** about 12 GiB for everything except the experts (32k bf16 KV, one request, no vision or proposal head), plus N. On a 32 GB card that leaves N = 19. A 19 GiB run here used 49 GiB in total with the default automatic KV size; set `--kv-capacity` to keep it small. Budgets below 13 GiB have not been measured.
- **Host RAM:** the 47.7 GiB PLE table plus the cold experts (44 GiB at N = 19, 50 GiB at 13), both page-locked, so about 128 GB. Windows pins about half the RAM minus 8 GiB, and startup stops if the pin fails.
- **CPU:** AVX-512 VNNI or AVX2 VNNI; there is a scalar fallback. `NINFER_EXPERT_CPU_THREADS` sets the workers (default 8).

Run the server directly rather than through `scripts/serve.cmd`, which asks for 262k context, vision, and 16 state slots:

```
ninfer-spo serve qwen3_8_flash_next_125b_a6b_nvfp4_fp8proj_nvfp4mtp.ninfer \
    --port 8003 --model-id Qwen/Qwen3.8-Flash-Next \
    --max-context 32768 --kv-capacity 32768 --kv-dtype bf16 --max-concurrency 1 \
    --spec mtp --draft-tokens 3 --expert-vram-gib 19
```

Set `--kv-capacity` explicitly: on Windows `cudaMemGetInfo` reports too little free VRAM once the cold experts are mapped, so `auto` sizes from a wrong number. Startup prints `expert tier: vram budget …, N slots of 24576 experts, pinned cold … GiB`. A routing profile (`NINFER_EXPERT_PROFILE`) picks which experts stay in VRAM; without one, the lowest expert ids stay. How to write one is in [docs/serving.md](docs/serving.md) under "Smaller cards, same artifact".

Expect about 15–19 tok/s and a first token within a second, against 240–290 tok/s with every expert in VRAM. Because the CPU dot product is fp32 rather than the GPU's FP4 tensor cores, greedy text can differ from a full-VRAM run.

<details>
<summary>Smaller-card measurements</summary>

Short greedy replies on this card with the budget limited, `--draft-tokens 3`:

| Run | Prompts | tok/s | TTFT | Greedy text |
|---|---|---:|---|---|
| Every expert in VRAM | 16 short | 286 | 70–90 ms | reference |
| Every expert in VRAM | first 4 of those | 239 | about 80 ms | reference |
| CPU misses, 13 GiB resident, 8 threads | those 4 | 18 | 0.7 s | diverges |
| CPU misses, 19 GiB resident, 8 threads | those 4 | 15–19 | 0.2–1.0 s | |
| CPU misses, 21 GiB resident, 8 threads | those 4 | 13–18 | 0.2–1.0 s | |
| PCIe zero-copy misses, 13 GiB (earlier decode path) | those 4 | 7.4 | 1.9–2.4 s | matches |
| PCIe zero-copy misses, 21 GiB (earlier decode path) | 12 short | 11 | 1.1–1.2 s | matches |

The 19 and 21 GiB CPU rows use the same four prompts as the 13 GiB row, measured 2026-10-29. Raising the budget from 13 to 21 GiB does not make those short replies faster. The PCIe rows are the earlier decode path, kept for comparison.

</details>

### Gemma 4 31B, voice chat

Convert `gemma4_31b_fp8` with `--components text,vision,mtp` and `--override gemma4_fp8_a8` ([docs/weight-conversion.md](docs/weight-conversion.md)). That artifact has the FP8 A8 text trunk, one FP8 vocabulary table, the MTP assistant, and the vision tower. The text-only FP8 artifact has no vision.

```
ninfer-spo serve <artifact> --port 8080 --model-id local --max-context 16384 --kv-dtype bf16 \
    --spec mtp --draft-tokens 4 --vision --no-thinking \
    --device-state-slots 4 --host-context-mib 8192
```

The server takes one request at a time. A client that omits sampling gets temperature 1.0, top_k 20, top_p 0.95; top_k above 20 is rejected. Four drafts is fastest for replies of 20 to 100 tokens; `--draft-tokens auto` (6) is faster once replies reach a few hundred tokens. The server uses 44.4 GiB at 16k context and 45.7 GiB at 32k. The checkpoint behaviour, the prewarm request, and the sizing are in [docs/serving.md](docs/serving.md) under "Gemma 4 for voice chat".

#### Speed

Cold prefill on the voice artifact, measured 2026-10-29. MTP changes it by only a few milliseconds:

| Prompt | 32 | 96 | 512 | 4,096 | 16,384 | 65,536 |
|---|---:|---:|---:|---:|---:|---:|
| TTFT | 27 ms | 34 ms | 85 ms | 650 ms | 3.2 s | 24 s |

Decode, 256 greedy tokens:

| Prompt | MTP off | 4 drafts | MTP `auto` |
|---|---:|---:|---:|
| 32–512 tokens, code and docs | 45–46 | 180–193 | 220–252 |
| 4,096, code and docs | 44 | 147 | 155 |
| 4,096, one ShareGPT prompt | 44 | 169 | 204 |
| 16,384, code and docs | 42 | | 129 |
| 65,536, code and docs | 34 | | 66 |

The Gemma bench corpus is 65,536 tokens long, so 128k and 262k were not measured. On chat prompts, `auto` accepts more drafts than on the code and docs corpus (6.4 against 4.9 at 4k).

| Case | MTP off | MTP |
|---|---:|---:|
| Voice replies of 20–100 tokens, recorded session | 43 | 87 at 4 drafts, 80 at `auto` |
| 256-token chat, temperature 1.0 | 46 | 134 median at `auto` |

On a recorded 62-request voice session with 14 tools, the median TTFT is 104 ms at the client and 67 ms at the server. The p90 is 337 ms; those are the turns that add a tool result or a long user message. Only the first request is cold (about 1.1 s). The session computed 26k of its 484k prompt tokens; the rest came from checkpoints.

The QAT `q4_g32` artifact (19.9 GB) decodes 68 tok/s without MTP and 226 with MTP on code and docs. On chat prompts, though, MTP accepts only 1.95 tokens per step and drops to 79 tok/s, so it is not the voice setup.

## Documentation

| Topic | Where |
|---|---|
| Building on Windows and Linux, CUDA architecture, FFmpeg | [docs/building.md](docs/building.md) |
| Every flag and `NINFER_*` switch | [docs/configuration.md](docs/configuration.md) |
| HTTP server, endpoints, launch setups | [docs/serving.md](docs/serving.md) |
| One-shot CLI | [docs/cli.md](docs/cli.md) |
| Converting checkpoints to `.ninfer` | [docs/weight-conversion.md](docs/weight-conversion.md) |
| DeepSeek-V4.1 expert placement (capture and build) | [tools/ds41_placement/README.md](tools/ds41_placement/README.md) |
| Perplexity and KL comparisons | [docs/perplexity.md](docs/perplexity.md) |
| Using it from Pi | [docs/pi.md](docs/pi.md) |
| Engine architecture and code map | [docs/architecture.md](docs/architecture.md), [docs/code-map.md](docs/code-map.md) |
| Adding a model, test gates | [docs/adding-a-model.md](docs/adding-a-model.md), [docs/gates.md](docs/gates.md) |

## License

Apache-2.0. See `NOTICE`. This engine is derived from NInfer (https://github.com/Neroued/ninfer), including the Windows build notes checked against the headpiece747 ninfer-5090-windows tree. Those projects remain under their own copyrights.
