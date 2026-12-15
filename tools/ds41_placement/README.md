# DeepSeek-V4.1 expert placement

DeepSeek-V4.1-Flash does not fit one GPU. Hybrid mode keeps the hottest routed experts in VRAM and
runs the rest on the CPU. Which experts those are decides decode speed: a placement built from your
own traffic roughly halves the cold experts per step against the default of lowest expert ids.

These two scripts build that file:

| Script | Role |
|---|---|
| `capture_routes.py` | Sends prompts to a running server and marks segments in its route dump |
| `make_placement.py` | Turns the dump into a `DS41RTS1` file for `NINFER_EXPERT_PLACEMENT` |

The router, not the placement, chooses experts, so a capture taken with no placement (or an old one)
is fine. Capture without a placement is slower; that is expected.

## Full command (Windows)

From the repository root. Paths below are examples; change the model and the output folder.
Leave `CUDA_VISIBLE_DEVICES` on the GPU that holds the model (here the RTX PRO 6000 is device 1).

**1. Start a capture server** (no placement, dump enabled):

```powershell
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "1"
$env:NINFER_MODEL = "D:\99_LLM_MODELS\DeepSeek-V4.1-Flash-1214\ninfer\deepseek_v41.ninfer"
$dir = "D:\99_LLM_MODELS\DeepSeek-V4.1-Flash-1214\placement"
New-Item -ItemType Directory -Force $dir | Out-Null
$env:NINFER_ROUTING_DUMP = "$dir\routes.txt"
Remove-Item Env:NINFER_EXPERT_PLACEMENT -ErrorAction SilentlyContinue
Remove-Item $env:NINFER_ROUTING_DUMP -ErrorAction SilentlyContinue
.\scripts\serve_deepseek41.cmd
```

Wait until the server prints ready and `GET http://127.0.0.1:8014/v1/models` answers. Loading from
NVMe takes about 7 minutes; from a hard disk, about 40.

**2. Capture routes** in a second shell. Built-in segments alone (`code`, `prose`, `code2`) are
enough for a first file. Adding a few of your own Pi agent sessions improves the ranking for that
kind of work:

```powershell
cd <repo>
python tools\ds41_placement\capture_routes.py `
  --dump D:\99_LLM_MODELS\DeepSeek-V4.1-Flash-1214\placement\routes.txt `
  --report D:\99_LLM_MODELS\DeepSeek-V4.1-Flash-1214\placement\capture.json `
  --pi-session $env:USERPROFILE\.pi\agent\sessions\<session-folder-1> `
  --pi-session $env:USERPROFILE\.pi\agent\sessions\<session-folder-2> `
  --pi-session $env:USERPROFILE\.pi\agent\sessions\<session-folder-3>
```

Each `--pi-session` is a `.jsonl` file or a folder; the largest `.jsonl` in a folder is used. The
built-in prompts run unless you pass `--prompts`. A six-segment capture like the one behind the
README numbers takes about 10 minutes once the server is up.

**3. Stop the capture server** (Ctrl+C in the first shell), then build the placement:

```powershell
python tools\ds41_placement\make_placement.py `
  D:\99_LLM_MODELS\DeepSeek-V4.1-Flash-1214\placement\routes.txt `
  D:\99_LLM_MODELS\DeepSeek-V4.1-Flash-1214\placement\routes_v1.ds41rts
```

It prints how many decode and prefill forwards it saw. A healthy capture has thousands of decode
forwards and tens of thousands of distinct (layer, expert) pairs.

**4. Serve with the placement:**

```powershell
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "1"
$env:NINFER_MODEL = "D:\99_LLM_MODELS\DeepSeek-V4.1-Flash-1214\ninfer\deepseek_v41.ninfer"
$env:NINFER_EXPERT_PLACEMENT = "D:\99_LLM_MODELS\DeepSeek-V4.1-Flash-1214\placement\routes_v1.ds41rts"
Remove-Item Env:NINFER_ROUTING_DUMP -ErrorAction SilentlyContinue
.\scripts\serve_deepseek41.cmd
```

Startup should print `expert_placement=...` and `hybrid experts: ready hot=3613 (63.3 GiB VRAM)`
on a 96 GB card at the launcher's 512k context. You can also pass `--expert-placement PATH` instead of the environment variable.

## Scoring

`make_placement.py` scores each (layer, expert) as

```
decode_uses * 1000 + min(prefill_uses, 999)
```

A decode forward is any MoE pass whose longest call has at most 8 rows (decode and DSpark verify).
Longer calls are prefill chunks; they only break ties among experts with the same decode count. The
server keeps the highest scores across all layers until the VRAM budget is full, and breaks equal
scores by flat expert index.

Use `--segments code,prose,agent_walder` to train on a subset and hold the rest out. Rebuild from
all segments for the file you actually serve.

## Custom prompts

`--prompts` replaces the three built-in segments with a JSON list:

```json
[
  {"name": "code", "prompt": "Write a Python LRU cache with tests.", "max_tokens": 900},
  {"name": "chat", "messages": [
    {"role": "system", "content": "You are a coding agent."},
    {"role": "user", "content": "Explain the upload handler."}
  ], "max_tokens": 700}
]
```

Segment names must be one word (letters, digits, underscore).

## Linux

Same steps with `scripts/serve_deepseek41.sh` if you have it, or the equivalent `ninfer-spo serve`
line from that script. Set `NINFER_ROUTING_DUMP` and `NINFER_EXPERT_PLACEMENT` the same way, and run
the two Python scripts with forward slashes.
