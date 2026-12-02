# Pi

Pi talks to this engine over HTTP as an OpenAI-compatible server. The model id it sends is `Qwen/Qwen3.8-Flash-Next`.

The Windows launcher is `scripts/serve.cmd`. It reads `NINFER_MODEL` (the `.ninfer` artifact), `NINFER_PORT` (8003 if unset), and `NINFER_BUILD` (the build folder, relative to the repo root or absolute; `..\build-spo-release` if unset). `NINFER_LM_HEAD_DRAFT=0` leaves out `--lm-head-draft`. The script selects GPU 1 by PCI bus order (it does not check the device name), so `--device 0` is that visible device. The arguments, including 16 device state slots, are in the script. Arguments given to the script are appended after its own, and a repeated flag takes its last value, so `scripts\serve.cmd --draft-tokens 3` overrides the script's `auto`.

Preserve-thinking is on, so a client that wants the next turn to reuse the assistant prefix sends `reasoning_content` back. The structural prefix (tools, then the leading system message) is what a second chat with the same tools and system prompt reuses.

Build the release preset with `scripts\build.cmd release` before starting the script. The binary comes from `NINFER_BUILD`.

## Provider entry

Pi reads the server from `~/.pi/agent/models.json`. Pi uses Chat Completions (`openai-completions`), and thinking is switched through the chat template:

```json
"ninfer": {
  "baseUrl": "http://127.0.0.1:8003/v1",
  "api": "openai-completions",
  "apiKey": "none",
  "compat": {
    "supportsDeveloperRole": false,
    "supportsReasoningEffort": false,
    "thinkingFormat": "qwen-chat-template"
  },
  "models": [{
    "id": "Qwen/Qwen3.8-Flash-Next",
    "reasoning": true,
    "input": ["text", "image"],
    "contextWindow": 262144,
    "maxTokens": 98304,
    "compat": { "thinkingFormat": "qwen-chat-template", "thinkingTokenBudgetField": "thinking_token_budget" }
  }]
}
```

`contextWindow` matches the script's `--max-context`. `input` lists `image` because the script starts with `--vision`. Without `--api-key` the server accepts any key. With it, the provider's key must match.

## Options for agent sessions

These are off by default. Pass them to `scripts\serve.cmd`.

| Option | What it does for Pi |
|---|---|
| `--draft-window 15` | Lets a lone request verify up to 15 MTP drafts per round instead of 7. Edit calls and file rewrites accept long runs of drafts. Batched requests keep 7. |
| `--stream-tool-calls` | Sends a tool call's name and argument fragments while the model writes them, instead of the whole call at the end. Applies to Chat Completions, which is what Pi uses. String arguments stream in pieces (`write`'s `content`). Other values arrive whole, so Pi's `edit` sends its `edits` array in one piece after `path`. A call cut off by `max_tokens` ends with `finish_reason: length`. Pi maps that to `stopReason: "length"` and does not run the tool: the agent loop fails every tool call in the turn before it looks at the arguments, and tells the model the output token limit was hit. It does not get there through `argumentsError`. If the terminal parser rejects a region after a call has already streamed, or reads calls that differ from the streamed ones, and the stop is a normal stop, the server appends a trailing comma to those arguments so they are not valid JSON. Pi then sets `argumentsError` and does not run the call, while `finish_reason` stays `tool_calls`. |
| `--keep-awake-after-ms 120000` | After each request, keeps the card at work for two minutes so the next turn does not pay the idle clock-down. Pi's own `cacheWarming` does not apply here: it only warms models that declare a prompt-cache lifetime, so it sends nothing to this server. The card draws more power while this runs. |
| `--rewrite-tail 12` | A cold prefill of a long Pi history (after a restart, `pi -r`, or a reopened session) splits only at the last 12 rewrite frontiers, not at every one. That prefill is faster, but its replies are not byte-identical to the live session's. A warm turn is unchanged only when its uncached new text has at most 12 rewrite frontiers. A smaller tail can also speed a warm turn up: tail 1 was about 40 ms faster. |

Example:

```bat
scripts\serve.cmd --draft-window 15 --stream-tool-calls --keep-awake-after-ms 120000
```

The server is ready when `GET /v1/models` answers. `GET /metrics` uses `ninfer_*` names, not vLLM's, so a client that reads only vLLM's counters sees none of them.
