"""Sends a workload to a DeepSeek-V4.1 server that writes NINFER_ROUTING_DUMP, one segment at a time.

Before each request it appends "# segment <name>" to the dump, so make_placement.py can use or
skip segments by name. The server must run on this machine with NINFER_ROUTING_DUMP set to the
same path as --dump.

Segments, in order:
  built-in   code, prose, code2 (two coding tasks and an essay), unless --prompts is given
  --prompts  a JSON list of {"name": ..., "prompt": "..."} or {"name": ..., "messages": [...]},
             each with an optional "max_tokens"
  --pi-session  a Pi session .jsonl file, or a folder whose largest .jsonl is used; repeatable.
             The history is replayed as one request (up to --agent-chars of text) that ends with
             "Continue", so the model writes the next agent turn.

Usage:
  python tools/ds41_placement/capture_routes.py --dump routes.txt [--url http://127.0.0.1:8014]
      [--prompts prompts.json] [--pi-session PATH ...] [--report capture.json]
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

BUILTIN = [
    ("code", "Write a Python module for an LRU cache with per-entry TTL, thread safety, and pytest tests. "
             "Explain the design briefly first.", 900),
    ("prose", "Write an essay of about 700 words on how the printing press changed European science and "
              "religion.", 900),
    ("code2", "Write a Rust CLI that tails a log file and counts HTTP status codes per minute, with unit "
              "tests. Explain the structure first.", 900),
]
CONTINUE = "Continue: state the next step, then write the code for it."


def post(url, payload, timeout):
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def model_id(base):
    with urllib.request.urlopen(f"{base}/v1/models", timeout=30) as response:
        return json.loads(response.read())["data"][0]["id"]


def text_of(content):
    if isinstance(content, str):
        return content
    parts = []
    for item in content or []:
        kind = item.get("type")
        if kind == "text":
            parts.append(item.get("text", ""))
        elif kind == "toolCall":
            parts.append(f"[tool call {item.get('name')} {json.dumps(item.get('arguments'))[:1500]}]")
    return "\n".join(p for p in parts if p)


def pi_session_messages(path, budget_chars):
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.jsonl"), key=lambda p: p.stat().st_size, reverse=True)
        if not files:
            sys.exit(f"no .jsonl session in {path}")
        path = files[0]
    messages = []
    used = 0
    for line in path.open(encoding="utf-8"):
        entry = json.loads(line)
        message = entry.get("message") or {}
        role = message.get("role")
        if entry.get("type") != "message" or role not in ("user", "assistant", "toolResult"):
            continue
        text = text_of(message.get("content"))
        if role == "toolResult":
            text = "Tool result:\n" + text[:2000]
            role = "user"
        if not text.strip():
            continue
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += "\n\n" + text
        else:
            messages.append({"role": role, "content": text})
        used += len(text)
        if used >= budget_chars:
            break
    if not messages:
        sys.exit(f"{path} has no user or assistant messages")
    if messages[-1]["role"] == "user":
        messages[-1]["content"] += "\n\n" + CONTINUE
    else:
        messages.append({"role": "user", "content": CONTINUE})
    return path, messages


def segments(args):
    out = []
    if args.prompts:
        for item in json.loads(Path(args.prompts).read_text(encoding="utf-8")):
            messages = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
            out.append((item["name"], messages, int(item.get("max_tokens", 900))))
    else:
        out += [(name, [{"role": "user", "content": prompt}], tokens) for name, prompt, tokens in BUILTIN]
    names = {name for name, _, _ in out}
    for raw in args.pi_session:
        path, messages = pi_session_messages(raw, args.agent_chars)
        words = "".join(c if c.isalnum() else " " for c in path.parent.name).split()
        name = "agent_" + (words[-1] if words else "session")
        while name in names:
            name += "_"
        names.add(name)
        out.append((name, messages, args.agent_tokens))
    for name, _, _ in out:
        if not name or any(c.isspace() for c in name):
            sys.exit(f"segment name {name!r} must be one word")
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True, help="the server's NINFER_ROUTING_DUMP path")
    ap.add_argument("--url", default="http://127.0.0.1:8014", help="server base URL")
    ap.add_argument("--prompts", help="JSON list of prompt segments; replaces the built-in ones")
    ap.add_argument("--pi-session", action="append", default=[], help="Pi session file or folder (repeatable)")
    ap.add_argument("--agent-chars", type=int, default=40000, help="history text taken from each Pi session")
    ap.add_argument("--agent-tokens", type=int, default=700, help="reply tokens for each Pi session")
    ap.add_argument("--report", help="JSON file for per-segment usage and timing")
    ap.add_argument("--timeout", type=float, default=1800.0, help="seconds per request")
    args = ap.parse_args()

    dump = Path(args.dump)
    if not dump.exists():
        sys.exit(f"{dump} does not exist; start the server with NINFER_ROUTING_DUMP={dump} first")
    base = args.url.rstrip("/")
    model = model_id(base)
    report = []
    for name, messages, max_tokens in segments(args):
        with dump.open("a", encoding="ascii") as f:
            f.write(f"# segment {name}\n")
        start = time.perf_counter()
        body = post(f"{base}/v1/chat/completions",
                    {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0},
                    args.timeout)
        seconds = time.perf_counter() - start
        usage = body.get("usage", {})
        report.append({"segment": name, "seconds": round(seconds, 1), "usage": usage,
                       "reply_head": (body["choices"][0]["message"].get("content") or "")[:300]})
        print(f"{name}: {usage.get('prompt_tokens', '?')} prompt, {usage.get('completion_tokens', '?')} "
              f"generated, {seconds:.1f} s", flush=True)
    with dump.open("a", encoding="ascii") as f:
        f.write("# end\n")
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
