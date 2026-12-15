"""Build DeepSeek-V4.1 frontend fixtures from encoding.py and the tokenizers library."""

import copy
import json
import sys
from pathlib import Path

OFFICIAL = Path(r"D:\01_PROJECTS\PICOT\tmp\refs\deepseek-official")
CHAT_CASES = Path(
    r"D:\01_PROJECTS\PICOT\tmp\refs\ninfer-all\tests\fixtures\deepseek_v41\chat_cases.json"
)
PRETOKEN = Path(
    r"D:\01_PROJECTS\PICOT\tmp\refs\ninfer-all\tests\fixtures\deepseek_v41\pretokenizer_cases.json"
)
OUT = Path(__file__).resolve().parents[3] / "tests" / "models" / "deepseek_v41" / "frontend"

sys.path.insert(0, str(OFFICIAL / "encoding"))
from encoding import encode_case, encode_messages  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


def dump(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def write(name, value):
    path = OUT / name
    path.write_text(json.dumps(value, ensure_ascii=True, indent=1) + "\n", encoding="utf-8")
    print(f"{name}: {len(value)} cases")


def fill_images(value):
    if isinstance(value, dict):
        if value.get("type") == "image" and not any(value.get(key) for key in ("source", "url", "data")):
            value["url"] = "image"
        for item in value.values():
            fill_images(item)
    elif isinstance(value, list):
        for item in value:
            fill_images(item)


def normalize_calls(messages):
    for message in messages:
        calls = message.get("tool_calls")
        if not calls:
            continue
        fixed = []
        for call in calls:
            if isinstance(call, dict) and "function" in call:
                fixed.append(call)
                continue
            wrapped = {
                "type": "function",
                "id": call.get("id", ""),
                "function": {"name": call["name"], "arguments": call.get("arguments", {})},
            }
            if "namespace" in call:
                wrapped["namespace"] = call["namespace"]
            fixed.append(wrapped)
        message["tool_calls"] = fixed


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(OFFICIAL / "tokenizer.json"))

    extra = [
        "Hello",
        "don't I'M you'RE",
        " \n\n\t ",
        "a  b",
        "def f(x):\n    return x + 1",
        "price 12345 end",
        "hi \U0001f600",
        "\u4f60\u597d",
        "\u3042\u30a2A",
        "line1\r\nline2",
        "<think></think>",
        "  spaces   end",
        "symbol: (a+b)*c",
    ]
    pre = json.loads(PRETOKEN.read_text(encoding="utf-8"))
    texts = [item["text"] for item in pre] + extra
    encoded = []
    for text in texts:
        ids = tokenizer.encode(text).ids
        encoded.append(
            {"text": text, "ids": ids, "decoded": tokenizer.decode(ids, skip_special_tokens=False)}
        )
    write("tokenizer_cases.json", encoded)
    write("pretokenizer_cases.json", pre)

    def load_official(path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = [data]
        elif data and isinstance(data[0], dict) and "role" in data[0]:
            data = [{"messages": data}]
        if len(data) != 1:
            raise SystemExit(f"{path.name} has {len(data)} cases")
        case = copy.deepcopy(data[0])
        messages = case["messages"]
        if "tools" in case:
            messages[0]["tools"] = case.pop("tools")
        return case

    official = []
    for path in sorted((OFFICIAL / "encoding" / "tests").glob("test_input_*.json")):
        case = load_official(path)
        prompt, images = encode_case(case, "chat")
        ids = tokenizer.encode(prompt).ids
        official.append(
            {
                "name": path.stem,
                "case_json": dump(case),
                "expected": prompt,
                "ids": ids,
                "images": [image.get("url", "") for image in images],
            }
        )
    write("official_cases.json", official)

    chat = []
    for index, case in enumerate(json.loads(CHAT_CASES.read_text(encoding="utf-8"))):
        oracle = copy.deepcopy(case)
        fill_images(oracle)
        messages = oracle["messages"]
        normalize_calls(messages)
        if oracle.get("tools") and messages:
            messages[0]["tools"] = oracle["tools"]
        thinking = "thinking" if oracle.get("thinking", True) else "chat"
        drop = True
        if oracle.get("preserve_thinking") is not None:
            drop = not oracle["preserve_thinking"]
        prompt = encode_messages(
            messages,
            thinking_mode=thinking,
            drop_thinking=drop,
            reasoning_effort=oracle.get("reasoning_effort"),
        )
        chat.append(
            {
                "name": f"{oracle.get('name', 'chat')}_{index}",
                "case_json": dump(oracle),
                "expected": prompt,
                "ids": tokenizer.encode(prompt).ids,
            }
        )
    write("chat_cases.json", chat)
    write("template_cases.json", template_cases(tokenizer))


def raise_exception(message):
    raise RuntimeError(str(message))


def template_cases(tokenizer):
    from jinja2 import Environment, FileSystemLoader

    env = Environment(loader=FileSystemLoader(str(OFFICIAL)))
    env.globals["raise_exception"] = raise_exception
    template = env.get_template("chat_template.jinja")
    hello = [{"role": "user", "content": "Hello"}]
    remembered = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer", "reasoning_content": "Because"},
        {"role": "user", "content": "Again"},
    ]
    tools = [
        {
            "type": "function",
            "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}},
        }
    ]
    specs = []
    for name in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        specs.append((f"effort_{name}", hello, {"reasoning_effort": name}))
    specs.append(("effort_40", hello, {"reasoning_effort": 40}))
    specs.append(("thinking_true", hello, {"thinking": True}))
    specs.append(("thinking_false", hello, {"thinking": False}))
    specs.append(("enable_thinking_true", hello, {"enable_thinking": True}))
    specs.append(("enable_thinking_false", hello, {"enable_thinking": False}))
    specs.append(("mode_thinking", hello, {"thinking_mode": "thinking"}))
    specs.append(("mode_chat", hello, {"thinking_mode": "chat"}))
    specs.append(("thinking_over_none", hello, {"thinking": True, "reasoning_effort": "none"}))
    specs.append(("drop_true", remembered, {"drop_thinking": True}))
    specs.append(("drop_false", remembered, {"drop_thinking": False}))
    specs.append(("drop_true_tools", remembered, {"drop_thinking": True, "tools": tools}))
    specs.append(("drop_false_tools", remembered, {"drop_thinking": False, "tools": tools}))
    alias = [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer", "thinking": "Because"},
        {"role": "user", "content": "Again"},
    ]
    specs.append(("thinking_alias", alias, {"drop_thinking": False}))
    specs.append(("tools_on_user", hello, {"tools": tools}))
    specs.append(("no_generation_header", hello, {"add_generation_prompt": False}))

    cases = []
    for name, messages, fields in specs:
        kwargs = {"add_generation_prompt": True}
        kwargs.update(fields)
        rendered = template.render(messages=messages, **kwargs)
        case = {"messages": messages, "add_generation_prompt": True}
        case.update(fields)
        expected = rendered
        comparable = name != "thinking_alias" and name != "no_generation_header" and fields.get(
            "reasoning_effort"
        ) in (None, "low", "high", "max", 40)
        if comparable:
            copied = copy.deepcopy(messages)
            if fields.get("tools"):
                copied.insert(0, {"role": "system", "content": "", "tools": fields["tools"]})
            mode = "thinking"
            if fields.get("thinking") is False or fields.get("enable_thinking") is False or fields.get(
                "thinking_mode"
            ) == "chat":
                mode = "chat"
            if fields.get("thinking_mode") == "thinking" or fields.get("thinking") is True or fields.get(
                "enable_thinking"
            ) is True:
                mode = "thinking"
            other = encode_messages(
                copied,
                thinking_mode=mode,
                drop_thinking=fields.get("drop_thinking", True),
                reasoning_effort=fields.get("reasoning_effort"),
            )
            if other != rendered:
                print(f"difference {name}: template and encoding.py disagree; expected follows encoding.py")
                expected = other
        cases.append(
            {
                "name": name,
                "case_json": dump(case),
                "expected": expected,
                "ids": tokenizer.encode(expected).ids,
            }
        )
    return cases


if __name__ == "__main__":
    main()
