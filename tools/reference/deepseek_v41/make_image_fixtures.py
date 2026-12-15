"""Image-span fixtures from the official prepare_vl_inputs and tokenizer."""

import base64
import hashlib
import io
import json
import sys
from pathlib import Path

from PIL import Image

OFFICIAL = Path(r"D:\01_PROJECTS\PICOT\tmp\refs\deepseek-official")
OUT = Path(__file__).resolve().parents[3] / "tests" / "models" / "deepseek_v41" / "frontend"

sys.path.insert(0, str(OFFICIAL / "inference"))
sys.path.insert(0, str(OFFICIAL / "encoding"))
from encoding import IMAGE_PLACEHOLDER  # noqa: E402
from image_processor import prepare_vl_inputs  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


class OfficialTokenizer:
    def __init__(self, path):
        self.impl = Tokenizer.from_file(str(path))
        self.unk_token_id = self.impl.token_to_id("<unk>")

    def encode(self, text):
        return self.impl.encode(text, add_special_tokens=False).ids

    def convert_tokens_to_ids(self, token):
        return self.impl.token_to_id(token)


class Args:
    pass


def load_args(max_tokens):
    config = json.loads((OFFICIAL / "inference" / "config.json").read_text(encoding="utf-8"))
    args = Args()
    args.vision_patch_size = config["vision_patch_size"]
    args.vision_downsample_ratio = config["vision_downsample_ratio"]
    args.vision_max_n_token = max_tokens
    args.vision_min_pixels = config["vision_min_pixels"]
    args.vision_max_wh_ratio = config["vision_max_wh_ratio"]
    args.image_token_id = config["image_token_id"]
    args.vision_enabled = config["vision_n_layers"] > 0
    return args


def png_bytes(width, height, color):
    image = Image.new("RGB", (width, height), color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def image_record(raw, image):
    types = [int(value) for value in image.types.tolist()]
    return {
        "png_base64": base64.b64encode(raw).decode("ascii"),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "width": int(Image.open(io.BytesIO(raw)).width),
        "height": int(Image.open(io.BytesIO(raw)).height),
        "n_tokens": len(types),
        "n_vit_h": int(image.n_vit_h),
        "n_vit_w": int(image.n_vit_w),
        "types": types,
    }


def build_case(name, pictures, args, tokenizer):
    prompt = "left "
    records = []
    for index, (width, height, color) in enumerate(pictures):
        if index:
            prompt += " mid "
        prompt += IMAGE_PLACEHOLDER
        records.append(png_bytes(width, height, color))
    prompt += " right"
    tokens, types, images = prepare_vl_inputs(
        prompt, [{"data": raw} for raw in records], tokenizer, args
    )
    if images is None or len(images) != len(records):
        raise RuntimeError(f"{name} image count")
    stored = [image_record(raw, image) for raw, image in zip(records, images)]
    cursor = 0
    for image in stored:
        while cursor < len(types) and types[cursor] == -1:
            cursor += 1
        end = cursor + image["n_tokens"]
        if types[cursor:end] != image["types"]:
            raise RuntimeError(f"{name} types diverged")
        if tokens[cursor:end] != [args.image_token_id] * image["n_tokens"]:
            raise RuntimeError(f"{name} token id diverged")
        cursor = end
    return {
        "name": name,
        "max_image_tokens": args.vision_max_n_token,
        "image_token_id": args.image_token_id,
        "images": stored,
    }


def main():
    tokenizer = OfficialTokenizer(OFFICIAL / "tokenizer.json")
    default = load_args(1024)
    tight = load_args(64)
    cases = [
        build_case("square_28", [(28, 28, (10, 20, 30))], default, tokenizer),
        build_case("wide_64x32", [(64, 32, (40, 50, 60))], default, tokenizer),
        build_case("photo_800x600", [(800, 600, (70, 80, 90))], default, tokenizer),
        build_case("tall_100x800", [(100, 800, (11, 22, 33))], default, tokenizer),
        build_case(
            "pair",
            [(28, 28, (10, 20, 30)), (64, 32, (40, 50, 60))],
            default,
            tokenizer,
        ),
        build_case("budget_64", [(800, 600, (70, 80, 90))], tight, tokenizer),
    ]
    path = OUT / "image_cases.json"
    path.write_text(json.dumps(cases, ensure_ascii=True, indent=1) + "\n", encoding="utf-8")
    for case in cases:
        sizes = [f"{image['n_tokens']} ({image['n_vit_h']}x{image['n_vit_w']})" for image in case["images"]]
        print(f"{case['name']} max {case['max_image_tokens']}: {', '.join(sizes)}")


if __name__ == "__main__":
    main()
