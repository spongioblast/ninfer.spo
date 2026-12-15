"""Oracle fixtures for the DeepSeek-V4.1 vision preprocessor and encoder.

Usage: python fixtures_vision.py [out_dir]
Default: D:\\01_PROJECTS\\PICOT\\tmp\\ds41\\fixtures\\vision
Run with CUDA_VISIBLE_DEVICES pointed at the RTX 3090.

Preprocessing is image_processor.py. The encoder is the official ViT and Aligner.
Attention uses the math SDPA (full fp32) so the scores are not a flash-kernel
approximation. Tiny weights come from the converted checkpoint. A second pair of
blocks uses the real shapes with random bf16 weights; norms are stored as bf16,
matching the release.
"""

import io
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

ORACLE = Path(r"D:\01_PROJECTS\PICOT\tmp\ds41\oracle")
OFFICIAL = Path(r"D:\01_PROJECTS\PICOT\tmp\refs\deepseek-official\inference")
TINY = Path(r"D:\01_PROJECTS\PICOT\tmp\ds41\tiny\hf\model-00001-of-00001.safetensors")
sys.path[:0] = [str(ORACLE), str(OFFICIAL)]

from image_processor import image_token_types, load_image  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402
from vision import Aligner, RMSNorm, ViT  # noqa: E402

CASES = (
    ("small", 36, 48, 1),
    ("wide", 90, 400, 2),
    ("tall", 420, 80, 3),
    ("square", 588, 588, 4),
    ("huge", 1600, 2000, 5),
    ("span1024", 588, 3024, 6),
)
REAL_CASES = ("small", "wide")


class Args:
    def __init__(self, layers, dim, heads, inter, text_dim):
        self.vision_n_layers = layers
        self.vision_dim = dim
        self.vision_n_heads = heads
        self.vision_inter_dim = inter
        self.vision_patch_size = 14
        self.vision_rope_theta = 10000.0
        self.vision_downsample_ratio = 3
        self.vision_max_n_token = 1024
        self.vision_min_pixels = 544 * 544
        self.vision_max_wh_ratio = None
        self.dim = text_dim


def save_bf16(path, tensor):
    bits = tensor.detach().to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    np.save(path, np.ascontiguousarray(bits))


def save_i32(path, array):
    np.save(path, np.ascontiguousarray(np.asarray(array, dtype=np.int32)))


def rgb_image(height, width, seed):
    values = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(values, "RGB").save(buffer, format="PNG")
    with Image.open(io.BytesIO(buffer.getvalue())) as opened:
        roundtrip = np.asarray(opened.convert("RGB"))
    if not np.array_equal(roundtrip, values):
        raise RuntimeError(f"png roundtrip changed {width}x{height}")
    return values, buffer.getvalue()


def prepare(rgb, args):
    buffer = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buffer, format="PNG")
    patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image({"data": buffer.getvalue()}, args)
    types = image_token_types(n_llm_h, n_llm_w)
    return patches, types, n_vit_h, n_vit_w, n_llm_h, n_llm_w


def encode(vit, aligner, patches, n_h, n_w):
    with sdpa_kernel(SDPBackend.MATH), torch.inference_mode():
        return aligner(vit(patches.cuda(), n_h, n_w), n_h, n_w)


def span_from(types, embeds, start, end, newline):
    out = torch.zeros(types.numel(), embeds.shape[-1], dtype=torch.bfloat16, device="cpu")
    out[types == 0] = start.to(torch.bfloat16).cpu()
    out[types == 3] = end.to(torch.bfloat16).cpu()
    out[types == 2] = newline.to(torch.bfloat16).cpu()
    out[types == 1] = embeds.to(torch.bfloat16).cpu()
    return out


def write_weights(directory, vit, aligner, start, end, newline):
    directory.mkdir(parents=True, exist_ok=True)
    weights = dict(vit.state_dict())
    save_bf16(directory / "patch_w.npy", weights["patch_embed.proj.weight"])
    save_bf16(directory / "patch_b.npy", weights["patch_embed.proj.bias"])
    save_bf16(directory / "final_norm.npy", weights["norm.weight"])
    for index, _block in enumerate(vit.blocks):
        prefix = f"l{index}_"
        save_bf16(directory / f"{prefix}norm1.npy", weights[f"blocks.{index}.norm1.weight"])
        save_bf16(directory / f"{prefix}wqkv_w.npy", weights[f"blocks.{index}.attn.wqkv.weight"])
        save_bf16(directory / f"{prefix}wqkv_b.npy", weights[f"blocks.{index}.attn.wqkv.bias"])
        save_bf16(directory / f"{prefix}wo_w.npy", weights[f"blocks.{index}.attn.wo.weight"])
        save_bf16(directory / f"{prefix}wo_b.npy", weights[f"blocks.{index}.attn.wo.bias"])
        save_bf16(directory / f"{prefix}norm2.npy", weights[f"blocks.{index}.norm2.weight"])
        save_bf16(directory / f"{prefix}w1.npy", weights[f"blocks.{index}.mlp.w1.weight"])
        save_bf16(directory / f"{prefix}w2.npy", weights[f"blocks.{index}.mlp.w2.weight"])
    aligned = dict(aligner.state_dict())
    save_bf16(directory / "aligner_w1.npy", aligned["w1.weight"])
    save_bf16(directory / "aligner_b1.npy", aligned["w1.bias"])
    save_bf16(directory / "aligner_w2.npy", aligned["w2.weight"])
    save_bf16(directory / "aligner_b2.npy", aligned["w2.bias"])
    save_bf16(directory / "image_start.npy", start)
    save_bf16(directory / "image_end.npy", end)
    save_bf16(directory / "image_newline.npy", newline)


def load_tiny(args):
    blob = {}
    with safe_open(TINY, framework="pt", device="cpu") as handle:
        for name in handle.keys():
            if name.startswith(("vision.", "aligner.", "image_")):
                blob[name] = handle.get_tensor(name)
    vit = ViT(args).cuda()
    aligner = Aligner(args).cuda()
    vision = {key[len("vision.") :]: value for key, value in blob.items() if key.startswith("vision.")}
    aligned = {key[len("aligner.") :]: value for key, value in blob.items() if key.startswith("aligner.")}
    vit.load_state_dict(vision)
    aligner.load_state_dict(aligned)
    return vit, aligner, blob["image_start"], blob["image_end"], blob["image_newline"]


def build_real(args):
    torch.manual_seed(41)
    vit = ViT(args).cuda()
    aligner = Aligner(args).cuda()
    with torch.no_grad():
        for module in vit.modules():
            if isinstance(module, RMSNorm):
                module.weight.normal_()
                module.weight.copy_(module.weight.detach().to(torch.bfloat16).float())
        start = torch.randn(args.dim, dtype=torch.bfloat16)
        end = torch.randn(args.dim, dtype=torch.bfloat16)
        newline = torch.randn(args.dim, dtype=torch.bfloat16)
    return vit, aligner, start, end, newline


def write_case(directory, name, rgb, patches, types, grid, embeds, span):
    case = directory / name
    case.mkdir(parents=True, exist_ok=True)
    np.save(case / "rgb.npy", rgb)
    save_i32(case / "grid.npy", grid)
    save_i32(case / "types.npy", types.cpu().numpy())
    save_bf16(case / "patches.npy", patches)
    if embeds is not None:
        save_bf16(case / "embeds.npy", embeds)
        save_bf16(case / "span.npy", span)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"D:\01_PROJECTS\PICOT\tmp\ds41\fixtures\vision")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the vision oracle")

    tiny = Args(2, 64, 4, 128, 256)
    real = Args(2, 1024, 16, 2816, 5120)
    vit, aligner, start, end, newline = load_tiny(tiny)
    write_weights(out / "tiny", vit, aligner, start, end, newline)
    real_vit, real_aligner, real_start, real_end, real_newline = build_real(real)
    write_weights(out / "real", real_vit, real_aligner, real_start, real_end, real_newline)

    lines = [
        "tiny 2 64 4 128 14 3 256",
        "real 2 1024 16 2816 14 3 5120",
    ]
    for name, height, width, seed in CASES:
        rgb, _png = rgb_image(height, width, seed)
        patches, types, n_vit_h, n_vit_w, n_llm_h, n_llm_w = prepare(rgb, tiny)
        embeds = encode(vit, aligner, patches, n_vit_h, n_vit_w)
        canvas_h = n_vit_h * tiny.vision_patch_size
        canvas_w = n_vit_w * tiny.vision_patch_size
        grid = (n_llm_h, n_llm_w, n_vit_h, n_vit_w, canvas_h, canvas_w, int(types.numel()))
        merged = span_from(types, embeds, start, end, newline)
        write_case(out / "cases", name, rgb, patches, types, grid, embeds, merged)
        lines.append(f"case {name}")
        if name in REAL_CASES:
            real_patches, real_types, rh, rw, _lh, _lw = prepare(rgb, real)
            if not torch.equal(real_patches, patches) or not torch.equal(real_types, types):
                raise RuntimeError(f"{name}: tiny and real preprocessing diverged")
            real_embeds = encode(real_vit, real_aligner, real_patches, rh, rw)
            real_span = span_from(real_types, real_embeds, real_start, real_end, real_newline)
            save_bf16(out / "cases" / name / "real_embeds.npy", real_embeds)
            save_bf16(out / "cases" / name / "real_span.npy", real_span)
            lines.append(f"realcase {name}")
        print(f"{name}: vit {n_vit_h}x{n_vit_w} llm {n_llm_h}x{n_llm_w} tokens {int(types.numel())}", flush=True)

    media = out / "media"
    media.mkdir(parents=True, exist_ok=True)
    gradient = np.zeros((64, 96, 3), dtype=np.uint8)
    gradient[..., 0] = np.linspace(0, 255, 96, dtype=np.uint8)
    gradient[..., 1] = np.linspace(0, 255, 64, dtype=np.uint8)[:, None]
    gradient[..., 2] = 90
    image = Image.fromarray(gradient, "RGB")
    image.save(media / "sample.png")
    image.save(media / "sample.jpg", quality=90)
    with Image.open(media / "sample.png") as opened:
        np.save(media / "png_rgb.npy", np.asarray(opened.convert("RGB")))
    with Image.open(media / "sample.jpg") as opened:
        np.save(media / "jpg_rgb.npy", np.asarray(opened.convert("RGB")))
    lines.append("media sample.png")
    lines.append("media sample.jpg")
    (out / "manifest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
