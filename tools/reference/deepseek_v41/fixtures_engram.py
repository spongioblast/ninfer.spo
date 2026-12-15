"""Oracle fixtures for the DeepSeek-V4.1 Engram hash and GPU gate.

Usage: python fixtures_engram.py [out_dir]
Default: D:\\01_PROJECTS\\PICOT\\tmp\\ds41\\fixtures\\engram
Run with CUDA_VISIBLE_DEVICES pointed at the RTX 3090.
Hash ids are the official NgramHashState, including a masked image span.
"""

import json
import os
import sys

import numpy as np
import torch

ORACLE = r"D:\01_PROJECTS\PICOT\tmp\ds41\oracle"
OFFICIAL = r"D:\01_PROJECTS\PICOT\tmp\refs\deepseek-official\inference"
TINY = r"D:\01_PROJECTS\PICOT\tmp\ds41\tiny"
sys.path[:0] = [ORACLE, OFFICIAL]

from engram import EngramLayout, NgramHashState  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
import model as dsm  # noqa: E402

EPS = 1e-20
CLAMP = 1e-6


class HfTokenizer:
    def __init__(self, path):
        self.backend_tokenizer = Tokenizer.from_file(path)

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


def save_bf16(path, tensor):
    bits = tensor.detach().to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    np.save(path, np.ascontiguousarray(bits))


def save_f32(path, tensor):
    np.save(path, tensor.detach().float().contiguous().cpu().numpy().astype(np.float32))


def save_i32(path, array):
    if torch.is_tensor(array):
        array = array.detach().to(torch.int32).cpu().numpy()
    np.save(path, np.ascontiguousarray(np.asarray(array, dtype=np.int32)))


def save_i64(path, tensor):
    np.save(path, tensor.detach().to(torch.int64).contiguous().cpu().numpy())


def save_u8(path, array):
    if torch.is_tensor(array):
        array = array.detach().to(torch.uint8).cpu().numpy()
    np.save(path, np.ascontiguousarray(np.asarray(array, dtype=np.uint8)))


def pack_rows(codes, scales):
    rows, dim = codes.shape
    row_bytes = dim + dim // 32
    packed = np.zeros((rows, row_bytes), dtype=np.uint8)
    packed[:, :dim] = codes
    packed[:, dim:] = scales
    return packed


def dequant(packed, dim):
    rows = packed.shape[0]
    codes = packed[:, :dim]
    scales = packed[:, dim : dim + dim // 32]
    values = torch.from_numpy(codes).cuda().view(torch.float8_e4m3fn).float()
    scale = torch.from_numpy(scales).cuda().view(torch.float8_e8m0fnu).float()
    out = (values.unflatten(-1, (-1, 32)) * scale.unsqueeze(-1)).flatten(-2)
    return out.to(torch.bfloat16)


def gate(h, kv, q_weight, k_weight, live):
    hc, dim = q_weight.shape
    key = kv[:, : hc * dim].float().view(-1, hc, dim)
    value = kv[:, hc * dim :].float()
    weight = q_weight.float() * k_weight.float()
    hf = h.float()
    rstd = torch.rsqrt(hf.square().mean(-1) + EPS) * torch.rsqrt(key.square().mean(-1) + EPS)
    dot = (hf * weight * key).sum(-1) * rstd * (dim**-0.5)
    g = torch.sigmoid(torch.copysign(dot.abs().clamp_min(CLAMP).sqrt(), dot))
    g = g.masked_fill(~live.unsqueeze(-1), 0)
    return (hf + g.unsqueeze(-1) * value.unsqueeze(-2)).to(torch.bfloat16)


def dump_dequant(root, prefix, n, cols, dim):
    rows = n * cols
    codes = np.random.randint(0, 256, size=(rows, dim), dtype=np.uint8)
    scales = np.random.randint(110, 140, size=(rows, dim // 32), dtype=np.uint8)
    packed = pack_rows(codes, scales)
    out = dequant(packed, dim).view(n, cols, dim)
    np.save(os.path.join(root, f"{prefix}_packed.npy"), packed)
    save_bf16(os.path.join(root, f"{prefix}_y.npy"), out)


def dump_gate(root, prefix, n, hc, dim):
    h = torch.randn(n, hc, dim, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(n, (hc + 1) * dim, device="cuda", dtype=torch.bfloat16)
    q_weight = 1 + 0.1 * torch.randn(hc, dim, device="cuda", dtype=torch.bfloat16)
    k_weight = 1 + 0.1 * torch.randn(hc, dim, device="cuda", dtype=torch.bfloat16)
    live = torch.ones(n, device="cuda", dtype=torch.bool)
    if n > 1:
        live[1] = False
    y = gate(h, kv, q_weight, k_weight, live)
    save_bf16(os.path.join(root, f"{prefix}_h.npy"), h)
    save_bf16(os.path.join(root, f"{prefix}_kv.npy"), kv)
    save_bf16(os.path.join(root, f"{prefix}_q.npy"), q_weight)
    save_bf16(os.path.join(root, f"{prefix}_k.npy"), k_weight)
    save_u8(os.path.join(root, f"{prefix}_mask.npy"), live.to(torch.uint8))
    save_bf16(os.path.join(root, f"{prefix}_y.npy"), y)


def model_args():
    with open(os.path.join(TINY, "golden", "tiny_args.json"), encoding="utf-8") as handle:
        raw = json.load(handle)
    fields = {key: tuple(value) if isinstance(value, list) else value for key, value in raw.items()}
    return dsm.ModelArgs(**fields)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else r"D:\01_PROJECTS\PICOT\tmp\ds41\fixtures\engram"
    os.makedirs(root, exist_ok=True)
    torch.manual_seed(1)
    np.random.seed(1)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    dump_dequant(root, "dequant", 2, 24, 256)
    dump_dequant(root, "dequant64", 3, 4, 64)
    dump_gate(root, "gate_tiny", 3, 4, 256)
    dump_gate(root, "gate_real", 1, 4, 5120)

    args = model_args()
    layout = EngramLayout.from_args(args)
    tokenizer = HfTokenizer(os.path.join(TINY, "hf", "tokenizer.json"))
    state = NgramHashState(args, layout, tokenizer).cuda()
    prompt = np.load(os.path.join(TINY, "golden", "prompt_ids.npy"))
    ids = torch.tensor(prompt, dtype=torch.long, device="cuda").view(1, -1)
    plain = state(ids, 0, None)[0]
    mask = torch.ones(ids.shape[1], dtype=torch.bool, device="cuda")
    mask[10:17] = False
    masked = state(ids, 0, mask.view(1, -1))[0]
    save_i32(os.path.join(root, "hash_token_map.npy"), state.token_map.detach().cpu().numpy())
    save_i32(os.path.join(root, "hash_pad.npy"), np.array([state.pad_id], dtype=np.int32))
    save_i64(os.path.join(root, "hash_multipliers.npy"), state.multipliers)
    save_i64(os.path.join(root, "hash_primes.npy"), state.primes)
    save_i64(os.path.join(root, "hash_offsets.npy"), state.offsets)
    save_i32(os.path.join(root, "hash_prompt.npy"), prompt)
    save_i32(os.path.join(root, "hash_out.npy"), plain)
    save_u8(os.path.join(root, "hash_mask.npy"), mask.to(torch.uint8).cpu().numpy())
    save_i32(os.path.join(root, "hash_out_masked.npy"), masked)
    print("wrote", root, "prompt", int(prompt.shape[0]), "hash", tuple(plain.shape))


if __name__ == "__main__":
    main()
