"""Oracle fixtures for DeepSeek-V4.1 core kernels.

Usage: python fixtures_core.py [out_dir]
Default out_dir: D:\\01_PROJECTS\\PICOT\\tmp\\ds41\\fixtures\\core
Run with CUDA_VISIBLE_DEVICES pointed at the RTX 3090.
bf16 arrays are uint16 bit patterns. fp32 is <f4, ids are <i4, masks are |u1.
"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ORACLE = r"D:\01_PROJECTS\PICOT\tmp\ds41\oracle"
OFFICIAL = r"D:\01_PROJECTS\PICOT\tmp\refs\deepseek-official\inference"
TINY = r"D:\01_PROJECTS\PICOT\tmp\ds41\tiny"
sys.path[:0] = [ORACLE, OFFICIAL]

from kernel import hc_split_sinkhorn  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

EPS = 1e-20
HC_EPS = 1e-6
ITERS = 20
HC = 4


def save_bf16(path, tensor):
    bits = tensor.detach().to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    np.save(path, np.ascontiguousarray(bits))


def save_f32(path, tensor):
    np.save(path, tensor.detach().float().contiguous().cpu().numpy().astype(np.float32))


def save_i32(path, tensor):
    np.save(path, tensor.detach().contiguous().cpu().numpy().astype(np.int32))


def save_u8(path, tensor):
    np.save(path, tensor.detach().to(torch.uint8).contiguous().cpu().numpy())


def rmsnorm(x, weight):
    xf = x.float()
    var = xf.square().mean(-1, keepdim=True)
    return (weight.float() * xf * torch.rsqrt(var + EPS)).to(torch.bfloat16)


def hc_mix(x, fn, scale, base, hc):
    flat = x.flatten(1).float()
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + EPS)
    mixes = F.linear(flat, fn.float()) * rsqrt
    return hc_split_sinkhorn(mixes, scale.float(), base.float(), hc, ITERS, HC_EPS)


def hc_pre(x, pre):
    return (pre.unsqueeze(-1) * x.float()).sum(1).to(torch.bfloat16)


def hc_post(sub, residual, post, comb):
    # model.py sums dim 2 of [b, s, hc, hc, 1]. A flat token batch is [1, n, ...].
    sub = sub.unsqueeze(0)
    residual = residual.unsqueeze(0)
    post = post.unsqueeze(0)
    comb = comb.unsqueeze(0)
    y = post.unsqueeze(-1) * sub.unsqueeze(-2) + torch.sum(
        comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2
    )
    return y.squeeze(0).to(torch.bfloat16)


def route(x, weight, bias, bias_vl, image, k, temp=1.0, scale=1.5):
    scores = F.linear(x.float(), weight.float()) / temp
    scores = F.softplus(scores).sqrt()
    image_b = None if image is None else image.bool()
    pick = bias if bias_vl is None else torch.where(image_b.unsqueeze(-1), bias_vl, bias)
    ids = (scores + pick).topk(k, dim=-1).indices
    weights = scores.gather(1, ids)
    if k > 1:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return ids.to(torch.int32), weights * scale, scores


def dump_hc(path, prefix, x, fn, scale, base, norm_w, sub):
    hc = x.shape[1]
    pre, post, comb = hc_mix(x, fn, scale, base, hc)
    pre_y = hc_pre(x, pre)
    post_y = hc_post(sub, x, post, comb)
    fused = rmsnorm(pre_y, norm_w)
    mean = x.float().mean(1).to(torch.bfloat16)
    save_bf16(path / f"{prefix}_x.npy", x)
    save_f32(path / f"{prefix}_fn.npy", fn)
    save_f32(path / f"{prefix}_scale.npy", scale)
    save_f32(path / f"{prefix}_base.npy", base)
    save_f32(path / f"{prefix}_pre.npy", pre)
    save_f32(path / f"{prefix}_post.npy", post)
    save_f32(path / f"{prefix}_comb.npy", comb)
    save_bf16(path / f"{prefix}_sub.npy", sub)
    save_bf16(path / f"{prefix}_pre_y.npy", pre_y)
    save_bf16(path / f"{prefix}_post_y.npy", post_y)
    save_bf16(path / f"{prefix}_norm_w.npy", norm_w)
    save_bf16(path / f"{prefix}_fused.npy", fused)
    save_bf16(path / f"{prefix}_mean.npy", mean)


def dump_rms(path, dim, n, weight):
    x = torch.randn(n, dim, device="cuda", dtype=torch.bfloat16)
    y = rmsnorm(x, weight)
    save_bf16(path / f"rms_{dim}_x.npy", x)
    save_bf16(path / f"rms_{dim}_w.npy", weight)
    save_bf16(path / f"rms_{dim}_y.npy", y)


def dump_route(path, prefix, x, weight, bias, bias_vl, image, k):
    ids, weights, scores = route(x, weight, bias, bias_vl, image, k)
    save_bf16(path / f"{prefix}_x.npy", x)
    save_bf16(path / f"{prefix}_w.npy", weight)
    save_f32(path / f"{prefix}_bias.npy", bias)
    save_f32(path / f"{prefix}_bias_vl.npy", bias_vl)
    save_u8(path / f"{prefix}_image.npy", image)
    save_i32(path / f"{prefix}_ids.npy", ids)
    save_f32(path / f"{prefix}_weights.npy", weights)
    save_f32(path / f"{prefix}_scores.npy", scores)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else r"D:\01_PROJECTS\PICOT\tmp\ds41\fixtures\core"
    os.makedirs(out, exist_ok=True)
    root = out

    class P(str):
        def __truediv__(self, other):
            return P(os.path.join(self, other))

    root = P(root)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")

    weights = load_file(os.path.join(TINY, "hf", "model-00001-of-00001.safetensors"))
    attn_w = weights["layers.0.attn_norm.weight"].cuda()
    dump_rms(root, 256, 4, attn_w)
    for dim, n in ((128, 4), (512, 4), (1280, 3), (5120, 2)):
        dump_rms(root, dim, n, torch.randn(dim, device="cuda", dtype=torch.bfloat16))

    x = torch.randn(3, HC, 256, device="cuda", dtype=torch.bfloat16)
    fn = weights["layers.0.hc_attn_fn"].float().cuda()
    scale = weights["layers.0.hc_attn_scale"].float().cuda()
    base = weights["layers.0.hc_attn_base"].float().cuda()
    sub = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16)
    dump_hc(root, "hc_tiny", x, fn, scale, base, attn_w, sub)

    dim = 5120
    x = torch.randn(2, HC, dim, device="cuda", dtype=torch.bfloat16)
    k = HC * dim
    fn = torch.randn(24, k, device="cuda") / k**0.5
    scale = torch.rand(3, device="cuda") + 0.25
    base = 0.1 * torch.randn(24, device="cuda")
    norm_w = torch.randn(dim, device="cuda", dtype=torch.bfloat16)
    sub = torch.randn(2, dim, device="cuda", dtype=torch.bfloat16)
    dump_hc(root, "hc_real", x, fn, scale, base, norm_w, sub)

    hc = 2
    dim = 64
    x = torch.randn(2, hc, dim, device="cuda", dtype=torch.bfloat16)
    mix = (2 + hc) * hc
    fn = torch.randn(mix, hc * dim, device="cuda") / (hc * dim) ** 0.5
    scale = torch.rand(3, device="cuda") + 0.25
    base = 0.1 * torch.randn(mix, device="cuda")
    norm_w = torch.randn(dim, device="cuda", dtype=torch.bfloat16)
    sub = torch.randn(2, dim, device="cuda", dtype=torch.bfloat16)
    dump_hc(root, "hc_g2", x, fn, scale, base, norm_w, sub)

    gate_w = weights["layers.0.ffn.gate.weight"].cuda()
    gate_b = weights["layers.0.ffn.gate.bias"].float().cuda()
    gate_vl = weights["layers.0.ffn.gate.bias_vl"].float().cuda()
    rx = torch.randn(5, 256, device="cuda", dtype=torch.bfloat16)
    image = torch.tensor([0, 1, 0, 1, 0], device="cuda", dtype=torch.uint8)
    dump_route(root, "route_tiny", rx, gate_w, gate_b, gate_vl, image, 4)
    ids, wts, _ = route(rx, gate_w, gate_b, None, image, 4)
    save_i32(root / "route_text_ids.npy", ids)
    save_f32(root / "route_text_weights.npy", wts)

    rx = torch.randn(2, 5120, device="cuda", dtype=torch.bfloat16)
    rw = torch.randn(384, 5120, device="cuda", dtype=torch.bfloat16) / 5120**0.5
    rb = 0.05 * torch.randn(384, device="cuda")
    rv = 0.05 * torch.randn(384, device="cuda")
    image = torch.tensor([0, 1], device="cuda", dtype=torch.uint8)
    dump_route(root, "route_real", rx, rw, rb, rv, image, 6)

    rx = torch.randn(2, 5120, device="cuda", dtype=torch.bfloat16)
    rw = torch.randn(128, 5120, device="cuda", dtype=torch.bfloat16) / 5120**0.5
    rb = 0.05 * torch.randn(128, device="cuda")
    rv = 0.05 * torch.randn(128, device="cuda")
    image = torch.zeros(2, device="cuda", dtype=torch.uint8)
    dump_route(root, "route_spark", rx, rw, rb, rv, image, 3)

    vocab, dim, n, hc = 48, 256, 6, 4
    table = torch.randn(vocab, dim, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, vocab, (n,), device="cuda")
    looked = table[ids]
    save_i32(root / "embed_ids.npy", ids)
    save_bf16(root / "embed_table.npy", table)
    save_bf16(root / "embed_y.npy", looked)
    save_bf16(root / "embed_expand.npy", looked.unsqueeze(1).expand(-1, hc, -1).contiguous())

    vocab, dim, n, hc = 8, 5120, 2, 4
    table = torch.randn(vocab, dim, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, vocab, (n,), device="cuda")
    looked = table[ids]
    save_i32(root / "embed_wide_ids.npy", ids)
    save_bf16(root / "embed_wide_table.npy", table)
    save_bf16(root / "embed_wide_y.npy", looked)
    save_bf16(root / "embed_wide_expand.npy", looked.unsqueeze(1).expand(-1, hc, -1).contiguous())

    n, dim, vocab = 4, 256, 1024
    x = torch.randn(n, dim, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(vocab, dim, device="cuda", dtype=torch.bfloat16) / dim**0.5
    save_bf16(root / "head_x.npy", x)
    save_bf16(root / "head_w.npy", w)
    save_f32(root / "head_y.npy", F.linear(x.float(), w.float()))

    n, dim, vocab = 2, 5120, 128
    x = torch.randn(n, dim, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(vocab, dim, device="cuda", dtype=torch.bfloat16) / dim**0.5
    save_bf16(root / "head_wide_x.npy", x)
    save_bf16(root / "head_wide_w.npy", w)
    save_f32(root / "head_wide_y.npy", F.linear(x.float(), w.float()))

    def dump_markov(prefix, n, rank, vocab):
        table = torch.randn(vocab, rank, device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(0, vocab, (n,), device="cuda")
        embed = table[ids]
        weight = torch.randn(vocab, rank, device="cuda", dtype=torch.bfloat16) / rank**0.5
        save_i32(root / f"{prefix}_ids.npy", ids)
        save_bf16(root / f"{prefix}_table.npy", table)
        save_bf16(root / f"{prefix}_embed.npy", embed)
        save_bf16(root / f"{prefix}_w.npy", weight)
        save_f32(root / f"{prefix}_y.npy", F.linear(embed.float(), weight.float()))

    dump_markov("markov", 4, 32, 256)
    dump_markov("markov256", 2, 256, 64)

    def dump_conf(prefix, n, hidden, rank):
        h = torch.randn(n, hidden, device="cuda", dtype=torch.bfloat16)
        m = torch.randn(n, rank, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(hidden + rank, device="cuda", dtype=torch.float32) / (hidden + rank) ** 0.5
        cat = torch.cat([h.float(), m.float()], dim=-1)
        y = F.linear(cat, w.view(1, -1)).squeeze(-1)
        save_bf16(root / f"{prefix}_h.npy", h)
        save_bf16(root / f"{prefix}_m.npy", m)
        save_f32(root / f"{prefix}_w.npy", w)
        save_f32(root / f"{prefix}_y.npy", y)

    dump_conf("conf", 4, 256, 32)
    dump_conf("conf_wide", 2, 5120, 256)
    with open(os.path.join(out, "cases.json"), "w", encoding="utf-8") as handle:
        json.dump({"eps": EPS, "hc_eps": HC_EPS, "iters": ITERS, "route_scale": 1.5}, handle)
    print("wrote", out)


if __name__ == "__main__":
    main()
