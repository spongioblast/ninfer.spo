"""Oracle fixtures for the DeepSeek-V4.1 attention kernels.

Run on the RTX 3090:  CUDA_VISIBLE_DEVICES=0 python tools/reference/deepseek_v41/fixtures_attention.py
Writes D:\\01_PROJECTS\\PICOT\\tmp\\ds41\\fixtures\\attention\\<case>\\
"""

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ORACLE = r"D:\01_PROJECTS\PICOT\tmp\ds41\oracle"
OFFICIAL = r"D:\01_PROJECTS\PICOT\tmp\refs\deepseek-official"
sys.path[:0] = [ORACLE, os.path.join(OFFICIAL, "inference")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

import model as dsm  # noqa: E402
from make_tiny import TINY, engram_num_embeddings  # noqa: E402

OUT = r"D:\01_PROJECTS\PICOT\tmp\ds41\fixtures\attention"
TINY_HF = r"D:\01_PROJECTS\PICOT\tmp\ds41\tiny\hf\model-00001-of-00001.safetensors"
GOLDEN_IDS = r"D:\01_PROJECTS\PICOT\tmp\ds41\tiny\golden\prompt_ids.npy"


def save_u16(path, tensor):
    bits = tensor.detach().to(torch.bfloat16).view(torch.uint16).cpu().numpy()
    np.save(path, bits)


def save_f32(path, tensor):
    np.save(path, tensor.detach().float().cpu().numpy())


def save_i32(path, tensor):
    np.save(path, tensor.detach().int().cpu().numpy())


def save_u8(path, tensor):
    np.save(path, tensor.detach().to(torch.uint8).cpu().numpy())


def meta_write(path, values):
    with open(path, "w", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def load_matching(module, raw, prefix):
    missing = 0
    with torch.no_grad():
        for name, param in module.state_dict().items():
            key = prefix + name
            if key not in raw:
                missing += 1
                continue
            src = raw[key]
            if param.dtype == torch.float4_e2m1fn_x2:
                param.view(torch.int8).copy_(src.view(torch.int8))
            elif src.shape == param.shape and src.dtype in (torch.bfloat16, torch.float32, torch.float8_e4m3fn):
                if src.dtype == torch.float8_e4m3fn and param.dtype != torch.float8_e4m3fn:
                    continue
                param.copy_(src.to(param.dtype))
            elif src.dtype == torch.bfloat16 and param.dtype == torch.float32 and src.shape == param.shape:
                param.copy_(src.float())
    return missing


def reset_module(attn):
    attn.window_kv_cache.zero_()
    if attn.compressor is not None and attn.compress_ratio > 1:
        attn.compressor.kv_state.zero_()
        attn.compressor.score_state.fill_(float("-inf"))
    if attn.is_kv_source:
        attn.compress_kv_cache.zero_()
    if attn.indexer is not None and attn.indexer.owns_k:
        attn.indexer.k_cache.zero_()


def reset_shared():
    shared = dsm.shared_attn
    shared.compress_kv = None
    shared.index_k = None
    shared.topk_idxs = None
    shared.candidates = None


def rope_rows(freqs):
    return torch.view_as_real(freqs).reshape(freqs.shape[0], -1).float().cpu().numpy()


class Tape:
    def __init__(self):
        self.box = {}

    def install(self):
        real = dsm.sparse_attn
        box = self.box

        def wrapped(q, kv, attn_sink, topk_idxs, softmax_scale, chunk=64):
            out = real(q, kv, attn_sink, topk_idxs, softmax_scale, chunk)
            # Clone before returning: Attention.forward inverse-ropes `out` in place.
            box["q"] = q.detach().clone()
            box["idx"] = topk_idxs.detach().clone()
            box["o"] = out.detach().clone()
            return out

        dsm.sparse_attn = wrapped
        self.real = real
        return self

    def remove(self):
        dsm.sparse_attn = self.real


def projections(attn, x):
    qr = attn.q_norm(attn.wq_a(x))
    heads = attn.n_local_heads
    q = attn.wq_b(qr).unflatten(-1, (heads, attn.head_dim))
    wkv = attn.wkv(x)
    out = {"q": q, "wkv": wkv}
    if attn.compressor is not None and attn.compress_ratio > 1:
        xf = x.float()
        out["kv"] = attn.compressor.wkv(xf)
        out["score"] = attn.compressor.wgate(xf)
    elif attn.compressor is not None:
        out["cwkv"] = attn.compressor.wkv(x)
    if attn.indexer is not None:
        ih, idim = attn.indexer.n_local_heads, attn.indexer.index_head_dim
        out["iq"] = attn.indexer.wq_b(qr).unflatten(-1, (ih, idim))
        out["iw"] = attn.indexer.weights_proj(x)
        if attn.indexer.owns_k:
            out["wk_weight"] = attn.indexer.wk.weight.detach()
            out["wk_norm"] = attn.indexer.k_norm.weight.detach()
    return out


def index_scores(attn, iq, iw, start, n, width):
    """Indexer scores from the same q/k the forward just wrote, for near-tie checks."""
    q = iq.clone()
    dsm.apply_rotary_emb(q[..., -attn.rope_head_dim :], attn.freqs_cis[start : start + n])
    dsm.fp4_act_quant(q, 32, True)
    scale = attn.indexer.softmax_scale * attn.indexer.n_heads**-0.5
    # bf16 projection times the python scale, one round. Dots are a bf16 GEMM.
    weights = (iw.float() * scale).bfloat16()
    keys = dsm.shared_attn.index_k[:, :width]
    dots = torch.einsum("bshd,btd->bsht", q, keys)
    prod = (dots.relu() * weights.unsqueeze(-1)).bfloat16()
    scores = prod.float().sum(dim=2).bfloat16().float()
    candidates = dsm.shared_attn.candidates
    if candidates is not None and attn.indexer.uses_candidates:
        scores = scores.masked_fill(~candidates[:, :, :width], float("-inf"))
    return scores


def compress_indices(idx, start, n, window, index_topk):
    win = min(n, window) if start == 0 else window
    comp = idx[..., win:]
    if comp.size(-1) < index_topk:
        comp = torch.nn.functional.pad(comp, (0, index_topk - comp.size(-1)), value=-1)
    return comp


def write_case(directory, attn, x, start, spec):
    os.makedirs(directory, exist_ok=True)
    reset_module(attn)
    proj = projections(attn, x)
    tape = Tape().install()
    try:
        attn.forward(x, start)
    finally:
        tape.remove()
    sparse_o = tape.box["o"]
    freqs = attn.freqs_cis[start : start + x.size(1)]
    final = sparse_o.clone()
    dsm.apply_rotary_emb(final[..., -attn.rope_head_dim :], freqs, True)
    n = x.size(1)
    ratio = attn.compress_ratio
    groups = (start + n) // ratio - start // ratio if ratio else 0
    values = {
        "n": n,
        "start": start,
        "heads": attn.n_local_heads,
        "head_dim": attn.head_dim,
        "rope_dim": attn.rope_head_dim,
        "window": attn.window_size,
        "ratio": ratio,
        "eps": attn.eps,
        "softmax_scale": float(attn.softmax_scale),
        "groups": groups,
        "rope_base": spec["rope_base"],
        "original_seq_len": spec["original"],
        "factor": spec["factor"],
        "beta_fast": spec["beta_fast"],
        "beta_slow": spec["beta_slow"],
    }
    save_u16(os.path.join(directory, "q.npy"), proj["q"][0])
    save_u16(os.path.join(directory, "wkv.npy"), proj["wkv"][0])
    save_f32(os.path.join(directory, "norm.npy"), attn.kv_norm.weight)
    save_f32(os.path.join(directory, "sink.npy"), attn.attn_sink)
    save_u16(os.path.join(directory, "out.npy"), final[0])
    if attn.indexer is not None:
        save_i32(os.path.join(directory, "topk.npy"),
                 compress_indices(tape.box["idx"], start, n, attn.window_size, attn.indexer.index_topk)[0])
    if ratio > 1:
        save_f32(os.path.join(directory, "kv.npy"), proj["kv"][0])
        save_f32(os.path.join(directory, "score.npy"), proj["score"][0])
        save_f32(os.path.join(directory, "cnorm.npy"), attn.compressor.norm.weight)
    elif attn.compressor is not None:
        save_f32(os.path.join(directory, "cnorm.npy"), attn.compressor.norm.weight)
        save_u16(os.path.join(directory, "cwkv.npy"), proj["cwkv"][0])
    if attn.indexer is not None:
        scale = attn.indexer.softmax_scale * attn.indexer.n_heads**-0.5
        values.update(
            index_heads=attn.indexer.n_local_heads,
            index_dim=attn.indexer.index_head_dim,
            index_topk=attn.indexer.index_topk,
            weight_scale=float(scale),
            owns_k=int(attn.indexer.owns_k),
            candidate="source" if attn.indexer.is_candidate_source else (
                "user" if attn.indexer.uses_candidates else "none"),
            block_size=attn.indexer.candidate_block_size,
            candidate_blocks=attn.indexer.candidate_topk_blocks,
            offset=n if start == 0 else attn.window_size,
        )
        save_u16(os.path.join(directory, "iq.npy"), proj["iq"][0])
        save_u16(os.path.join(directory, "iw.npy"), proj["iw"][0])
        if attn.indexer.owns_k:
            save_f32(os.path.join(directory, "knorm.npy"), proj["wk_norm"])
        if dsm.shared_attn.candidates is not None:
            save_u8(os.path.join(directory, "mask.npy"), dsm.shared_attn.candidates[0])
        if dsm.shared_attn.index_k is not None and groups > 0:
            width = (start + n) // ratio
            save_u16(os.path.join(directory, "index_k.npy"), dsm.shared_attn.index_k[0, :width])
            save_f32(os.path.join(directory, "iscores.npy"),
                     index_scores(attn, proj["iq"], proj["iw"], start, n, width)[0])
        if attn.is_kv_source and groups > 0:
            width = (start + n) // ratio
            save_u16(os.path.join(directory, "latent_cache.npy"), attn.compress_kv_cache[0, :width])
        elif ratio and dsm.shared_attn.compress_kv is not None and groups > 0:
            width = (start + n) // ratio
            save_u16(os.path.join(directory, "shared_kv.npy"), dsm.shared_attn.compress_kv[0, :width])
    else:
        values.update(index_heads=0, index_dim=0, index_topk=0, weight_scale=0, owns_k=0,
                      candidate="none", block_size=0, candidate_blocks=0, offset=0)
    # Recompute wk(latent) with a second pass that stops before rope, via the compressor.
    if attn.compressor is not None and attn.indexer is not None and attn.indexer.owns_k and groups > 0:
        reset_module(attn)
        latent = attn.compressor(x, start)
        wk = attn.indexer.wk(latent)
        save_u16(os.path.join(directory, "wk.npy"), wk[0])
        save_u16(os.path.join(directory, "latent.npy"), latent[0])
    meta_write(os.path.join(directory, "meta.txt"), values)


def write_steps(directory, attn, xs, starts, spec):
    """xs is a list of [1, n_i, dim] tensors run in order. Outputs are concatenated on tokens."""
    os.makedirs(directory, exist_ok=True)
    reset_module(attn)
    parts = {key: [] for key in ("q", "wkv", "out", "topk", "kv", "score", "iq", "iw", "wk", "latent")}
    handles = []
    if attn.indexer is not None and attn.indexer.owns_k:
        handles.append(attn.indexer.wk.register_forward_hook(
            lambda _m, _i, out: parts["wk"].append(out.detach())))
    if attn.compressor is not None:
        handles.append(attn.compressor.register_forward_hook(
            lambda _m, _i, out: parts["latent"].append(out.detach()) if out is not None else None))
    for x, start in zip(xs, starts):
        proj = projections(attn, x)
        tape = Tape().install()
        try:
            attn.forward(x, start)
        finally:
            tape.remove()
        final = tape.box["o"].clone()
        freqs = attn.freqs_cis[start : start + x.size(1)]
        dsm.apply_rotary_emb(final[..., -attn.rope_head_dim :], freqs, True)
        parts["q"].append(proj["q"][0])
        parts["wkv"].append(proj["wkv"][0])
        parts["out"].append(final[0])
        parts["topk"].append(tape.box["idx"][0])
        if "kv" in proj:
            parts["kv"].append(proj["kv"][0])
            parts["score"].append(proj["score"][0])
        if "iq" in proj:
            parts["iq"].append(proj["iq"][0])
            parts["iw"].append(proj["iw"][0])
    n = sum(t.size(0) for t in parts["q"])
    ratio = attn.compress_ratio
    values = {
        "n": n,
        "start": starts[0],
        "prefill": xs[0].size(1),
        "steps": len(xs) - 1,
        "heads": attn.n_local_heads,
        "head_dim": attn.head_dim,
        "rope_dim": attn.rope_head_dim,
        "window": attn.window_size,
        "ratio": ratio,
        "eps": attn.eps,
        "softmax_scale": float(attn.softmax_scale),
        "rope_base": spec["rope_base"],
        "original_seq_len": spec["original"],
        "factor": spec["factor"],
        "beta_fast": spec["beta_fast"],
        "beta_slow": spec["beta_slow"],
        "schedule": "steps",
    }
    save_u16(os.path.join(directory, "q.npy"), torch.cat(parts["q"], 0))
    save_u16(os.path.join(directory, "wkv.npy"), torch.cat(parts["wkv"], 0))
    save_u16(os.path.join(directory, "out.npy"), torch.cat(parts["out"], 0))
    if attn.indexer is not None:
        rows = []
        offs = []
        for x, start, idx in zip(xs, starts, parts["topk"]):
            rows.append(compress_indices(idx, start, x.size(1), attn.window_size, attn.indexer.index_topk))
            step_offset = x.size(1) if start == 0 else attn.window_size
            offs.append(torch.full((x.size(1),), step_offset, dtype=torch.int32))
        save_i32(os.path.join(directory, "topk.npy"), torch.cat(rows, 0))
        save_i32(os.path.join(directory, "offsets.npy"), torch.cat(offs, 0))
    save_f32(os.path.join(directory, "norm.npy"), attn.kv_norm.weight)
    save_f32(os.path.join(directory, "sink.npy"), attn.attn_sink)
    if parts["kv"]:
        save_f32(os.path.join(directory, "kv.npy"), torch.cat(parts["kv"], 0))
        save_f32(os.path.join(directory, "score.npy"), torch.cat(parts["score"], 0))
        save_f32(os.path.join(directory, "cnorm.npy"), attn.compressor.norm.weight)
    if attn.indexer is not None:
        scale = attn.indexer.softmax_scale * attn.indexer.n_heads**-0.5
        values.update(
            index_heads=attn.indexer.n_local_heads,
            index_dim=attn.indexer.index_head_dim,
            index_topk=attn.indexer.index_topk,
            weight_scale=float(scale),
            owns_k=int(attn.indexer.owns_k),
            candidate="source" if attn.indexer.is_candidate_source else (
                "user" if attn.indexer.uses_candidates else "none"),
            block_size=attn.indexer.candidate_block_size,
            candidate_blocks=attn.indexer.candidate_topk_blocks,
            offset=attn.window_size,
        )
        save_u16(os.path.join(directory, "iq.npy"), torch.cat(parts["iq"], 0))
        save_u16(os.path.join(directory, "iw.npy"), torch.cat(parts["iw"], 0))
        if attn.indexer.owns_k:
            save_f32(os.path.join(directory, "knorm.npy"), attn.indexer.k_norm.weight)
            if parts["wk"]:
                save_u16(os.path.join(directory, "wk.npy"), torch.cat([t[0] for t in parts["wk"]], 0))
            if parts["latent"]:
                save_u16(os.path.join(directory, "latent.npy"), torch.cat([t[0] for t in parts["latent"]], 0))
    for handle in handles:
        handle.remove()
    meta_write(os.path.join(directory, "meta.txt"), values)


def write_dspark(directory, attn, main_x, block_x, start, spec, keep_ring=False):
    os.makedirs(directory, exist_ok=True)
    if not keep_ring:
        reset_module(attn)
    if start == 0:
        attn.forward(block_x, 0, main_x)
        values = {"mode": "seed", "n": main_x.size(1), "start": 0}
    else:
        tape = Tape().install()
        try:
            attn.forward(block_x, start, main_x)
        finally:
            tape.remove()
        final = tape.box["o"].clone()
        rd = attn.rope_head_dim
        freqs = attn.freqs_cis[start + main_x.size(1) : start + main_x.size(1) + block_x.size(1)]
        dsm.apply_rotary_emb(final[..., -rd:], freqs, True)
        save_u16(os.path.join(directory, "out.npy"), final[0])
        save_i32(os.path.join(directory, "topk.npy"), tape.box["idx"][0])
        values = {"mode": "draft", "n": block_x.size(1)}
    main_wkv = attn.wkv(main_x)
    block_wkv = attn.wkv(block_x)
    qr = attn.q_norm(attn.wq_a(block_x))
    q = attn.wq_b(qr).unflatten(-1, (attn.n_local_heads, attn.head_dim))
    save_u16(os.path.join(directory, "main_wkv.npy"), main_wkv[0])
    save_u16(os.path.join(directory, "block_wkv.npy"), block_wkv[0])
    save_u16(os.path.join(directory, "q.npy"), q[0])
    save_f32(os.path.join(directory, "norm.npy"), attn.kv_norm.weight)
    save_f32(os.path.join(directory, "sink.npy"), attn.attn_sink)
    save_u16(os.path.join(directory, "ring.npy"), attn.window_kv_cache[0])
    values.update(
        main_n=main_x.size(1), block=block_x.size(1), start=start, heads=attn.n_local_heads,
        head_dim=attn.head_dim, rope_dim=attn.rope_head_dim, window=attn.window_size, eps=attn.eps,
        softmax_scale=float(attn.softmax_scale), rope_base=spec["rope_base"], original_seq_len=0,
        factor=spec["factor"], beta_fast=spec["beta_fast"], beta_slow=spec["beta_slow"],
    )
    meta_write(os.path.join(directory, "meta.txt"), values)


def capture_inputs(model, token_ids):
    found = {}

    def hook(layer_id):
        def fn(module, inputs, _output):
            found[layer_id] = inputs[0].detach()
        return fn

    handles = [layer.attn.register_forward_hook(hook(i)) for i, layer in enumerate(model.layers)]
    ids = torch.tensor([token_ids], device="cuda")
    model(ids, 0)
    for handle in handles:
        handle.remove()
    return {key: value.clone() for key, value in found.items()}


def build_model():
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    args = dict(TINY)
    args["engram_num_embeddings"] = engram_num_embeddings(args)

    class Tok:
        def __init__(self, path):
            self.backend_tokenizer = Tokenizer.from_file(path)

        def __len__(self):
            return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)

    model = dsm.Transformer(dsm.ModelArgs(**args), Tok(os.path.join(OFFICIAL, "tokenizer.json")))
    raw = load_file(TINY_HF, device="cpu")
    missing = 0
    with torch.no_grad():
        for name, param in model.state_dict().items():
            if name not in raw:
                missing += 1
                continue
            src = raw[name].cuda()
            if param.dtype == torch.float4_e2m1fn_x2:
                param.view(torch.int8).copy_(src.view(torch.int8))
            elif src.dtype == torch.float8_e4m3fn and param.dtype != src.dtype:
                continue
            else:
                param.copy_(src.to(param.dtype))
    print(f"loaded tiny model, {missing} tensors absent (shared embeds / wo scales)")
    return model, args


def spec_for(args, layer):
    ratio = args["compress_ratios"][layer]
    if ratio:
        return {"rope_base": args["compress_rope_theta"], "original": args["original_seq_len"],
                "factor": args["rope_factor"], "beta_fast": args["beta_fast"], "beta_slow": args["beta_slow"]}
    return {"rope_base": args["rope_theta"], "original": 0, "factor": args["rope_factor"],
            "beta_fast": args["beta_fast"], "beta_slow": args["beta_slow"]}


def write_rope(directory, args):
    os.makedirs(directory, exist_ok=True)
    plain = dsm.precompute_freqs_cis(args["rope_head_dim"], 64, 0, args["rope_theta"],
                                     args["rope_factor"], args["beta_fast"], args["beta_slow"])
    yarn = dsm.precompute_freqs_cis(args["rope_head_dim"], 64, args["original_seq_len"],
                                    args["compress_rope_theta"], args["rope_factor"],
                                    args["beta_fast"], args["beta_slow"])
    np.save(os.path.join(directory, "plain.npy"), rope_rows(plain))
    np.save(os.path.join(directory, "yarn.npy"), rope_rows(yarn))
    real = dsm.precompute_freqs_cis(64, 128, args["original_seq_len"], args["compress_rope_theta"],
                                    args["rope_factor"], args["beta_fast"], args["beta_slow"])
    np.save(os.path.join(directory, "yarn64.npy"), rope_rows(real))
    meta_write(os.path.join(directory, "meta.txt"), {
        "plain_dim": args["rope_head_dim"], "plain_len": 64, "plain_base": args["rope_theta"],
        "yarn_dim": args["rope_head_dim"], "yarn_len": 64, "yarn_base": args["compress_rope_theta"],
        "original": args["original_seq_len"], "factor": args["rope_factor"],
        "beta_fast": args["beta_fast"], "beta_slow": args["beta_slow"],
        "yarn64_dim": 64, "yarn64_len": 128,
    })


def random_attention(cfg, layer, spec):
    # The tiny Transformer leaves the global storage dtype at fp8. A standalone module has to
    # be built in bf16 or its projections are uninitialized quantized weights.
    previous = dsm.default_dtype
    dsm.default_dtype = torch.bfloat16
    try:
        attn = dsm.Attention(layer, dsm.ModelArgs(**cfg)).cuda()
    finally:
        dsm.default_dtype = previous
    with torch.no_grad():
        for name, param in attn.named_parameters():
            if param.dtype not in (torch.bfloat16, torch.float32):
                continue
            if "norm" in name:
                param.copy_(torch.ones_like(param) + 0.02 * torch.randn_like(param))
            else:
                fan = param.shape[-1] if param.ndim > 1 else 1
                param.normal_(0, 0.02 / math.sqrt(max(fan, 1)))
    return attn


def main():
    torch.set_grad_enabled(False)
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    os.makedirs(out, exist_ok=True)
    model, args = build_model()
    write_rope(os.path.join(out, "rope"), args)
    ids = np.load(GOLDEN_IDS).tolist()
    seq = ids[:41]
    print(f"capturing {len(seq)} tokens")
    inputs = capture_inputs(model, seq)
    # Isolated replay in layer order so shared indexer state matches the capture.
    reset_shared()
    for layer in model.layers:
        reset_module(layer.attn)
    order = [0, 2, 4, 5]
    for layer_id in order:
        attn = model.layers[layer_id].attn
        x = inputs[layer_id]
        print(f"layer {layer_id} x {tuple(x.shape)} ratio {attn.compress_ratio}")
        reset_shared()
        for layer in model.layers:
            reset_module(layer.attn)
        # Rebuild shared state up to this layer by running earlier index/kv sources on their x.
        for prev in range(layer_id):
            model.layers[prev].attn.forward(inputs[prev], 0)
        write_case(os.path.join(out, f"tiny_l{layer_id}"), attn, x, 0, spec_for(args, layer_id))
    # Decode schedule on layer 2: prefill 30 of the captured x, then 11 single steps.
    # Those steps use the same captured rows (position-independent projections) so the
    # schedule matches a chunked run of one sequence, which is what the kernels promise.
    attn = model.layers[2].attn
    x = inputs[2]
    reset_shared()
    for layer in model.layers:
        reset_module(layer.attn)
    model.layers[0].attn.forward(inputs[0], 0)
    model.layers[1].attn.forward(inputs[1], 0)
    pieces = [x[:, :30]] + [x[:, i : i + 1] for i in range(30, 41)]
    starts = [0] + list(range(30, 41))
    write_steps(os.path.join(out, "tiny_l2_steps"), attn, pieces, starts, spec_for(args, 2))

    # DSpark: seed the ring, then a draft block. Weights are the stage's own.
    spark = model.mtp[0].attn
    gen = torch.Generator(device="cuda")
    gen.manual_seed(7)
    main_x = torch.randn(1, 1, args["dim"], generator=gen)
    block_x = torch.randn(1, args["dspark_block_size"], args["dim"], generator=gen)
    write_dspark(os.path.join(out, "dspark_seed"), spark, main_x, block_x, 0, spec_for(args, 0))
    # Fill 20 positions so the ring has wrapped past the window of 16, then draft.
    hist = torch.randn(1, 20, args["dim"], generator=gen)
    reset_module(spark)
    spark.forward(block_x, 0, hist)
    one = torch.randn(1, 1, args["dim"], generator=gen)
    write_dspark(os.path.join(out, "dspark_draft"), spark, one, block_x, 20, spec_for(args, 0), True)

    # Real shapes, random weights, short sequences. Indexer top-k is the full visible set
    # when the sequence is shorter than index_topk; a longer ratio-1 run exercises the cutoff.
    real = dict(args)
    real.update(dim=256, q_lora_rank=64, head_dim=512, rope_head_dim=64, n_heads=64, o_groups=8,
                o_lora_rank=128, window_size=128, index_n_heads=32, index_head_dim=128, index_topk=512,
                candidate_source_layer=0, candidate_topk_blocks=16, candidate_block_size=8,
                compress_ratios=(2,), kv_source_layers=(0,), index_source_layers=(0,), n_layers=1,
                max_seq_len=128)
    real_attn = random_attention(real, 0, None)
    rx = (0.2 * torch.randn(1, 40, real["dim"])).cuda()
    write_case(os.path.join(out, "real_attn"), real_attn, rx, 0, spec_for(real, 0))

    long = dict(real)
    long.update(compress_ratios=(1,), max_seq_len=1200, candidate_source_layer=-1,
                index_topk=64, candidate_topk_blocks=8)
    long_attn = random_attention(long, 0, None)
    lx = (0.2 * torch.randn(1, 256, long["dim"])).cuda()
    write_case(os.path.join(out, "real_index"), long_attn, lx, 0, spec_for(long, 0))
    print("fixtures", out)


if __name__ == "__main__":
    main()
