"""Per-layer dumps from the official tiny model, for bisecting the ninfer forward.

Rebuilds the seeded checkpoint the same way as tmp/ds41/oracle/make_tiny.py and runs the
52-token prefill. Writes float32 npy files next to the C++ activation dumps:

  embed.npy       [n, hc, dim]   token embedding repeated across hc copies
  l0_attn_x.npy   [n, dim]       layer 0 attention input, after hc_pre and attn_norm
  l0_attn_y.npy   [n, dim]       layer 0 attention output, before hc_post
  l0_out.npy      [n, hc, dim]   layer 0 block output
  final.npy       [n, dim]       final RMSNorm output

Run on the oracle GPU: CUDA_VISIBLE_DEVICES=1 python tools/reference/deepseek_v41/fixtures_e2e.py <out>
"""

import os
import sys

ORACLE = r"D:\01_PROJECTS\PICOT\tmp\ds41\oracle"
OFFICIAL = r"D:\01_PROJECTS\PICOT\tmp\refs\deepseek-official"
sys.path[:0] = [ORACLE, os.path.join(OFFICIAL, "inference")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

import make_tiny  # noqa: E402
import model as dsm  # noqa: E402


def load_release(net, path):
    """Put the exported checkpoint back into the official module dtypes."""
    blob = load_file(path)
    missing = []
    for name, param in net.state_dict().items():
        if name.endswith(".attn.wo_a.weight"):
            codes = blob[name]
            scale = blob[name[: -len("weight")] + "scale"]
            full = scale.float().repeat_interleave(32, 0).repeat_interleave(32, 1)
            param.copy_((codes.float() * full).to(param.dtype))
            continue
        src = blob.get(name)
        if src is None and name.startswith("mtp.") and name.endswith("embed.weight"):
            src = blob["embed.weight"]
        if src is None and name.startswith("mtp.") and name.endswith("head.weight"):
            src = blob["head.weight"]
        if src is None:
            missing.append(name + " (absent)")
            continue
        if src.dtype == torch.int8 and param.dtype == torch.float4_e2m1fn_x2:
            param.view(torch.int8).copy_(src.reshape(param.shape).view(torch.int8))
        elif src.shape == param.shape and src.dtype == param.dtype:
            param.copy_(src)
        elif src.shape == param.shape and src.dtype == torch.bfloat16 and param.dtype == torch.float32:
            param.copy_(src.float())
        else:
            missing.append(f"{name} file {tuple(src.shape)} {src.dtype} param {tuple(param.shape)} {param.dtype}")
    if missing:
        raise SystemExit("unloaded tensors:\n" + "\n".join(missing[:30]))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else r"D:\01_PROJECTS\PICOT\tmp\ds41\probe\oracle"
    os.makedirs(out, exist_ok=True)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(1017)
    args = dict(make_tiny.TINY)
    args["engram_num_embeddings"] = make_tiny.engram_num_embeddings(args)
    tokenizer = make_tiny.HfTokenizer(os.path.join(OFFICIAL, "tokenizer.json"))
    net = dsm.Transformer(dsm.ModelArgs(**args), tokenizer)
    load_release(net, r"D:\01_PROJECTS\PICOT\tmp\ds41\tiny\hf\model-00001-of-00001.safetensors")

    saved = {}

    def keep(name, tensor):
        saved[name] = tensor.detach().float().cpu().numpy()

    def on_embed(_mod, _inputs, output):
        hc = args["hc_mult"]
        keep("embed", output.unsqueeze(2).expand(-1, -1, hc, -1).contiguous())

    def on_attn(_mod, inputs, output):
        keep("l0_attn_x", inputs[0])
        keep("l0_attn_y", output)

    def on_layer(_mod, _inputs, output):
        keep("l0_out", output[0])

    def on_norm(_mod, _inputs, output):
        keep("final", output)

    def on_engram(_mod, inputs, output):
        keep("l1_pre", inputs[0])
        keep("l1_engram", output)

    net.embed.register_forward_hook(on_embed)
    def on_attn2(_mod, inputs, output):
        keep("l2_attn_x", inputs[0])
        keep("l2_attn_y", output)

    def on_layer_named(name):
        def hook(_mod, _inputs, output):
            keep(name, output[0])
        return hook

    def on_compress(_mod, _inputs, output):
        if output is not None:
            keep("l4_latent", output)

    net.layers[4].attn.compressor.register_forward_hook(on_compress)
    net.layers[1].engram.register_forward_hook(on_engram)
    for index, layer in enumerate(net.layers):
        def on_attn_i(idx):
            def hook(_mod, inputs, output):
                keep(f"l{idx}_attn_x", inputs[0])
                keep(f"l{idx}_attn_y", output)
            return hook
        layer.attn.register_forward_hook(on_attn_i(index))
        layer.register_forward_hook(on_layer_named(f"l{index}_out"))
    net.norm.register_forward_hook(on_norm)

    orig_index = dsm.Indexer.forward

    def indexed(self, x, qr, latent, start_pos, offset):
        result = orig_index(self, x, qr, latent, start_pos, offset)
        if self.is_candidate_source:
            np.save(os.path.join(out, "l4_topk.npy"), result.detach().to(torch.int32).cpu().numpy())
            if int(start_pos) == 68:
                end = int(start_pos) + x.size(1)
                ratio = self.compress_ratio
                q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.index_head_dim))
                dsm.apply_rotary_emb(q[..., -self.rope_head_dim :], self.freqs_cis[int(start_pos) : end])
                dsm.fp4_act_quant(q, dsm.fp4_block_size, True)
                keys = self.k_cache[: x.size(0), : end // ratio]
                scale = self.softmax_scale * self.n_heads**-0.5
                weights = self.weights_proj(x) * scale
                score = torch.einsum("bshd,btd->bsht", q, keys)
                score = (score.relu() * weights.unsqueeze(-1)).sum(dim=2)[0, 0]
                order = torch.topk(score, k=min(self.index_topk, score.numel()), sorted=True)
                np.save(os.path.join(out, "l4_score.npy"), score.detach().float().cpu().numpy())
                np.save(os.path.join(out, "l4_score_top.npy"), order.values.detach().float().cpu().numpy())
                np.save(os.path.join(out, "l4_score_idx.npy"), order.indices.detach().to(torch.int32).cpu().numpy())
        return result

    dsm.Indexer.forward = indexed

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")

    prompt = np.load(r"D:\01_PROJECTS\PICOT\tmp\ds41\tiny\golden\prompt_ids.npy")
    prefill = int(np.load(r"D:\01_PROJECTS\PICOT\tmp\ds41\tiny\golden\prefill_len.npy")[0])
    ids = torch.tensor(prompt[:prefill].reshape(1, -1).astype(np.int64))
    out_ids, logits, main_hidden = net(ids, 0)
    net.forward_spec(out_ids, main_hidden, 0)
    saved.clear()
    watch = prefill + 16
    for pos in range(prefill, prefill + 17):
        saved.clear()
        net(torch.tensor([[int(prompt[pos])]]), pos)
        if pos == watch:
            break
    gold = np.load(r"D:\01_PROJECTS\PICOT\tmp\ds41\tiny\golden\prefill_logits.npy")
    got = logits.float().cpu().numpy().reshape(-1)
    print("reloaded prefill max", float(np.max(np.abs(got - gold.reshape(-1)))))
    for name, value in saved.items():
        np.save(os.path.join(out, "dec_" + name + ".npy"), value[0])
        print("dec", name, value[0].shape, float(np.max(np.abs(value[0]))))
    cache = net.layers[4].attn.indexer.k_cache[0, :70].detach().float().cpu().numpy()
    np.save(os.path.join(out, "l4_index_k.npy"), cache)
    print("index k", cache.shape, float(np.max(np.abs(cache))))


if __name__ == "__main__":
    main()
