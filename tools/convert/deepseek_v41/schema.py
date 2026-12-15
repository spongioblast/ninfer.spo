"""Name, shape, and dtype contract for DeepSeek-V4.1 safetensors checkpoints.

Official tensor names are the artifact names. MXFP8 pairs and routed-expert
pairs collapse to one tensor each; Engram embedding tables are marked for the
side artifact. Shapes come from config.json. A safetensors header, when the
shard is present, must match this contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import struct
from typing import Iterable, Mapping

from tools.artifact.file_io import BINARY, IO_CHUNK_BYTES, pread
from tools.artifact.framing import PAYLOAD_ALIGNMENT
from tools.artifact.layouts import encoded_size
from tools.artifact.schema import (
    ResourceSpec,
    TensorSpec,
    plan_objects,
)
from tools.artifact.writer import layout_directory

FAMILY = "deepseek_v41"
MXFP8 = "mxfp8_e4m3_ue8m0"
MXFP4 = "mxfp4_e2m1_ue8m0"
ENGRAM = "fp8_engram_e4m3_ue8m0"
LAYOUT_32 = "block_scale_32x32_v1"
LAYOUT_K32 = "block_scale_k32_row_v1"
LAYOUT_ROW = "row_interleaved_k32_v1"
LAYOUT_DIRECT = "contiguous_le_v1"

_DTYPE_ALIASES = {
    "BF16": frozenset(("BF16",)),
    "F32": frozenset(("F32",)),
    "F8_E4M3": frozenset(("F8_E4M3", "F8_E4M3FN")),
    "F8_E8M0": frozenset(("F8_E8M0", "F8_E8M0FNU")),
    "I8": frozenset(("I8", "U8")),
}
_DIRECT_BYTES = {"BF16": 2, "F32": 4}
_DIRECT_FORMAT = {"BF16": "bf16", "F32": "fp32"}
_PROJECTIONS = ("w1", "w2", "w3")


@dataclass(frozen=True, slots=True)
class Source:
    name: str
    dtype: str
    shape: tuple[int, ...]
    output: str
    role: str
    expert: int = -1

    @property
    def nbytes(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        if self.dtype in _DIRECT_BYTES:
            return count * _DIRECT_BYTES[self.dtype]
        if self.dtype in ("F8_E4M3", "F8_E8M0", "I8"):
            return count
        raise ValueError(f"{self.name}: no byte width for {self.dtype}")


@dataclass(frozen=True, slots=True)
class Output:
    name: str
    shape: tuple[int, ...]
    format: str
    layout: str
    artifact: str
    kind: str

    @property
    def nbytes(self) -> int:
        return encoded_size(self.layout, self.format, self.shape)


@dataclass
class Plan:
    config: dict
    sources: dict[str, Source] = field(default_factory=dict)
    outputs: dict[str, Output] = field(default_factory=dict)
    pieces: dict[str, list[Source]] = field(default_factory=dict)

    def add_source(self, source: Source) -> None:
        if source.name in self.sources:
            raise ValueError(f"duplicate source tensor {source.name}")
        self.sources[source.name] = source
        self.pieces.setdefault(source.output, []).append(source)

    def add_output(self, output: Output) -> None:
        if output.name in self.outputs:
            raise ValueError(f"duplicate output tensor {output.name}")
        self.outputs[output.name] = output

    def account(self, names: Iterable[str]) -> tuple[list[str], list[str]]:
        present = set(names)
        missing = sorted(self.sources.keys() - present)
        unmapped = sorted(present - self.sources.keys())
        return missing, unmapped


def _positive(value, name: str) -> int:
    if type(value) is not int or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name}: expected a positive integer")
    return value


def _nonneg(value, name: str) -> int:
    if type(value) is not int or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name}: expected a non-negative integer")
    return value


def _ints(value, name: str) -> list[int]:
    if not isinstance(value, list) or any(type(item) is not int or item < 0 for item in value):
        raise ValueError(f"{name}: expected a list of non-negative integers")
    return list(value)


def _multiple(value: int, name: str) -> int:
    if value % 32:
        raise ValueError(f"{name}: expected a multiple of 32, got {value}")
    return value


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path}: config must be a JSON object")
    architectures = config.get("architectures")
    if architectures != ["DeepseekV41ForCausalLM"]:
        raise ValueError(f"unsupported architecture {architectures!r}")
    if config.get("model_type") != "deepseek_v41":
        raise ValueError("config.model_type must be deepseek_v41")
    return config


def _text(config: dict) -> dict:
    text = config.get("text_config")
    if not isinstance(text, dict) or text.get("model_type") != "deepseek_v41_text":
        raise ValueError("expected text_config.model_type deepseek_v41_text")
    if text.get("hidden_act") != "silu" or text.get("attention_bias", False) is not False:
        raise ValueError("DeepSeek-V4.1 uses SwiGLU and no attention bias")
    if text.get("n_shared_experts") != 1 or text.get("scoring_func") != "sqrtsoftplus":
        raise ValueError("DeepSeek-V4.1 has one shared expert and sqrt-softplus routing")
    if text.get("tie_word_embeddings") is not False:
        raise ValueError("the output head is stored separately from the token table")
    if text.get("num_key_value_heads") != 1:
        raise ValueError("attention shares one key/value latent")
    rope = text.get("rope_scaling") or {}
    if not isinstance(rope, dict) or rope.get("rope_type") != "yarn":
        raise ValueError("compressed blocks rotate with YaRN")
    quant = config.get("quantization_config") or {}
    if quant.get("expert_dtype") != "fp4" or quant.get("scale_fmt") != "ue8m0":
        raise ValueError("routed experts are FP4 with UE8M0 scales")
    block = quant.get("weight_block_size")
    if block != [32, 32]:
        raise ValueError("dense weights use 32x32 UE8M0 blocks")
    return text


@dataclass(frozen=True, slots=True)
class Dims:
    hidden: int
    intermediate: int
    layers: int
    vocab: int
    heads: int
    head_dim: int
    q_lora: int
    o_lora: int
    o_groups: int
    experts: int
    hc: int
    mix: int
    index_heads: int
    index_dim: int
    engram_dim: int
    engram_heads: int
    ngram: int
    engram_cols: int
    markov: int
    mtp: int
    mtp_experts: int
    ratios: tuple[int, ...]
    kv_sources: frozenset[int]
    index_sources: frozenset[int]
    engram_layers: tuple[int, ...]
    engram_rows: tuple[int, ...]
    targets: tuple[int, ...]
    vision_layers: int
    vision_hidden: int
    vision_intermediate: int
    vision_patch: int
    vision_down: int


def dims_from(config: dict) -> Dims:
    text = _text(config)
    vision = config.get("vision_config")
    if not isinstance(vision, dict) or vision.get("model_type") != "deepseek_v41_vision":
        raise ValueError("expected vision_config.model_type deepseek_v41_vision")
    hidden = _multiple(_positive(text.get("hidden_size"), "hidden_size"), "hidden_size")
    intermediate = _multiple(
        _positive(text.get("moe_intermediate_size"), "moe_intermediate_size"),
        "moe_intermediate_size",
    )
    layers = _positive(text.get("num_hidden_layers"), "num_hidden_layers")
    heads = _positive(text.get("num_attention_heads"), "num_attention_heads")
    head_dim = _multiple(_positive(text.get("head_dim"), "head_dim"), "head_dim")
    q_lora = _multiple(_positive(text.get("q_lora_rank"), "q_lora_rank"), "q_lora_rank")
    o_lora = _multiple(_positive(text.get("o_lora_rank"), "o_lora_rank"), "o_lora_rank")
    o_groups = _positive(text.get("o_groups"), "o_groups")
    if heads * head_dim % o_groups or (heads * head_dim // o_groups) % 32 or (o_groups * o_lora) % 32:
        raise ValueError("grouped output projection is not a whole number of 32-wide blocks")
    experts = _positive(text.get("n_routed_experts"), "n_routed_experts")
    per_tok = _positive(text.get("num_experts_per_tok"), "num_experts_per_tok")
    if per_tok > experts:
        raise ValueError("selected experts exceed the routed expert count")
    hc = _positive(text.get("hc_mult"), "hc_mult")
    mtp = _positive(text.get("num_nextn_predict_layers"), "num_nextn_predict_layers")
    ratios = tuple(_nonneg(item, "compress_ratios") for item in _ints(text.get("compress_ratios"), "compress_ratios"))
    if len(ratios) != layers + mtp:
        raise ValueError("compress_ratios must cover the backbone and the MTP layers")
    if any(ratios[layers:]):
        raise ValueError("MTP layers do not compress their own KV")
    kv = frozenset(_ints(text.get("kv_source_layer_ids"), "kv_source_layer_ids"))
    index = frozenset(_ints(text.get("index_source_layer_ids"), "index_source_layer_ids"))
    if any(layer >= layers or ratios[layer] <= 0 for layer in kv | index):
        raise ValueError("KV and index sources must be compressed backbone layers")
    engram_layers = tuple(_ints(text.get("engram_layer_ids"), "engram_layer_ids"))
    engram_rows = tuple(_ints(text.get("engram_num_embeddings"), "engram_num_embeddings"))
    if len(engram_layers) != len(engram_rows) or any(layer >= layers for layer in engram_layers):
        raise ValueError("engram_layer_ids and engram_num_embeddings must name backbone layers")
    engram_dim = _multiple(_positive(text.get("engram_head_dim"), "engram_head_dim"), "engram_head_dim")
    ngram = _positive(text.get("engram_max_ngram_size"), "engram_max_ngram_size")
    engram_heads = _positive(text.get("engram_n_heads"), "engram_n_heads")
    cols = (ngram - 1) * engram_heads
    if cols <= 0 or (cols * engram_dim) % 32 or (hidden * (hc + 1)) % 32:
        raise ValueError("Engram projection is not a whole number of 32-wide blocks")
    index_heads = _positive(text.get("index_n_heads"), "index_n_heads")
    index_dim = _multiple(_positive(text.get("index_head_dim"), "index_head_dim"), "index_head_dim")
    if (index_heads * index_dim) % 32:
        raise ValueError("indexer query projection is not a whole number of 32-wide blocks")
    markov = _positive(text.get("dspark_markov_rank"), "dspark_markov_rank")
    mtp_experts = _positive(text.get("dspark_n_routed_experts"), "dspark_n_routed_experts")
    targets = tuple(_ints(text.get("dspark_target_layer_ids"), "dspark_target_layer_ids"))
    if not targets or any(layer >= layers for layer in targets):
        raise ValueError("dspark_target_layer_ids must name backbone layers")
    if (hidden * len(targets)) % 32:
        raise ValueError("MTP main projection is not a whole number of 32-wide blocks")
    return Dims(
        hidden=hidden,
        intermediate=intermediate,
        layers=layers,
        vocab=_positive(text.get("vocab_size"), "vocab_size"),
        heads=heads,
        head_dim=head_dim,
        q_lora=q_lora,
        o_lora=o_lora,
        o_groups=o_groups,
        experts=experts,
        hc=hc,
        mix=(2 + hc) * hc,
        index_heads=index_heads,
        index_dim=index_dim,
        engram_dim=engram_dim,
        engram_heads=engram_heads,
        ngram=ngram,
        engram_cols=cols,
        markov=markov,
        mtp=mtp,
        mtp_experts=mtp_experts,
        ratios=ratios,
        kv_sources=kv,
        index_sources=index,
        engram_layers=engram_layers,
        engram_rows=engram_rows,
        targets=targets,
        vision_layers=_positive(vision.get("num_hidden_layers"), "vision.num_hidden_layers"),
        vision_hidden=_positive(vision.get("hidden_size"), "vision.hidden_size"),
        vision_intermediate=_positive(vision.get("intermediate_size"), "vision.intermediate_size"),
        vision_patch=_positive(vision.get("patch_size"), "vision.patch_size"),
        vision_down=_positive(vision.get("downsample_ratio"), "vision.downsample_ratio"),
    )


def _expert_nk(dims: Dims, proj: str) -> tuple[int, int]:
    if proj == "w2":
        return dims.hidden, dims.intermediate
    if proj in ("w1", "w3"):
        return dims.intermediate, dims.hidden
    raise ValueError(f"unknown expert projection {proj}")


class _Catalog:
    def __init__(self, config: dict):
        self.plan = Plan(config)
        self.dims = dims_from(config)

    def direct(self, name: str, shape: tuple[int, ...], dtype: str) -> None:
        if dtype not in _DIRECT_BYTES:
            raise ValueError(f"{name}: direct tensors are BF16 or F32")
        self.plan.add_source(Source(name, dtype, shape, name, "direct"))
        self.plan.add_output(
            Output(name, shape, _DIRECT_FORMAT[dtype], LAYOUT_DIRECT, "main", "direct")
        )

    def mxfp8(self, name: str, n: int, k: int) -> None:
        if not name.endswith(".weight") or n % 32 or k % 32:
            raise ValueError(f"{name}: MXFP8 matrix must be a .weight with 32-wide sides")
        scale = name[: -len("weight")] + "scale"
        self.plan.add_source(Source(name, "F8_E4M3", (n, k), name, "mxfp8_code"))
        self.plan.add_source(Source(scale, "F8_E8M0", (n // 32, k // 32), name, "mxfp8_scale"))
        self.plan.add_output(Output(name, (n, k), MXFP8, LAYOUT_32, "main", "mxfp8"))

    def experts(self, prefix: str, count: int) -> None:
        for proj in _PROJECTIONS:
            n, k = _expert_nk(self.dims, proj)
            output = f"{prefix}.{proj}.weight"
            for expert in range(count):
                code = f"{prefix}.{expert}.{proj}.weight"
                scale = f"{prefix}.{expert}.{proj}.scale"
                self.plan.add_source(Source(code, "I8", (n, k // 2), output, "expert_code", expert))
                self.plan.add_source(
                    Source(scale, "F8_E8M0", (n, k // 32), output, "expert_scale", expert)
                )
            self.plan.add_output(Output(output, (count, n, k), MXFP4, LAYOUT_K32, "main", "expert"))

    def block(self, prefix: str, experts: int, *, ratio: int, kv: bool, index: bool, engram: int | None) -> None:
        dims = self.dims
        hidden, heads, head = dims.hidden, dims.heads, dims.head_dim
        self.direct(f"{prefix}.attn_norm.weight", (hidden,), "BF16")
        self.direct(f"{prefix}.ffn_norm.weight", (hidden,), "BF16")
        self.direct(f"{prefix}.attn.attn_sink", (heads,), "F32")
        self.direct(f"{prefix}.attn.q_norm.weight", (dims.q_lora,), "BF16")
        self.direct(f"{prefix}.attn.kv_norm.weight", (head,), "BF16")
        self.mxfp8(f"{prefix}.attn.wq_a.weight", dims.q_lora, hidden)
        self.mxfp8(f"{prefix}.attn.wq_b.weight", heads * head, dims.q_lora)
        self.mxfp8(f"{prefix}.attn.wkv.weight", head, hidden)
        grouped = heads * head // dims.o_groups
        self.mxfp8(f"{prefix}.attn.wo_a.weight", dims.o_groups * dims.o_lora, grouped)
        self.mxfp8(f"{prefix}.attn.wo_b.weight", hidden, dims.o_groups * dims.o_lora)
        self.direct(f"{prefix}.ffn.gate.weight", (experts, hidden), "BF16")
        self.direct(f"{prefix}.ffn.gate.bias", (experts,), "F32")
        self.direct(f"{prefix}.ffn.gate.bias_vl", (experts,), "F32")
        for stem in ("hc_attn_fn", "hc_ffn_fn"):
            self.direct(f"{prefix}.{stem}", (dims.mix, dims.hc * hidden), "F32")
        for stem in ("hc_attn_base", "hc_ffn_base"):
            self.direct(f"{prefix}.{stem}", (dims.mix,), "F32")
        for stem in ("hc_attn_scale", "hc_ffn_scale"):
            self.direct(f"{prefix}.{stem}", (3,), "F32")
        for proj in _PROJECTIONS:
            n, k = _expert_nk(dims, proj)
            self.mxfp8(f"{prefix}.ffn.shared_experts.{proj}.weight", n, k)
        self.experts(f"{prefix}.ffn.experts", experts)
        if kv:
            # The checkpoint stores the compressor in BF16. Ratio > 1 is promoted at runtime.
            self.direct(f"{prefix}.attn.compressor.norm.weight", (head,), "BF16")
            self.direct(f"{prefix}.attn.compressor.wkv.weight", (head, hidden), "BF16")
            if ratio > 1:
                self.direct(f"{prefix}.attn.compressor.wgate.weight", (head, hidden), "BF16")
        if index:
            self.mxfp8(
                f"{prefix}.attn.indexer.wq_b.weight",
                dims.index_heads * dims.index_dim,
                dims.q_lora,
            )
            self.direct(
                f"{prefix}.attn.indexer.weights_proj.weight",
                (dims.index_heads, hidden),
                "BF16",
            )
            if kv:
                self.direct(
                    f"{prefix}.attn.indexer.wk.weight",
                    (dims.index_dim, head),
                    "BF16",
                )
                self.direct(f"{prefix}.attn.indexer.k_norm.weight", (dims.index_dim,), "BF16")
        if engram is not None:
            self.mxfp8(
                f"{prefix}.engram.wkv.weight",
                hidden * (dims.hc + 1),
                dims.engram_cols * dims.engram_dim,
            )
            self.direct(f"{prefix}.engram.q_weight", (dims.hc, hidden), "BF16")
            self.direct(f"{prefix}.engram.k_weight", (dims.hc, hidden), "BF16")
            weight = f"{prefix}.engram.embed.weight"
            scale = f"{prefix}.engram.embed.scale"
            rows, width = engram, dims.engram_dim
            self.plan.add_source(Source(weight, "F8_E4M3", (rows, width), weight, "engram_code"))
            self.plan.add_source(
                Source(scale, "F8_E8M0", (rows, width // 32), weight, "engram_scale")
            )
            self.plan.add_output(Output(weight, (rows, width), ENGRAM, LAYOUT_ROW, "engram", "engram"))


def build_plan(config: dict) -> Plan:
    """Every source tensor the checkpoint must contain, and the artifact tensor it joins."""

    catalog = _Catalog(config)
    dims = catalog.dims
    rows = {layer: count for layer, count in zip(dims.engram_layers, dims.engram_rows)}
    for layer in range(dims.layers):
        catalog.block(
            f"layers.{layer}",
            dims.experts,
            ratio=dims.ratios[layer],
            kv=layer in dims.kv_sources,
            index=layer in dims.index_sources,
            engram=rows.get(layer),
        )
    catalog.direct("embed.weight", (dims.vocab, dims.hidden), "BF16")
    catalog.direct("head.weight", (dims.vocab, dims.hidden), "BF16")
    catalog.direct("norm.weight", (dims.hidden,), "BF16")
    catalog.direct("image_start", (dims.hidden,), "BF16")
    catalog.direct("image_end", (dims.hidden,), "BF16")
    catalog.direct("image_newline", (dims.hidden,), "BF16")
    _vision(catalog)
    for stage in range(dims.mtp):
        prefix = f"mtp.{stage}"
        catalog.block(
            prefix,
            dims.mtp_experts,
            ratio=0,
            kv=False,
            index=False,
            engram=None,
        )
        if stage == 0:
            catalog.mxfp8(f"{prefix}.main_proj.weight", dims.hidden, dims.hidden * len(dims.targets))
            catalog.direct(f"{prefix}.main_norm.weight", (dims.hidden,), "BF16")
        if stage == dims.mtp - 1:
            catalog.direct(f"{prefix}.norm.weight", (dims.hidden,), "BF16")
            catalog.direct(
                f"{prefix}.markov_head.embed.weight",
                (dims.vocab, dims.markov),
                "BF16",
            )
            catalog.direct(
                f"{prefix}.markov_head.head.weight",
                (dims.vocab, dims.markov),
                "BF16",
            )
            catalog.direct(
                f"{prefix}.confidence_head.proj.weight",
                (1, dims.hidden + dims.markov),
                "BF16",
            )
    _hash_tables(catalog.plan, dims)
    return catalog.plan


def _hash_tables(plan: Plan, dims: Dims) -> None:
    shape = (len(dims.engram_layers), dims.ngram - 1, dims.engram_heads)
    for name in ("engram.primes", "engram.offsets"):
        plan.add_output(Output(name, shape, "int32", LAYOUT_DIRECT, "main", "index"))
    plan.add_output(
        Output("engram.token_map", (dims.vocab,), "int32", LAYOUT_DIRECT, "main", "index")
    )


def _vision(catalog: _Catalog) -> None:
    dims = catalog.dims
    hidden, inter = dims.vision_hidden, dims.vision_intermediate
    patch = 3 * dims.vision_patch * dims.vision_patch
    catalog.direct("vision.patch_embed.proj.weight", (hidden, patch), "BF16")
    catalog.direct("vision.patch_embed.proj.bias", (hidden,), "BF16")
    catalog.direct("vision.norm.weight", (hidden,), "BF16")
    for layer in range(dims.vision_layers):
        prefix = f"vision.blocks.{layer}"
        catalog.direct(f"{prefix}.norm1.weight", (hidden,), "BF16")
        catalog.direct(f"{prefix}.norm2.weight", (hidden,), "BF16")
        catalog.direct(f"{prefix}.attn.wqkv.weight", (3 * hidden, hidden), "BF16")
        catalog.direct(f"{prefix}.attn.wqkv.bias", (3 * hidden,), "BF16")
        catalog.direct(f"{prefix}.attn.wo.weight", (hidden, hidden), "BF16")
        catalog.direct(f"{prefix}.attn.wo.bias", (hidden,), "BF16")
        catalog.direct(f"{prefix}.mlp.w1.weight", (2 * inter, hidden), "BF16")
        catalog.direct(f"{prefix}.mlp.w2.weight", (hidden, inter), "BF16")
    text = dims.hidden
    wide = hidden * dims.vision_down * dims.vision_down
    catalog.direct("aligner.w1.weight", (text, wide), "BF16")
    catalog.direct("aligner.w1.bias", (text,), "BF16")
    catalog.direct("aligner.w2.weight", (text, text), "BF16")
    catalog.direct("aligner.w2.bias", (text,), "BF16")


def accept_patch_shape(source: Source, shape: tuple[int, ...], config: dict) -> tuple[int, ...] | None:
    """The release stores the patch projection flat. A rank-4 view of the same elements is kept."""

    if source.name != "vision.patch_embed.proj.weight" or source.shape == shape:
        return None
    vision = config["vision_config"]
    hidden = vision["hidden_size"]
    patch = vision["patch_size"]
    if shape == (hidden, 3, patch, patch) and source.shape == (hidden, 3 * patch * patch):
        return shape
    return None


def check_source(source: Source, info: Mapping, config: dict) -> tuple[int, ...] | None:
    """Return a replacement shape when the header legally differs, else None. Raise on a mismatch."""

    shape = tuple(info["shape"])
    dtype = info["dtype"]
    if dtype not in _DTYPE_ALIASES.get(source.dtype, ()):
        raise ValueError(f"{source.name}: dtype {dtype}, expected {source.dtype}")
    replacement = accept_patch_shape(source, shape, config)
    expected = source.shape if replacement is None else replacement
    if shape != expected and shape != source.shape:
        raise ValueError(f"{source.name}: shape {shape}, expected {source.shape}")
    if info["nbytes"] != _nbytes(source.dtype, shape):
        raise ValueError(f"{source.name}: byte count does not match shape and dtype")
    return replacement


def _nbytes(dtype: str, shape: tuple[int, ...]) -> int:
    count = 1
    for dim in shape:
        count *= dim
    if dtype in _DTYPE_ALIASES["BF16"]:
        return count * 2
    if dtype in _DTYPE_ALIASES["F32"]:
        return count * 4
    return count


def _stored_dtype(weight_map: Mapping[str, Path], headers: Mapping[Path, dict], name: str) -> str | None:
    path = weight_map.get(name)
    if path is None:
        return None
    header = headers.get(path)
    if header is None or name not in header:
        return None
    dtype = header[name]["dtype"]
    return dtype if isinstance(dtype, str) else None


def _retarget(plan: Plan, source: Source) -> None:
    previous = plan.sources[source.name]
    plan.sources[source.name] = source
    bucket = plan.pieces[previous.output]
    plan.pieces[previous.output] = [
        source if item.name == source.name else item for item in bucket
    ]


def _discard(plan: Plan, name: str) -> None:
    source = plan.sources.pop(name)
    plan.pieces[source.output] = [item for item in plan.pieces[source.output] if item.name != name]


def _either_float(name: str) -> bool:
    if name in ("head.weight", "vision.norm.weight"):
        return True
    if name.startswith("vision.blocks.") and name.endswith((".norm1.weight", ".norm2.weight")):
        return True
    return name.endswith(
        (
            ".attn.compressor.wkv.weight",
            ".attn.compressor.wgate.weight",
            ".confidence_head.proj.weight",
            ".markov_head.head.weight",
        )
    )


def adopt_checkpoint(plan: Plan, weight_map: Mapping[str, Path], headers: Mapping[Path, dict]) -> None:
    """Follow the bytes actually stored when the release and model.py disagree.

    The release keeps wo_a as MXFP8 and stores several compute-time FP32 weights as BF16.
    A model.py state dict has no wo_a scale and keeps those weights in FP32. The index
    decides whether wo_a is quantized; a shard header decides BF16 versus FP32.
    """

    for name in [item for item in plan.outputs if item.endswith(".attn.wo_a.weight")]:
        scale = name[: -len("weight")] + "scale"
        if scale in weight_map:
            continue
        stored = _stored_dtype(weight_map, headers, name)
        if stored is not None and stored not in _DTYPE_ALIASES["BF16"]:
            raise ValueError(f"{name}: missing scale and dtype is {stored}")
        _discard(plan, scale)
        weight = plan.sources[name]
        _retarget(plan, Source(name, "BF16", weight.shape, name, "direct"))
        plan.outputs[name] = Output(name, weight.shape, "bf16", LAYOUT_DIRECT, "main", "direct")
    for name, source in list(plan.sources.items()):
        if source.role != "direct" or not _either_float(name):
            continue
        stored = _stored_dtype(weight_map, headers, name)
        if stored is None or stored in _DTYPE_ALIASES.get(source.dtype, ()):
            continue
        if stored in _DTYPE_ALIASES["BF16"]:
            dtype = "BF16"
        elif stored in _DTYPE_ALIASES["F32"]:
            dtype = "F32"
        else:
            continue
        _retarget(plan, Source(name, dtype, source.shape, source.output, source.role, source.expert))
        plan.outputs[name] = Output(
            name, source.shape, _DIRECT_FORMAT[dtype], LAYOUT_DIRECT, "main", "direct"
        )


def read_header(path: Path) -> dict[str, dict]:
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        length = struct.unpack("<Q", prefix)[0]
        file_bytes = os.fstat(stream.fileno()).st_size
        if length > file_bytes - 8:
            raise ValueError(f"{path}: safetensors header exceeds the file")
        payload = json.loads(stream.read(length))
    base = 8 + length
    found = {}
    for name, item in payload.items():
        if name == "__metadata__":
            continue
        begin, end = item["data_offsets"]
        if not 0 <= begin <= end <= file_bytes - base:
            raise ValueError(f"{path}/{name}: invalid data range")
        found[name] = {
            "dtype": item["dtype"],
            "shape": tuple(item["shape"]),
            "offset": base + begin,
            "nbytes": end - begin,
        }
    return found


def load_index(model: Path) -> tuple[Path, dict[str, Path]]:
    root = model if model.is_dir() else model.parent
    if model.is_file() and model.name == "model.safetensors.index.json":
        index = model
        root = model.parent
    elif model.is_file() and model.suffix == ".safetensors":
        header = read_header(model)
        return root, {name: model for name in header}
    else:
        index = root / "model.safetensors.index.json"
    if not index.is_file():
        single = root / "model.safetensors"
        if single.is_file():
            header = read_header(single)
            return root, {name: single for name in header}
        raise FileNotFoundError(index)
    data = json.loads(index.read_text(encoding="utf-8"))
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{index}: weight_map is empty")
    return root, {name: root / file for name, file in weight_map.items()}


def headers_of(weight_map: Mapping[str, Path]) -> tuple[dict[Path, dict[str, dict]], list[Path]]:
    present: dict[Path, dict[str, dict]] = {}
    missing: list[Path] = []
    for path in sorted(set(weight_map.values())):
        if path.is_file():
            present[path] = read_header(path)
        else:
            missing.append(path)
    return present, missing


def apply_headers(plan: Plan, weight_map: Mapping[str, Path], headers: Mapping[Path, dict]) -> int:
    """Check every tensor whose shard is on disk. A 4-D patch projection replaces the flat shape."""

    checked = 0
    seen: set[str] = set()
    for path, header in headers.items():
        for name, info in header.items():
            seen.add(name)
            source = plan.sources.get(name)
            if source is None:
                continue
            if weight_map.get(name) != path:
                raise ValueError(f"{name}: header file does not match the index")
            replacement = check_source(source, info, plan.config)
            checked += 1
            if replacement is None:
                continue
            output = plan.outputs[source.output]
            plan.outputs[source.output] = Output(
                output.name, replacement, output.format, output.layout, output.artifact, output.kind
            )
            plan.sources[name] = Source(
                source.name, source.dtype, replacement, source.output, source.role, source.expert
            )
    extras = sorted(seen - plan.sources.keys())
    if extras:
        raise ValueError(f"shard header has {len(extras)} tensors that are not in the contract, including {extras[:4]}")
    return checked


class FileCache:
    """A few read-only shard descriptors. Callers stream; nothing is memory-mapped."""

    def __init__(self) -> None:
        self._fds: dict[Path, int] = {}

    def read(self, path: Path, offset: int, size: int) -> bytes:
        if size < 0:
            raise ValueError(f"{path}: negative read")
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY | BINARY)
            self._fds[path] = fd
        buf = bytearray(size)
        view = memoryview(buf)
        got = 0
        while got < size:
            chunk = pread(fd, min(IO_CHUNK_BYTES, size - got), offset + got)
            if not chunk:
                raise ValueError(f"{path}: short read at {offset + got}")
            view[got : got + len(chunk)] = chunk
            got += len(chunk)
        return buf

    def close(self) -> None:
        while self._fds:
            _, fd = self._fds.popitem()
            os.close(fd)

    def __enter__(self) -> FileCache:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def locate(weight_map: Mapping[str, Path], headers: Mapping[Path, dict], name: str) -> tuple[Path, dict]:
    path = weight_map[name]
    try:
        return path, headers[path][name]
    except KeyError as error:
        raise FileNotFoundError(f"{name}: shard {path} is not available") from error


def default_generation(config: dict) -> dict:
    return {
        "bos_token_id": config["bos_token_id"],
        "eos_token_id": config["eos_token_id"],
        "do_sample": True,
        "temperature": 1.0,
        "top_p": 1.0,
    }


def special_tokens(tokenizer: dict, config: dict) -> dict:
    added = tokenizer.get("added_tokens")
    if not isinstance(added, list):
        raise ValueError("tokenizer.json has no added_tokens list")
    by_content = {}
    for token in added:
        content = token.get("content")
        index = token.get("id")
        if not isinstance(content, str) or type(index) is not int:
            raise ValueError("added token is missing content or id")
        by_content[content] = index

    def need(content: str) -> int:
        if content not in by_content:
            raise ValueError(f"tokenizer is missing {content}")
        return by_content[content]

    marks = [token["id"] for token in added if "DSML" in str(token.get("content"))]
    if len(marks) != 1:
        raise ValueError("expected one DSML mark token")
    images = {
        str(token["content"]): token["id"]
        for token in added
        if "image" in str(token.get("content", "")).lower()
    }
    return {
        "bos_token_id": _nonneg(config.get("bos_token_id"), "bos_token_id"),
        "eos_token_id": _nonneg(config.get("eos_token_id"), "eos_token_id"),
        "pad_token_id": _nonneg(config.get("pad_token_id"), "pad_token_id"),
        "image_token_id": _nonneg(config.get("image_token_id"), "image_token_id"),
        "think_start_id": need("<think>"),
        "think_end_id": need("</think>"),
        "dsml_mark_id": marks[0],
        "dsml_open_id": need("<dsml:"),
        "dsml_close_id": need("</dsml:"),
        "image_tokens": images,
    }


def text_component(config: dict, tokens: dict, generation: dict) -> dict:
    text = config["text_config"]
    body = {
        "model_type": FAMILY,
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_model_type": text["model_type"],
    }
    for key, value in text.items():
        if key != "model_type":
            body[key] = value
    for key in ("bos_token_id", "eos_token_id", "pad_token_id", "image_token_id"):
        body[key] = tokens[key]
    body["quantization_config"] = config["quantization_config"]
    body["special_tokens"] = tokens
    body["generation"] = generation
    return body


def metadata_of(
    config: dict,
    tokens: dict,
    generation: dict,
    *,
    role: str,
    name: str | None,
    engram_artifact: str | None,
    token_ids: tuple[int, ...],
) -> dict:
    text = config["text_config"]
    meta = {
        "family": FAMILY,
        "role": role,
        "model_type": config["model_type"],
        "architectures": list(config["architectures"]),
        "dtype": config.get("dtype"),
        "text_config": text,
        "vision_config": config["vision_config"],
        "quantization_config": config["quantization_config"],
        "bos_token_id": tokens["bos_token_id"],
        "eos_token_id": tokens["eos_token_id"],
        "pad_token_id": tokens["pad_token_id"],
        "image_token_id": tokens["image_token_id"],
        "special_tokens": tokens,
        "special_token_ids": list(token_ids),
        "generation": generation,
        "engram_layer_ids": list(text["engram_layer_ids"]),
        "engram_num_embeddings": list(text["engram_num_embeddings"]),
        "engram_head_dim": text["engram_head_dim"],
        "engram_n_heads": text["engram_n_heads"],
        "engram_max_ngram_size": text["engram_max_ngram_size"],
        "engram_vocab_size": text["engram_vocab_size"],
        "engram_pad_token_id": text["engram_pad_token_id"],
        "engram_compressed_vocab_size": text["engram_compressed_vocab_size"],
        "compress_ratios": list(text["compress_ratios"]),
        "kv_source_layer_ids": list(text["kv_source_layer_ids"]),
        "index_source_layer_ids": list(text["index_source_layer_ids"]),
        "rope_theta": text["rope_theta"],
        "compress_rope_theta": text["compress_rope_theta"],
        "rope_scaling": text["rope_scaling"],
        "hc_mult": text["hc_mult"],
        "hc_sinkhorn_iters": text["hc_sinkhorn_iters"],
        "hc_eps": text["hc_eps"],
        "dspark_block_size": text["dspark_block_size"],
        "dspark_noise_token_id": text["dspark_noise_token_id"],
        "dspark_target_layer_ids": list(text["dspark_target_layer_ids"]),
        "dspark_markov_rank": text["dspark_markov_rank"],
        "dspark_n_routed_experts": text["dspark_n_routed_experts"],
        "dspark_num_experts_per_tok": text["dspark_num_experts_per_tok"],
    }
    if name:
        meta["name"] = name
    if engram_artifact is not None:
        meta["engram_artifact"] = engram_artifact
    return meta


def engram_metadata(config: dict, *, name: str | None, parent: str) -> dict:
    text = config["text_config"]
    meta = {
        "family": FAMILY,
        "role": "engram",
        "model_type": FAMILY,
        "engram_layer_ids": list(text["engram_layer_ids"]),
        "engram_num_embeddings": list(text["engram_num_embeddings"]),
        "engram_head_dim": text["engram_head_dim"],
        "engram_n_heads": text["engram_n_heads"],
        "engram_max_ngram_size": text["engram_max_ngram_size"],
        "engram_vocab_size": text["engram_vocab_size"],
        "engram_pad_token_id": text["engram_pad_token_id"],
        "engram_compressed_vocab_size": text["engram_compressed_vocab_size"],
        "parent": parent,
    }
    if name:
        meta["name"] = name
    return meta


def components_for(config: dict, tokens: dict, generation: dict, resources: dict[str, str] | None) -> dict:
    text = text_component(config, tokens, generation)
    if resources is not None:
        record = {"config": text, "resources": resources}
    else:
        record = {"config": text}
    vision = dict(config["vision_config"])
    vision["image_token_id"] = tokens["image_token_id"]
    return {"text": record, "vision": {"config": vision, "target": "text"}}


def engram_components(config: dict) -> dict:
    text = config["text_config"]
    return {
        "text": {
            "config": {
                "model_type": FAMILY,
                "architectures": ["DeepseekV41ForCausalLM"],
                "role": "engram",
                "engram_layer_ids": list(text["engram_layer_ids"]),
                "engram_num_embeddings": list(text["engram_num_embeddings"]),
                "engram_head_dim": text["engram_head_dim"],
            }
        }
    }


def specs_for(plan: Plan, artifact: str, resources: Mapping[str, bytes] | None = None) -> list:
    specs = []
    if resources:
        for key in sorted(resources):
            specs.append(ResourceSpec(key, len(resources[key])))
    names = sorted(name for name, output in plan.outputs.items() if output.artifact == artifact)
    for name in names:
        output = plan.outputs[name]
        specs.append(TensorSpec(name, output.shape, output.format, output.layout))
    return specs


def measure(entry_name: str, specs, components: dict, metadata: dict, provenance: dict, max_file_bytes: int) -> dict:
    objects = plan_objects(specs)
    description = {
        "components": components,
        "objects": [obj.to_json() for obj in objects],
        "bindings": {},
        "uses": [],
        "metadata": metadata,
        "provenance": provenance,
    }
    payload = objects[-1].offset + objects[-1].bytes
    directory, _encoded, payload_offset = layout_directory(
        entry_name, description, payload, max_file_bytes=max_file_bytes
    )
    file_bytes = payload_offset + payload + (len(directory.files) - 1) * PAYLOAD_ALIGNMENT
    return {
        "tensors": sum(1 for obj in objects if getattr(obj, "kind", "") == "tensor"),
        "objects": len(objects),
        "payload_bytes": directory.payload_bytes,
        "file_bytes": file_bytes,
        "files": len(directory.files),
    }
