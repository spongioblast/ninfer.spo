"""DeepSeek-V4.1 converter: synthetic checkpoint, both artifacts, and the official index."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import pytest

from tools.artifact.layouts import block_32x32_geometry, engram_row_bytes, k32_row_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorObject
from tools.convert.deepseek_v41.cli import convert, dry_run
from tools.convert.deepseek_v41.schema import adopt_checkpoint, build_plan, load_config, load_index
from tools.reference.deepseek_v41.engram_tables import (
    build_tables,
    hash_multipliers,
    multiplier_fields,
    prime_table,
)
from tools.convert.official_recipes import RECIPES

OFFICIAL = Path(r"D:\01_PROJECTS\PICOT\tmp\refs\deepseek-official")
EXPERT_SLAB = 6_266_880


def _pattern(name: str, size: int) -> bytes:
    seed = sum(name.encode("utf-8")) % 251
    return bytes((seed + index * 13) & 0xFF for index in range(size))


def _save_safetensors(path: Path, items: list[tuple]) -> None:
    header = {}
    blobs = []
    offset = 0
    for name, dtype, shape, raw in items:
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
        blobs.append(raw)
        offset = end
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))


def _mini_config() -> dict:
    text = {
        "model_type": "deepseek_v41_text",
        "vocab_size": 64,
        "hidden_size": 64,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "qk_rope_head_dim": 32,
        "q_lora_rank": 64,
        "o_lora_rank": 64,
        "o_groups": 2,
        "hidden_act": "silu",
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-6,
        "attention_bias": False,
        "tie_word_embeddings": False,
        "max_position_embeddings": 128,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 2.0,
            "beta_fast": 4.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 64,
        },
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "sliding_window": 8,
        "compress_ratios": [0, 0, 2, 0],
        "compress_rope_theta": 10000.0,
        "kv_source_layer_ids": [2],
        "index_source_layer_ids": [2],
        "index_n_heads": 4,
        "index_head_dim": 32,
        "index_topk": 4,
        "candidate_source_layer_id": 2,
        "candidate_topk_blocks": 2,
        "candidate_block_size": 4,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 2,
        "hc_eps": 1e-6,
        "engram_layer_ids": [1],
        "engram_num_embeddings": [int(prime_table([1], 2, 2, 32).sum())],
        "engram_max_ngram_size": 2,
        "engram_vocab_size": 32,
        "engram_n_heads": 2,
        "engram_head_dim": 32,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": 63,
        "num_nextn_predict_layers": 1,
        "dspark_block_size": 2,
        "dspark_noise_token_id": 3,
        "dspark_target_layer_ids": [2],
        "dspark_markov_rank": 32,
        "dspark_n_routed_experts": 2,
        "dspark_num_experts_per_tok": 1,
    }
    return {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "image_token_id": 8,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": text,
        "vision_config": {
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 2,
            "hidden_size": 64,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "patch_size": 2,
            "rope_theta": 10000,
            "downsample_ratio": 2,
            "max_image_tokens": 4,
            "min_pixels": 16,
            "max_wh_ratio": None,
        },
    }


def _token_contents() -> list[str]:
    contents = [f"tok{i}" for i in range(64)]
    contents[0] = "<bos>"
    contents[1] = "<eos>"
    contents[2] = "<pad>"
    contents[3] = "<think>"
    contents[4] = "</think>"
    contents[5] = "DSML"
    contents[6] = "<dsml:"
    contents[7] = "</dsml:"
    contents[8] = "<image>"
    contents[62] = "abc"
    contents[63] = "ABC"
    return contents


def _save_tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    contents = _token_contents()
    Tokenizer(WordLevel({contents[i]: i for i in range(64)}, unk_token="<bos>")).save(str(path))
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["added_tokens"] = [
        {
            "id": index,
            "content": contents[index],
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": index < 3,
        }
        for index in range(9)
    ]
    path.write_text(json.dumps(saved), encoding="utf-8")


def _write_checkpoint(root: Path) -> None:
    config = _mini_config()
    plan = build_plan(config)
    groups: list[list] = [[], []]
    for name, source in plan.sources.items():
        raw = _pattern(name, source.nbytes)
        groups["engram.embed" in name].append((name, source.dtype, source.shape, raw))
    root.mkdir()
    names = []
    for index, items in enumerate(groups, start=1):
        file_name = f"model-0000{index}-of-00002.safetensors"
        _save_safetensors(root / file_name, items)
        names.append((file_name, [item[0] for item in items]))
    weight_map = {name: file_name for file_name, tensors in names for name in tensors}
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    _save_tokenizer(root / "tokenizer.json")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (root / "chat_template.jinja").write_text("hello {{ messages }}", encoding="utf-8")


def _expected(plan, output) -> bytes:
    pieces = plan.pieces[output.name]
    if output.kind == "direct":
        return _pattern(output.name, output.nbytes)
    if output.kind == "mxfp8":
        geom = block_32x32_geometry(output.format, output.shape)
        code = next(piece for piece in pieces if piece.role == "mxfp8_code")
        scale = next(piece for piece in pieces if piece.role == "mxfp8_scale")
        gap = geom.scale_plane_offset - geom.code_plane_bytes
        return _pattern(code.name, code.nbytes) + bytes(gap) + _pattern(scale.name, scale.nbytes)
    if output.kind == "expert":
        geom = k32_row_geometry(output.format, output.shape)
        codes = {piece.expert: piece for piece in pieces if piece.role == "expert_code"}
        scales = {piece.expert: piece for piece in pieces if piece.role == "expert_scale"}
        slabs = []
        for expert in range(geom.experts):
            gap = geom.scale_plane_offset - geom.code_plane_bytes
            tail = geom.expert_stride - geom.scale_plane_offset - geom.scale_plane_bytes
            slabs.append(
                _pattern(codes[expert].name, codes[expert].nbytes)
                + bytes(gap)
                + _pattern(scales[expert].name, scales[expert].nbytes)
                + bytes(tail)
            )
        return b"".join(slabs)
    rows, width = output.shape
    row_bytes = engram_row_bytes(width)
    code = next(piece for piece in pieces if piece.role == "engram_code")
    scale = next(piece for piece in pieces if piece.role == "engram_scale")
    codes = _pattern(code.name, code.nbytes)
    scales = _pattern(scale.name, scale.nbytes)
    scale_width = width // 32
    rows_out = []
    for row in range(rows):
        rows_out.append(codes[row * width : (row + 1) * width])
        rows_out.append(scales[row * scale_width : (row + 1) * scale_width])
    blob = b"".join(rows_out)
    assert len(blob) == rows * row_bytes
    return blob


def _assert_artifact(path: Path, plan, artifact: str, blobs: dict[str, bytes] | None = None) -> Artifact:
    art = Artifact.open(path)
    outputs = [output for output in plan.outputs.values() if output.artifact == artifact]
    stored = [obj for obj in art.objects if isinstance(obj, TensorObject)]
    assert len(stored) == len(outputs)
    for output in outputs:
        obj = art.object(output.name)
        assert isinstance(obj, TensorObject)
        assert tuple(obj.shape) == output.shape
        assert obj.format == output.format
        assert obj.layout == output.layout
        if output.kind == "index":
            assert blobs is not None
            assert art.read_object(output.name) == blobs[output.name]
        else:
            assert art.read_object(output.name) == _expected(plan, output)
    return art


def test_recipe_is_registered():
    assert "deepseek_v41" in RECIPES


def test_round_trip(tmp_path, capsys):
    root = tmp_path / "hf"
    _write_checkpoint(root)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    plan = build_plan(config)
    tables = build_tables(config, root / "tokenizer.json")
    out = tmp_path / "out" / "tiny.ninfer"
    report = convert(root, out, name="tiny")
    captured = capsys.readouterr().out
    assert captured.count("shard ") == 2
    assert report["unmapped"] == 0 and report["missing"] == 0
    main = _assert_artifact(out, plan, "main", tables.blobs())
    side = _assert_artifact(out.with_name("tiny.engram.ninfer"), plan, "engram")
    try:
        meta = main.directory.metadata
        assert meta["family"] == "deepseek_v41"
        assert meta["role"] == "weights"
        assert meta["name"] == "tiny"
        assert meta["text_config"]["hidden_size"] == 64
        assert meta["text_config"]["compress_ratios"] == [0, 0, 2, 0]
        assert meta["text_config"]["kv_source_layer_ids"] == [2]
        assert meta["text_config"]["index_source_layer_ids"] == [2]
        assert meta["text_config"]["engram_layer_ids"] == [1]
        assert meta["text_config"]["hc_mult"] == 4
        assert meta["text_config"]["hc_sinkhorn_iters"] == 2
        assert meta["text_config"]["hc_eps"] == 1e-6
        assert meta["rope_scaling"]["rope_type"] == "yarn"
        assert meta["vision_config"]["num_hidden_layers"] == 2
        assert meta["quantization_config"]["expert_dtype"] == "fp4"
        assert meta["dspark_n_routed_experts"] == 2
        assert meta["dspark_target_layer_ids"] == [2]
        tokens = meta["special_tokens"]
        assert tokens["bos_token_id"] == 0
        assert tokens["eos_token_id"] == 1
        assert tokens["pad_token_id"] == 2
        assert tokens["image_token_id"] == 8
        assert tokens["think_start_id"] == 3
        assert tokens["think_end_id"] == 4
        assert tokens["dsml_mark_id"] == 5
        assert tokens["dsml_open_id"] == 6
        assert tokens["dsml_close_id"] == 7
        assert meta["special_token_ids"] == [0, 1, 2]
        assert meta["generation"]["temperature"] == 1.0
        assert meta["generation"]["do_sample"] is True
        assert meta["engram_artifact"] == "tiny.engram.ninfer"
        assert meta["engram_multipliers"] == tables.multipliers
        assert meta["engram_multipliers_str"] == [
            [str(value) for value in row] for row in tables.multipliers
        ]
        assert meta["engram_compressed_pad_id"] == tables.pad_id
        assert meta["engram_hash_columns"] == tables.columns == 2
        assert main.object("engram.token_map").format == "int32"
        assert main.object("engram.primes").layout == "contiguous_le_v1"
        assert main.directory.components["text"]["config"]["model_type"] == "deepseek_v41"
        assert main.directory.components["vision"]["target"] == "text"
        assert main.read_object("resource/text/chat_template.jinja") == b"hello {{ messages }}"
        assert main.object("layers.2.attn.wo_a.weight").format == "mxfp8_e4m3_ue8m0"
        assert main.object("layers.0.ffn.experts.w1.weight").format == "mxfp4_e2m1_ue8m0"
        assert main.object("layers.0.hc_attn_fn").format == "fp32"
        assert main.object("layers.2.attn.compressor.wkv.weight").format == "bf16"
        assert main.object("layers.0.attn.attn_sink").format == "fp32"
        assert main.object("embed.weight").format == "bf16"
        assert side.directory.metadata["role"] == "engram"
        assert side.directory.metadata["engram_num_embeddings"] == config["text_config"]["engram_num_embeddings"]
        assert side.directory.metadata["parent"] == "tiny.ninfer"
        assert side.object("layers.1.engram.embed.weight").layout == "row_interleaved_k32_v1"
    finally:
        main.close()
        side.close()


def test_account_reports_unknown_and_absent_names():
    plan = build_plan(_mini_config())
    names = set(plan.sources)
    names.add("layers.0.extra")
    missing, unmapped = plan.account(names)
    assert unmapped == ["layers.0.extra"] and not missing
    names.remove("embed.weight")
    missing, unmapped = plan.account(names)
    assert "embed.weight" in missing


def test_official_contract_and_dry_run():
    index = OFFICIAL / "model.safetensors.index.json"
    if not index.is_file():
        pytest.skip("official index is not present")
    config = load_config(OFFICIAL / "config.json")
    plan = build_plan(config)
    _, weight_map = load_index(OFFICIAL)
    missing, unmapped = plan.account(weight_map)
    assert len(weight_map) == 96_085
    assert not missing and not unmapped
    assert sum(1 for output in plan.outputs.values() if output.artifact == "main") == 1394
    assert sum(1 for output in plan.outputs.values() if output.artifact == "engram") == 2
    expert = sum(output.nbytes for output in plan.outputs.values() if output.kind == "expert")
    assert expert == 40 * 3 * 384 * EXPERT_SLAB + 3 * 3 * 128 * EXPERT_SLAB
    wo = plan.outputs["layers.0.attn.wo_a.weight"]
    assert wo.format == "mxfp8_e4m3_ue8m0" and wo.shape == (8192, 4096)
    assert plan.sources["layers.0.ffn.experts.0.w1.weight"].shape == (2304, 2560)
    assert plan.sources["layers.0.ffn.experts.0.w1.weight"].dtype == "I8"
    assert plan.outputs["layers.0.ffn.experts.w1.weight"].shape == (384, 2304, 5120)
    assert plan.outputs["layers.1.engram.embed.weight"].shape == (384006168, 256)
    assert plan.sources["layers.0.hc_attn_fn"].dtype == "F32"
    assert plan.sources["layers.2.attn.compressor.wkv.weight"].dtype == "BF16"
    assert plan.sources["layers.20.attn.compressor.wkv.weight"].dtype == "BF16"
    assert "layers.20.attn.compressor.wgate.weight" not in plan.sources
    assert "layers.24.attn.indexer.wk.weight" not in plan.sources
    assert "mtp.0.norm.weight" not in plan.sources
    assert plan.outputs["mtp.0.main_proj.weight"].format == "mxfp8_e4m3_ue8m0"
    assert plan.sources["vision.patch_embed.proj.weight"].shape == (1024, 588)
    release_multipliers = hash_multipliers(
        config["text_config"]["engram_layer_ids"],
        config["text_config"]["engram_max_ngram_size"],
        config["text_config"]["engram_compressed_vocab_size"],
    )
    assert "engram_multipliers_str" not in multiplier_fields(release_multipliers)
    report = dry_run(OFFICIAL, OFFICIAL / "dry-run-name.ninfer")
    assert report["source"] == 96_085
    assert report["mapped"] == 96_085
    assert report["unmapped"] == 0
    assert report["missing"] == 0
    assert report["main"]["tensors"] == 1394
    assert report["engram"]["tensors"] == 2
    assert report["main"]["payload_bytes"] == 307_535_009_536
    assert report["main"]["files"] == 10
    assert report["engram"]["payload_bytes"] == 202_758_032_464
    assert report["engram"]["files"] == 7


def test_multiplier_strings_appear_above_json_exact_ints():
    small = [[1, 3], [5, 7]]
    assert multiplier_fields(small) == {"engram_multipliers": small}
    huge = [[2**53 + 3]]
    fields = multiplier_fields(huge)
    assert fields["engram_multipliers"] == huge
    assert fields["engram_multipliers_str"] == [[str(2**53 + 3)]]


def test_header_selects_stored_dtype_and_plain_wo_a():
    config = _mini_config()
    plan = build_plan(config)
    path = Path("shard.safetensors")
    weight_map = {name: path for name in plan.sources if not name.endswith(".attn.wo_a.scale")}
    adopt_checkpoint(plan, weight_map, {})
    assert plan.outputs["layers.0.attn.wo_a.weight"].format == "bf16"
    assert "layers.0.attn.wo_a.scale" not in plan.sources
    assert plan.outputs["head.weight"].format == "bf16"

    plan = build_plan(config)
    header = {}
    weight_map = {}
    for name, source in plan.sources.items():
        if name.endswith(".attn.wo_a.scale"):
            continue
        dtype = "BF16" if name.endswith(".attn.wo_a.weight") else source.dtype
        if name == "head.weight" or name.endswith(".attn.compressor.wkv.weight"):
            dtype = "F32"
        weight_map[name] = path
        count = 1
        for dim in source.shape:
            count *= dim
        header[name] = {"dtype": dtype, "shape": source.shape, "nbytes": count * (4 if dtype == "F32" else 2 if dtype == "BF16" else 1)}
    adopt_checkpoint(plan, weight_map, {path: header})
    assert plan.outputs["head.weight"].format == "fp32"
    assert plan.outputs["layers.2.attn.compressor.wkv.weight"].format == "fp32"
    assert plan.outputs["layers.0.attn.wo_a.weight"].format == "bf16"
    assert plan.outputs["layers.0.attn.wo_a.weight"].kind == "direct"


def hash_token_ids(token_ids, *, token_map, multipliers, primes, offsets, pad_id, blocked=None):
    """Hash token ids using only the stored Engram tables.

    ``token_map[id]`` is the compressed id. ``multipliers[layer]`` holds
    ``max_ngram`` integers. ``primes`` and ``offsets`` have shape
    ``[n_layers, max_ngram - 1, n_heads]``. ``pad_id`` is the compressed pad.
    ``blocked[i]`` is true when position ``i`` takes no part in an n-gram.

    At absolute position ``p``, look back ``shift`` = 0 .. max_ngram-1. The
    source is the compressed id at ``p - shift`` (position 0 when ``p < shift``),
    or -1 when that position is blocked. The slot becomes ``pad_id`` when
    ``p < shift`` or the source is -1, and every longer slot stays on the pad.
    The running value starts at ``tokens[0] * multipliers[layer][0]``. For
    ``i`` = 1 .. max_ngram-1, XOR in ``tokens[i] * multipliers[layer][i]``.
    That value is the (i+1)-gram. For each head ``h`` emit
    ``rolling % primes[layer, i - 1, h] + offsets[layer, i - 1, h]``.
    Heads of one n-gram are contiguous, then the next n-gram size.

    Products fit in int64 and the XOR stays below 2^63, so the remainder
    matches a signed 64-bit modulo. A later chunk carries only the previous
    ``max_ngram - 1`` compressed ids, with -1 for a blocked position, and
    keeps each position's absolute index.
    """

    import numpy as np

    max_ngram = len(multipliers[0])
    n_layers = len(multipliers)
    n_heads = int(primes.shape[-1])
    compressed = []
    for index, token in enumerate(token_ids):
        if blocked is not None and blocked[index]:
            compressed.append(-1)
        else:
            compressed.append(int(token_map[token]))
    columns = (max_ngram - 1) * n_heads
    out = np.empty((len(token_ids), n_layers, columns), dtype=np.int64)
    for position, _token in enumerate(compressed):
        out[position] = _hash_position(
            compressed, position, multipliers, primes, offsets, pad_id, max_ngram, n_heads
        )
    return out


def hash_token_ids_chunked(token_ids, chunk, **tables):
    """Same hash, carrying only the last max_ngram-1 compressed ids across chunks."""

    import numpy as np

    max_ngram = len(tables["multipliers"][0])
    history = []
    parts = []
    blocked = tables.get("blocked")
    for start in range(0, len(token_ids), chunk):
        piece = token_ids[start : start + chunk]
        piece_blocked = None if blocked is None else blocked[start : start + chunk]
        span = []
        for index, token in enumerate(piece):
            if piece_blocked is not None and piece_blocked[index]:
                span.append(-1)
            else:
                span.append(int(tables["token_map"][token]))
        window = history + span
        base = start - len(history)
        rows = []
        for local in range(len(span)):
            rows.append(
                _hash_position(
                    window,
                    local + len(history),
                    tables["multipliers"],
                    tables["primes"],
                    tables["offsets"],
                    tables["pad_id"],
                    max_ngram,
                    int(tables["primes"].shape[-1]),
                    absolute=base,
                )
            )
        parts.append(np.stack(rows, axis=0))
        history.extend(span)
        keep = max_ngram - 1
        if len(history) > keep:
            history = history[-keep:]
    return np.concatenate(parts, axis=0)


def _hash_position(window, local, multipliers, primes, offsets, pad_id, max_ngram, n_heads, absolute=0):
    import numpy as np

    position = absolute + local
    blocked = False
    tokens = []
    for shift in range(max_ngram):
        source = window[0] if position < shift else window[local - shift]
        if position < shift or source == -1:
            blocked = True
        tokens.append(pad_id if blocked else int(source))
    row = []
    for layer, factors in enumerate(multipliers):
        rolling = tokens[0] * factors[0]
        for lookback in range(1, max_ngram):
            rolling ^= tokens[lookback] * factors[lookback]
            slot = lookback - 1
            for head in range(n_heads):
                row.append(rolling % int(primes[layer, slot, head]) + int(offsets[layer, slot, head]))
    return np.asarray(row, dtype=np.int64).reshape(len(multipliers), -1)


def test_hash_matches_official_ngram_state():
    root = Path(r"D:\01_PROJECTS\PICOT\tmp\ds41\tiny")
    prompt_path = root / "golden" / "prompt_ids.npy"
    config_path = root / "hf" / "config.json"
    tokenizer_path = root / "hf" / "tokenizer.json"
    official = Path(r"D:\01_PROJECTS\PICOT\tmp\refs\deepseek-official\inference")
    if not (prompt_path.is_file() and config_path.is_file() and tokenizer_path.is_file() and (official / "engram.py").is_file()):
        pytest.skip("tiny prompt or official engram.py is not present")
    import sys

    import numpy as np
    import torch

    sys.path.insert(0, str(official))
    try:
        from engram import EngramLayout, NgramHashState

        from tools.reference.deepseek_v41.engram_tables import CheckpointTokenizer

        config = json.loads(config_path.read_text(encoding="utf-8"))
        text = config["text_config"]
        prompt = np.load(prompt_path).reshape(-1).astype(np.int64)
        tables = build_tables(config, tokenizer_path)

        class Args:
            pass

        args = Args()
        args.engram_layer_ids = tuple(text["engram_layer_ids"])
        args.engram_max_ngram_size = text["engram_max_ngram_size"]
        args.engram_n_heads = text["engram_n_heads"]
        args.engram_vocab_size = text["engram_vocab_size"]
        args.engram_num_embeddings = tuple(text["engram_num_embeddings"])
        args.engram_head_dim = text["engram_head_dim"]
        args.engram_compressed_vocab_size = text["engram_compressed_vocab_size"]
        args.engram_pad_id = text["engram_pad_token_id"]
        args.max_batch_size = 1
        args.max_seq_len = max(int(prompt.shape[0]), 4096)
        layout = EngramLayout.from_args(args)
        tokenizer = CheckpointTokenizer(tokenizer_path)
        state = NgramHashState(args, layout, tokenizer)
        assert np.array_equal(tables.token_map, state.token_map.numpy())
        assert np.array_equal(tables.primes, state.primes.numpy())
        assert np.array_equal(tables.offsets.reshape(tables.offsets.shape[0], -1), state.offsets.numpy())
        assert tables.multipliers == [[int(value) for value in row] for row in state.multipliers.tolist()]
        kwargs = {
            "token_map": tables.token_map,
            "multipliers": tables.multipliers,
            "primes": tables.primes,
            "offsets": tables.offsets,
            "pad_id": tables.pad_id,
        }

        def official_ids(ids, live=None, chunk=None):
            batch_ids = [int(item) for item in ids]
            if chunk is None:
                mask = None if live is None else torch.tensor(live, dtype=torch.bool).view(1, -1)
                values = state(torch.tensor(batch_ids, dtype=torch.long).view(1, -1), 0, mask)
                return values[0].numpy()
            parts = []
            for start in range(0, len(batch_ids), chunk):
                piece = batch_ids[start : start + chunk]
                mask = None
                if live is not None:
                    mask = torch.tensor(live[start : start + chunk], dtype=torch.bool).view(1, -1)
                parts.append(state(torch.tensor(piece, dtype=torch.long).view(1, -1), start, mask)[0])
            return torch.cat(parts, dim=0).numpy()

        sequences = [
            (prompt.tolist(), None),
            (np.random.default_rng(0).integers(0, text["vocab_size"], size=3000).tolist(), None),
        ]
        masked = list(range(32))
        live = [True] * 32
        live[4] = False
        live[5] = False
        sequences.append((masked, live))
        for ids, live_mask in sequences:
            blocked = None if live_mask is None else [not flag for flag in live_mask]
            whole = hash_token_ids(ids, blocked=blocked, **kwargs)
            chunks = hash_token_ids_chunked(ids, 7, blocked=blocked, **kwargs)
            assert np.array_equal(whole, chunks)
            assert np.array_equal(whole, official_ids(ids, live_mask))
            assert np.array_equal(chunks, official_ids(ids, live_mask, chunk=7))
    finally:
        sys.path.remove(str(official))
