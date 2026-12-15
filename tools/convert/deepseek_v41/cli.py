"""CLI for the DeepSeek-V4.1 streaming converter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.artifact.writer import DEFAULT_MAX_FILE_BYTES, ArtifactWriter
from tools.convert.resources import TEXT_RESOURCES, token_domain
from tools.reference.deepseek_v41.engram_tables import build_tables

from .pack_dense import write_direct, write_mxfp8
from .pack_engram import write_engram
from .pack_experts import write_expert
from .schema import (
    FileCache,
    apply_headers,
    build_plan,
    components_for,
    default_generation,
    engram_components,
    adopt_checkpoint,
    engram_metadata,
    headers_of,
    load_config,
    load_index,
    measure,
    metadata_of,
    special_tokens,
    specs_for,
)

ROLES = TEXT_RESOURCES


def engram_file(main: Path) -> Path:
    stem = main.name[: -len(".ninfer")] if main.name.endswith(".ninfer") else main.name
    return main.with_name(stem + ".engram.ninfer")


def resolve_output(path: Path) -> Path:
    if path.name.endswith(".ninfer"):
        return path
    return path / "deepseek_v41.ninfer"


def _overrides(values: list[str]) -> dict[str, Path]:
    found = {}
    for value in values:
        role, separator, raw = value.partition("=")
        if not separator or not role or not raw or role in found:
            raise ValueError("resource overrides are unique ROLE=PATH entries")
        if role not in ROLES:
            raise ValueError(f"unknown resource role {role!r}")
        found[role] = Path(raw)
    return found


def _read_role(root: Path, role: str, overrides: dict[str, Path], config: dict) -> bytes:
    if role in overrides:
        path = overrides[role]
        data = path.read_bytes()
    elif role == "generation_config.json" and not (root / role).is_file():
        data = (json.dumps(default_generation(config), indent=2) + "\n").encode("utf-8")
    else:
        path = root / role
        data = path.read_bytes()
    if not data:
        raise ValueError(f"{role}: resource is empty")
    return data


def _resources(root: Path, overrides: dict[str, Path], config: dict):
    payloads = {}
    refs = {}
    parsed = {}
    for role in ROLES:
        data = _read_role(root, role, overrides, config)
        if role.endswith(".json"):
            value = json.loads(data)
            if not isinstance(value, dict):
                raise ValueError(f"{role}: resource must be a JSON object")
            parsed[role] = value
        object_id = f"resource/text/{role}"
        payloads[object_id] = data
        refs[role] = object_id
    return payloads, refs, parsed


def prepare(model: Path, output: Path, *, name: str | None, max_file_bytes: int, overrides: dict[str, Path], require_shards: bool):
    root, weight_map = load_index(model)
    config = load_config(root / "config.json")
    plan = build_plan(config)
    headers, absent = headers_of(weight_map)
    adopt_checkpoint(plan, weight_map, headers)
    missing, unmapped = plan.account(weight_map)
    for tensor, path in weight_map.items():
        if path in headers and tensor not in headers[path]:
            raise ValueError(f"{path.name}: index lists {tensor} but the header does not")
    checked = apply_headers(plan, weight_map, headers)
    if require_shards and absent:
        sample = ", ".join(path.name for path in absent[:4])
        raise FileNotFoundError(f"{len(absent)} shards are missing, including {sample}")
    payloads, refs, parsed = _resources(root, overrides, config)
    tokenizer_path = overrides.get("tokenizer.json", root / "tokenizer.json")
    tables = build_tables(config, tokenizer_path)
    count, token_ids = token_domain(
        parsed["tokenizer.json"], parsed["tokenizer_config.json"], config["text_config"]["vocab_size"]
    )
    if count != config["text_config"]["vocab_size"]:
        raise ValueError(f"tokenizer domain {count} does not match vocab_size")
    tokens = special_tokens(parsed["tokenizer.json"], config)
    generation = parsed.get("generation_config.json") or default_generation(config)
    provenance = {
        "converter": "ninfer-v3",
        "recipe": "deepseek_v41",
        "sources": {"base": {"path": str(root)}},
    }
    main = resolve_output(output)
    side = engram_file(main)
    meta = metadata_of(
        config,
        tokens,
        generation,
        role="weights",
        name=name,
        engram_artifact=side.name,
        token_ids=token_ids,
    )
    meta.update(tables.metadata())
    side_meta = engram_metadata(config, name=name, parent=main.name)
    components = components_for(config, tokens, generation, refs)
    main_specs = specs_for(plan, "main", payloads)
    side_specs = specs_for(plan, "engram")
    report = {
        "source": len(weight_map),
        "mapped": len(weight_map) - len(unmapped),
        "unmapped": len(unmapped),
        "missing": len(missing),
        "unmapped_names": unmapped[:8],
        "missing_names": missing[:8],
        "headers_checked": checked,
        "main": measure(main.name, main_specs, components, meta, provenance, max_file_bytes),
        "engram": measure(
            side.name, side_specs, engram_components(config), side_meta, provenance, max_file_bytes
        ),
    }
    bundle = {
        "plan": plan,
        "weight_map": weight_map,
        "headers": headers,
        "main_path": main,
        "engram_path": side,
        "main_specs": main_specs,
        "engram_specs": side_specs,
        "components": components,
        "engram_components": engram_components(config),
        "metadata": meta,
        "engram_metadata": side_meta,
        "provenance": provenance,
        "payloads": payloads,
        "tables": tables.blobs(),
        "missing": missing,
        "unmapped": unmapped,
    }
    return report, bundle


def format_report(report: dict) -> str:
    main, side = report["main"], report["engram"]
    lines = [
        f"source tensors: {report['source']}",
        f"mapped: {report['mapped']}",
        f"unmapped: {report['unmapped']}",
        f"missing: {report['missing']}",
        f"main tensors: {main['tensors']}",
        f"engram tensors: {side['tensors']}",
        f"main payload bytes: {main['payload_bytes']}",
        f"main file bytes: {main['file_bytes']}",
        f"main files: {main['files']}",
        f"engram payload bytes: {side['payload_bytes']}",
        f"engram file bytes: {side['file_bytes']}",
        f"engram files: {side['files']}",
        f"headers checked: {report['headers_checked']}",
    ]
    if report["unmapped_names"]:
        lines.append("unmapped sample: " + ", ".join(report["unmapped_names"]))
    if report["missing_names"]:
        lines.append("missing sample: " + ", ".join(report["missing_names"]))
    return "\n".join(lines)


def _reject(bundle: dict) -> None:
    if bundle["missing"] or bundle["unmapped"]:
        raise ValueError(
            f"{len(bundle['unmapped'])} unmapped, {len(bundle['missing'])} missing source tensors"
        )


def convert(model: Path, output: Path, *, name: str | None = None, max_file_bytes: int = DEFAULT_MAX_FILE_BYTES, overrides: dict[str, Path] | None = None) -> dict:
    report, bundle = prepare(
        model, output, name=name, max_file_bytes=max_file_bytes, overrides=overrides or {}, require_shards=True
    )
    print(format_report(report), flush=True)
    _reject(bundle)
    main_path, side_path = bundle["main_path"], bundle["engram_path"]
    plan = bundle["plan"]
    done: set[str] = set()
    writers = {"main": None, "engram": None}
    with ArtifactWriter(
        main_path,
        bundle["main_specs"],
        components=bundle["components"],
        bindings={},
        uses=(),
        metadata=bundle["metadata"],
        provenance=bundle["provenance"],
        max_file_bytes=max_file_bytes,
    ) as main_writer, ArtifactWriter(
        side_path,
        bundle["engram_specs"],
        components=bundle["engram_components"],
        bindings={},
        uses=(),
        metadata=bundle["engram_metadata"],
        provenance=bundle["provenance"],
        max_file_bytes=max_file_bytes,
    ) as side_writer, FileCache() as cache:
        writers["main"] = main_writer
        writers["engram"] = side_writer
        for key in sorted(bundle["payloads"]):
            main_writer.write_object(key, bundle["payloads"][key])
        for key in sorted(bundle["tables"]):
            main_writer.write_object(key, bundle["tables"][key])
            done.add(key)
        files = sorted(set(bundle["weight_map"].values()))
        for path in files:
            header = bundle["headers"][path]
            print(f"shard {path.name}: {len(header)} tensors", flush=True)
            for tensor in sorted(header):
                source = plan.sources.get(tensor)
                if source is None or source.output in done:
                    continue
                output = plan.outputs[source.output]
                pieces = plan.pieces[source.output]
                writer = writers[output.artifact]
                if output.kind == "direct":
                    write_direct(writer, output, source, bundle["weight_map"], bundle["headers"], cache)
                elif output.kind == "mxfp8":
                    write_mxfp8(writer, output, pieces, bundle["weight_map"], bundle["headers"], cache)
                elif output.kind == "expert":
                    write_expert(writer, output, pieces, bundle["weight_map"], bundle["headers"], cache)
                elif output.kind == "engram":
                    write_engram(writer, output, pieces, bundle["weight_map"], bundle["headers"], cache)
                else:
                    raise ValueError(f"{output.name}: unknown pack kind {output.kind}")
                done.add(source.output)
    expected = {output.name for output in plan.outputs.values()}
    if done != expected:
        raise ValueError(f"{len(expected - done)} output tensors were not written")
    print(
        f"wrote {main_path.name} and {side_path.name}: "
        f"{report['main']['tensors']} + {report['engram']['tensors']} tensors",
        flush=True,
    )
    return report


def dry_run(model: Path, output: Path, *, name: str | None = None, max_file_bytes: int = DEFAULT_MAX_FILE_BYTES, overrides: dict[str, Path] | None = None) -> dict:
    report, bundle = prepare(
        model, output, name=name, max_file_bytes=max_file_bytes, overrides=overrides or {}, require_shards=False
    )
    print(format_report(report), flush=True)
    _reject(bundle)
    return report


def main(argv=None, args=None) -> None:
    if args is None:
        parser = argparse.ArgumentParser(description="Convert a DeepSeek-V4.1 safetensors checkpoint.")
        parser.add_argument("--model", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--dry-run", action="store_true")
        parser.add_argument("--name", default=None)
        parser.add_argument("--max-file-bytes", type=int, default=DEFAULT_MAX_FILE_BYTES)
        parser.add_argument("--resource", action="append", default=[])
        args = parser.parse_args(argv)
    overrides = _overrides(getattr(args, "resource", None) or [])
    if args.dry_run:
        dry_run(args.model, args.out, name=args.name, max_file_bytes=args.max_file_bytes, overrides=overrides)
    else:
        convert(args.model, args.out, name=args.name, max_file_bytes=args.max_file_bytes, overrides=overrides)
