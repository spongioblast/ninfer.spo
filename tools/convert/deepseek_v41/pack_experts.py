"""Pack one routed expert's verbatim codes and scales into its 4 KiB slab."""

from __future__ import annotations

from typing import Mapping
from pathlib import Path

from tools.artifact.layouts import k32_row_geometry
from tools.artifact.writer import ArtifactWriter

from .schema import FileCache, Output, Source, locate


def write_expert(
    writer: ArtifactWriter,
    output: Output,
    pieces: list[Source],
    weight_map: Mapping[str, Path],
    headers: Mapping[Path, dict],
    cache: FileCache,
) -> None:
    """One expert: codes at the slab start, scales at the next 4 KiB boundary, tail padded."""

    geom = k32_row_geometry(output.format, output.shape)
    if geom.payload_bytes != output.nbytes or geom.experts != output.shape[0]:
        raise ValueError(f"{output.name}: expert bank geometry does not match the artifact")
    codes = {piece.expert: piece for piece in pieces if piece.role == "expert_code"}
    scales = {piece.expert: piece for piece in pieces if piece.role == "expert_scale"}
    if set(codes) != set(range(geom.experts)) or set(scales) != set(codes):
        raise ValueError(f"{output.name}: expert ids are not 0..{geom.experts - 1}")
    for expert in range(geom.experts):
        code_path, code_info = locate(weight_map, headers, codes[expert].name)
        scale_path, scale_info = locate(weight_map, headers, scales[expert].name)
        if code_info["nbytes"] != geom.code_plane_bytes or scale_info["nbytes"] != geom.scale_plane_bytes:
            raise ValueError(f"{codes[expert].name}: plane size does not match the bank")
        base = expert * geom.expert_stride
        writer.write_region(output.name, base, cache.read(code_path, code_info["offset"], code_info["nbytes"]))
        gap = geom.scale_plane_offset - geom.code_plane_bytes
        if gap:
            writer.write_zeros(output.name, base + geom.code_plane_bytes, gap)
        scale_at = base + geom.scale_plane_offset
        writer.write_region(
            output.name, scale_at, cache.read(scale_path, scale_info["offset"], scale_info["nbytes"])
        )
        tail = geom.expert_stride - (geom.scale_plane_offset + geom.scale_plane_bytes)
        if tail:
            writer.write_zeros(output.name, scale_at + geom.scale_plane_bytes, tail)
