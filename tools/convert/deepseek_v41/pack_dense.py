"""Copy MXFP8 pairs and plain BF16/F32 tensors into one artifact, in chunks."""

from __future__ import annotations

from typing import Mapping
from pathlib import Path

from tools.artifact.layouts import block_32x32_geometry
from tools.artifact.writer import ArtifactWriter

from .schema import IO_CHUNK_BYTES, FileCache, Output, Source, locate

_CHUNK = IO_CHUNK_BYTES


def _transfer(cache: FileCache, path: Path, offset: int, size: int, emit) -> None:
    cursor = 0
    while cursor < size:
        count = min(_CHUNK, size - cursor)
        emit(cursor, cache.read(path, offset + cursor, count))
        cursor += count


def write_direct(
    writer: ArtifactWriter,
    output: Output,
    source: Source,
    weight_map: Mapping[str, Path],
    headers: Mapping[Path, dict],
    cache: FileCache,
) -> None:
    path, info = locate(weight_map, headers, source.name)
    if info["nbytes"] != output.nbytes:
        raise ValueError(f"{source.name}: {info['nbytes']} bytes, artifact holds {output.nbytes}")

    def emit(cursor: int, data: bytes) -> None:
        writer.write_region(output.name, cursor, data)

    _transfer(cache, path, info["offset"], info["nbytes"], emit)


def write_mxfp8(
    writer: ArtifactWriter,
    output: Output,
    pieces: list[Source],
    weight_map: Mapping[str, Path],
    headers: Mapping[Path, dict],
    cache: FileCache,
) -> None:
    code = next(piece for piece in pieces if piece.role == "mxfp8_code")
    scale = next(piece for piece in pieces if piece.role == "mxfp8_scale")
    geom = block_32x32_geometry(output.format, output.shape)
    if geom.payload_bytes != output.nbytes:
        raise ValueError(f"{output.name}: geometry does not match the artifact object")
    code_path, code_info = locate(weight_map, headers, code.name)
    scale_path, scale_info = locate(weight_map, headers, scale.name)
    if code_info["nbytes"] != geom.code_plane_bytes or scale_info["nbytes"] != geom.scale_plane_bytes:
        raise ValueError(f"{output.name}: source planes do not match the MXFP8 block grid")
    if geom.code_plane_bytes < geom.scale_plane_offset:
        writer.write_zeros(
            output.name, geom.code_plane_bytes, geom.scale_plane_offset - geom.code_plane_bytes
        )

    def emit_code(cursor: int, data: bytes) -> None:
        writer.write_region(output.name, cursor, data)

    def emit_scale(cursor: int, data: bytes) -> None:
        writer.write_region(output.name, geom.scale_plane_offset + cursor, data)

    _transfer(cache, code_path, code_info["offset"], code_info["nbytes"], emit_code)
    _transfer(cache, scale_path, scale_info["offset"], scale_info["nbytes"], emit_scale)
