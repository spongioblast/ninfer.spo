"""Stream Engram rows:  K code bytes then K/32 scale bytes, one million rows at a time."""

from __future__ import annotations

from typing import Mapping
from pathlib import Path

import numpy as np

from tools.artifact.layouts import engram_row_bytes
from tools.artifact.writer import ArtifactWriter

from .schema import FileCache, Output, Source, locate

ROWS_PER_CHUNK = 1_000_000


def write_engram(
    writer: ArtifactWriter,
    output: Output,
    pieces: list[Source],
    weight_map: Mapping[str, Path],
    headers: Mapping[Path, dict],
    cache: FileCache,
    *,
    rows_per_chunk: int = ROWS_PER_CHUNK,
) -> None:
    code = next(piece for piece in pieces if piece.role == "engram_code")
    scale = next(piece for piece in pieces if piece.role == "engram_scale")
    rows, width = output.shape
    row_bytes = engram_row_bytes(width)
    if rows * row_bytes != output.nbytes:
        raise ValueError(f"{output.name}: row layout does not fill the artifact object")
    if rows_per_chunk <= 0:
        raise ValueError("engram row chunk must be positive")
    code_path, code_info = locate(weight_map, headers, code.name)
    scale_path, scale_info = locate(weight_map, headers, scale.name)
    scale_width = width // 32
    if code_info["nbytes"] != rows * width or scale_info["nbytes"] != rows * scale_width:
        raise ValueError(f"{output.name}: Engram table byte count does not match the config")
    done = 0
    while done < rows:
        count = min(rows_per_chunk, rows - done)
        codes = np.frombuffer(
            cache.read(code_path, code_info["offset"] + done * width, count * width),
            dtype=np.uint8,
        ).reshape(count, width)
        scales = np.frombuffer(
            cache.read(scale_path, scale_info["offset"] + done * scale_width, count * scale_width),
            dtype=np.uint8,
        ).reshape(count, scale_width)
        block = np.empty((count, row_bytes), dtype=np.uint8)
        block[:, :width] = codes
        block[:, width:] = scales
        writer.write_region(output.name, done * row_bytes, block.reshape(-1))
        done += count
