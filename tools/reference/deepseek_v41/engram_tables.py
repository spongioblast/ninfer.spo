"""Engram hash tables from the official inference code, stored for the runtime.

`prime_table` follows `EngramLayout.from_args`. `compressed_token_map` follows
`build_compressed_token_map`. Multipliers follow `compute_hash_multipliers`.
The runtime then only needs the stored map, primes, offsets, and multipliers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

_I64_MAX = int(np.iinfo(np.int64).max)
_EXACT_JSON_INT = 2**53


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    if value % 3 == 0:
        return value == 3
    factor = 5
    while factor * factor <= value:
        if value % factor == 0 or value % (factor + 2) == 0:
            return False
        factor += 6
    return True


def find_next_prime(start: int, seen: set[int]) -> int:
    """Smallest prime strictly above `start` that `seen` does not already hold."""

    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen:
        candidate += 1
    return candidate


def prime_table(layer_ids: list[int], max_ngram: int, n_heads: int, vocab_size: int) -> np.ndarray:
    """Primes shaped [n_layers, max_ngram - 1, n_heads], in the official column order."""

    if max_ngram < 2 or n_heads < 1 or vocab_size < 2 or not layer_ids:
        raise ValueError("Engram hash needs at least a 2-gram, one head, and a vocab above 1")
    primes = np.empty((len(layer_ids), max_ngram - 1, n_heads), dtype=np.int32)
    seen: set[int] = set()
    for layer in range(len(layer_ids)):
        for group in range(max_ngram - 1):
            current = vocab_size - 1
            for head in range(n_heads):
                current = find_next_prime(current, seen)
                seen.add(current)
                if current > np.iinfo(np.int32).max:
                    raise ValueError("Engram prime does not fit in int32")
                primes[layer, group, head] = current
    return primes


def offsets_for(primes: np.ndarray) -> np.ndarray:
    """Cumulative row offsets with the same shape as `primes`. Each layer starts at 0."""

    flat = primes.reshape(primes.shape[0], -1).astype(np.int64)
    offsets = np.zeros(flat.shape, dtype=np.int64)
    if flat.shape[1] > 1:
        offsets[:, 1:] = np.cumsum(flat[:, :-1], axis=1)
    if int(offsets.max()) > np.iinfo(np.int32).max:
        raise ValueError("Engram offset does not fit in int32")
    return offsets.reshape(primes.shape).astype(np.int32)


def hash_multipliers(layer_ids: list[int], max_ngram: int, compressed_vocab: int) -> list[list[int]]:
    """One odd int64 multiplier per (engram layer, lookback), seeded by the layer id."""

    if compressed_vocab < 1:
        raise ValueError("compressed vocab must be positive")
    bound = max(1, (_I64_MAX // compressed_vocab) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * int(layer_id))
        values = generator.integers(low=0, high=bound, size=(max_ngram,), dtype=np.int64)
        rows.append([int(item) for item in values * 2 + 1])
    return rows


class CheckpointTokenizer:
    """The slice of a Hugging Face tokenizer that the official hash reads."""

    def __init__(self, path: Path):
        from tokenizers import Tokenizer

        self.backend_tokenizer = Tokenizer.from_file(str(path))

    def __len__(self) -> int:
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


def compressed_token_map(tokenizer: CheckpointTokenizer) -> np.ndarray:
    """Original token id to compressed id. Tokens that normalize alike share an id."""

    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = np.empty(len(tokenizer), dtype=np.int32)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup


def multiplier_fields(rows: list[list[int]]) -> dict:
    """JSON metadata for the multipliers. Decimal strings travel with values above 2^53."""

    fields = {"engram_multipliers": rows}
    if any(abs(value) > _EXACT_JSON_INT for row in rows for value in row):
        fields["engram_multipliers_str"] = [[str(value) for value in row] for row in rows]
    return fields


def i32_bytes(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(values, dtype="<i4").tobytes()


@dataclass(frozen=True)
class EngramTables:
    token_map: np.ndarray
    primes: np.ndarray
    offsets: np.ndarray
    multipliers: list[list[int]]
    pad_id: int
    columns: int

    def blobs(self) -> dict[str, bytes]:
        return {
            "engram.token_map": i32_bytes(self.token_map),
            "engram.primes": i32_bytes(self.primes),
            "engram.offsets": i32_bytes(self.offsets),
        }

    def metadata(self) -> dict:
        fields = multiplier_fields(self.multipliers)
        fields["engram_compressed_pad_id"] = self.pad_id
        fields["engram_hash_columns"] = self.columns
        return fields


def build_tables(config: dict, tokenizer_path: Path) -> EngramTables:
    """Build the three int32 tables and the multiplier metadata for one checkpoint."""

    text = config["text_config"]
    layer_ids = [int(item) for item in text["engram_layer_ids"]]
    max_ngram = int(text["engram_max_ngram_size"])
    n_heads = int(text["engram_n_heads"])
    rows = [int(item) for item in text["engram_num_embeddings"]]
    compressed_vocab = int(text["engram_compressed_vocab_size"])
    pad_token = int(text["engram_pad_token_id"])
    vocab = int(text["vocab_size"])
    primes = prime_table(layer_ids, max_ngram, n_heads, int(text["engram_vocab_size"]))
    sums = [int(primes[layer].sum()) for layer in range(primes.shape[0])]
    if sums != rows:
        raise ValueError(f"engram_num_embeddings {rows} does not match the prime sums {sums}")
    tokenizer = CheckpointTokenizer(tokenizer_path)
    if len(tokenizer) != vocab:
        raise ValueError(f"tokenizer length {len(tokenizer)} does not match vocab_size {vocab}")
    token_map = compressed_token_map(tokenizer)
    distinct = int(np.unique(token_map).size)
    if distinct != compressed_vocab:
        raise ValueError(
            f"compressed token map has {distinct} ids, config says {compressed_vocab}"
        )
    if not 0 <= pad_token < vocab:
        raise ValueError("engram_pad_token_id is outside the vocab")
    pad_id = int(token_map[pad_token])
    multipliers = hash_multipliers(layer_ids, max_ngram, compressed_vocab)
    return EngramTables(
        token_map=token_map,
        primes=primes,
        offsets=offsets_for(primes),
        multipliers=multipliers,
        pad_id=pad_id,
        columns=(max_ngram - 1) * n_heads,
    )
