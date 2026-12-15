"""Exact-tie indexer fixture.

Two keys land on the same bf16 score while their fp32 dots differ, so a lowest-index
tie break is required. Position 1 must be kept and position 2 dropped at k=1.

Run: python tools/reference/deepseek_v41/fixture_index_tie.py
"""

import os

import numpy as np

OUT = r"D:\01_PROJECTS\PICOT\tmp\ds41\fixtures\attention\index_tie"


def round_bf16_bits(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32).copy()
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return (rounded >> np.uint32(16)).astype(np.uint16)


def main():
    heads, dim, width = 1, 64, 3
    q = np.zeros((1, heads, dim), dtype=np.float32)
    q[0, 0, 0:3] = 1.0
    keys = np.zeros((width, dim), dtype=np.float32)
    keys[0, 0] = 0.5
    keys[1, 0:3] = (1.0, 0.5, 0.0078125)
    keys[2, 0:3] = (1.0, 0.5, 0.009765625)
    weights = np.ones((1, heads), dtype=np.float32)
    # fp32 dots: 0.5, 1.5078125, 1.509765625. The last two round to the same bf16.
    dots = np.array([0.5, 1.5078125, 1.509765625], dtype=np.float32)
    scores = dots.view(np.uint32).copy()
    lsb = (scores >> np.uint32(16)) & np.uint32(1)
    scores = ((scores + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)).view(np.float32)
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, "iq.npy"), round_bf16_bits(q))
    np.save(os.path.join(OUT, "iw.npy"), round_bf16_bits(weights))
    np.save(os.path.join(OUT, "index_k.npy"), round_bf16_bits(keys))
    np.save(os.path.join(OUT, "iscores.npy"), scores.reshape(1, width))
    np.save(os.path.join(OUT, "topk.npy"), np.array([[1]], dtype=np.int32))
    with open(os.path.join(OUT, "meta.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join([
            "n=1",
            "start=2",
            "heads=1",
            "head_dim=64",
            "index_heads=1",
            "index_dim=64",
            "index_topk=1",
            "rope_dim=0",
            "ratio=1",
            "offset=0",
            "weight_scale=1",
            "candidate=none",
            "strict_topk=1",
        ]) + "\n")
    print("scores", scores.tolist(), "keep", 1)


if __name__ == "__main__":
    main()
