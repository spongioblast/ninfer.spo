"""Writes a DS41RTS1 expert placement from a DeepSeek-V4.1 NINFER_ROUTING_DUMP file.

The dump has one line per MoE layer call, "layer rows id id ..." (rows x top-k ids, row-major),
and "# segment <name>" lines written by capture_routes.py. A forward is a run of lines with rising
layer numbers. Forwards whose longest call has at most 8 rows are decode or verify steps; longer
ones are prefill chunks.

Score per (layer, expert) = decode_uses * 1000 + min(prefill_uses, 999), where decode_uses counts
the decode forwards that route to the expert and prefill_uses the prefill forwards. Prefill only
breaks ties between experts with the same decode count. The server keeps the highest scores over
all layers in VRAM, as many as its budget holds, and breaks equal scores by flat index.

Usage: python tools/ds41_placement/make_placement.py routes.txt out.ds41rts [--segments a,b]
"""
import argparse
import struct
import sys

LAYERS = 40
EXPERTS = 384
STAGE_ABOVE = 8


def forwards(path, wanted):
    """Yields (segment, [(layer, rows, ids), ...]) per forward, in file order."""
    segment = "start"
    forward = []
    last = None
    with open(path, encoding="ascii", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                if forward and (not wanted or segment in wanted):
                    yield segment, forward
                forward, last = [], None
                parts = line.split()
                if len(parts) >= 3 and parts[1] == "segment":
                    segment = parts[2]
                continue
            values = line.split()
            if len(values) < 3:
                continue
            layer, rows = int(values[0]), int(values[1])
            if layer >= LAYERS:
                continue
            if last is not None and layer <= last:
                if not wanted or segment in wanted:
                    yield segment, forward
                forward = []
            last = layer
            forward.append((layer, rows, {int(v) for v in values[2:]}))
    if forward and (not wanted or segment in wanted):
        yield segment, forward


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("routes", help="the NINFER_ROUTING_DUMP file")
    ap.add_argument("out", help="DS41RTS1 file to write, for NINFER_EXPERT_PLACEMENT")
    ap.add_argument("--segments", default="", help="comma-separated segment names to use (default: all)")
    args = ap.parse_args()
    wanted = set(filter(None, args.segments.split(",")))

    decode_uses = [[0] * EXPERTS for _ in range(LAYERS)]
    prefill_uses = [[0] * EXPERTS for _ in range(LAYERS)]
    decode_forwards = 0
    prefill_forwards = 0
    segments = set()
    for segment, forward in forwards(args.routes, wanted):
        segments.add(segment)
        if max(rows for _, rows, _ in forward) > STAGE_ABOVE:
            prefill_forwards += 1
            uses = prefill_uses
        else:
            decode_forwards += 1
            uses = decode_uses
        for layer, _rows, ids in forward:
            row = uses[layer]
            for expert in ids:
                if 0 <= expert < EXPERTS:
                    row[expert] += 1
    if decode_forwards == 0:
        sys.exit("no decode forwards in the dump; was NINFER_ROUTING_DUMP set on the server?")
    missing = wanted - segments
    if missing:
        print(f"warning: segments not in the dump: {', '.join(sorted(missing))}", file=sys.stderr)

    with open(args.out, "wb") as f:
        f.write(b"DS41RTS1")
        f.write(struct.pack("<IiiiiI", 1, LAYERS, EXPERTS, len(segments), decode_forwards, 0))
        for layer in range(LAYERS):
            scores = [decode_uses[layer][e] * 1000 + min(prefill_uses[layer][e], 999) for e in range(EXPERTS)]
            f.write(struct.pack(f"<{EXPERTS}q", *scores))
    seen_decode = sum(1 for row in decode_uses for n in row if n)
    seen_all = sum(1 for l in range(LAYERS) for e in range(EXPERTS) if decode_uses[l][e] or prefill_uses[l][e])
    print(f"{len(segments)} segments, {decode_forwards} decode forwards, {prefill_forwards} prefill forwards, "
          f"{seen_decode} experts seen in decode, {seen_all} seen at all, wrote {args.out}")


if __name__ == "__main__":
    main()
