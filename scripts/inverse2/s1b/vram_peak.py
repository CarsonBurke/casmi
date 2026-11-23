"""Attribute a VRAM peak from the allocator's history (vram_probe.py's PROBE_SNAPSHOT): replay the device trace's
alloc and free events to the moment of most allocated memory, then group the blocks live at that moment by their
innermost casmi frame (and the innermost frame of any kind), largest first.
A trace keeps at most its max_entries most recent events, so blocks allocated before the window are not seen; the
replay reports the bytes it saw against the allocator's segments, so a truncated window shows as a gap.
usage: vram_peak.py SNAPSHOT.pickle [TOP]"""
import pickle
import sys
from collections import defaultdict


def frame_key(frames, want="casmi"):
    for f in frames:
        if want in f["filename"]:
            name = f["filename"].split("/src/")[-1] if "/src/" in f["filename"] else f["filename"].split("/")[-1]
            return f"{name}:{f['line']} {f['name']}"
    return "?"


def main(path, top=25):
    snap = pickle.load(open(path, "rb"))
    trace = snap["device_traces"][0]
    live, cur, peak, peak_at = {}, 0, 0, -1
    for i, e in enumerate(trace):
        if e["action"] == "alloc":
            live[e["addr"]] = e
            cur += e["size"]
        elif e["action"] in ("free_completed",):
            b = live.pop(e["addr"], None)
            if b is not None:
                cur -= b["size"]
        if cur > peak:
            peak, peak_at = cur, i
    # the live set at the peak
    live, cur = {}, 0
    for e in trace[:peak_at + 1]:
        if e["action"] == "alloc":
            live[e["addr"]] = e
        elif e["action"] == "free_completed":
            live.pop(e["addr"], None)
    seg = sum(s["total_size"] for s in snap["segments"])
    ooms = [e for e in trace if e["action"] == "oom"]
    print(f"events {len(trace)}; peak seen {peak / 2**30:.2f} GiB at event {peak_at}; segments at dump "
          f"{seg / 2**30:.2f} GiB; oom events {len(ooms)}")
    for by in ("casmi", "torch", ""):
        g = defaultdict(lambda: [0, 0])
        for b in live.values():
            k = frame_key(b.get("frames", []), by) if by else frame_key(b.get("frames", []), "/")
            g[k][0] += b["size"]
            g[k][1] += 1
        print(f"\n-- live at peak by innermost {'casmi' if by == 'casmi' else by or 'any'} frame")
        for k, (s, n) in sorted(g.items(), key=lambda kv: -kv[1][0])[:top]:
            print(f"{s / 2**30:7.3f} GiB {n:6d}  {k}")
    # the casmi call path of the largest single blocks
    print("\n-- largest live blocks, casmi path (innermost first)")
    for b in sorted(live.values(), key=lambda b: -b["size"])[:12]:
        path = [f"{f['filename'].split('/src/')[-1]}:{f['line']}" for f in b.get("frames", []) if "casmi" in f["filename"]]
        print(f"{b['size'] / 2**20:8.1f} MiB  {' < '.join(path[:6])}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 25)
