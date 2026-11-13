"""Bounded CPU compression/IO profile after complete packing; no neural work.

Only a declared small prefix is profiled. This does not cache an epoch or change
the data stream, model random draws, training exposure, or scientific recipe.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
import zlib
from contextlib import closing
from pathlib import Path

from casmi.forward.v4_data import training_components
from casmi.receipt import file_digest


def profile_payload(payload: memoryview, *, level: int = 1) -> tuple[dict, bytes]:
    started = time.monotonic()
    compressed = zlib.compress(payload, level)
    compress_seconds = time.monotonic() - started
    started = time.monotonic()
    restored = zlib.decompress(compressed)
    decompress_seconds = time.monotonic() - started
    raw_sha, restored_sha = hashlib.sha256(payload).hexdigest(), hashlib.sha256(restored).hexdigest()
    if raw_sha != restored_sha:
        raise ValueError("compression changed a collation byte")
    return {"raw_bytes": payload.nbytes, "compressed_bytes": len(compressed),
            "raw_sha256": raw_sha, "compressed_sha256": hashlib.sha256(compressed).hexdigest(),
            "compress_seconds": compress_seconds, "decompress_seconds": decompress_seconds}, compressed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--retain-compressed", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.batches <= 32 or args.epoch < 0:
        raise ValueError("profile1..32 physical batches and a nonnegative epoch")
    components = training_components(args.manifest)
    started = time.monotonic()
    records = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with closing(components["batches"](args.epoch, 0)) as stream:
        for index in range(args.batches):
            batch = next(stream)
            record, compressed = profile_payload(memoryview(batch["buf"].numpy()), level=1)
            record.update(physical_batch=index, owner_ids=batch["owner_ids"],
                          grid_edges=batch["grid_edges"], grid_bins=batch["grid_bins"],
                          collation_seconds=batch["collate_seconds"],
                          prefetch_wait_seconds=batch.get("prefetch_wait_seconds"))
            if args.retain_compressed:
                path = args.out.with_name(f"{args.out.stem}_epoch{args.epoch}_batch{index:05d}.zlib")
                path.write_bytes(compressed)
                record["retained_path"] = str(path)
            del compressed
            records.append(record)
    report = {"scope": "First declared physical-batch prefix compression profile, not a full-epoch size guarantee.",
              "manifest": file_digest(args.manifest), "source": file_digest(Path(__file__)),
              "epoch": args.epoch, "codec": "zlib", "level": 1, "zlib_version": zlib.ZLIB_RUNTIME_VERSION,
              "records": records, "elapsed_seconds": time.monotonic() - started,
              "main_process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "cache_scope": "CPU collation bytes only; no model/optimizer/EMA/RNG is cached."}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
