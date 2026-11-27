"""Assemble independently budgeted C3 slices into the original v2 draw order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi import receipt
from casmi.forward.refit import signed
from scripts.editsearch.c3_preference import atomic_output

DRAW_FIELDS = ("ids", "score_cond", "score_prior", "done")


def assemble(panel: str, parts: list[Path], out: Path) -> dict:
    archives, ids_by_part = [], []
    fixed = None
    qids = None
    inputs = []
    stem = f"{panel}_w0p00"
    meta_name, seeds_name = f"{panel}_meta.parquet", f"{panel}_seeds.parquet"
    for folder in parts:
        meta_path = folder / f"{panel}_summary.json"
        header = json.loads(meta_path.read_text())
        path = signed(folder / f"{stem}.npz", header["draw_archive"])
        signature = {
            **{name: header[name] for name in ("checkpoint", "preset", "step", "q_batch", "teacher", "seed_bank", "analog_store")},
            "meta": receipt.file_digest(folder / meta_name), "seeds": receipt.file_digest(folder / seeds_name),
        }
        if fixed is None:
            fixed = signature
        if fixed != signature or header["preset"] != "v2" or header["draws_per_slice"] != 64:
            raise ValueError("portfolio parts require one exact v2 writer and one physical query/seed roster")
        with np.load(path, allow_pickle=False) as data:
            draft = data["qids"]
            if qids is None:
                qids = draft
            if not np.array_equal(qids, draft) or len(qids) != header["queries"] or len(np.unique(qids)) != len(qids):
                raise ValueError("portfolio part query rows do not align")
            shard = data["slice_id"]
            first, stop = header["slice_range"]
            if not np.array_equal(shard, np.repeat(np.arange(first, stop), 64)):
                raise ValueError("portfolio part does not match its declared original slice indexes")
            block = {name: data[name] for name in DRAW_FIELDS}
            if any(rows.shape[:2] != (len(qids), len(shard)) for rows in block.values()):
                raise ValueError("portfolio slice score and token arrays disagree")
            archives.append(block)
            ids_by_part.append(shard)
        inputs.extend((meta_path, path, folder / meta_name, folder / seeds_name))
    slices = np.concatenate(ids_by_part)
    order = np.argsort(slices, kind="stable")
    if not np.array_equal(slices[order], np.repeat(np.arange(8), 64)):
        raise ValueError("portfolio parts do not cover each original slice exactly once")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{stem}.npz"
    atomic_output(path, lambda f: np.savez(f, qids=qids, slice_id=slices[order], **{
        name: np.concatenate([a[name] for a in archives], axis=1)[:, order] for name in DRAW_FIELDS
    }))
    for name in (meta_name, seeds_name):
        atomic_output(out / name, lambda f: f.write((parts[0] / name).read_bytes()))
    return receipt.receipt({"parts": inputs, "archive": path}, fixed | {"queries": len(qids), "draws": len(slices)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("np500", "clean_z"), required=True)
    parser.add_argument("--part", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = assemble(args.panel, args.part, args.out)
    receipt.write(args.out / f"{args.panel}_assembly.json", result)
    print(json.dumps(result["config"]), flush=True)


if __name__ == "__main__":
    main()
