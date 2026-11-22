"""Run-to-run determinism of the A0 catalogue embedder: re-embed a random subset of an embedded directory's catalogue
tower chunks with their original spans (same molecules, same batch-mates, same packing), then compare each row
with the first run's (CPU). A molecule's numerics may depend on its place in a tower batch, so a subset re-packed
into new chunks would not answer the question; whole chunks do.

    rerun_chunks.py embed DIR OUT_DIR --ckpt CKPT [--chunks 600] [--seed 0] [--workers 4] [--device cuda]
    rerun_chunks.py compare DIR OUT_DIR [--differing ROWS.npy]                              (CPU)

`embed` writes OUT_DIR/items.npy (the chunk items), positions.npy (their catalogue.npy rows) and catalogue.npy (the
re-run's embeddings, in that order). `compare` reports rows bitwise equal to DIR/catalogue.npy, split by whether
`--differing` (positions where two earlier runs disagreed) lists them.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from casmi.inverse.embed import EXPORT, Chunks, Dense, Embedder, Export, catalogue_chunks
from casmi.inverse.score import load_inverse
from casmi.roster import Roster


class Picked(Chunks):
    """Some items of a chunk plan, in the given order, each with its original span."""

    def __init__(self, base: Chunks, items: np.ndarray):
        super().__init__(base.plan, base.records)
        self.base, self.items, self.n_items = base, items, len(items)

    def span(self, j: int) -> tuple[int, int]:
        return self.base.span(int(self.items[j]))


def embed(d: Path, out: Path, ckpt: Path, chunks: int, seed: int, workers: int, device: torch.device) -> None:
    prep = json.loads((d / "prepare.json").read_text())
    roster = Roster.open(prep["roster"])
    export = Export(EXPORT, roster.store.meta["database"]["sha256"])
    if export.sha256 != prep["export_sha256"]:
        raise ValueError("the catalogue's chunk plan was made from another export")
    base = catalogue_chunks(Dense(roster.store), export, np.load(d / "ranges.npy"), np.load(d / "chunks.npy"))
    items = np.sort(np.random.default_rng(seed).choice(base.n_items, chunks, replace=False))
    picked = Picked(base, items)
    spans = [picked.span(j) for j in range(len(items))]
    positions = np.concatenate([np.arange(a, b) for a, b in spans])
    model, _ = load_inverse(ckpt, device)
    embedder = Embedder(model, device)
    emb = np.empty((len(positions), embedder.d), np.float16)
    start = np.concatenate([[0], np.cumsum([b - a for a, b in spans])])
    t = time.perf_counter()
    for j, _, pending in embedder.items(picked, workers):
        emb[start[j] : start[j + 1]] = pending.numpy()
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "items.npy", items)
    np.save(out / "positions.npy", positions)
    np.save(out / "catalogue.npy", emb)
    print(json.dumps({"chunks": len(items), "molecules": len(positions), "seconds": time.perf_counter() - t,
                      "tower": embedder.timings()}, indent=1))


def compare(d: Path, out: Path, differing: Path | None) -> None:
    positions = np.load(out / "positions.npy")
    again = np.load(out / "catalogue.npy")
    first = np.asarray(np.load(d / "catalogue.npy", mmap_mode="r")[positions])
    equal = (again == first).all(1)
    res = {"molecules": len(positions), "bitwise_equal": int(equal.sum())}
    if differing is not None:
        listed = np.isin(positions, np.load(differing))
        res |= {"listed": int(listed.sum()), "listed_equal": int(equal[listed].sum()),
                "unlisted": int((~listed).sum()), "unlisted_equal": int(equal[~listed].sum())}
    if not equal.all():
        x, y = again[~equal].astype(np.float32), first[~equal].astype(np.float32)
        res["min_cosine"] = float(((x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1)).min())
    (out / "compare.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("dir", type=Path)
    e.add_argument("out", type=Path)
    e.add_argument("--ckpt", type=Path, required=True)
    e.add_argument("--chunks", type=int, default=600)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--device", default="cuda")
    c = sub.add_parser("compare")
    c.add_argument("dir", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--differing", type=Path)
    args = ap.parse_args()
    if args.cmd == "embed":
        embed(args.dir, args.out, args.ckpt, args.chunks, args.seed, args.workers, torch.device(args.device))
    else:
        compare(args.dir, args.out, args.differing)


if __name__ == "__main__":
    main()
