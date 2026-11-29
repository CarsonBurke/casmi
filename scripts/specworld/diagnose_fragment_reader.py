"""Score a quarter reader on its whole roster bank, under right and donor spectra, for the roster/W1 gap.

The fit's validation bag is the truth and two challengers per source, so its loss cannot be read against W1.
Each candidate's score is a sum over its own acquisitions and never depends on its bag mates. Two audition
visits therefore cover every banked proposal (at most four catalogue, three Writer and three edit drawings), and
the whole bank can be reassembled per owner. The wrong lane scores the same drawings under a signed donor's
spectra. A reader that ranks the truth as well under the donor's spectra has learned the pool, not the spectrum.
Rows are written per (panel, owner, proposal) so the CPU 2x2 can join drawing features without the GPU.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.cuda_graph import GraphedForward, StaticBatch, compiled
from casmi.specworld.data import check_unsealed
from casmi.specworld.fragment_reader import FragmentReader
from casmi.specworld.training import training_device
from scripts.specworld.profile_fragment_reader import reader_config
from scripts.specworld.train_fragment_reader import (
    OWNERS,
    WIDTH,
    Feed,
    auditions,
    prefetch,
    prepare_binding,
    scores,
    shapes,
)

FORMAT = "casmi-specreader-frag-quarter-bank-diagnosis-v1"
VISITS = (0, 1)
PANEL = 1200


def panels(held, seed=2603):
    train = np.flatnonzero(~held)
    sample = np.sort(np.random.default_rng(seed).choice(train, PANEL, replace=False))
    return {"validation": np.flatnonzero(held), "training": sample}


def score_bank(feed, owners, assess, threads, workers, device):
    """Right and donor scores for every banked proposal of `owners`, one row per (owner, cell)."""
    veto = np.zeros_like(feed.veto)
    parts = []
    for visit in VISITS:
        proposals = auditions(feed.draws.offsets, feed.draws.flags, visit, owners, veto)
        descs = feed.tiles(owners, proposals, visit, validate=False)
        tiles = []
        for desc, (tier, n, bufs) in zip(descs, prefetch(feed, descs, threads, workers * 2), strict=True):
            right = torch.zeros((OWNERS, WIDTH), device=device)
            wrong = torch.zeros_like(right)
            for buf in bufs:
                a, b = assess[tier](buf)
                right.add_(a)
                wrong.add_(b)
            views = assess[tier].batch.views
            block = {k: views[k][:n].cpu().numpy() for k in ("valid", "wrong_valid", "source_flags")}
            tiles.append((desc[1], desc[2], right[:n].cpu().numpy(), wrong[:n].cpu().numpy(), block))
        for tile_owners, props, right, wrong, block in tiles:
            rows = np.concatenate((np.full((len(tile_owners), 1), -1), props), axis=1)
            keep = block["valid"]
            parts.append(pl.DataFrame({
                "owner": np.broadcast_to(tile_owners[:, None], keep.shape)[keep],
                "proposal": rows[keep],
                "source_flags": block["source_flags"][keep].astype(np.uint8),
                "right": right[keep],
                "wrong": np.where(block["wrong_valid"], wrong, np.nan)[keep],
                "visit": np.full(int(keep.sum()), visit, np.int8),
            }))
    table = pl.concat(parts).sort("owner", "proposal", "visit")
    # Revisited drawings must score identically: the bag never enters a candidate's score.
    spread = table.group_by("owner", "proposal").agg((pl.col("right").max() - pl.col("right").min()).alias("d"))
    return table.unique(["owner", "proposal"], keep="first", maintain_order=True).drop("visit"), float(spread["d"].max())


def main() -> None:
    from scripts.specworld.prepare_fragment_reader_acquisitions import open_acquisitions
    from scripts.specworld.prepare_fragment_reader_drawings import open_drawings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drawings", type=Path, required=True)
    parser.add_argument("--acquisitions", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True, help="the plateau fit directory holding best.pt")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("reader diagnosis GPU work requires mlq and gpuscope")
    args.out.mkdir(parents=True, exist_ok=False)
    draws, acqs = open_drawings(args.drawings), open_acquisitions(args.acquisitions)
    keys, held, _ = prepare_binding(args.drawings, args.acquisitions, args.out, draws, acqs)
    fit_manifest = json.loads(check_unsealed(args.fit / "manifest.json").read_text())
    ours = json.loads((args.out / "manifest.json").read_text())
    if any(fit_manifest[k] != ours[k] for k in ("held_components", "drawings", "acquisitions", "roles")):
        raise ValueError("the diagnosis inputs differ from the plateau fit")
    checkpoint = args.fit / "best.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["fit_manifest"] != receipt.file_digest(args.fit / "manifest.json"):
        raise ValueError("checkpoint does not belong to this fit")

    specs = shapes()
    feed = Feed(draws, acqs, keys, held, specs)
    device = training_device()
    model = FragmentReader(reader_config()).to(device)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    pool = torch.cuda.graph_pool_handle()
    assess = []
    for s in specs:
        fn = compiled(lambda x, s=s: scores(model, s, x), variants=4, fullgraph=True)
        assess.append(GraphedForward(model, fn, StaticBatch(s, device), torch.bfloat16, pool=lambda: pool))
    workers = max(1, min(4, grant() - 1))
    report = {"format": FORMAT, "checkpoint": receipt.file_digest(checkpoint), "epoch": saved.get("epoch"),
              "panels": {}}
    with ThreadPoolExecutor(workers) as threads, usage.Scope() as scope, torch.no_grad():
        for name, owners in panels(held).items():
            table, spread = score_bank(feed, owners, assess, threads, workers, device)
            if set(table["owner"].unique().to_list()) != set(owners.tolist()):
                raise RuntimeError(f"{name} panel lost owners")
            path = args.out / f"{name}.parquet"
            table.write_parquet(path)
            report["panels"][name] = {"owners": len(owners), "rows": len(table), "revisit_spread": spread,
                                      "file": receipt.file_digest(path)}
            print(json.dumps({name: report["panels"][name]}), flush=True)
    report["usage"] = scope.report()
    receipt.write(args.out / "result.json", report)


if __name__ == "__main__":
    main()
