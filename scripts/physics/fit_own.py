"""Train the placement explanation arms against actual native-spectrum writes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.e2s.explain import CONTACT_WIDTH, PEAK_WIDTH, PeakExplanationHead
from casmi.e2s.kpack import ranges
from casmi.receipt import file_digest
from scripts.physics.assignment import batched_inputs
from scripts.physics.score_roster import ARMS


def known_bags(roster, requests):
    """Return only complete lists, including bags of an independent writer."""
    requests = requests.with_row_index("instance")
    physical = (roster.select("qid", "drawing_id", "row", "is_true", "producer", "fragment_status",
                              spectrum_row="spectrum_rows").explode("spectrum_row", empty_as_null=True)
                .join(requests, on=["row", "spectrum_row"], how="left", validate="m:1"))
    state = physical.group_by("qid").agg(
        complete=(pl.col("instance").is_not_null() & (pl.col("fragment_status") == 0)).all(),
        written=pl.col("producer").is_not_null().any(),
    )
    return physical.join(state.filter("complete", "written").select("qid"), on="qid", how="semi")


def list_loss(score, group, truth, groups):
    """Equal weight per measured training bag."""
    maximum = score.new_full((groups,), -torch.inf).scatter_reduce(0, group, score.detach(), "amax")
    total = score.new_zeros(groups).index_add_(0, group, (score - maximum[group]).exp())
    positive = score.new_zeros(groups).index_add_(0, group, score * truth)
    return (maximum + total.log() - positive).mean()


def plan_batch(part, offsets, device):
    qid = part["qid"].to_numpy()
    drawing = part["drawing_id"].to_numpy()
    start = np.r_[True, (qid[1:] != qid[:-1]) | (drawing[1:] != drawing[:-1])]
    candidate = np.cumsum(start) - 1
    group = np.searchsorted(np.unique(qid), qid[start])
    is_true = part["is_true"].to_numpy()[start]
    n_candidates = int(start.sum())
    if not np.all(np.bincount(group, weights=is_true) == 1):
        raise ValueError("Each placement training list must have one truth")
    unique, inverse = np.unique(part["instance"].to_numpy(), return_inverse=True)
    counts = np.bincount(candidate, minlength=n_candidates)
    return (
        batched_inputs(offsets, unique, device),
        *(torch.from_numpy(a).to(device) for a in (inverse, candidate, counts, group, is_true)),
        n_candidates, int(group[-1]) + 1,
    )


def train(pack, roster_path, initial, out, epochs, batch_size):
    """Reuse one resident gathered layout across both aligned and shuffled arms."""
    prep = json.loads((pack / "prepare.json").read_text())
    bind = json.loads(roster_path.with_name("usage.json").read_text())
    if prep["roster"] != file_digest(roster_path) or prep["requests"] != file_digest(pack / "requests.parquet"):
        raise ValueError("The prepared own-negative features belong to different training rows")
    if bind["outputs"]["roster"] != prep["roster"]:
        raise ValueError("The prepared roster is outside the frozen own-proposal binding")
    roster = pl.read_parquet(roster_path)
    requests = pl.read_parquet(pack / "requests.parquet")
    physical = known_bags(roster, requests).sort("qid", "drawing_id", "instance")
    bags = physical["qid"].unique().sort().to_numpy()
    producers = set(physical["producer"].drop_nulls())
    required = {bind["primary"], *bind["independent"]}
    if missing := required - producers:
        raise ValueError(f"No complete native-written negatives survived for {sorted(missing)}")
    src = lambda name: np.load(pack / f"{name}.npy", mmap_mode="r")
    scan_off, scan_index = src("scan_off"), src("scan_index")
    inst_off = np.r_[0, np.cumsum(np.diff(scan_off)[scan_index])]
    offsets = scan_off, inst_off, scan_index
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    relation = torch.empty((inst_off[-1], CONTACT_WIDTH), dtype=torch.float16, device=device)
    for number, (start, end, n_peaks) in enumerate(prep["shards"]):
        a, b = inst_off[start], inst_off[end]
        rel = np.load(pack / f"contact-{number:05d}.npy")
        if b - a != n_peaks or rel.shape != (n_peaks, CONTACT_WIDTH):
            raise ValueError("Own-negative relation shard and view layout disagree")
        relation[a:b].copy_(torch.from_numpy(rel))
    query = torch.from_numpy(np.load(pack / "query.npy")).to(device)
    rng = np.random.default_rng(0)
    bag_order = rng.permutation(len(bags))
    bag_off = np.searchsorted(physical["qid"].to_numpy(), bags)
    bag_off = np.r_[bag_off, physical.height]
    batches = []
    for a in range(0, len(bags), batch_size):
        ids, _ = ranges(bag_off, np.sort(bag_order[a:a + batch_size]))
        batches.append(plan_batch(physical[ids], offsets, device))
    order = [rng.permutation(len(batches)) for _ in range(epochs)]
    times = {}
    for i, name in enumerate(ARMS):
        head = PeakExplanationHead()
        head.load_state_dict(torch.load(initial / f"{name}.pt", map_location="cpu", weights_only=True))
        head.to(device).train()
        optim = torch.optim.AdamW(head.parameters(), lr=.001, fused=True)
        torch.cuda.synchronize()
        start = time.monotonic()
        for epoch in order:
            for b in epoch:
                inputs, inverse, candidate, counts, group, truth, n_candidates, n_bags = batches[b]
                link, peak, owner, n_views = inputs
                q = query[peak].float()
                view = head(q[:, :PEAK_WIDTH], relation[link[i]].float(), q[:, PEAK_WIDTH], owner, n_views)
                scores = view.new_zeros(n_candidates).index_add_(0, candidate, view[inverse]) / counts
                loss = list_loss(scores, group, truth, n_bags)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
        torch.cuda.synchronize()
        times[f"{name}_train_s"] = time.monotonic() - start
        torch.save(head.state_dict(), out / f"{name}.pt")
    supports = physical.select("qid", "drawing_id", "producer", "is_true").unique()
    return {
        "training": "own-spectrum writes",
        "primary_producer": bind["primary"], "independent_producers": bind["independent"],
        "train_bags": len(bags), "requested_bags": roster["qid"].n_unique(),
        "train_candidates_by_producer": supports.group_by("producer", "is_true").len().to_dicts(),
        "epochs": epochs, "batch_bags": batch_size, **times,
        "peak_device_gib": torch.cuda.max_memory_allocated() / 2**30,
        "pack_binding": file_digest(pack / "prepare.json"), "roster_binding": file_digest(roster_path.with_name("usage.json")),
        "initial": {name: file_digest(initial / f"{name}.pt") for name in ARMS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "roster", "initial", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True, help="Training bags per batch")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        parser.error("epochs and batch must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Use an empty output directory")
    with usage.Scope() as scope:
        report = train(args.pack, args.roster, args.initial, args.out, args.epochs, args.batch)
    report.update(scope=scope.report(), main=usage.process())
    (args.out / "usage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
