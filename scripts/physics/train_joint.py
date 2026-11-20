"""Train one independent listwise Judge across bound synthetic and measured stages.

The config gives vocab, training stages (roster, fragment bank, Candidates store,
epochs), one eval stage, and explicit candidate/edge/list batch budgets. Candidate
store IDs are stringified drawing_id values. Physics and other Judge channels
return hidden features and share a final listwise score.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.e2s.fragment_channel import FragmentChannel
from casmi.e2s.kpack import ranges
from casmi.receipt import file_digest
from scripts.physics.joint_judge import IndependentFragmentJudge


def pack_lists(groups, edges, pair_budget, edge_budget, list_budget):
    """Greedy bounded batching without splitting a complete candidate list."""
    pack, n_pairs, n_edges = [], 0, 0
    for group in groups:
        m, e = len(group), int(edges[group].sum())
        if m > pair_budget or e > edge_budget:
            raise ValueError(f"One list requires {m} pairs and {e} edges, above the priced batch budget")
        if pack and (len(pack) == list_budget or n_pairs + m > pair_budget or n_edges + e > edge_budget):
            yield pack
            pack, n_pairs, n_edges = [], 0, 0
        pack.append(group)
        n_pairs += m
        n_edges += e
    if pack:
        yield pack


def pair_cost(channel):
    bank = channel.bank
    costs = np.r_[np.diff(bank.edge_off), 0]
    cumulative = np.r_[0, np.cumsum(costs[bank.pair_view])]
    out = np.diff(cumulative[bank.pair_off])
    return out if channel.pair_row is None else out[channel.pair_row]


def pair_table(frame, path, device):
    # The independent Judge uses sequence identities, so no writer likelihood read is required.
    from casmi.aligned.head import PairTable
    from casmi.aligned.score import Candidates

    candidates = Candidates(path)
    position = candidates.rows(frame["drawing_id"].cast(pl.String))
    spelling = candidates.sp[position]
    if (spelling < 0).any() or not candidates.canonical[position].all():
        raise ValueError("A list candidate has no frozen spelling in the declared vocabulary")
    extent, lengths = ranges(candidates.off, spelling)
    start = np.cumsum(lengths) - lengths
    target = candidates.tok[extent[~np.isin(np.arange(len(extent)), start)]].astype(np.int64)
    off = np.r_[0, np.cumsum(lengths - 1)]
    token = torch.from_numpy(target).to(device)
    terms = torch.zeros(1, 2, device=device).expand(len(token), 2)
    return PairTable(token, terms, torch.from_numpy(off).to(device)), candidates.vocab


def frame_of(stage):
    return pl.read_parquet(stage["roster"], columns=["qid", "drawing_id", "is_true"]).sort("qid", "drawing_id")


def lists_of(p):
    qid = p["qid"].to_numpy()
    return np.split(np.arange(len(p)), np.flatnonzero(qid[1:] != qid[:-1]) + 1) if len(p) else []


def validate_training(stages):
    """Refuse to label an isomer-only or a score-leaking training run as the shared judge."""
    kinds = []
    for stage in stages:
        root = Path(stage["bank"])
        bank = json.loads((root / "build.json").read_text())
        roster = Path(stage["roster"])
        if bank["roster"] != file_digest(roster) or bank["profile_per_cell"]:
            raise ValueError("A training stage must bind the complete declared roster")
        kind = bank["spectra_source"]["kind"]
        if kind == "corpus":
            binding = json.loads(roster.with_name("usage.json").read_text())
            if binding["outputs"]["roster"] != bank["roster"]:
                raise ValueError("The measured stage needs a sealed hard-negative roster")
            sources = pl.read_parquet(roster, columns=["source", "producer"])
            if not sources.filter(pl.col("source") == "own_write", pl.col("producer") == binding["primary"]).height:
                raise ValueError("The measured stage lacks c2 writes on their own spectra")
            if not sources.filter(pl.col("source") == "formula_isomer").height:
                raise ValueError("The measured stage lacks same-formula isomers")
            if not sources.filter(pl.col("source").is_in(["search_pool", "judge_search"])).height:
                raise ValueError("The measured stage lacks search-pool or judge-mined hard negatives")
        kinds.append(kind)
    if not kinds or kinds[0] != "synth2" or kinds[-1] != "corpus" or kinds != sorted(kinds, reverse=True):
        raise ValueError("Train first on the registered simulation source, then measured hard-negative stages")


def run(config, out):
    from casmi.aligned.head import list_loss

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    budgets = [config[name] for name in ("pair_budget", "edge_budget", "list_budget")]
    if min(budgets) < 1:
        raise ValueError("All batch budgets must be positive")
    stages = [*config["train"], config["eval"]]
    if not config["train"]:
        raise ValueError("At least one declared training stage is required")
    validate_training(config["train"])
    first = stages[0]
    channel = FragmentChannel.of(Path(first["bank"]), frame_of(first))
    model = IndependentFragmentJudge(config["vocab"], channel).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.get("lr", .001), fused=True)
    rng = np.random.default_rng(0)
    usage_stages = []
    token_order = None
    for k, stage in enumerate(stages):
        model.train(k < len(stages) - 1)
        frame = frame_of(stage)
        name = str(k)
        channel.bind_source(name, Path(stage["bank"]), frame)
        channel.use_source(name)
        table, vocab = pair_table(frame, Path(stage["candidates"]), device)
        if config["vocab"] != len(vocab) or (token_order is not None and vocab != token_order):
            raise ValueError("The Judge and training stages must share the exact vocabulary order")
        token_order = vocab
        truth = frame["is_true"].to_numpy()
        groups = lists_of(frame)
        if model.training:
            if not groups or any(len(g) < 2 or truth[g].sum() != 1 for g in groups):
                raise ValueError("Each training bag needs one bound truth and at least one rival")
        costs = pair_cost(channel)
        torch.cuda.synchronize()
        start = time.monotonic()

        def batch(part):
            rows = np.concatenate(part)
            ids = torch.from_numpy(rows)
            group = torch.from_numpy(np.repeat(np.arange(len(part)), [len(x) for x in part])).to(device)
            z = model(*table.gather(ids.to(device)), pairs=len(rows), group=group, ids=ids)
            return rows, group, z

        if model.training:
            epochs = stage["epochs"]
            if epochs < 1:
                raise ValueError("Training stage epochs must be positive")
            for _ in range(epochs):
                for p in pack_lists((groups[i] for i in rng.permutation(len(groups))), costs, *budgets):
                    rows, group, z = batch(p)
                    loss = list_loss(z, group, torch.from_numpy(truth[rows]).to(device), len(p))
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
        else:
            scores = np.full(len(frame), np.nan, np.float32)
            with torch.no_grad():
                for p in pack_lists(groups, costs, *budgets):
                    rows, _, z = batch(p)
                    scores[rows] = z.float().cpu().numpy()
            arms = out / "arms"
            arms.mkdir(exist_ok=True)
            frame.select("qid", "drawing_id").with_columns(score=pl.Series(scores).fill_nan(None)).write_parquet(
                arms / "independent_fragment.parquet")
        torch.cuda.synchronize()
        usage_stages.append({"stage": k, "pairs": len(frame), "lists": len(groups), "edges_upper_bound": int(costs.sum()),
                             "seconds": time.monotonic() - start,
                             "bank": file_digest(Path(stage["bank"]) / "build.json"),
                             "roster": file_digest(Path(stage["roster"]))})
        del table
    torch.save(model.state_dict(), out / "judge.pt")
    return {"stages": usage_stages, "device_gib": torch.cuda.max_memory_allocated() / 2**30}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Use an empty output directory")
    config = json.loads(args.config.read_text())
    with usage.Scope() as scope:
        result = run(config, args.out)
    result.update(config=file_digest(args.config), scope=scope.report(), main=usage.process())
    (args.out / "usage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
