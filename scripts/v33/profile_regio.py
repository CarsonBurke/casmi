"""ABBA CPU replay of the six Pass-2 move edits on fold-1 proxy seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from casmi.generate.edits import apply_edit
from casmi.usage import process
from casmi.v32.c3 import _MOVE_REGIO_EDITS, _regio_moves


def _samples(root: Path):
    shard = root / "data/tmp/v33_joint_bags_20261211/pretrain_25k_fold1_only/train/bags_shard_0000.pt"
    with shard.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "2fd4528a5e63691895f5f9a9a0f03da2942d3059ed5187892a24f68ab734d02d"
        ):
            raise ValueError("Unexpected shard")
    meta = torch.load(shard, map_location="cpu", weights_only=False)["bag_meta"]
    if len(meta) != 512:
        raise ValueError("Unexpected shard length")
    return {
        i: [
            s.strip()
            for s, generated in zip(meta[i]["smiles"], meta[i]["is_c3"], strict=True)
            if not generated
        ][:5]
        for i in range(16, len(meta), 32)
    }


def _products(seeds, arm):
    cache = {}
    return [
        [sorted(apply_edit(seed, edit)) for edit in _MOVE_REGIO_EDITS]
        if arm == "A"
        else [sorted(products) for products in _regio_moves(seed, cache)]
        for seed in seeds
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    samples = _samples(parser.parse_args().root)
    for arm in "AB":
        _products(["COc1ccc(C)cc1O"], arm)
    totals = {arm: {"cpu": 0.0, "wall": 0.0} for arm in "AB"}
    digest = hashlib.sha256()
    products = 0
    ratios = []
    for idx, seeds in samples.items():
        ref = None
        bag_cpu = {"A": 0.0, "B": 0.0}
        for arm in "ABBA":
            wall = time.perf_counter()
            cpu = time.process_time()
            result = _products(seeds, arm)
            elapsed = time.process_time() - cpu
            totals[arm]["wall"] += time.perf_counter() - wall
            totals[arm]["cpu"] += elapsed
            bag_cpu[arm] += elapsed
            if ref is None:
                ref = result
                digest.update(json.dumps([idx, seeds, ref]).encode())
                products += sum(len(group) for row in ref for group in row)
            elif result != ref:
                raise AssertionError(f"Different products for bag {idx}, arm {arm}")
        ratios.append(bag_cpu["A"] / bag_cpu["B"])
    print(
        json.dumps(
            {
                "samples": len(samples),
                "seeds": sum(map(len, samples.values())),
                "per_edit_products": products,
                "ordered_sha256": digest.hexdigest(),
                "seconds": totals,
                "speedup": totals["A"]["cpu"] / totals["B"]["cpu"],
                "median_speedup": statistics.median(ratios),
                "minimum_speedup": min(ratios),
                "resources": process(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
