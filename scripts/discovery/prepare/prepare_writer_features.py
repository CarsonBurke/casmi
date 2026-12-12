"""Warm persistent drawing keys and fingerprints ahead of the masked union, on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import MetricKeys, morgan_cache, pack_morgan
from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import Scope

ROOT = Path("data/tmp/discovery_20261211/raw-v5-offers")
RECEIPT = "bc7e722b36bea61ad8dd2b40dcf9bfd04816b0324f89cfc1764ecb4f08fb0998"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm", action="store_true", help="Compute previously unseen structures once")
    args = parser.parse_args()
    destination = ROOT.parent / "raw-v5-features.npy"
    require(not destination.exists(), "already projected")
    report = json.loads(checked(ROOT / "receipt.json", RECEIPT).read_bytes())
    offers = pl.read_parquet(checked(ROOT / "offers.parquet", report["outputs"]["offers.parquet"]["sha256"]))
    stats = {}
    with Scope() as scope:
        keys = MetricKeys().keys(
            offers["smiles"].to_list(), workers=grant(), chunk=16, counts=stats, require_cached=not args.warm
        )
        mismatch = keys != offers["metric_key"].to_numpy().astype("S14")
        print(stats, "canonical disagreements", int(mismatch.sum()), flush=True)
        require(not mismatch.any(), "published key changed after canonicalization")
        cache = morgan_cache()
        if args.warm:
            cache.rows(offers["smiles"], workers=grant(), chunk=512)
        found = offers.select("smiles").join(
            cache.found(offers["smiles"]), on="smiles", how="left", validate="m:1", maintain_order="left"
        )
        require(found["row"].null_count() == 0, "missing fingerprint")
        index, _, offsets = cache.arrays()
        bits = pack_morgan(index, offsets, found["row"].to_numpy())
        require(bits.any(axis=1).all(), "empty fingerprint")
        dtype = np.dtype([("molecule_id", "S20"), ("rank", "u1"), ("key", "S14"), ("fp", "u1", (256,))])
        payload = np.empty(len(offers), dtype=dtype)
        payload["molecule_id"] = offers["molecule_id"].to_numpy().astype("S20")
        payload["rank"] = offers["rank"].to_numpy()
        payload["key"] = keys
        payload["fp"] = bits.view(np.uint8)
        with destination.open("xb") as f:
            np.save(f, payload, allow_pickle=False)
        print(file_digest(destination), scope.report(), flush=True)


if __name__ == "__main__":
    main()
