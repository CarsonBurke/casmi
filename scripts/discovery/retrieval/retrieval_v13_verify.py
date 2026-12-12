"""Exercise the independently rendered v13 provider against signed acquisition coordinates."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import usage
from scripts.discovery import observed_issue_release, observed_runtime, observed_search
from scripts.discovery import retrieval_v13_issue as price
from scripts.discovery import retrieval_v13_provider as provider
from scripts.discovery.refit_model_data import digest, require

ROOT = price.drawings.ROOT
MODEL = Path("data/tmp/discovery_observed_duplex_20261212/release/inverse")
PIN = "f1cc2d87680b2bcf755afb0fa4afb0f611373bc5e1bfc234dc30a56942ab177a"


def run(gpu):
    with TemporaryDirectory(dir=ROOT) as td:
        tmp = Path(td)
        path = tmp / "discovery_provider.py"
        path.write_bytes(provider.render())
        mod = observed_runtime.module(path)
        mount = tmp / "models/casmi-discovery-inverse/pyTorch/duplex/1"
        mount.parent.mkdir(parents=True)
        mount.symlink_to(MODEL.resolve())
        model = mod.resolve(tmp)
        print("Provider", digest(path), flush=True)
        for role in ("history",) if gpu else ("history", "test"):
            search = observed_search.load(role, observed_issue_release.PINS[role][0])
            queries = pl.DataFrame({"molecule_id": search.ids}).with_row_index("qid")
            if gpu:
                ids, slots, _, idx, packed = price.drawings.load(price.PACK)
                require(np.array_equal(ids, search.ids), "changed owner axis")
                d = price.drawings
                panel = pl.read_parquet(
                    d.checked(d.history.ROOT / "ledger.parquet", d.history.SHA), columns=["qid", "uid"]
                )
                queries = panel.select("qid", pl.Series("molecule_id", [d.opaque(u) for u in panel["uid"]]))
            query_path = tmp / "queries.parquet"
            queries.reverse().write_parquet(query_path)
            mapping, sparse = mod.inputs(search.raw, query_path)
            require(
                all(np.array_equal(a, b) for a, b in zip(sparse, search.sparse, strict=True)),
                "different raw projection",
            )
            print(role, len(search.ids), len(sparse[1]), flush=True)
            if gpu:
                names, owner, drawing = mod.key_index(slots, mapping)
                require(np.array_equal(owner, slots["owner"]) and np.array_equal(drawing, idx), "owner drift")
                expected = price.load(PIN)
                z = mod.prices(model, sparse, packed, owner, drawing)
                np.testing.assert_allclose(z, expected, atol=2e-5, rtol=1e-6)
                print("Maximum difference", float(np.max(np.abs(z - expected))), flush=True)
        if not gpu:
            final = ROOT / "discovery_provider.py"
            require(not final.exists(), "existing provider")
            path.rename(final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    with usage.Scope() as scope:
        run(parser.parse_args().gpu)
    print(usage.process(), scope.report(), torch.cuda.max_memory_reserved() / 2**30)
