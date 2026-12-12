"""Resolve drawing-related family threshold alerts on fixed eligible development only."""

from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery import panel_inner_folds, prospective_custody, prospective_judge
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery.prospective_frame import require, sha

PATH = Path("data/tmp/discovery_observed_anatomy_20261212/fit/prospective.parquet")
DIGEST = "49fe9c63521fad683a08cba463a2abdd23c2934a5abcf048bd8278416ea23ae0"


def tan(a, b):
    return np.bitwise_count(a & b).sum(axis=1) / np.bitwise_count(a | b).sum(axis=1)


def audit():
    require(sha(PATH) == DIGEST, "wrong source")
    suspected = pl.read_parquet(PATH, columns=["owner", "sid", "fit_chem", "fit_tan"]).filter(
        pl.col("fit_tan") >= 0.65
    )
    owners, _ = prospective_judge.private(prospective_judge.PIN)
    current = owners[suspected["owner"].to_numpy()]
    fit = panel_inner_folds.Allocation()
    nearest = fit.owners[fit.fold != 0][suspected["fit_chem"].to_numpy()]
    table = prospective_custody.STRUCTURES
    require(sha(table) == prospective_custody.PINS[table], "wrong structure table")
    rows = pl.read_parquet(table, columns=["mol_id", "smiles", "key"]).sort("mol_id")
    truth = rows[current["mol_id"].to_numpy()]
    target = rows[nearest]
    sid = suspected["sid"].to_numpy()
    metric, _, _ = catalogue._keys(sid)
    require(np.array_equal(metric, truth["key"].to_numpy().astype("S14")), "wrong representative")
    raw = prospective_custody.cohort._bits(truth["smiles"])
    reference = prospective_custody.cohort._bits(target["smiles"])
    physical = np.load(catalogue.ISO / "fp.npy", mmap_mode="r")[sid]
    graph = graph_cache().found(truth["smiles"])
    literal = truth.join(graph, on="smiles", how="left", maintain_order="left")["row"].to_numpy()
    store = DigestStore()
    store.check()
    require(np.array_equal(store.skeleton[sid], store.skeleton[literal]), "incorrect skeleton")
    print(
        pl.DataFrame(
            dict(
                owner=suspected["owner"],
                source=current["source"],
                reported=suspected["fit_tan"],
                raw_fit=tan(raw, reference),
                physical_fit=tan(physical, reference),
                raw_physical=tan(raw, physical),
                changed=(raw != physical).any(axis=1),
            )
        )
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        audit()
    print(usage.process(), scope.report())
