"""Exposure census for 38057 on the previously used Direct menus. Never imported by inference."""

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery import arbitrate_sensitivity as contacts
from scripts.discovery import (
    fit_projection,
    ion_transfer_ancestry,
    lineage,
    lineage_core,
    panel_spectra,
    panel_targets,
)
from scripts.discovery import panel_capacity_cohort as cohort
from scripts.discovery import refit_model_data as data
from scripts.v33.masked_policy import population


def audit():
    panel = population(cohort.DATA).sort("uid")
    ids = panel["uid"]
    owners, raw, md, index, family = ion_transfer_ancestry.query_data(panel)
    keep = ~contacts.exclusion(ids, family)
    require(keep.sum() == 839, "changed family exclusions")
    labels = panel_targets.load()
    pairs = fit_projection.fit_rows()
    fit = np.unique(pairs[:, 1])
    ix = labels.indices(fit)
    require(
        np.array_equal(ix, np.flatnonzero(labels.fold != 0))
        and data.sha(labels.keys[ix]) == fit_projection._binding()["keys"],
        "wrong fit owners",
    )
    qid = owners["mol_id"].to_numpy()
    physical = np.isin(qid, fit)
    shared = np.bincount(index, weights=np.isin(md["row"].to_numpy(), pairs[:, 0]), minlength=len(qid)) > 0
    alias = np.logical_or.reduce(
        [
            np.isin(panel[k].to_numpy().astype("S14"), labels.keys[ix])
            for k in ("truth_key", "truth_ik14", "key")
        ]
    )
    registered = np.r_[qid, fit].astype(np.int64)
    scaffold_table = (
        pl.scan_parquet(checked(cohort.DATA / lineage.SCAFFOLDS, lineage.SCAFFOLDS_SHA))
        .filter(pl.col("mol_id").is_in(pl.Series(registered).implode()))
        .select("mol_id", "key", "scaffold")
        .collect()
    )
    routed = pl.DataFrame({"mol_id": registered}).join(
        scaffold_table, on="mol_id", how="left", validate="m:1", maintain_order="left"
    )
    n = len(qid)
    require(
        routed["key"][:n].equals(panel["key"]) and not routed["scaffold"].null_count(), "missing scaffold"
    )
    sc = routed["scaffold"].to_numpy()
    seen = (sc[:n] != "") & np.isin(sc[:n], sc[n:])
    store = DigestStore()
    store.check()
    skeleton = store.skeleton[labels.rows[ix]]
    query_skeleton = store.skeleton[cohort._rows(graph_cache(), panel["smiles"])]
    require((skeleton > 0).all() and (query_skeleton > 0).all(), "missing graph skeleton")
    sk = np.isin(query_skeleton, skeleton)
    train = fit_projection.load()
    require(np.array_equal(train.spectra.owners, fit), "changed train order")
    train_bits = np.ascontiguousarray(train.bits[:, :256]).view(np.uint64)
    qb = cohort._bits(panel["smiles"])
    scores, _ = lineage_core.nearest(qb, train_bits, np.ones((1, len(fit)), bool))
    near = scores[0] >= 0.65
    acquired = (
        pl.scan_parquet(checked(panel_spectra.LIBRARY / "meta.parquet", panel_spectra.LIBRARY_META))
        .with_row_index("row")
        .filter(pl.col("row").is_in(pl.Series(pairs[:, 0]).implode()))
        .select("row", "mol_id", "mode", "precursor_mz", pl.lit(False).alias("selection"))
        .collect()
        .sort("row")
    )
    require(np.array_equal(acquired.select("row", "mol_id").to_numpy(), pairs), "bad physical input")
    copies = ion_transfer_ancestry.copies(ion_transfer_ancestry.Physical(raw), md, acquired)
    copy = np.bincount(index, weights=copies.any(0), minlength=n) > 0
    exposure = dict(
        copy=copy, owner=physical, scan=shared, alias=alias, scaffold=seen, skeleton=sk, neighbor=near
    )
    bad = np.logical_or.reduce(list(exposure.values()))
    clean = ~np.isin(family, family[bad])
    for name, use in (("all", np.ones(len(ids), bool)), ("filtered", keep)):
        print(
            name,
            {
                k: int((v & use).sum())
                for k, v in dict(exposure, clean_direct=~bad, clean_closed=clean).items()
            },
        )
    print("adducts", raw["adduct"].unique().to_list())


if __name__ == "__main__":
    with usage.Scope() as scope:
        audit()
    print(usage.process(), scope.report())
