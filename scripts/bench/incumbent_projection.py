"""Project paired served writer scalars onto their exact catalogue drawings."""

from __future__ import annotations

import json

import numpy as np
import polars as pl

KEYS = ("qid", "ik14")


def catalogue_rows(roster, scored, store):
    windows = {qid: (lo, hi) for qid, lo, hi in roster.select("qid", "isomer_start", "isomer_stop").iter_rows()}
    matches = []
    for (qid,), group in scored.group_by("qid", maintain_order=True):
        lo, hi = windows[qid]
        candidates = store.ik14[lo:hi]
        wanted = np.unique(np.asarray(group["ik14"].to_list(), dtype="S14"))
        physical = lo + np.flatnonzero(np.isin(candidates, wanted))
        by_drawing = {}
        for i, key, drawn in zip(physical, store.ik14[physical].astype(str), store.smiles(physical), strict=True):
            by_drawing.setdefault((key, drawn), []).append(int(i))
        for key, smiles, spelling, q, prior, origin in group.select(
            "ik14", "smiles", "spelling", "writer", "prior", "origin",
        ).iter_rows():
            for i in by_drawing.get((key, smiles), by_drawing.get((key, spelling), [])):
                matches.append((qid, i, q, prior, origin, spelling))
    return pl.DataFrame(matches, schema={"qid": pl.UInt32, "isomer_row": pl.Int64, "q": pl.Float64, "q_prior": pl.Float64,
                                      "origin": pl.String, "spelling": pl.String}, orient="row").unique(
        ["qid", "isomer_row"], keep="first", maintain_order=True,
    ).sort("qid", "isomer_row")


def project(args, out):
    from casmi import receipt
    from casmi.e2s.isomers import IsomerStore

    home = args.test.parents[1] / "catalogue-v1"
    binding = json.loads((home / "manifest.json").read_text())
    path = home / "rosters.parquet"
    if receipt.file_digest(path) != binding["outputs"][path.name]:
        raise ValueError("the catalogue windows changed after binding")
    store = IsomerStore.open(args.test.parents[3] / "e2s/isomers", unmasked=True)
    if binding["isomer_store"] != store.meta["build"]:
        raise ValueError("the catalogue row ordinals refer to a different store")
    rosters = pl.read_parquet(path).filter(pl.col("qid").is_between(args.start, args.stop - 1))
    root = args.work / "writer"
    pieces = []
    for scores, drawings, label in (("rows", "cands", "shortlist"), ("written", "written", "written")):
        table = pl.read_parquet(root / f"{scores}.parquet", columns=[*KEYS, "writer", "prior"]).filter(
            pl.col("writer").is_finite(),
        )
        if not table["prior"].is_finite().fill_null(False).all():
            raise ValueError("a served q row lacks formula-only q_prior")
        spelling = pl.read_parquet(root / f"{drawings}-scored-drawings.parquet")
        table = table.join(spelling, on=KEYS, validate="1:1", maintain_order="left").with_columns(origin=pl.lit(label))
        pieces.append(table)
    scored = pl.concat(pieces)
    projected = catalogue_rows(rosters, scored, store)
    projected.write_parquet(out / "q-and-prior.parquet")
    return {"native_scored_rows": len(scored), "catalogue_rows": len(projected), "isomer_store": store.meta["build"],
            "roster_binding": receipt.file_digest(home / "manifest.json")}
