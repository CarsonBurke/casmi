"""Compare full W1 v13 and frozen Duplex without changing offers or candidate keys."""

import json

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import retrieval_v13_issue as price
from scripts.discovery import system_grade
from scripts.discovery import v13_scalar_audit as audit
from scripts.discovery.refit_model_data import digest, require

PIN = "f1cc2d87680b2bcf755afb0fa4afb0f611373bc5e1bfc234dc30a56942ab177a"
SLOPES = (0.125, 0.25, 0.5, 1.0)


def run():
    raw = price.load(PIN).astype(np.float64)
    ids, slots, _, _ = price.drawings.axes()
    archive = price.drawings.archive
    parts = (
        pl.scan_parquet(checked(archive.ROOT / "v13_slates.parquet", archive.SLATES))
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(slots["qid"].unique().implode()))
        .select("qid", "ik14", "mk", "score")
        .collect()
    )
    require(parts.select("qid", "ik14").equals(slots.select("qid", "ik14")), "different slots")
    z = parts["score"].to_numpy().astype(np.float64)
    require(np.isfinite(z).all(), "invalid archive scores")
    arms = {"v13": z, **{f"add_{s}": z + s * raw for s in SLOPES}, "native": raw}
    d = audit.align(ids)
    keys = parts["mk"].to_numpy().astype("S14")
    owner = slots["owner"].to_numpy()
    hit = keys == d["truth_key"].to_numpy().astype("S14")[owner]
    require(hit.sum() == len(np.unique(owner[hit])), "wrong answer support")
    key = parts["ik14"].to_numpy().astype("S14")
    print("Exact archived support", int(hit.sum()), flush=True)
    values = {}
    for name, score in arms.items():
        order = np.lexsort((key, -score, owner))
        lengths = np.bincount(owner, minlength=len(ids))
        start = lengths.cumsum() - lengths
        positions = np.flatnonzero(hit[order])
        index = owner[order[positions]]
        rank = 1 + positions - start[index]
        rr = np.zeros(len(ids))
        rr[index] = np.where(rank <= 25, 1 / rank, 0)
        values[name] = rr
    require(np.allclose(values["v13"], d["v13_raw_window"].to_numpy(), atol=1e-8, rtol=0), "archive mismatch")
    masks = {k: v for k, v in audit.cells(d).items() if v.any()}
    report = system_grade.intervals(
        d["merged_family"].to_numpy(), masks, values, [(a, "v13") for a in arms if a != "v13"]
    )
    report.update(
        support=int(hit.sum()),
        source=PIN,
        issuer=digest(price.__file__),
        code=digest(__file__),
        allow_promotion=False,
    )
    return report


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(process=usage.process(), scope=scope.report())
    path = price.drawings.ROOT / "grade.json"
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(path, digest(path), result["process"], result["scope"])
    for cell in ("exact", "v13_C1C2", "c3", "C2_np", "C3_np", "C2_e180", "C3_e180"):
        print(cell, result["scores"][cell])
