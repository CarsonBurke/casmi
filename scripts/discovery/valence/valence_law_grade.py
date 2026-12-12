"""Prospective ranks for the signed whole-graph law, on the same open-axis outreach as 41012."""

import argparse

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import valence_exchange_grade as control
from scripts.discovery import valence_law_fit as fit
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

GRADE = "d8b3fd9408392fe17d9157757f1f2012d3977f1736682c8b78c3a10ee186a04f"


def run(pin):
    law = fit.law
    lock = read_receipt(fit.ROOT / "prices.json", pin)
    require(
        lock["features"] == fit.PIN
        and lock["code"] == digest(fit.__file__)
        and lock["arms"] == list(fit.ARMS),
        "different conditional law",
    )
    d = law.io.load(fit.ROOT / "prices.npz", lock["payload"])
    src = control.src
    old = read_receipt(src.ROOT / "grade.json", GRADE)
    require(old["code"] == digest(control.__file__) and old["prices"] == law.EXCHANGE, "changed judge")
    previous = read_receipt(src.ROOT / "prices.json", law.EXCHANGE)
    release, slate = control.stage.ledger(previous["proposals"])
    original = law.io.load(src.ROOT / "scores.npz", previous["scores"]).native
    require(
        np.array_equal(d.rows, slate.rows)
        and np.array_equal(d.ptr, slate.ptr)
        and np.array_equal(d.z[:, 0], original)
        and np.isfinite(d.z).all(),
        "changed exposures",
    )
    raw = np.memmap(checked(src.ROOT / "proposals" / "data", release["data"]), mode="r", dtype=np.int32)
    grade = control.grade
    prior = read_receipt(src.io.ROOT / src.ROLE / "grade.json", old["prior"])
    db, support, p = grade.issue.sealed(src.ROLE, src.transfer.PRICES)
    y, _ = grade.judge.prev.openings(src.ROLE, db)
    family, keys, _, _, sk = grade.labels.receivers(src.ROLE)
    require(
        prior["owners"] == release["owners"] == sha(db.owners)
        and prior["family"] == sha(family)
        and prior["truth"] == sha(keys),
        "changed exposed roster",
    )
    hits, audit = grade.target(db, support, sk, keys)
    baseline = (hits & np.isfinite(p.external)).any(1)
    owner = np.repeat(d.rows, np.diff(d.ptr))
    idx = np.flatnonzero((slate.sk == 0) | (slate.sk == sk[owner]))
    words = control.export.literals(raw, slate.off, idx, grant())
    resolved = chem.metric_keys([word or None for word in words], workers=grant())
    exact = np.zeros(len(owner), bool)
    exact[idx] = resolved == keys[owner[idx]]
    require(
        audit == prior["match"] and len(idx) == old["screened"] and exact.sum() == old["matches"],
        "different exact comparisons",
    )
    ranks = np.column_stack([control.rank(len(keys), owner, exact, z) for z in d.z.T])
    masks = grade.judge.prev.judge.split(y, "mask_")
    masks["tims_unindexed"] = masks["tims"] & masks["unindexed"]
    masks["indexed_unavailable"] = ~masks["unindexed"] & ~baseline
    stats = {}
    for name, ref in old["summary"].items():
        cell = masks[name]
        r = ranks[cell & ~baseline & (ranks[:, 0] > 0)]
        require(
            len(r) == ref["union"]["new"]
            and (r[:, 0] <= 128).sum() == ref["union"]["new_at_128"]
            and (r[:, 0] <= 25).sum() == ref["union"]["new_at_25"],
            "wrong incumbent",
        )
        values = dict(
            n=int(cell.sum()),
            new=len(r),
            at128=(r <= 128).sum(0).tolist(),
            at25=(r <= 25).sum(0).tolist(),
            first=(r == 1).sum(0).tolist(),
            rr_sum=np.where(r <= 25, 1 / r, 0).sum(0).tolist(),
            median=np.median(r, axis=0).tolist() if len(r) else [],
        )
        stats[name] = values
        print(name, values, flush=True)
    return dict(prices=pin, control=GRADE, summary=stats, code=digest(__file__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        fit.law.io.publish(fit.ROOT / "grade.json", scope, **run(parser.parse_args().pin))
