"""Measure distinct target coverage by an equal number of pre-cut seed expansions."""

from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import formula_mass, parse_formula
from casmi.eval.transfer import checked
from casmi.generate.edits import EDITS
from scripts.discovery import isolation_forecast_grade as rates
from scripts.discovery.refit_model_data import digest, require, sha

BASE = Path("data/tmp/lead_20261109/temporal/y2017")
TARGET = "868f3af26748cdd5e562cf551930c95ef5ff04251a958bb8ad75bf22529948a5"
EDGES = "cf7ebd9a39219675b8ec6deee463dade6104032a774ddbc4dfb64e01fd7e9b2a"
ARMS = ("mixture", "count", "plant", "diverse")
C = rates.C


def mass(formula):
    try:
        return formula_mass(parse_formula(formula))
    except (ValueError, KeyError):
        return np.nan


def choose(shelf, observed):
    formulas = (
        shelf.select("formula")
        .unique()
        .with_columns(mono=C("formula").map_elements(mass, return_dtype=pl.Float64))
    )
    x = shelf.join(formulas, on="formula", validate="m:1").filter(C("mono").is_finite()).sort("mono", "key")
    masses = x["mono"].to_numpy()
    keys = x["key"].to_numpy().astype("S14")
    prices = x.select(ARMS).to_numpy()
    out = np.full((len(observed), len(ARMS), 64), b"", dtype="S14")
    full = []
    deltas = np.unique([e.mass for e in EDITS if e.kind != "detach"])
    starts = np.searchsorted(masses, observed[:, None] - deltas - 0.003)
    stops = np.searchsorted(masses, observed[:, None] - deltas + 0.003, side="right")
    for i, (a, b) in enumerate(zip(starts, stops, strict=True)):
        take = (
            np.concatenate([np.arange(u, v, dtype=int) for u, v in zip(a, b, strict=True) if v > u])
            if (b > a).any()
            else np.empty(0, int)
        )
        require(len(np.unique(take)) == len(take), "overlapping mass windows")
        full.append(keys[take])
        if len(take):
            idx = np.lexsort((np.broadcast_to(keys[take], (len(ARMS), len(take))), -prices[take].T))[:, :64]
            out[i, :, : idx.shape[1]] = keys[take[idx]]
    return out, full


def run():
    shelf, block = rates.release(2014)
    path = checked(BASE / "reach.parquet", TARGET)
    q = pl.scan_parquet(path).filter(C("group") == "target").select("qid", "mono").sort("qid").collect()
    require(len(q) == 3000 and q["qid"].is_unique().all(), "wrong target roster")
    picks, allkeys = choose(shelf.drop_nulls("formula"), q["mono"].to_numpy())
    receipt = sha(picks)
    print("sealed", receipt, sum(map(len, allkeys)), flush=True)
    y = (
        pl.scan_parquet(path)
        .filter(C("group") == "target")
        .select("qid", "ik14", "truth_key")
        .sort("qid")
        .collect()
    )
    require(y.select("qid").equals(q.select("qid")) and y["ik14"].is_unique().all(), "roster changed")
    seed = (
        pl.read_parquet(checked(BASE / "seeds.parquet", EDGES), columns=["qid", "ik14", "truth_key", "edit"])
        .join(y.select("qid", "truth_key").with_row_index("row"), on=["qid", "truth_key"])
        .unique(["qid", "ik14"])
    )
    ledger, mask = rates.issue.read()
    require(mask == block, "calendar drift")
    verified = (
        ledger.group_by("key")
        .agg(confirmed=C("year").is_not_null().all() & (C("year").min() >= 2017))
        .filter(C("confirmed"))
    )
    clean = y["ik14"].is_in(verified["key"].implode()).to_numpy()
    key = seed["ik14"].to_numpy().astype("S14")
    row = seed["row"].to_numpy()
    hit = picks[row] == key[:, None, None]
    ok = np.zeros((len(q), len(ARMS), 2), bool)
    for j, b in enumerate((8, 64)):
        np.logical_or.at(ok[:, :, j], row, hit[:, :, :b].any(2))
    upper = np.zeros(len(q), bool)
    upper[row[np.asarray([k in allkeys[r] for k, r in zip(key, row, strict=True)])]] = True
    require(not ok[~upper].any(), "invalid ceiling")
    answers = {}
    for k, m in dict(all=np.ones(len(q), bool), confirmed=clean, uncertain=~clean).items():
        v = ok[m]
        answers[k] = dict(
            n=int(m.sum()),
            ceiling=int(upper[m].sum()),
            covered=dict(zip(ARMS, v.sum(0).tolist(), strict=True)),
            gains=(v[:, 0] & ~v[:, 1]).sum(0).tolist(),
            losses=(v[:, 1] & ~v[:, 0]).sum(0).tolist(),
        )
    print(answers, flush=True)
    return dict(
        prior=rates.PIN, program=digest(__file__), targets=TARGET, edges=EDGES, picks=receipt, results=answers
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        rates.issue.io.publish(rates.ROOT / "search.json", scope, **run())
