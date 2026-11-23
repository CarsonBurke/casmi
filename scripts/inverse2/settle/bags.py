"""The settling experiment's reference bags (data/tmp/inverse2_20261121/settle/PREREG.md): per np500 query, 8 other
panel queries whose spectra stand in for its own, so a verifier's mean score over them estimates its
spectrum-invariant term f(c) on the query's own candidates.

    bags.py select              # CPU, seconds: bags.parquet, queries_right.parquet, queries_bag{k}.parquet
    bags.py pack [--workers 8]  # CPU: table_right and table_bag{k}, omni's packed tables over the db pool rows

The bank is the np-series-v1 panel (input-v1: 2,000 queries, Enveda's NP examples; np500's queries are 500 of
them), each member read through its readable spectra (`readable_spectra`, as `pack_panel` reads them). For query q,
a member b is eligible when b != q, b's truth formula != q's (so b's truth is never in q's db pool, all of q's
formula) and b's truth heavy-atom stratum (np500's edges) == q's. Tier 1: b's majority acquisition domain and
majority polarity equal q's; tier 2: the other eligible members. The bags are the first K of tier 1 then tier 2,
each ordered by |monoisotopic mass of b's truth - q's|, ties broken by a seeded uniform key per member (seed
20261122). The rows are np500's db pool and the truth (`pool == "db" | is_true`), as the onepager's reads.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import polars as pl

R = Path("/home/marvin/Documents/repositories/casmi")
NP = R / "data/tmp/verifier_20261122/np500"
PANEL = R / "data/bench/np-series/input-v1"
OUT = R / "data/tmp/inverse2_20261121/settle"
K = 8
SEED = 20261122


def formula_mass_heavy(formula: str) -> tuple[float, int]:
    from rdkit import Chem

    pt = Chem.GetPeriodicTable()
    mass, heavy = 0.0, 0
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        n = int(n or 1)
        mass += n * pt.GetMostCommonIsotopeMass(el)
        heavy += 0 if el == "H" else n
    return mass, heavy


def bank() -> pl.DataFrame:
    """Every panel query: qid, key, formula, mass, heavy, stratum, spectra (readable), domain, mode (majorities)."""
    from casmi.omni.evaluate import panel_answers, readable_spectra
    from casmi.spectra import SpectrumStore

    store = SpectrumStore(PANEL / "input/spectra_store")
    usable = readable_spectra(store, True)
    a = panel_answers(PANEL)
    a = a.with_columns(spectra=pl.Series([sorted(int(s) for s in sp if usable[s]) for sp in a["spectra"].to_list()],
                                         dtype=pl.List(pl.Int64)))
    mh = [formula_mass_heavy(f) for f in a["formula"]]
    edges = json.loads((NP / "build.json").read_text())["heavy_edges"]
    a = a.with_columns(mass=pl.Series([m for m, _ in mh]), heavy=pl.Series([h for _, h in mh]))
    a = a.with_columns(stratum=pl.Series(np.searchsorted(np.asarray(edges), a["heavy"].to_numpy(), side="right")))
    meta = pl.read_parquet(PANEL / "input/spectra_store/meta.parquet", columns=["spec_id", "domain", "mode"])
    maj = (a.select("qid", "spectra").explode("spectra").drop_nulls()
           .join(meta.with_columns(pl.col("spec_id").cast(pl.Int64)), left_on="spectra", right_on="spec_id")
           .group_by("qid").agg(domain=pl.col("domain").mode().sort().first(),
                                mode=pl.col("mode").mode().sort().first()))
    return a.join(maj, on="qid", how="left").select("qid", "key", "formula", "mass", "heavy", "stratum", "spectra",
                                                    "domain", "mode")


def select() -> None:
    b = bank()
    ql = pl.read_parquet(NP / "query_list.parquet", columns=["qid", "key", "formula", "heavy", "stratum"])
    q = ql.join(b.select("qid", "mass", bheavy="heavy", bstratum="stratum", bkey="key", bformula="formula",
                         domain="domain", mode="mode", spectra="spectra"), on="qid", how="left", validate="1:1")
    # The bank's own derivations must reproduce np500's: its truths' heavy counts and strata, and its right spectra.
    assert (q["heavy"] == q["bheavy"]).all() and (q["stratum"] == q["bstratum"]).all(), "heavy/stratum mismatch"
    assert (q["key"] == q["bkey"]).all() and (q["formula"] == q["bformula"]).all(), "truth mismatch"
    own = pl.read_parquet(NP / "queries.parquet").select("qid", own=pl.col("spectra").cast(pl.List(pl.Int64)))
    chk = q.join(own, on="qid")
    assert all(a == c for a, c in zip(chk["spectra"].to_list(), chk["own"].to_list(), strict=True)), \
        "readable spectra differ from np500's queries.parquet"
    ok = b.filter(pl.col("spectra").list.len() > 0)
    tie = dict(zip(ok["qid"].to_list(), np.random.default_rng(SEED).random(ok.height), strict=True))
    bq, bf, bk, bm = ok["qid"].to_numpy(), ok["formula"].to_numpy(), ok["key"].to_numpy(), ok["mass"].to_numpy()
    bs, bd, bo = ok["stratum"].to_numpy(), ok["domain"].to_numpy(), ok["mode"].to_numpy()
    bt = np.array([tie[x] for x in bq])
    out = []
    for r in q.iter_rows(named=True):
        elig = (bq != r["qid"]) & (bf != r["formula"]) & (bk != r["key"]) & (bs == r["stratum"])
        tier1 = elig & (bd == r["domain"]) & (bo == r["mode"])
        gap = np.abs(bm - r["mass"])
        chosen = []
        for tier, m in ((1, tier1), (2, elig & ~tier1)):
            idx = np.flatnonzero(m)
            idx = idx[np.lexsort((bt[idx], gap[idx]))]
            chosen += [(tier, i) for i in idx[:K - len(chosen)]]
            if len(chosen) == K:
                break
        assert len(chosen) == K, f"query {r['qid']}: {len(chosen)} eligible bags"
        out += [{"qid": r["qid"], "k": k, "bag_qid": int(bq[i]), "bag_formula": bf[i], "tier": t,
                 "mass_gap": float(gap[i]), "bag_spectra": len(ok["spectra"][int(i)])} for k, (t, i) in enumerate(chosen)]
    bags = pl.DataFrame(out, schema_overrides={"qid": pl.UInt32, "bag_qid": pl.UInt32})
    OUT.mkdir(parents=True, exist_ok=True)
    bags.write_parquet(OUT / "bags.parquet")
    spec = dict(zip(b["qid"].to_list(), b["spectra"].to_list(), strict=True))
    q.select("qid", "spectra").sort("qid").write_parquet(OUT / "queries_right.parquet")
    for k in range(K):
        s = bags.filter(pl.col("k") == k).sort("qid")
        pl.DataFrame({"qid": s["qid"], "spectra": pl.Series([spec[x] for x in s["bag_qid"]], dtype=pl.List(pl.Int64))}
                     ).write_parquet(OUT / f"queries_bag{k}.parquet")
    summ = {"queries": q.height, "bank": ok.height, "bags": bags.height,
            "tier1_share": float((bags["tier"] == 1).mean()),
            "mass_gap_median": float(bags["mass_gap"].median()), "mass_gap_q90": float(bags["mass_gap"].quantile(.9)),
            "mass_gap_max": float(bags["mass_gap"].max()),
            "distinct_bag_queries": int(bags["bag_qid"].n_unique()),
            "max_uses_of_one_bag": int(bags.group_by("bag_qid").len()["len"].max()),
            "bag_spectra_mean": float(bags["bag_spectra"].mean()),
            "right_spectra_mean": float(q["spectra"].list.len().mean()),
            "bags_from_np500": float(bags["bag_qid"].is_in(q["qid"].implode()).mean())}
    (OUT / "bags.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


def pack(workers: int) -> None:
    from casmi.omni.evaluate import pack_panel, panel_answers
    from casmi.roster import ROSTER

    answers = panel_answers(PANEL)
    t = (pl.read_parquet(NP / "rows.parquet", columns=["qid", "ik14", "formula", "smiles", "is_true", "pool"])
         .filter((pl.col("pool") == "db") | pl.col("is_true")))
    for name in ["right", *(f"bag{k}" for k in range(K))]:
        d = OUT / f"table_{name}"
        if (d / "queries.parquet").exists():
            continue
        q = pl.read_parquet(OUT / f"queries_{name}.parquet")
        sw = dict(zip(q["qid"].to_list(), q["spectra"].to_list(), strict=True))
        swapped = answers.with_columns(spectra=pl.Series(
            [sw.get(x, s) for x, s in zip(answers["qid"].to_list(), answers["spectra"].to_list(), strict=True)],
            dtype=answers["spectra"].dtype))
        pack_panel(d, t, swapped, PANEL, {"roster": ROSTER / "queries.parquet"}, workers)
        print(name, "packed", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "pack"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    select() if a.cmd == "select" else pack(a.workers)


if __name__ == "__main__":
    main()
