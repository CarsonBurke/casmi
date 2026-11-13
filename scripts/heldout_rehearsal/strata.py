"""Which eval sub-populations reproduce the LB order W1 > A3 > P6 (offline out-of-fold, CPU only).

Reads `strata_extract.py`'s per-query table; for every stratum of every family reports each system's MRR@25
(unweighted over the stratum's queries unless stated), paired query-bootstrap 90 % intervals of A3 - W1, A3 - P6
and A3 - RFX2, and whether the point estimates order W1 > A3 > P6. Writes <dir>/strata.json and the tables
`strata.md` embeds (<dir>/strata_tables.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.studies.poe import lb_mix

SYSTEMS = ["W1", "A3", "P6", "RFX2"]
ATTRIBUTION = ["W1", "W1E", "A3", "W1bag", "A3bag"]
BOOT = 4000
MIN_N = 30


def tertiles(col: str, label: str, present: pl.Expr | None = None) -> pl.Expr:
    """`label` low/mid/high by the column's tertiles over the queries where it is present."""
    x = pl.col(col)
    keep = x.is_not_null() if present is None else present & x.is_not_null()
    lo, hi = x.filter(keep).quantile(1 / 3), x.filter(keep).quantile(2 / 3)
    return (pl.when(~keep).then(pl.lit("absent")).when(x <= lo).then(pl.lit("low"))
            .when(x <= hi).then(pl.lit("mid")).otherwise(pl.lit("high"))).alias(label)


def families(q: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, list[str]]]:
    q = q.with_columns(
        db_kind=pl.when(pl.col("in_coconut") | pl.col("in_lotus")).then(pl.lit("np_db"))
        .when(pl.col("in_pubchem")).then(pl.lit("pubchem_only")).otherwise(pl.lit("no_db")),
        pc_lit=pl.when(pl.col("pc_literature").fill_null(0) <= 0).then(pl.lit("0"))
        .when(pl.col("pc_literature") <= 10).then(pl.lit("1-10"))
        .when(pl.col("pc_literature") <= 100).then(pl.lit("11-100")).otherwise(pl.lit(">100")),
        in_pubchem_s=pl.col("in_pubchem").cast(pl.String), in_coconut_s=pl.col("in_coconut").cast(pl.String),
        in_lotus_s=pl.col("in_lotus").cast(pl.String))
    q = q.with_columns(tertiles("truth_env_pct", "env_pct_t"), tertiles("np_score", "np_score_t"),
                       tertiles("maxsim_train", "novelty_t"))
    fam = {"all": [], "pool": ["pool"], "class": ["cls"], "pool x class": ["pool", "cls"],
           "in_pubchem": ["in_pubchem_s"], "in_coconut": ["in_coconut_s"], "in_lotus": ["in_lotus_s"],
           "truth DB kind": ["db_kind"], "class x DB kind": ["cls", "db_kind"],
           "PubChem literature": ["pc_lit"], "env-prior percentile tertile (A3 shortlist)": ["env_pct_t"],
           "RDKit NP-likeness tertile": ["np_score_t"], "class x NP-likeness tertile": ["cls", "np_score_t"],
           "instrument domain": ["domain"], "source library": ["lib"], "ion mode": ["mode"],
           "pool x domain": ["pool", "domain"], "train-similarity tertile": ["novelty_t"]}
    return q, fam


def boot_index(n: int, rng: np.random.Generator) -> np.ndarray:
    return np.vstack([np.arange(n), rng.integers(0, n, (BOOT, n))])


def stratum(cell: pl.DataFrame, rng: np.random.Generator, cols: list[str], weight: str | None = None,
            within: str | None = None) -> dict:
    """Means of `cols` (index 0) and BOOT paired bootstrap replicates; resampled within `within` groups."""
    w = np.ones(cell.height) if weight is None else cell[weight].to_numpy()
    groups = [np.arange(cell.height)] if within is None else [
        np.flatnonzero((cell[within] == g).to_numpy()) for g in cell[within].unique().sort()]
    picks = [g[boot_index(len(g), rng)] for g in groups]
    pick = np.hstack(picks)
    ww = w[pick]
    return {c: (cell[c].to_numpy()[pick] * ww).sum(1) / ww.sum(1) for c in cols}


def summarise(est: dict[str, np.ndarray], n: int) -> dict:
    out = {"n": n, **{c: float(v[0]) for c, v in est.items()}}
    for other in ("W1", "P6", "RFX2", "W1E"):
        if other in est and "A3" in est:
            d = est["A3"] - est[other]
            out[f"A3-{other}"] = float(d[0])
            out[f"A3-{other}_ci90"] = [float(np.quantile(d[1:], .05)), float(np.quantile(d[1:], .95))]
    d = est["W1E"] - est["W1"]
    out["W1E-W1"], out["W1E-W1_ci90"] = float(d[0]), [float(np.quantile(d[1:], .05)), float(np.quantile(d[1:], .95))]
    m = out
    out["order_W1>A3>P6"] = bool(m["W1"] > m["A3"] > m["P6"])
    out["strict"] = bool(out["order_W1>A3>P6"] and out["A3-W1_ci90"][1] < 0 and out["A3-P6_ci90"][0] > 0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True, help="strata_extract.py output")
    args = ap.parse_args()
    q = pl.read_parquet(args.dir / "per_query.parquet")
    q, fam = families(q)
    q = q.join(lb_mix(q.select("qid", "pool", "cls", "wh")).select("qid", pl.col("wh").alias("wl")), on="qid")
    rng = np.random.default_rng(20261109)
    cols = SYSTEMS + ["W1E", "W1bag", "A3bag"]
    res = {"lb_mix_weighted": summarise(stratum(q.filter(pl.col("wl") > 0), rng, cols, "wl", "cls"),
                                        q.filter(pl.col("wl") > 0).height),
           "families": {}}
    for name, by in fam.items():
        rows = []
        cells = [((), q)] if not by else sorted(q.group_by(by), key=lambda kv: tuple(str(k) for k in kv[0]))
        for key, cell in cells:
            s = summarise(stratum(cell, rng, cols), cell.height)
            rows.append({"stratum": " x ".join(str(k) for k in key) or "all", **s})
        res["families"][name] = rows
    flat = [r for rows in res["families"].values() for r in rows if r["stratum"] != "all"]
    big = [r for r in flat if r["n"] >= MIN_N]
    res["counts"] = {"strata": len(flat), "order": sum(r["order_W1>A3>P6"] for r in flat),
                     "strict": sum(r["strict"] for r in flat), "strata_n>=30": len(big),
                     "order_n>=30": sum(r["order_W1>A3>P6"] for r in big),
                     "strict_n>=30": sum(r["strict"] for r in big)}
    (args.dir / "strata.json").write_text(json.dumps(res, indent=1))

    def fmt(r: dict) -> str:
        ci = lambda k: f"{r[k]:+.3f} [{r[k + '_ci90'][0]:+.3f}, {r[k + '_ci90'][1]:+.3f}]"  # noqa: E731
        mark = "**yes**" if r["strict"] else ("yes" if r["order_W1>A3>P6"] else "")
        small = " (n<30)" if r["n"] < MIN_N else ""
        return (f"| {r['stratum']}{small} | {r['n']} | {r['W1']:.3f} | {r['A3']:.3f} | {r['P6']:.3f} | {r['RFX2']:.3f} | "
                f"{ci('A3-W1')} | {ci('A3-P6')} | {ci('A3-RFX2')} | {mark} |")

    head = ("| stratum | n | W1 | A3 | P6 | RFX2 | A3 - W1 [90 %] | A3 - P6 [90 %] | A3 - RFX2 [90 %] | W1>A3>P6 |\n"
            "|---|---|---|---|---|---|---|---|---|---|")
    lines = ["### LB-mix weighted (all eval queries)", head, fmt({"stratum": "LB mix", **res["lb_mix_weighted"]})]
    for name, rows in res["families"].items():
        lines += ["", f"### {name}", head, *(fmt(r) for r in rows)]
    lines += ["", "### Attribution (same strata, MRR): W1 -> W1E (+ env prior, v3_frag) -> A3 (mined8x + env)", "",
              "| family | stratum | n | W1 | W1E | A3 | W1bag | A3bag | W1E - W1 (env) [90 %] | A3 - W1E (inverse) [90 %] |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, rows in res["families"].items():
        for r in rows:
            lines.append(f"| {name} | {r['stratum']} | {r['n']} | {r['W1']:.3f} | {r['W1E']:.3f} | {r['A3']:.3f} | "
                         f"{r['W1bag']:.3f} | {r['A3bag']:.3f} | {r['W1E-W1']:+.3f} [{r['W1E-W1_ci90'][0]:+.3f}, "
                         f"{r['W1E-W1_ci90'][1]:+.3f}] | {r['A3-W1E']:+.3f} [{r['A3-W1E_ci90'][0]:+.3f}, "
                         f"{r['A3-W1E_ci90'][1]:+.3f}] |")
    (args.dir / "strata_tables.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(res["counts"]), json.dumps(res["lb_mix_weighted"]))


if __name__ == "__main__":
    main()
