"""Toy T-D: the closure seen from one holder. A holder-anchored writer retrieves a world molecule h and edits it;
given the right holder, how many one-exchange edits of h reach the truth's formula, and where do the priors put
the truth among them?

Per reached target: c* = the truth's representation with the largest core (prior-neutral: the closest holder; ties
by cid); holders = world molecules with a
cut whose core is c*; one holder h is drawn (seed 0). Two sets, in pair space (c, b), closure rules (vocabulary
substituent, heavy(c) >= heavy(b), (c, b) not a world molecule):
- site: c = c* (holder and site known; which substituent?);
- holder: every core c of h's cuts (holder known; which site and substituent?).
The truth takes its best representation inside the set. Output OUT/holder.parquet and a summary on stdout.

    python holder.py G1_DIR CLOSURE_OUT_DIR OUT_DIR [POP_DIR|-]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from closure import EPS, HEAVY, K, MMP, expected_rr, find, fkey, load, pair_scores, truth_side  # noqa: E402

from casmi.usage import Scope, process  # noqa: E402


def scores(d: dict, c: int, k: int, logm: np.ndarray, vpos: dict, out: np.ndarray) -> None:
    b = int(d["v_sid"][k])
    pair_scores(c, b, logm[c], d["v_logv"][k], d["cs_start"], d["cs_sid"], d["cs_m"], d["r_start"], d["r_b"],
                d["r_rate"], d["env_of"], d["es_start"], d["es_sid"], d["es_n"], d["env_n"], d["v_q"][k], out)


if __name__ == "__main__":
    g1, res, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    pop = Path(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "-" else None
    out.mkdir(parents=True, exist_ok=True)
    with Scope() as scope:
        d = load(g1)
        _, rep = truth_side(g1, d, pop, reps=True)
        reached = pl.read_parquet(res / "targets.parquet", columns=["id", "reached", "formula"]).filter("reached")
        rep = rep.join(reached.select("id", "formula"), on="id")
        cores = pl.read_parquet(g1 / "cores.parquet", columns=["cid", "core", "fid", "m", "heavy"]).sort("cid")
        best = (rep.join(cores.select(pl.col("cid").cast(rep["cid"].dtype), "heavy"), on="cid")
                .sort(["heavy", "cid"], descending=[True, False]).unique("id", keep="first").select("id", "cid", "formula"))
        star = best.join(cores.select("cid", "core"), on="cid")
        world = pl.scan_parquet(MMP / "world/cuts-*.parquet").filter(pl.col("n_core") >= pl.col("n_sub"))
        holders = (world.join(star.select("core").unique().lazy(), on="core", how="semi").select("core", "id")
                   .unique().collect())
        pick = (star.join(holders.rename({"id": "h"}), on="core").sort("id", "h")
                .group_by("id", maintain_order=True).agg(pl.col("h").sample(1, seed=0).first(), holders=pl.len()))
        h_cores = (world.join(pick.select("h").unique().lazy(), left_on="id", right_on="h", how="semi")
                   .select(h="id", core="core").unique().collect().join(cores.select("cid", "core"), on="core"))
        h_of = dict(h_cores.group_by("h").agg("cid").iter_rows())
        logm = np.log(cores["m"].to_numpy().astype(np.float64))
        core_fid = cores["fid"].to_numpy()
        fvec, keys_sorted, keys_fid = d["fvec"], d["keys_sorted"], d["keys_fid"]
        by_fid: dict[int, list[int]] = {}
        for k, f in enumerate(d["v_fid"]):
            by_fid.setdefault(int(f), []).append(k)
        vpos = {int(s): k for k, s in enumerate(d["v_sid"])}
        from index import ELEMENTS, parse
        rows = []
        sc = np.empty(K)
        for r in pick.join(best, on="id").iter_rows(named=True):
            p = parse(r["formula"])
            ft = np.array([p.get(e, 0) for e in ELEMENTS], np.int64)
            reps = rep.filter(pl.col("id") == r["id"])
            t_cid = reps["cid"].to_numpy()
            t_s = reps.select([f"s{k}" for k in range(K)]).to_numpy()
            rec = {"id": r["id"], "holders": r["holders"]}
            for name, cset in (("site", [r["cid"]]), ("holder", h_of.get(r["h"], []))):
                allowed = set(int(c) for c in cset)
                mine = np.isin(t_cid, list(allowed))
                truth = t_s[mine].max(0) if mine.any() else np.full(K, np.nan)
                gt, eq, n = np.zeros(K, np.int64), np.zeros(K, np.int64), 0
                for c in allowed:
                    h = ft - fvec[core_fid[c]].astype(np.int64)
                    if (h < 0).any() or h[HEAVY].sum() > fvec[core_fid[c]][HEAVY].sum():
                        continue
                    i = np.searchsorted(keys_sorted, fkey(h))
                    if i >= len(keys_sorted) or keys_sorted[i] != fkey(h) or (fvec[keys_fid[i]] != h).any():
                        continue
                    for k in by_fid.get(int(keys_fid[i]), []):
                        b = int(d["v_sid"][k])
                        if find(d["cs_sid"], d["cs_start"][c], d["cs_start"][c + 1], b) >= 0:
                            continue
                        n += 1
                        scores(d, c, k, logm, vpos, sc)
                        gt += sc > truth + EPS
                        eq += (sc <= truth + EPS) & (sc > truth - EPS)
                rec[f"{name}_pairs"] = n
                for k in range(K):
                    rec[f"{name}_g{k + 1}"], rec[f"{name}_e{k + 1}"] = int(gt[k]), int(eq[k])
            rows.append(rec)
        t = pl.DataFrame(rows)
        for name in ("site", "holder"):
            for k in range(1, K + 1):
                t = t.with_columns(pl.Series(f"{name}_rr{k}", expected_rr(t[f"{name}_g{k}"].to_numpy(), t[f"{name}_e{k}"].to_numpy())))
            t = t.with_columns(pl.Series(f"{name}_rr0", expected_rr(np.zeros(t.height, np.int64), t[f"{name}_pairs"].to_numpy())))
        t.write_parquet(out / "holder.parquet")
    summary = {"targets": t.height, "scope": scope.report(), "main": process()}
    for name in ("site", "holder"):
        summary[name] = {"pairs_median": t[f"{name}_pairs"].median(), "pairs_q90": t[f"{name}_pairs"].quantile(.9),
                         **{f"mrr_p{k}": t[f"{name}_rr{k}"].mean() for k in range(K + 1)},
                         **{f"top1_p{k}": float(((t[f"{name}_g{k}"] == 0) / t[f"{name}_e{k}"]).mean()) for k in range(1, K + 1)}}
    summary["holders_median"] = t["holders"].median()
    (out / "holder.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
