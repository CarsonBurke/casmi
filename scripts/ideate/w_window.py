"""W: how much of the dev-to-board deficit window width and rival geometry explain (full eval pools, CPU).

Record: docs/experiments/2026-11-23_ideate_selection-and-ionisation-falsifiers.md (section W).
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl

from casmi.compile_cache import grant
from casmi.usage import Scope, process

ROOT = "/home/marvin/Documents/repositories/casmi"
OUT = f"{ROOT}/data/tmp/ideate_20261123"
CAP = 3000
MIX = {"np": .75, "e180": .14, "pub": .11}


def geometry(task):
    """(qid, truth smiles, rival smiles) -> (qid, nearest-rival Tanimoto, count at >= .65 rescaled, n sampled)."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for qid, t, rivals, scale in task:
        m = Chem.MolFromSmiles(t or "")
        if m is None:
            out.append((qid, None, None))
            continue
        ft = gen.GetFingerprint(m)
        fps = [gen.GetFingerprint(x) for x in (Chem.MolFromSmiles(s) for s in rivals) if x is not None]
        sims = np.array(DataStructs.BulkTanimotoSimilarity(ft, fps)) if fps else np.zeros(0)
        out.append((qid, float(sims.max()) if len(sims) else 0.0, float((sims >= .65).sum() * scale)))
    return out


def main() -> None:
    scope = Scope()
    rng = np.random.default_rng(0)
    q = pl.read_parquet(f"{ROOT}/data/eval_lists/v1/queries.parquet", columns=["qid", "pool", "cls", "smiles", "formula"])
    q = q.with_columns(pl.col("qid").cast(pl.UInt32))
    import duckdb
    con = duckdb.connect()
    con.execute("SET threads=4"); con.execute("SET memory_limit='3GB'"); con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{OUT}/duck_tmp'")
    con.register("qf", q.select("qid", pl.col("formula").alias("tf")).to_arrow())
    rk = f"{ROOT}/data/eval_v2g/ranked_v3frag_g_s2.parquet"
    # RR over the whole pool by rank_score: distinct ik14 scoring above the truth's best row.
    rr = con.execute(f"""
        WITH t AS (SELECT qid, max(rank_score) AS ts FROM read_parquet('{rk}') WHERE is_true GROUP BY qid),
             k AS (SELECT r.qid, r.ik14 FROM read_parquet('{rk}') r JOIN t USING (qid)
                   WHERE r.rank_score > t.ts AND NOT r.is_true GROUP BY r.qid, r.ik14)
        SELECT t.qid, coalesce(c.n, 0) + 1 AS rk FROM t LEFT JOIN (SELECT qid, count(*) AS n FROM k GROUP BY qid) c USING (qid)
    """).pl().with_columns(pl.col("qid").cast(pl.UInt32),
                           pl.when(pl.col("rk") <= 25).then(1.0 / pl.col("rk")).otherwise(0.0).alias("rr"))
    print("rr", rr.height, process(), flush=True)
    win = con.execute(f"""
        SELECT p.qid, p.ik14, any_value(p.smiles) AS smiles
        FROM read_parquet('{ROOT}/data/eval_v2g/pool.parquet') p JOIN qf ON p.qid = qf.qid AND p.formula = qf.tf
        WHERE NOT coalesce(p.generated, false) GROUP BY p.qid, p.ik14
    """).pl().with_columns(pl.col("qid").cast(pl.UInt32))
    con.close()
    print("windows", win.shape, process(), flush=True)
    width = win.group_by("qid").agg(pl.len().alias("W"))
    tsm = dict(zip(q["qid"].to_list(), q["smiles"].to_list()))
    tasks = []
    for (qid,), g in win.group_by("qid"):
        sm = g["smiles"].to_list()
        scale = 1.0
        if len(sm) > CAP:
            scale = len(sm) / CAP
            sm = [sm[i] for i in rng.choice(len(sm), CAP, replace=False)]
        tasks.append((qid, tsm.get(qid), sm, scale))
    del win
    chunks = [tasks[i::64] for i in range(64)]
    with ProcessPoolExecutor(max(1, grant())) as ex:
        geo = [r for part in ex.map(geometry, chunks) for r in part]
    geo = pl.DataFrame(geo, schema={"qid": pl.UInt32, "nn": pl.Float64, "near": pl.Float64}, orient="row")
    d = (q.join(rr.select("qid", "rr"), on="qid", how="left").join(width, on="qid", how="left")
         .join(geo, on="qid", how="left").with_columns(pl.col("rr").fill_null(0.0), pl.col("W").fill_null(0),
                                                       pl.col("near").fill_null(0.0)))
    d.write_parquet(f"{OUT}/w_queries.parquet")
    wb = [0, 50, 200, 500, 1000, 2000, 10 ** 9]
    nb = [-1, 0.5, 2.5, 5.5, 15.5, 10 ** 9]
    d = d.with_columns(pl.col("W").cut(wb, labels=[str(i) for i in range(len(wb) + 1)]).alias("wbin"),
                       pl.col("near").cut(nb, labels=[str(i) for i in range(len(nb) + 1)]).alias("nbin"))
    rep = {"by_pool": d.group_by("pool").agg(pl.len(), pl.col("rr").mean().round(4), pl.col("W").median(),
                                             pl.col("nn").median().round(3), pl.col("near").median()).sort("pool").to_dicts(),
           "rr_by_wbin": d.group_by("pool", "wbin").agg(pl.len(), pl.col("rr").mean().round(3)).sort("pool", "wbin").to_dicts(),
           "rr_by_nbin": d.group_by("pool", "nbin").agg(pl.len(), pl.col("rr").mean().round(3)).sort("pool", "nbin").to_dicts()}
    target = d.filter(pl.col("pool") == "np")

    def weights(sub: pl.DataFrame, cols: list[str]) -> np.ndarray:
        """Importance weights moving `sub`'s distribution over `cols` cells to np-ex's (cells absent in sub drop)."""
        tgt = target.group_by(cols).agg(pl.len().alias("t")).with_columns(pl.col("t") / pl.col("t").sum())
        src = sub.group_by(cols).agg(pl.len().alias("s"))
        w = sub.join(src, on=cols).join(tgt, on=cols, how="left").with_columns(pl.col("t").fill_null(0.0))
        w = (w["t"] / w["s"]).to_numpy()
        return w / w.sum() if w.sum() > 0 else w

    out = {}
    for name, cols in [("raw", None), ("width", ["wbin"]), ("width+near", ["wbin", "nbin"]), ("near", ["nbin"])]:
        per, boots = {}, []
        parts = {}
        for p in MIX:
            sub = d.filter(pl.col("pool") == p)
            w = np.full(sub.height, 1 / sub.height) if cols is None or p == "np" else weights(sub, cols)
            parts[p] = (sub["rr"].to_numpy(), w)
            per[p] = round(float((parts[p][0] * w).sum()), 4)
        for _ in range(2000):
            s = 0.0
            for p, (r, w) in parts.items():
                i = rng.integers(0, len(r), len(r))
                s += MIX[p] * (r[i] * w[i]).sum() / w[i].sum()
            boots.append(s)
        out[name] = {"per_pool": per, "board_mix": round(sum(MIX[p] * per[p] for p in MIX), 4),
                     "ci90": [round(float(np.quantile(boots, .05)), 4), round(float(np.quantile(boots, .95)), 4)]}
    for k in out:
        out[k]["delta_vs_raw"] = round(out[k]["board_mix"] - out["raw"]["board_mix"], 4)
    # Paired CI for the deltas: bootstrap the same resamples for raw and reweighted.
    rep["reweight"] = out
    # RR vs log width within pool (slope per doubling), the across-formula association.
    slopes = {}
    for p in MIX:
        sub = d.filter((pl.col("pool") == p) & (pl.col("W") > 0))
        x, y = np.log2(sub["W"].to_numpy()), sub["rr"].to_numpy()
        slopes[p] = round(float(np.polyfit(x, y, 1)[0]), 4)
    rep["rr_slope_per_doubling"] = slopes
    rep["usage"] = scope.report()
    json.dump(rep, open(f"{OUT}/w_report.json", "w"), indent=1, default=str)
    print(json.dumps({k: rep[k] for k in ["by_pool", "reweight", "rr_slope_per_doubling"]}, indent=0, default=str))


if __name__ == "__main__":
    main()
