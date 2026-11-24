"""D2: protocol-aware spectrum weighting in the bag, on cached per-view f0 step-4737 log likelihoods.

Record: docs/experiments/2026-11-23_ideate_selection-and-ionisation-falsifiers.md (D2). CPU only, seconds.
Rows: top 100 W1+2q listed key-rep rows per eval query. Cell = adduct x CE schedule of each view. Arms (5 folds
grouped by the truth's generic Murcko scaffold): F_sum (uniform), F_w (conditional logit over per-cell ll sums),
W2F (weight2 + lambda F_sum, lambda fitted) and W2Fw (joint logit on weight2 + per-cell sums).
"""

import json
import sys

import numpy as np
import polars as pl

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from f1_analyse import fit, rr  # noqa: E402

ROOT = "/home/marvin/Documents/repositories/casmi"
EL = f"{ROOT}/data/eval_lists/v1"
OUT = f"{ROOT}/data/tmp/ideate_20261123"
TOP = 100
MIN_Q = 30


def scaffold(smiles: list[str]) -> list[str]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s or "")
        try:
            out.append(Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m))))
        except Exception:
            out.append(s or "")
    return out


def ce_cell(ce, units) -> str:
    if ce is None or len(ce) == 0:
        return "ce?"
    v = ",".join(str(int(round(x))) for x in ce)
    return f"{'' if units in (None, 'eV', 'ev') else 'n'}{v}"


def main() -> None:
    q = pl.read_parquet(f"{EL}/queries.parquet", columns=["qid", "pool", "cls", "spectra", "smiles"])
    q = q.with_columns(pl.Series("fam", scaffold(q["smiles"].to_list())))
    views = q.select("qid", "spectra").explode("spectra").rename({"spectra": "spectrum_row"}).with_columns(
        pl.col("spectrum_row").cast(pl.UInt32))
    meta = (pl.scan_parquet(f"{ROOT}/data/corpus/spectra.parquet").select("spec_id", "adduct", "ce", "ce_units")
            .filter(pl.col("spec_id").is_in(views["spectrum_row"].implode())).collect())
    meta = meta.with_columns(pl.Series("cecell", [ce_cell(c, u) for c, u in zip(meta["ce"].to_list(),
                                                                                  meta["ce_units"].to_list())]))
    views = views.join(meta.select(pl.col("spec_id").alias("spectrum_row"), "adduct", "cecell"), on="spectrum_row")
    views = views.with_columns((pl.col("adduct") + "|" + pl.col("cecell")).alias("cell"))
    nq = views.group_by("cell").agg(pl.col("qid").n_unique().alias("nq"))
    views = views.join(nq, on="cell").with_columns(
        pl.when(pl.col("nq") >= MIN_Q).then(pl.col("cell"))
        .otherwise(pl.col("adduct").str.slice(-1) + "|other").alias("cell"))
    rows = (pl.scan_parquet(f"{EL}/rows.parquet")
            .filter((pl.col("source") == "listed") & pl.col("is_key_rep").fill_null(False))
            .select("qid", "drawing_id", "weight2_score", "is_true")
            .sort(["qid", "weight2_score"], descending=[False, True])
            .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("r"))
            .filter(pl.col("r") <= TOP).collect())
    sid = pl.read_parquet(f"{EL}/structures.parquet", columns=["drawing_id", "sid"])
    vll = pl.read_parquet(f"{EL}/f0_step4737/view_ll.parquet", columns=["sid", "spectrum_row", "f0_ll"])
    rv = (rows.join(sid, on="drawing_id", how="left").join(views.select("qid", "spectrum_row", "cell"), on="qid")
          .join(vll, on=["sid", "spectrum_row"], how="left"))
    # A missing view ll takes the query-view minimum, so a missing score can't help a candidate.
    rv = rv.with_columns(pl.col("f0_ll").fill_null(pl.col("f0_ll").min().over("qid", "spectrum_row")))
    rv = rv.filter(pl.col("f0_ll").is_not_null())
    rep = {"missing_view_share": None}
    # Diagnostic: single-view truth RR by cell (truth ranked by that one view's ll among the query's rows).
    rv = rv.with_columns(pl.col("f0_ll").rank("min", descending=True).over("qid", "spectrum_row").alias("vrank"))
    single = (rv.filter(pl.col("is_true")).join(q.select("qid", "pool"), on="qid")
              .with_columns(pl.when(pl.col("vrank") <= 25).then(1.0 / pl.col("vrank")).otherwise(0.0).alias("vrr"))
              .group_by("pool", "cell").agg(pl.col("vrr").mean().round(3), pl.len().alias("n"))
              .filter(pl.col("n") >= 20).sort("pool", "n", descending=[False, True]))
    rep["single_view_rr"] = single.to_dicts()
    cells = sorted(views["cell"].unique().to_list())
    wide = (rv.group_by("qid", "drawing_id", "cell").agg(pl.col("f0_ll").sum())
            .pivot(on="cell", index=["qid", "drawing_id"], values="f0_ll"))
    wide = wide.with_columns(pl.exclude("qid", "drawing_id").fill_null(0.0))
    d = (rows.join(wide, on=["qid", "drawing_id"]).join(q.select("qid", "pool", "cls", "fam"), on="qid")
         .sort("qid", "r"))
    cells = [c for c in cells if c in d.columns]
    xc = d.select(cells).to_numpy().astype(float)
    fsum = xc.sum(1)
    w2 = d["weight2_score"].to_numpy().astype(float)
    qid, true = d["qid"].to_numpy(), d["is_true"].to_numpy()
    sc = np.abs(xc).mean() + 1e-9
    xcn = xc / sc
    w2s = (w2 - w2.mean()) / w2.std()
    rng = np.random.default_rng(0)
    fams = d.group_by("fam").agg(pl.col("qid").first())["fam"].to_list()
    ff = dict(zip(rng.permutation(fams), np.arange(len(fams)) % 5))
    fold = np.array([ff[f] for f in d["fam"].to_list()])
    out = {k: {} for k in ["W2", "F_sum", "F_w", "W2F", "W2Fw"]}
    wts = []
    for f in range(5):
        tr, te = fold != f, fold == f
        out["W2"].update(rr(w2[te], qid[te], true[te]))
        out["F_sum"].update(rr(fsum[te], qid[te], true[te]))
        w = fit(np.c_[np.zeros(tr.sum()), xcn[tr]], qid[tr], true[tr], 0.3)[1:]
        wts.append(w)
        out["F_w"].update(rr(xcn[te] @ w, qid[te], true[te]))
        a = fit(np.c_[w2s[tr], fsum[tr] / sc], qid[tr], true[tr], 0.0)
        out["W2F"].update(rr(np.c_[w2s[te], fsum[te] / sc] @ a, qid[te], true[te]))
        b = fit(np.c_[w2s[tr], xcn[tr]], qid[tr], true[tr], 0.3)
        out["W2Fw"].update(rr(np.c_[w2s[te], xcn[te]] @ b, qid[te], true[te]))
    wm = np.mean(wts, 0)
    rep["cell_weights_rel"] = sorted([(c, round(float(v / np.median(np.abs(wm))), 2)) for c, v in zip(cells, wm)],
                                     key=lambda t: -abs(t[1]))
    meta_q = d.group_by("qid").agg(pl.col("pool").first(), pl.col("fam").first())
    res = {}
    allq = q.select("qid", "pool", "fam")
    for pool in ["np", "e180", "pub"]:
        g = allq.filter(pl.col("pool") == pool)
        qs, fm = g["qid"].to_numpy(), g["fam"].to_numpy()
        v = {k: np.array([out[k].get(int(x), 0.0) for x in qs]) for k in out}
        ufam, inv = np.unique(fm, return_inverse=True)

        def ci(diff):
            bs = []
            for _ in range(2000):
                pick = rng.integers(0, len(ufam), len(ufam))
                wq = np.bincount(pick, minlength=len(ufam))[inv]
                bs.append((diff * wq).sum() / wq.sum())
            return [round(float(np.quantile(bs, .05)), 4), round(float(np.quantile(bs, .95)), 4)]

        res[pool] = {"n": len(qs), **{k: round(float(x.mean()), 4) for k, x in v.items()},
                     "F_w-F_sum": round(float((v["F_w"] - v["F_sum"]).mean()), 4),
                     "ci_F": ci(v["F_w"] - v["F_sum"]),
                     "W2Fw-W2F": round(float((v["W2Fw"] - v["W2F"]).mean()), 4),
                     "ci_W2": ci(v["W2Fw"] - v["W2F"])}
    board = {k: round(.75 * res["np"][k] + .14 * res["e180"][k] + .11 * res["pub"][k], 4)
             for k in ["F_w-F_sum", "W2Fw-W2F"]}
    rep.update(rr=res, board_mix=board, n_cells=len(cells),
               multi_cell_query_share=float(views.group_by("qid").agg(pl.col("cell").n_unique() > 1)["cell"].mean()))
    json.dump(rep, open(f"{OUT}/d2_report.json", "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ["rr", "board_mix", "n_cells", "multi_cell_query_share"]}, indent=0))
    print("weights", rep["cell_weights_rel"][:12])
    for r in rep["single_view_rr"]:
        print(r)


if __name__ == "__main__":
    main()
