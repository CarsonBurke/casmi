"""T-P panels: truths, their same-formula database rivals (every other identity of the formula group), Tanimoto,
relation and toy-observe's confusion probability for the rivals a spectrum may confuse (Tanimoto > .3).

Panels (`panel`):
- X  np-ex: the 250 enveda-np-examples truths of toy-observe (popular; reference to its numbers).
- L  listed, unpopular, unmeasured: catalogue natural products (COCONUT | LOTUS) with no PubChem literature and no
     corpus spectra; sampled uniformly. Structure-only priors score the truth as if it were unlisted.
- M  measured natural products: corpus structures that are catalogue natural products (not np-ex truths); all with
     literature <= 10, plus a sample above, so popularity can be matched.
- N  novel_z clean z (K1's 685 queries): measured structures the database lacks, series held out from the writer.

Output (data/tmp/toys_20261119/prior/): queries.parquet (q = panel index, one row per truth), rivals.parquet (q,
row, tan, rival flags and popularity, and for tan > .3 relation/band/p1/pm). Integer keys only: store rows and
corpus mol ids; the only SMILES read are those the relation annotation needs (`observe.annotate`, a keyed cache).

    PYTHONPATH=src:scripts/toys/observe python scripts/toys/prior/panels.py
"""

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.e2s.isomers import IsomerStore
from casmi.studies import observe as ob
from casmi.studies import prior as pr
from casmi.usage import Scope, process

OUT = "data/tmp/toys_20261119/prior/"
OBS = "data/tmp/toys_20261119/observe/"
N_L, N_M_HI, N_M_LO = 4000, 1000, 4000
BANDS = [0.3, 0.5, 0.7, 0.85]
LAB = ["<.3", ".3-.5", ".5-.7", ".7-.85", ">=.85"]


def db_columns(db_rows: np.ndarray) -> dict[str, np.ndarray]:
    """Popularity and provenance of database rows, one column read at a time and gathered."""
    out = {}
    f = pq.ParquetFile("data/db/structures.parquet")
    for c, dt in (
        ("pc_literature", np.float32),
        ("cid", np.int64),
        ("lotus_organisms", np.int32),
        ("coconut_organisms", np.int32),
    ):
        col = f.read(columns=[c]).column(0)
        a = col.to_numpy(zero_copy_only=False)
        a = a[db_rows]
        out[c] = np.nan_to_num(a.astype(np.float64), nan=0.0 if c != "cid" else -1).astype(dt)
        del col
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    s = IsomerStore(unmasked=True)
    flags = np.asarray(s.flags)
    ident = s.ident
    an = s.anchors
    own = np.asarray(an.own)
    is_np = (flags & pr.NP_FLAGS) > 0

    # --- truths -------------------------------------------------------------------------------------------------
    T = []
    x = pl.read_parquet(OBS + "npex_truths.parquet")
    T.append(pl.DataFrame({"panel": "X", "qid": x["qid"].cast(pl.Int64), "t_row": x["t_row"], "t_mol": -1}))
    npex_rows = set(x["t_row"].to_list())

    reps = np.flatnonzero(is_np & (np.asarray(ident) == np.arange(len(ident), dtype=ident.dtype)))
    g = s.group_of(reps)
    reps = reps[s.group_rep[g] >= 2]
    corpus_rows = np.unique(own[own >= 0])
    cols = db_columns(np.asarray(s.db_row)[reps])
    lit = cols["pc_literature"]
    cand_l = reps[(lit == 0) & ~np.isin(reps, corpus_rows)]
    pick = np.sort(rng.choice(cand_l, N_L, replace=False))
    T.append(pl.DataFrame({"panel": "L", "qid": pick, "t_row": pick, "t_mol": -1}))

    mols = np.flatnonzero(own >= 0)
    mols = mols[is_np[own[mols]] & (np.asarray(ident)[own[mols]] == own[mols])]
    mols = mols[~np.isin(own[mols], list(npex_rows))]
    mols = mols[s.group_rep[s.group_of(own[mols])] >= 2]
    mlit = db_columns(np.asarray(s.db_row)[own[mols]])["pc_literature"]
    lo, hi = mols[mlit <= 10], mols[mlit > 10]
    lo = np.sort(rng.choice(lo, min(N_M_LO, len(lo)), replace=False))
    hi = np.sort(rng.choice(hi, min(N_M_HI, len(hi)), replace=False))
    m = np.concatenate([lo, hi])
    T.append(pl.DataFrame({"panel": "M", "qid": m, "t_row": own[m], "t_mol": m}))

    k1 = pl.read_parquet(
        "data/tmp/aligned_20261116/agents/objective/k1b_rows.parquet", columns=["qid", "pool"]
    )
    nq = k1["qid"].cast(pl.Int64).to_numpy()
    assert (own[nq] < 0).all(), "a novel_z truth the store holds"
    T.append(pl.DataFrame({"panel": "N", "qid": nq, "t_row": -1, "t_mol": nq}))
    T = [t.select(pl.col("panel"), pl.col("qid", "t_row", "t_mol").cast(pl.Int64)) for t in T]
    Q = pl.concat(T).with_row_index("q")
    t_row, t_mol = Q["t_row"].to_numpy(), Q["t_mol"].to_numpy()
    t_group = np.where(
        t_row >= 0, s.group_of(np.maximum(t_row, 0)), np.asarray(an.group)[np.maximum(t_mol, 0)]
    )
    assert (t_group >= 0).all()
    t_fp = np.where(
        (t_row >= 0)[:, None], np.asarray(s.fp[np.maximum(t_row, 0)]), np.asarray(an.fp)[np.maximum(t_mol, 0)]
    )
    print(f"truths {Q.group_by('panel').len().sort('panel').rows()} ({time.time() - t0:.0f} s)", flush=True)

    # --- windows ------------------------------------------------------------------------------------------------
    off, rows, tan = pr.window(s.fp, s.group_off, s.group_rep, t_fp, t_group, t_row)
    q = np.repeat(np.arange(len(Q)), np.diff(off))
    # a rival that is the truth under the metric (another identity of its formula and skeleton with its key)
    tr = t_row[q]
    same = (tr >= 0) & (np.asarray(s.skel)[rows] == np.asarray(s.skel)[np.maximum(tr, 0)])
    if same.any():
        a = s.metric_keys(rows[same])
        b = s.metric_keys(tr[same])
        dup = np.zeros(len(rows), bool)
        dup[np.flatnonzero(same)[a == b]] = True
        print("metric-key twins of truths dropped:", int(dup.sum()), flush=True)
        keep = ~dup
        q, rows, tan = q[keep], rows[keep], tan[keep]
    print(f"rivals {len(rows):,} ({time.time() - t0:.0f} s)", flush=True)

    # --- relation for the confusable -------------------------------------------------------------------------------
    conf = tan > 0.3  # toy-observe bands are right-closed: (.3, .5] is the first confusable band
    cq, cr = q[conf], rows[conf]
    smi_r = s.smiles(np.unique(cr))
    r_of = dict(zip(np.unique(cr).tolist(), smi_r, strict=True))
    corpus = pl.read_parquet("data/corpus/structures.parquet", columns=["mol_id", "smiles"])
    c_smi = dict(zip(corpus["mol_id"].to_list(), corpus["smiles"].to_list(), strict=True))
    t_smi = [
        s.smiles([r])[0] if r >= 0 else c_smi[mm]
        for r, mm in zip(t_row.tolist(), t_mol.tolist(), strict=True)
    ]
    ann = ob.annotate(sorted(set(smi_r) | set(t_smi)), workers=8)
    rec = {r["smiles"]: r for r in ann.iter_rows(named=True)}
    rel = []
    for qq, rr in zip(cq.tolist(), cr.tolist(), strict=True):
        a, b = rec.get(t_smi[qq]), rec.get(r_of[rr])
        rel.append(ob.relation(a, b) if a and b and a["family"] and b["family"] else None)
    print(f"annotated {len(rec):,} ({time.time() - t0:.0f} s)", flush=True)

    # --- tables -------------------------------------------------------------------------------------------------
    pt = pl.read_parquet(OUT + "ptable.parquet").select("relation", "band", "p1", "pm")
    R = pl.DataFrame({"q": q.astype(np.int32), "row": rows, "tan": tan})
    R = R.with_columns(band=pl.col("tan").cut(BANDS, labels=LAB).cast(pl.String))
    C = pl.DataFrame({"q": cq.astype(np.int32), "row": cr, "relation": pl.Series(rel, dtype=pl.String)})
    R = R.join(C, on=["q", "row"], how="left", maintain_order="left")
    R = R.with_columns(relation=pl.when(pl.col("tan") > 0.3).then(pl.col("relation").fill_null("skeletal")))
    R = R.join(pt, on=["relation", "band"], how="left", maintain_order="left").with_columns(
        pl.col("p1", "pm").fill_null(0.0)
    )
    rc = db_columns(np.asarray(s.db_row)[rows])
    R = R.with_columns(
        np=pl.Series(is_np[rows]),
        coconut=pl.Series((flags[rows] & 2) > 0),
        lotus=pl.Series((flags[rows] & 4) > 0),
        lit=pl.Series(rc["pc_literature"]),
        cid=pl.Series(rc["cid"]),
        np_likeness=pl.Series(np.asarray(s.np_likeness)[rows]),
    )
    tc = db_columns(np.asarray(s.db_row)[np.maximum(t_row, 0)])
    Q = Q.with_columns(
        group=pl.Series(t_group),
        n_riv=pl.Series(np.bincount(q, minlength=len(Q))),
        n_conf=pl.Series(np.bincount(cq, minlength=len(Q))),
        lit=pl.Series(np.where(t_row >= 0, tc["pc_literature"], 0.0)),
        cid=pl.Series(np.where(t_row >= 0, tc["cid"], -1)),
        lotus_org=pl.Series(np.where(t_row >= 0, tc["lotus_organisms"], 0)),
        coconut_org=pl.Series(np.where(t_row >= 0, tc["coconut_organisms"], 0)),
        t_np=pl.Series(np.where(t_row >= 0, is_np[np.maximum(t_row, 0)], False)),
        t_smiles=pl.Series(t_smi),
    )
    Q = Q.join(
        k1.select(pl.col("qid").cast(pl.Int64), pl.col("pool")), on="qid", how="left", maintain_order="left"
    )
    Q = Q.with_columns(pool=pl.when(pl.col("panel") == "N").then("pool"))
    Q.write_parquet(OUT + "queries.parquet")
    R.write_parquet(OUT + "rivals.parquet")
    np.save(OUT + "t_fp.npy", t_fp)
    print(
        Q.group_by("panel")
        .agg(
            pl.len(),
            pl.col("n_riv").median().alias("riv_med"),
            pl.col("n_conf").median().alias("conf_med"),
            pl.col("lit").median(),
        )
        .sort("panel")
    )


if __name__ == "__main__":
    with Scope() as scope:
        main()
    rep = {"scope": scope.report(), "main": process()}
    Path(OUT + "panels_usage.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
