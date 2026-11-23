"""S2-ft provenance audit (AGENTS.md, 03c42f7a): how well candidate-provenance variables predict the truth within a
list, in S2-ft's training lists against the board's (the S2o-nbL shortlist of the 250 np-example dev queries, the
board's candidate generator on the board's regime).

Within-list AUC of a variable v: P(v(truth) > v(rival)) + P(tie)/2 over the list's rivals, averaged over lists.
.5 = carries nothing; 1 = the variable alone picks the truth.

Training lists (contrastive, f844f216's recipe): a spectrum's truth against up to 15 same-formula decoys drawn
uniformly from its formula's rows of data/decoys/decoys.parquet, less the S2-ft training mask and its own key (AUC
over every eligible row = the expectation over draws), and against the batch's other structures (in-batch).
  - released: the 200 a fold arm releases (all 250 here), boosted 8 per batch;
  - general: 3,000 training structures drawn uniformly (what every arm and f844f216 train on);
  variables: decoy source corpus (a library structure; truths always are), NP-likeness (RDKit NP score).
  In-batch: NP-likeness of a released truth against general structures (a released spectrum's in-batch rivals).
Board lists: the shortlist rows of the 250 (eval_v2g pool columns): in_library, generated, in_coconut,
np_likeness, pc_literature.
usage: provenance.py OUT_JSON"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.studies.prior import np_scores

R = Path("/home/marvin/Documents/repositories/casmi")
D = R / "data"
CAP = 100  # decoy rows scored per list (uniform sample; the AUC is over the sample)


def auc(truth: float, rivals: np.ndarray) -> float:
    rivals = rivals[~np.isnan(rivals)]
    if np.isnan(truth) or not len(rivals):
        return float("nan")
    return float((rivals < truth).mean() + 0.5 * (rivals == truth).mean())


def summary(values) -> dict:
    v = np.array([x for x in values if not np.isnan(x)])
    return {"lists": len(v), "auc": round(float(v.mean()), 4) if len(v) else None,
            "se": round(float(v.std(ddof=1) / np.sqrt(len(v))), 4) if len(v) > 1 else None}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    rng = np.random.default_rng(0)
    folds = pl.read_parquet(D / "e2s/npft/v1/folds.parquet", columns=["mol_id", "metric_key", "formula", "smiles"])
    structures = pl.read_parquet(D / "corpus/structures.parquet", columns=["mol_id", "key", "smiles", "formula", "n_spectra"])
    splits = D / "tmp/bench_20261120/refit/whole-source-v2/inverse-prepared/splits"
    held = np.load(splits / "train_excluded_mols.npy")
    general = structures.filter(~pl.col("mol_id").is_in(held.tolist()) & (pl.col("n_spectra") > 0))
    general = general[np.sort(rng.choice(general.height, 3000, replace=False))]
    released = structures.filter(pl.col("mol_id").is_in(folds["mol_id"].implode()))
    manifest = json.loads((D / "tmp/inverse2_20261121/s2ft/masks/negative-identity.json").read_text())
    mask = np.load(R / manifest["sources"]["decoys"]["corrected_exclusion_mask"]["path"])
    decoys = pl.read_parquet(D / "decoys/decoys.parquet").with_row_index("row")
    decoys = decoys.filter(~pl.Series(mask))
    formulas = pl.concat([general["formula"], released["formula"]]).unique()
    decoys = decoys.filter(pl.col("formula").is_in(formulas.implode()))
    by_formula = {f: g for (f,), g in decoys.group_by("formula")}
    # sample decoy rows per list, then score NP-likeness once per distinct SMILES
    lists = {}
    for name, frame in (("released", released), ("general", general)):
        rows = []
        for m, key, smi, f in frame.select("mol_id", "key", "smiles", "formula").iter_rows():
            g = by_formula.get(f)
            if g is None:
                continue
            g = g.filter(pl.col("key") != key)
            if not g.height:
                continue
            if g.height > CAP:
                g = g[np.sort(rng.choice(g.height, CAP, replace=False))]
            rows.append((m, smi, g))
        lists[name] = rows
    smiles = set()
    for rows in lists.values():
        for _, smi, g in rows:
            smiles.add(smi); smiles.update(g["smiles"].to_list())
    smiles = sorted(smiles)
    print(f"scoring {len(smiles)} SMILES", flush=True)
    scores = np_scores(smiles, 8)
    score = dict(zip(smiles, scores["np_score"].to_list() if isinstance(scores, pl.DataFrame) else scores))
    report = {"training": {}, "board": {}}
    for name, rows in lists.items():
        src, nps, n_rows, corpus_share = [], [], [], []
        for _, smi, g in rows:
            is_corpus = (g["source"] == "corpus").to_numpy().astype(float)
            src.append(auc(1.0, is_corpus))
            nps.append(auc(score.get(smi, np.nan), np.array([score.get(s, np.nan) for s in g["smiles"].to_list()], float)))
            n_rows.append(g.height); corpus_share.append(is_corpus.mean())
        report["training"][name] = {"decoy_source_corpus": summary(src), "np_likeness": summary(nps),
                                    "median_eligible_decoys_capped": float(np.median(n_rows)),
                                    "corpus_share_of_decoys": round(float(np.mean(corpus_share)), 4)}
    rel = np.array([score.get(s, np.nan) for s in released["smiles"].to_list()], float)
    gen = np.array([score.get(s, np.nan) for s in general["smiles"].to_list()], float)
    report["training"]["in_batch_released_vs_general_np_likeness"] = summary([auc(t, gen) for t in rel])
    report["training"]["np_likeness_mean"] = {"released": float(np.nanmean(rel)), "general": float(np.nanmean(gen))}
    # board: S2o-nbL's shortlist of the 250
    cands = pl.read_parquet(D / "tmp/omnifull_20261120/readout/cands_omni-kin2.parquet", columns=["qid", "ik14"])
    row = np.load(D / "tmp/anatomy_20261120/s2/pool_row.npy")
    cols = ["qid", "is_true", "in_library", "generated", "in_coconut", "np_likeness", "pc_literature"]
    pool = pl.read_parquet(D / "eval_v2g/pool.parquet", columns=cols)[row]
    q = pl.read_parquet(D / "splits/queries.parquet", columns=["key", "cls"]).with_row_index("qid")
    q = q.join(pl.read_parquet(D / "e2s/npft/v1/folds.parquet", columns=["key"]), on="key")
    pool = pool.join(q.select(pl.col("qid").cast(pool["qid"].dtype), "cls"), on="qid")
    for scope, frame in (("all250", pool), *((c, pool.filter(pl.col("cls") == c)) for c in ("C1", "C2", "C3"))):
        res = {}
        for v in ("in_library", "generated", "in_coconut", "np_likeness", "pc_literature"):
            vals = []
            for (_,), g in frame.group_by("qid"):
                x = g[v].cast(pl.Float64).to_numpy()
                t = g["is_true"].to_numpy()
                if t.sum() != 1:
                    continue
                vals.append(auc(float(x[t][0]), x[~t]))
            res[v] = summary(vals)
        res["truth_shares"] = {v: round(float(frame.filter("is_true")[v].cast(pl.Float64).mean()), 4)
                               for v in ("in_library", "generated", "in_coconut")}
        res["rival_shares"] = {v: round(float(frame.filter(~pl.col("is_true"))[v].cast(pl.Float64).mean()), 4)
                               for v in ("in_library", "generated", "in_coconut")}
        report["board"][scope] = res
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    print(usage.process(), flush=True)
