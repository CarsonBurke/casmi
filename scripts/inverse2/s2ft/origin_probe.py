"""Structure-only origin probe (lead, e2bb4562): can a model tell the truth from its decoys by structure alone,
because truths are always corpus structures and most decoys database ones? If so, every inverse trained on these
lists can learn "the corpus-like structure wins" without the spectrum.

Lists: f844f216's training lists, contrastive recipe: a training structure (not held out, with spectra) against its
formula's rows of data/decoys/decoys.parquet under f844f216's training mask (negative-identity 262119f6), less its
own key; up to CAP rows per list, uniform.
Probe: LightGBM on Morgan bits (casmi.chem.morgan_fingerprints) plus structural descriptors (rings, aromatic rings,
fraction sp3, rotatable bonds, H donors/acceptors, TPSA, BertzCT, stereo centres written, NP score), label corpus (1)
vs db (0), over truths and decoys. Cross-fitted: four folds by formula (casmi.studies.prior.fold_of), so every list
is scored by a probe that never saw its formula.
Reads (within-list AUC, P(probe(truth) > probe(rival)) + ties/2, averaged over lists):
  - training: truth vs db decoys; truth vs corpus decoys (control: both corpus); truth vs all decoys as drawn;
  - board proxy: S2o-nbL's shortlist (the board's candidate generator) of dev queries, truth vs rivals, by pool and
    class, and by whether the truth is a PubChem row; the probe fit on every formula outside the query's fold.
usage: origin_probe.py OUT_JSON"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import morgan_fingerprints
from casmi.studies.prior import fold_of, np_scores

R = Path("/home/marvin/Documents/repositories/casmi")
D = R / "data"
CAP, N_LISTS, N_DEV_OTHER, BOARD_CAP, FOLDS = 50, 4000, 600, 100, 4
DESCRIPTORS = ["rings", "aromatic_rings", "fsp3", "rotatable", "hbd", "hba", "tpsa", "bertz", "stereo"]


def _descriptors(smiles: list[str]) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    out = np.full((len(smiles), len(DESCRIPTORS)), np.nan, np.float32)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        out[i] = (rdMolDescriptors.CalcNumRings(mol), rdMolDescriptors.CalcNumAromaticRings(mol),
                  rdMolDescriptors.CalcFractionCSP3(mol), rdMolDescriptors.CalcNumRotatableBonds(mol),
                  rdMolDescriptors.CalcNumHBD(mol), rdMolDescriptors.CalcNumHBA(mol), rdMolDescriptors.CalcTPSA(mol),
                  Descriptors.BertzCT(mol), s.count("@"))
    return out


def features(smiles: list[str]) -> np.ndarray:
    fp = np.unpackbits(morgan_fingerprints(smiles, 8).view(np.uint8), axis=1)
    parts = [smiles[i:i + 4096] for i in range(0, len(smiles), 4096)]
    with ProcessPoolExecutor(8) as ex:
        desc = np.concatenate(list(ex.map(_descriptors, parts)))
    nps = np_scores(smiles, 8)["np_score"].to_numpy().astype(np.float32)[:, None]
    return np.hstack([fp, desc, nps]).astype(np.float32)


def auc(truth: float, rivals: np.ndarray) -> float:
    if not len(rivals):
        return float("nan")
    return float((rivals < truth).mean() + 0.5 * (rivals == truth).mean())


def summary(values) -> dict:
    v = np.array([x for x in values if not np.isnan(x)])
    return {"lists": len(v), "auc": round(float(v.mean()), 4) if len(v) else None,
            "se": round(float(v.std(ddof=1) / np.sqrt(len(v))), 4) if len(v) > 1 else None}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    rng = np.random.default_rng(0)
    splits = D / "tmp/bench_20261120/refit/whole-source-v2/inverse-prepared/splits"
    held = np.load(splits / "train_excluded_mols.npy")
    structures = pl.read_parquet(D / "corpus/structures.parquet", columns=["mol_id", "key", "smiles", "formula", "n_spectra"])
    train = structures.filter(~pl.col("mol_id").is_in(held.tolist()) & (pl.col("n_spectra") > 0))
    base = json.loads((D / "tmp/bench_20261120/refit/whole-source-v2/inverse-prepared/negative-identity.json").read_text())
    mask = np.load(R / base["sources"]["decoys"]["corrected_exclusion_mask"]["path"])
    decoys = pl.read_parquet(D / "decoys/decoys.parquet").filter(~pl.Series(mask))
    formulas = decoys["formula"].unique().sort()
    formula_fold = dict(zip(formulas.to_list(), fold_of(np.arange(len(formulas))).tolist()))
    train = train.filter(pl.col("formula").is_in(formulas.implode()))
    train = train[np.sort(rng.choice(train.height, min(N_LISTS, train.height), replace=False))]
    by_formula = {f: g for (f,), g in decoys.filter(pl.col("formula").is_in(train["formula"].unique().implode()))
                  .group_by("formula")}
    rows = []  # (list, role, smiles, formula, corpus): role 0 truth, 1 decoy
    for li, (key, smi, f) in enumerate(train.select("key", "smiles", "formula").iter_rows()):
        g = by_formula[f].filter(pl.col("key") != key)
        if not g.height:
            continue
        if g.height > CAP:
            g = g[np.sort(rng.choice(g.height, CAP, replace=False))]
        rows.append((li, 0, smi, f, 1))
        rows += [(li, 1, s, f, int(src == "corpus")) for s, src in g.select("smiles", "source").iter_rows()]
    lists = pl.DataFrame(rows, schema=["list", "role", "smiles", "formula", "corpus"], orient="row")
    lists = lists.with_columns(fold=pl.col("formula").replace_strict(formula_fold, return_dtype=pl.Int64))
    print(f"{lists['list'].n_unique()} lists, {lists.height} rows, corpus share of decoys "
          f"{lists.filter(pl.col('role') == 1)['corpus'].mean():.3f}", flush=True)
    # board proxy: shortlist rows of the 250 np-examples and a uniform draw of other dev queries
    cands = pl.read_parquet(D / "tmp/omnifull_20261120/readout/cands_omni-kin2.parquet", columns=["qid"])
    row = np.load(D / "tmp/anatomy_20261120/s2/pool_row.npy")
    pool = pl.read_parquet(D / "eval_v2g/pool.parquet", columns=["qid", "smiles", "formula", "is_true", "in_pubchem",
                                                                  "in_library", "generated"])[row]
    q = pl.read_parquet(D / "splits/queries.parquet", columns=["key", "pool", "cls"]).with_row_index("qid")
    np250 = q.join(pl.read_parquet(D / "e2s/npft/v1/folds.parquet", columns=["key"]), on="key")["qid"]
    others = pool.filter(~pl.col("qid").is_in(np250.implode()))["qid"].unique().sort()
    keep = pl.concat([np250.cast(pool["qid"].dtype), pl.Series(rng.choice(others.to_numpy(), N_DEV_OTHER, replace=False)).cast(pool["qid"].dtype)])
    board = pool.filter(pl.col("qid").is_in(keep.implode()))
    board = board.join(q.select(pl.col("qid").cast(pool["qid"].dtype), "pool", "cls"), on="qid")
    board = board.with_columns(np250=pl.col("qid").is_in(np250.cast(pool["qid"].dtype).implode()),
                               r=pl.int_range(pl.len()).shuffle(seed=0).over("qid"))
    board = board.filter(pl.col("is_true") | (pl.col("r") < BOARD_CAP))
    board = board.with_columns(fold=pl.col("formula").replace_strict(formula_fold, default=-1, return_dtype=pl.Int64))
    board = board.with_columns(fold=pl.when(pl.col("fold") >= 0).then("fold")
                               .otherwise(pl.col("formula").hash(0) % FOLDS).cast(pl.Int64))
    print(f"board proxy {board['qid'].n_unique()} queries, {board.height} rows", flush=True)
    X = features(lists["smiles"].to_list())
    Xb = features(board["smiles"].to_list())
    y = lists["corpus"].to_numpy()
    p, pb = np.full(len(y), np.nan), np.full(board.height, np.nan)
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 50,
              "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "num_threads": 8}
    fold, bfold = lists["fold"].to_numpy(), board["fold"].to_numpy()
    for k in range(FOLDS):
        fit = fold != k
        model = lgb.train(params, lgb.Dataset(X[fit], y[fit]), num_boost_round=400)
        p[~fit] = model.predict(X[~fit])
        pb[bfold == k] = model.predict(Xb[bfold == k])
    lists = lists.with_columns(p=pl.Series(p))
    board = board.with_columns(p=pl.Series(pb))
    report = {"training": {}, "board": {}, "rows": lists.height, "lists": int(lists["list"].n_unique())}
    vs = {"db": [], "corpus": [], "all": []}
    for (_,), g in lists.group_by("list"):
        t = float(g.filter(pl.col("role") == 0)["p"][0])
        d = g.filter(pl.col("role") == 1)
        vs["db"].append(auc(t, d.filter(pl.col("corpus") == 0)["p"].to_numpy()))
        vs["corpus"].append(auc(t, d.filter(pl.col("corpus") == 1)["p"].to_numpy()))
        vs["all"].append(auc(t, d["p"].to_numpy()))
    report["training"] = {f"truth_vs_{k}": summary(v) for k, v in vs.items()}
    from sklearn.metrics import roc_auc_score
    report["training"]["row_auc_corpus_vs_db"] = round(float(roc_auc_score(y, p)), 4)

    def board_auc(frame: pl.DataFrame) -> dict:
        vals = []
        for (_,), g in frame.group_by("qid"):
            t = g.filter("is_true")
            if t.height != 1:
                continue
            vals.append(auc(float(t["p"][0]), g.filter(~pl.col("is_true"))["p"].to_numpy()))
        return summary(vals)

    report["board"]["np250"] = board_auc(board.filter("np250"))
    for c in ("C1", "C2", "C3"):
        report["board"][f"np250_{c}"] = board_auc(board.filter(pl.col("np250") & (pl.col("cls") == c)))
    report["board"]["dev_other"] = board_auc(board.filter(~pl.col("np250")))
    truth = board.filter("is_true").select("qid", truth_pubchem="in_pubchem", truth_library="in_library",
                                           truth_generated="generated")
    board = board.join(truth, on="qid")
    for v in ("truth_pubchem", "truth_library", "truth_generated"):
        for val in (True, False):
            report["board"][f"{v}={val}"] = board_auc(board.filter(pl.col(v) == val))
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    print(usage.process(), flush=True)
