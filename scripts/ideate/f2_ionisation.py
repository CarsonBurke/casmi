"""F2: does the bag's ionisation outcome (which polarities and adducts formed) separate same-formula rivals?

Record: docs/experiments/2026-11-23_ideate_selection-and-ionisation-falsifiers.md (F2). CPU only, no network.

Labels per molecule come from the competition train file's Enveda rows (enveda-180, enveda-np-examples). A LightGBM
per label maps structure (Morgan r2 counts, acid/base SMARTS counts, a few RDKit descriptors) to P(label); it is
trained on Enveda-180 molecules with every evaluation truth excluded. A candidate's pattern score is the log
likelihood of the query's observed labels. Read: label AUC on held-out truths, truth-vs-rival AUC inside the top
100 W1+2q rows, and cross-fitted RR@25 of weight2_score + lambda * pattern against weight2_score alone.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import polars as pl
import scipy.sparse as sp

from casmi.compile_cache import grant
from casmi.usage import Scope, process

ROOT = "/home/marvin/Documents/repositories/casmi"
OUT = f"{ROOT}/data/tmp/ideate_20261123"
TOP = 100
NBITS = 2048
N_TRAIN = 60_000
LABELS = ["pos", "neg", "na", "multimer", "formate", "nh4"]
SMARTS = {
    "cooh": "[CX3](=O)[OX2H1,OX1-]",
    "phenol": "[OX2H]c",
    "enol": "[OX2H][CX3]=[CX3]",
    "sulf": "[SX4](=O)(=O)[OX2H1,OX1-]",
    "phos": "P(=O)[OX2H1,OX1-]",
    "tetrazole": "c1nn[nH]n1",
    "imide": "C(=O)[NH]C(=O)",
    "sulfonamide_nh": "S(=O)(=O)[NH]",
    "amine_aliph": "[NX3;H2,H1,H0;!$(NC=[O,S,N]);!$(N-a);!$(N-[SX4]);!$(N#*);!$(N=*)]",
    "aniline": "[NX3;H2,H1;!$(NC=O)]c",
    "pyridine_n": "[nX2;r6]",
    "imidazole": "c1cnc[nH]1",
    "amidine": "[NX3][CX3]=[NX2]",
    "quat_n": "[NX4+]",
    "amide": "C(=O)[NX3]",
    "ester": "[CX3](=O)[OX2][#6]",
    "oh_aliph": "[OX2H][CX4]",
    "glycoside": "[CX4]([OX2][#6])[OX2][CX4]",
    "nitro": "[N+](=O)[O-]",
    "carbonyl": "[CX3]=O",
}


def featurise(smiles: list[str]) -> tuple[list, np.ndarray]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    pats = [Chem.MolFromSmarts(s) for s in SMARTS.values()]
    fps, dense = [], np.full((len(smiles), len(pats) + 8), np.nan, dtype=np.float32)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            fps.append({})
            continue
        fps.append(dict(gen.GetCountFingerprint(m).GetNonzeroElements()))
        dense[i, :len(pats)] = [len(m.GetSubstructMatches(p)) for p in pats]
        dense[i, len(pats):] = [Crippen.MolLogP(m), rdMolDescriptors.CalcTPSA(m), rdMolDescriptors.CalcNumHBD(m),
                                rdMolDescriptors.CalcNumHBA(m), m.GetNumHeavyAtoms(),
                                rdMolDescriptors.CalcFractionCSP3(m), Chem.GetFormalCharge(m),
                                Descriptors.NumAromaticRings(m)]
    return fps, dense


def matrix(smiles: list[str], workers: int) -> sp.csr_matrix:
    chunks = [smiles[i:i + 2000] for i in range(0, len(smiles), 2000)]
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(featurise, chunks))
    fps = [f for p in parts for f in p[0]]
    dense = np.concatenate([p[1] for p in parts])
    rows, cols, vals = [], [], []
    for i, f in enumerate(fps):
        for k, v in f.items():
            rows.append(i)
            cols.append(k)
            vals.append(v)
    fp = sp.csr_matrix((np.asarray(vals, np.float32), (rows, cols)), shape=(len(smiles), NBITS))
    return sp.hstack([fp, sp.csr_matrix(np.nan_to_num(dense, nan=-1.0))]).tocsr()


def bag_labels(lib: list[str]) -> pl.DataFrame:
    t = (pl.scan_parquet(f"{ROOT}/data/raw/competition/train.parquet")
         .filter(pl.col("ingest_lib").is_in(lib))
         .select("ingest_lib", "inchikey14", "normalized_smiles", "ionization_mode", "adduct")
         .collect())
    a = pl.col("adduct")
    return (t.group_by("ingest_lib", "inchikey14")
            .agg(pl.col("normalized_smiles").first().alias("smiles"),
                 (pl.col("ionization_mode") == "positive").any().alias("pos"),
                 (pl.col("ionization_mode") == "negative").any().alias("neg"),
                 a.str.contains(r"\+Na\]|\+K\]").any().alias("na"),
                 a.str.starts_with("[2M").any().alias("multimer"),
                 a.str.contains("CH2O2|HCOO").any().alias("formate"),
                 a.str.contains("NH4").any().alias("nh4"),
                 pl.len().alias("n_spec")))


def rr_at(score: np.ndarray, qid: np.ndarray, true: np.ndarray) -> dict:
    out = {}
    order = np.lexsort((-score, qid))
    q, t = qid[order], true[order]
    starts = np.r_[0, np.flatnonzero(np.diff(q)) + 1]
    rank = np.arange(len(q)) - np.repeat(starts, np.diff(np.r_[starts, len(q)]))
    for qq, rk in zip(q[t], rank[t]):
        out[int(qq)] = 1.0 / (rk + 1) if rk < 25 else 0.0
    return out


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    r = allv.argsort().argsort().astype(float) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    scope = Scope()
    workers = max(1, len(grant()))
    rng = np.random.default_rng(0)
    labels = bag_labels(["enveda-180", "enveda-np-examples"])
    queries = pl.read_parquet(f"{ROOT}/data/eval_lists/v1/queries.parquet",
                              columns=["qid", "pool", "cls", "key", "smiles"])
    evq = queries.filter(pl.col("pool").is_in(["np", "e180"]))
    # Query labels: the truth molecule's Enveda bag in its own library (np -> np-examples, e180 -> enveda-180).
    lib_of = {"np": "enveda-np-examples", "e180": "enveda-180"}
    evq = evq.with_columns(pl.col("pool").replace_strict(lib_of).alias("ingest_lib"))
    qlab = evq.join(labels.drop("smiles"), left_on=["ingest_lib", "key"], right_on=["ingest_lib", "inchikey14"],
                    how="left")
    print("query label coverage", qlab.group_by("pool").agg(pl.col("pos").is_not_null().mean()).to_dicts(),
          flush=True)
    excluded = set(queries["key"].to_list())
    train = (labels.filter((pl.col("ingest_lib") == "enveda-180") & ~pl.col("inchikey14").is_in(excluded)
                           & pl.col("smiles").is_not_null()))
    train = train[rng.choice(train.height, min(N_TRAIN, train.height), replace=False)]
    rows = (pl.scan_parquet(f"{ROOT}/data/eval_lists/v1/rows.parquet")
            .filter((pl.col("source") == "listed") & pl.col("is_key_rep").fill_null(False))
            .select("qid", "metric_key", "issued_smiles", "weight2_score", "is_true")
            .join(evq.select("qid", "pool", "cls").lazy(), on="qid")
            .sort(["qid", "weight2_score"], descending=[False, True])
            .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("r"))
            .filter(pl.col("r") <= TOP).collect())
    print("rows", rows.shape, process(), flush=True)
    xtr = matrix(train["smiles"].to_list(), workers)
    xc = matrix(rows["issued_smiles"].fill_null("").to_list(), workers)
    print("features", xtr.shape, xc.shape, process(), flush=True)
    pc = {}
    for lab in LABELS:
        y = train[lab].to_numpy().astype(np.float32)
        model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=20,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.5, n_jobs=workers,
                                   verbose=-1)
        model.fit(xtr, y)
        pc[lab] = np.clip(model.predict_proba(xc)[:, 1], 1e-4, 1 - 1e-4)
        print("fit", lab, round(float(y.mean()), 3), process(), flush=True)
    rows = rows.with_columns([pl.Series(f"p_{k}", v) for k, v in pc.items()])
    rows = rows.join(qlab.select("qid", *[pl.col(k).alias(f"y_{k}") for k in LABELS]), on="qid", how="left")
    rows.write_parquet(f"{OUT}/f2_rows.parquet")
    report = {"n_train": train.height, "train_rates": {k: float(train[k].mean()) for k in LABELS}}
    # Pattern score: log likelihood of the query's observed labels.
    ll = np.zeros(rows.height)
    for k in LABELS:
        y = rows[f"y_{k}"].to_numpy().astype(float)
        p = rows[f"p_{k}"].to_numpy()
        ll += np.where(np.isnan(y), 0.0, y * np.log(p) + (1 - y) * np.log(1 - p))
    rows = rows.with_columns(pl.Series("pattern", ll))
    for pool in ["np", "e180"]:
        d = rows.filter((pl.col("pool") == pool) & pl.col("y_pos").is_not_null())
        tr = d.filter(pl.col("is_true"))
        res = {"queries": d["qid"].n_unique(), "truth_listed_top100": tr.height}
        res["label_auc_truth"] = {k: auc(tr.filter(pl.col(f"y_{k}"))[f"p_{k}"].to_numpy(),
                                         tr.filter(~pl.col(f"y_{k}"))[f"p_{k}"].to_numpy()) for k in LABELS}
        # Within-query truth-vs-rival AUC of the pattern score (ties count half).
        wins = []
        for _, g in d.filter(pl.col("qid").is_in(tr["qid"])).group_by("qid"):
            t = g.filter(pl.col("is_true"))["pattern"].to_numpy()
            r = g.filter(~pl.col("is_true"))["pattern"].to_numpy()
            if len(t) and len(r):
                wins.append(((t[0] > r).sum() + 0.5 * (t[0] == r).sum()) / len(r))
        res["truth_vs_rival_auc"] = float(np.mean(wins))
        qid = d["qid"].to_numpy()
        true = d["is_true"].to_numpy()
        w2 = d["weight2_score"].to_numpy()
        pat = d["pattern"].to_numpy()
        res["w2_sd_within_q"] = float(d.group_by("qid").agg(pl.col("weight2_score").std())["weight2_score"].median())
        uq = np.unique(qid)
        fold = {q: i % 5 for i, q in enumerate(rng.permutation(uq))}
        fq = np.array([fold[q] for q in qid])
        grid = [0, .05, .1, .2, .3, .5, .75, 1, 1.5, 2, 3]
        base = rr_at(w2, qid, true)
        cross = {}
        chosen = []
        for f in range(5):
            trm = fq != f
            best = max(grid, key=lambda lam: sum(rr_at(w2[trm] + lam * pat[trm], qid[trm], true[trm]).values()))
            chosen.append(best)
            cross.update(rr_at(w2[~trm] + best * pat[~trm], qid[~trm], true[~trm]))
        qs = uq
        b = np.array([base.get(q, 0.0) for q in qs])
        c = np.array([cross.get(q, 0.0) for q in qs])
        boot = [np.mean((c - b)[rng.integers(0, len(qs), len(qs))]) for _ in range(2000)]
        res.update(rr_base=float(b.mean()), rr_cross=float(c.mean()), gain=float((c - b).mean()),
                   gain_ci90=[float(np.quantile(boot, .05)), float(np.quantile(boot, .95))], lambdas=chosen,
                   by_lambda={str(lam): float(np.mean([v for v in rr_at(w2 + lam * pat, qid, true).values()]
                                                      + [0.0] * (len(qs) - len(base)))) for lam in grid})
        report[pool] = res
        print(pool, json.dumps(res), flush=True)
    report["usage"] = scope.report()
    json.dump(report, open(f"{OUT}/f2_report.json", "w"), indent=1)
    print("done", process(), file=sys.stderr)


if __name__ == "__main__":
    main()
