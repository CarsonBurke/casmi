"""Does a donor's structural likeness to the truth explain the donor-bank PMI deficit? (CPU, archived reads only.)

    PYTHONPATH=src python scripts/dc2/donor_sim.py BANK_DERIVED PRIOR_READ OUT.json

For each eval query on its truth formula's rows: the truth's reciprocal rank under PMI_hat = q_cond - b_hat (the
donor bank, BANK_DERIVED) and under PMI = q_cond - q_prior (the formula-only read, PRIOR_READ), and the truth's
largest Morgan r2/2048 Tanimoto to the formula's donor structures (`donors/bank`). If subtracting a donor's score
removes the truth's genuine evidence when the donor resembles it, the bank's RR deficit grows with that similarity.
Reported per similarity bin, for same-formula donors only (`same` = 4) and for all.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[2]
SIDE = ROOT / "data/aligned/c2tables/v1/eval"
BANK = ROOT / "data/tmp/dc2_20261120/donors/bank/bank.parquet"
BINS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01)
RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(smiles: str):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return GEN.GetFingerprint(mol) if mol is not None else None


def truth_rr(t: pl.DataFrame, score: str) -> pl.DataFrame:
    truth = t.filter("is_true").group_by("qid").agg(ts=pl.col(score).max())
    return (t.filter(pl.col(score).is_finite()).join(truth, on="qid")
            .group_by("qid").agg(rank=1 + (pl.col(score) > pl.col("ts")).sum()
                                 + 0.5 * ((pl.col(score) == pl.col("ts")).sum() - 1))
            .select("qid", pl.when(pl.col("rank") <= 25).then(1 / pl.col("rank")).otherwise(0.0).alias(score)))


def main() -> None:
    bank_read, prior_read, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    pairs = (pl.read_parquet(SIDE / "pairs.parquet", columns=["qid", "drawing_id", "is_true", "truth_formula",
                                                              "formula", "issued_smiles"])
             .filter("truth_formula"))
    bank = pl.read_parquet(bank_read / "eval.parquet").select("qid", "drawing_id", pmi_hat=pl.col("q_cond") - pl.col("q_prior"))
    prior = pl.read_parquet(prior_read / "eval.parquet").select("qid", "drawing_id", pmi=pl.col("q_cond") - pl.col("q_prior"))
    t = pairs.join(bank, on=["qid", "drawing_id"]).join(prior, on=["qid", "drawing_id"])
    rr = truth_rr(t, "pmi_hat").join(truth_rr(t, "pmi"), on="qid")
    truths = t.filter("is_true").group_by("qid").agg(pl.col("formula").first(), pl.col("issued_smiles").first())
    smiles = dict(pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "smiles"]).iter_rows())
    b = pl.read_parquet(BANK).select("formula", "donor_key", "same_formula", "same")
    donors = {f: g for (f,), g in b.group_by("formula")}
    rows = []
    for qid, formula, smi in truths.iter_rows():
        f_t = fp(smi)
        g = donors.get(formula)
        if f_t is None or g is None:
            continue
        sims = [DataStructs.TanimotoSimilarity(f_t, f_d) for k in g["donor_key"] if (f_d := fp(smiles.get(k)))]
        if sims:
            rows.append((qid, max(sims), int(g["same"][0])))
    s = pl.DataFrame(rows, schema=["qid", "max_sim", "same"], orient="row").join(rr, on="qid")
    s = s.with_columns(d=pl.col("pmi_hat") - pl.col("pmi"),
                       bin=pl.col("max_sim").cut(list(BINS[1:-1]), left_closed=True))
    report = {}
    for name, block in (("same 4", s.filter(pl.col("same") == 4)), ("all", s)):
        cells = (block.group_by("bin").agg(queries=pl.len(), rr_bank=pl.col("pmi_hat").mean(),
                                           rr_prior=pl.col("pmi").mean(), delta=pl.col("d").mean())
                 .sort("bin"))
        rho = block.select(pl.corr("max_sim", "d", method="spearman")).item()
        report[name] = {"spearman_maxsim_vs_delta": rho, "queries": block.height,
                        "bins": [{k: (str(v) if k == "bin" else v) for k, v in r.items()} for r in cells.iter_rows(named=True)]}
        print(name, f"n={block.height} spearman(max_sim, RR_bank - RR_prior) = {rho:+.3f}")
        print(cells)
    out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
