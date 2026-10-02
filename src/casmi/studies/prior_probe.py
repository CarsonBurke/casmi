"""Predicted leaderboard score of the `casmi.submit --mode prior --gate-library T` probe.

The probe ranks candidates by database popularity alone and leaves queries with a near-identical
library spectrum (likely class 1) unanswered. On the eval pools it is simulated exactly, with the
library restricted as in the eval (withheld spectra and molecules removed). The prediction is
reported per pool and C2 obscurity level (`casmi.eval.report`): comparing the leaderboard result with
this table calibrates how well studied the hidden class-2 structures are.

    uv run python -m casmi.studies.prior_probe
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from casmi.data.splits import CLASS_MIX
from casmi.eval.report import query_weights, true_ranks, truth_literature
from casmi.metric import MAX_RANK
from casmi.rank import prior_score
from casmi.spectra import SpectrumStore
from casmi.studies.class_mix import best_library_similarity

ROOT = Path(__file__).resolve().parents[3]
GATES = (None, 0.6, 0.7, 0.8)
OBSCURITY = (0.0, 0.25, 0.5, 0.75, 1.0)


def main() -> None:
    queries = pl.read_parquet(ROOT / "data/splits/queries.parquet").with_row_index("qid").filter(
        pl.col("pool").is_in(["np", "pub"]))
    cands = (pl.scan_parquet(ROOT / "data/eval/candidates.parquet")
             .select("qid", "is_true", "pc_literature", "pc_patents", "pc_synonyms").collect()
             .join(queries.select("qid"), on="qid").with_columns(prior_score().alias("s")))
    corpus = SpectrumStore()
    usable = np.ones(len(corpus), bool)
    usable[np.load(ROOT / "data/splits/train_excluded_spectra.npy")] = False
    usable &= ~np.isin(corpus.mol_id, np.load(ROOT / "data/splits/train_excluded_mols.npy"))
    structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "mass"])
    lib = best_library_similarity(queries, corpus, corpus, usable, structures)

    ranks = true_ranks(cands, "s")
    rr = queries.select("qid", "pool", "cls").join(ranks, on="qid", how="left").join(lib.select("qid", "sim"), on="qid").with_columns(
        rr=pl.when(pl.col("rank") <= MAX_RANK).then(1.0 / pl.col("rank")).otherwise(0.0))
    lit = truth_literature(cands)
    rows = []
    for gate in GATES:
        g = rr.with_columns(rr=pl.col("rr") * (pl.col("sim") < gate if gate is not None else pl.lit(True)))
        answered = {c: g.filter(pl.col("cls") == c)["sim"].lt(gate if gate is not None else 2.0).mean() for c in CLASS_MIX}
        for a in OBSCURITY:
            w = query_weights(queries, lit, a, pools={"np": 1.0, "pub": 1.0})
            s = g.join(w, on="qid").group_by("pool").agg((pl.col("w") * pl.col("rr")).sum().alias("lb"))
            rows.append({"gate": gate, "obscurity": a, **dict(s.iter_rows()),
                         **{f"answered_{c}": v for c, v in answered.items()}})
    pl.Config.set_tbl_rows(40)
    print("predicted probe score (class-mix-weighted MRR; unanswered queries score 0):")
    print(pl.DataFrame(rows))


if __name__ == "__main__":
    main()
