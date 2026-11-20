"""Toy T-B domain: flavonoid truths (structure-defined), their queries, and every same-formula DB rival.

    python scripts/toys/discriminate/domain.py domain     # CPU: truths, tiers, rivals, in-class flags (8 workers)

Domain D is computed from structure: a corpus structure whose drawn graph holds one of the five class cores
(`CORES`: flavone (flavonols included), isoflavone, flavanone (dihydroflavonols included), chalcone,
dihydrochalcone). Widening tiers come from NPClassifier labels (`npclass_ik14.parquet`, LOTUS then COCONUT) of
structures outside D: S = superclass Flavonoids or Isoflavonoids, P = pathway Shikimates and Phenylpropanoids.

Rivals: every representative row of the truth's formula group in the 90.8M isomer store (`IsomerStore`), the
truth's own identity marked (`rows_of`, metric key). `core` flags each rival row with the cores it holds (RDKit once
per distinct rival row; kept in `rival_core.parquet`, keyed by store row).

Outputs in data/tmp/toys_20261119/discriminate/:
  truths.parquet   mol_id, key, smiles, formula, tier, core bits, npclass, truth store row, group, eval flag
  rivals.parquet   group, row (store rep rows of every group a truth needs), core bits, member, pc_literature
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
OUT = ROOT / "data/tmp/toys_20261119/discriminate"
NPCLASS = ROOT / "data/tmp/toys_20261119/npclass_ik14.parquet"
CORES = {
    "flavone": "O=c1cc(-c2ccccc2)oc2ccccc12",
    "isoflavone": "O=c1c(-c2ccccc2)coc2ccccc12",
    "flavanone": "O=C1CC(-c2ccccc2)Oc2ccccc21",
    "chalcone": "O=C(-[CX3;!R]=[CX3;!R]-c1ccccc1)-c1ccccc1",
    "dihydrochalcone": "O=C(-[CH2;!R]-[CH2;!R]-c1ccccc1)-c1ccccc1",
}
_Q = None


def _init():
    global _Q
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    _Q = [Chem.MolFromSmarts(s) for s in CORES.values()]


def _cores(chunk: list[str]) -> tuple[np.ndarray, dict]:
    from rdkit import Chem

    from casmi import usage

    out = np.zeros(len(chunk), np.uint8)
    for i, s in enumerate(chunk):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        for b, q in enumerate(_Q):
            if m.HasSubstructMatch(q):
                out[i] |= 1 << b
    return out, usage.process()


def cores(smiles: list[str], workers: int) -> tuple[np.ndarray, dict]:
    import multiprocessing as mp

    from casmi import usage

    chunks = [smiles[i:i + 2048] for i in range(0, len(smiles), 2048)]
    pool_usage = usage.Workers()
    with mp.get_context("forkserver").Pool(workers, _init) as pool:
        parts = []
        for bits, used in pool.imap(_cores, chunks):
            parts.append(bits)
            pool_usage.add(used)
    return (np.concatenate(parts) if parts else np.zeros(0, np.uint8)), pool_usage.report()


def domain(workers: int = 8) -> None:
    from casmi import usage
    from casmi.e2s.isomers import COCONUT, LOTUS, IsomerStore, _vector

    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    with usage.Scope() as scope:
        corpus = pl.read_parquet(ROOT / "data/corpus/structures.parquet",
                                 columns=["mol_id", "key", "smiles", "formula", "charge", "train_ik14s", "n_spectra"])
        corpus = corpus.filter(pl.col("charge") == 0)
        bits, used = cores(corpus["smiles"].to_list(), workers)
        report["corpus_cores"] = used
        corpus = corpus.with_columns(core=pl.Series(bits))
        npc = pl.read_parquet(NPCLASS)
        lab = (corpus.select("mol_id", "train_ik14s").explode("train_ik14s")
               .join(npc, left_on="train_ik14s", right_on="ik14").unique("mol_id", keep="first")
               .select("mol_id", "pw", "sc", "cl"))
        t = corpus.join(lab, on="mol_id", how="left")
        tier = (pl.when(pl.col("core") > 0).then(pl.lit("D"))
                .when(pl.col("sc").str.contains("Flavonoids")).then(pl.lit("S"))
                .when(pl.col("pw").str.contains("Shikimates")).then(pl.lit("P")).otherwise(None))
        t = t.with_columns(tier=tier).filter(pl.col("tier").is_not_null())
        evalq = pl.read_parquet(ROOT / "data/splits/queries.parquet", columns=["mol_id", "pool", "cls"])
        t = t.join(evalq.rename({"pool": "eval_pool", "cls": "eval_cls"}), on="mol_id", how="left")
        store = IsomerStore.open(unmasked=True)
        vec = [(_vector(f)) for f in t["formula"].to_list()]
        group = np.array([int(store.groups_of(v)[0]) if v is not None else -1 for v in vec], np.int64)
        row = store.rows_of(t["smiles"].to_list(), workers)
        t = t.with_columns(group=pl.Series(group), row=pl.Series(row),
                           n_rivals=pl.Series(np.where(group >= 0, store.group_rep[np.maximum(group, 0)], 0)))
        t = t.drop("train_ik14s").sort("mol_id")
        t.write_parquet(OUT / "truths.parquet")
        groups = np.unique(group[group >= 0])
        rows = np.concatenate([np.arange(store.group_off[g], store.group_off[g] + store.group_rep[g]) for g in groups])
        need_core = np.unique(np.concatenate([np.arange(store.group_off[g], store.group_off[g] + store.group_rep[g])
                                              for g in np.unique(t.filter(pl.col("tier") == "D")["group"].to_numpy())
                                              if g >= 0]))
        cbits, used = cores(store.smiles(need_core), workers)
        report["rival_cores"] = used
        core = np.zeros(len(rows), np.uint8)
        core[np.searchsorted(rows, need_core)] = cbits
        db_row = np.asarray(store.db_row[rows])
        import pyarrow.parquet as pq

        lit = pq.read_table(ROOT / "data/db/structures.parquet", columns=["pc_literature"])["pc_literature"]
        lit = lit.to_numpy()[db_row]  # one f64 column (0.7 GB), taken by row: no join against 91M rows
        rv = pl.DataFrame({"row": rows, "group": store.group_of(rows), "core": core, "core_read": np.isin(rows, need_core),
                           "member": (np.asarray(store.flags[rows]) & (COCONUT | LOTUS)) != 0,
                           "db_row": db_row.astype(np.uint32), "ik14": np.asarray(store.ik14[rows]).astype(str),
                           "pc_literature": lit})
        rv.write_parquet(OUT / "rivals.parquet")
        report.update(truths=t.group_by("tier").len().sort("tier").rows(), groups=len(groups), rival_rows=len(rows),
                      d_rival_rows_core_read=len(need_core), d_rivals_in_core=int((cbits > 0).sum()),
                      truth_in_db=t.group_by("tier").agg((pl.col("row") >= 0).mean()).sort("tier").rows(),
                      seconds=time.monotonic() - start, main=usage.process())
    report["scope"] = scope.report()
    (OUT / "domain.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    {"domain": domain}[sys.argv[1]]()
