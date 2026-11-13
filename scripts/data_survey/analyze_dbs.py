"""Coverage value of newly allowed structure DBs relative to data/db/structures.parquet.

    uv run python -I scripts/data_survey/analyze_dbs.py --external data/db/external \
        --structures data/db/structures.parquet --train data/raw/competition/train.parquet \
        --queries data/splits/queries.parquet --out <json>

Identity is the InChIKey first block computed by RDKit (the key structures.parquet and competition train use).
Only structures passing the structure-DB admission rules count as candidates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import polars as pl
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
SOURCES = ("npatlas", "hmdb", "chebi", "lipidmaps")


def load_external(d: Path) -> pl.DataFrame:
    frames = []
    for s in SOURCES:
        files = sorted(d.glob(f"{s}.parquet")) or sorted(d.glob(f"{s}.*of*.parquet"))
        if files:
            frames.append(pl.concat([pl.read_parquet(f, columns=["source", "source_id", "smiles", "ik14", "metric_key",
                                                                  "formula", "mono", "admissible"]) for f in files]))
    return pl.concat(frames)


def ik14(smiles: str) -> str | None:
    m = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", type=Path, required=True)
    ap.add_argument("--structures", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ext_all = load_external(args.external)
    raw_counts = ext_all.group_by("source").agg(rows=pl.len(), parsed=pl.col("ik14").is_not_null().sum(),
                                                admissible=pl.col("admissible").sum())
    ext = ext_all.filter("admissible").unique(["source", "ik14"])
    keys = ext.select("ik14").unique()

    con = duckdb.connect()
    con.execute("SET threads=8; SET memory_limit='12GB'")
    con.register("keys", keys.to_arrow())
    cur = con.execute(f"""
        SELECT s.ik14, s.in_pubchem, s.in_coconut, s.in_lotus FROM read_parquet('{args.structures}') s
        JOIN keys USING (ik14)""").pl()
    ext = ext.join(cur, on="ik14", how="left").with_columns(in_current=pl.col("in_pubchem").is_not_null())

    report: dict = {"raw": {r["source"]: r for r in raw_counts.to_dicts()}}
    per = ext.group_by("source").agg(
        unique_ik14=pl.len(), in_current=pl.col("in_current").sum(),
        new_vs_current=(~pl.col("in_current")).sum(),
        in_pubchem=pl.col("in_pubchem").fill_null(False).sum(),
        np_db=(pl.col("in_coconut") | pl.col("in_lotus")).fill_null(False).sum())
    report["per_source"] = {r["source"]: r for r in per.to_dicts()}
    new = ext.filter(~pl.col("in_current"))
    only = new.group_by("ik14").agg(pl.col("source").unique()).filter(pl.col("source").list.len() == 1).explode("source")
    report["new_unique_to_source"] = dict(only.group_by("source").len().iter_rows())
    newu = new.unique("ik14")
    report["union"] = {"unique_ik14": ext["ik14"].n_unique(), "new_vs_current": newu.height}

    # Pool growth: new structures per formula against current per-formula pool sizes.
    nf = newu.group_by("formula").agg(n_new=pl.len())
    con.register("nf", nf.to_arrow())
    cf = con.execute(f"""
        SELECT s.formula, count(*) AS n_cur FROM read_parquet('{args.structures}') s
        JOIN nf USING (formula) GROUP BY 1""").pl()
    nf = nf.join(cf, on="formula", how="left").with_columns(pl.col("n_cur").fill_null(0))
    report["pool_growth"] = {
        "formulas_touched": nf.height,
        "formulas_new_entirely": int((nf["n_cur"] == 0).sum()),
        "new_per_formula_median": float(nf["n_new"].median()),
        "new_per_formula_max": int(nf["n_new"].max()),
        "top_formulas": nf.sort("n_new", descending=True).head(10).rows(),
    }
    per_src_growth = {}
    for s in SOURCES:
        x = new.filter(pl.col("source") == s).group_by("formula").agg(n_new=pl.len())
        per_src_growth[s] = {"formulas": x.height, "median": float(x["n_new"].median()) if x.height else None,
                             "max": int(x["n_new"].max()) if x.height else None}
    report["pool_growth_by_source"] = per_src_growth

    # Truth coverage.
    tr = pl.scan_parquet(args.train).select("ingest_lib", "inchikey14", "molecular_formula").unique(
        ["ingest_lib", "inchikey14"]).collect()
    tkeys = tr.select(pl.col("inchikey14").alias("ik14")).unique()
    con.register("tkeys", tkeys.to_arrow())
    tcur = con.execute(f"SELECT DISTINCT ik14 FROM read_parquet('{args.structures}') JOIN tkeys USING (ik14)").pl()
    cur_set = set(tcur["ik14"].to_list())
    src_sets = {s: set(ext.filter(pl.col("source") == s)["ik14"].to_list()) for s in SOURCES}
    any_new = set().union(*src_sets.values())
    # Formulas of truths: how much the candidate pool for that formula grows.
    nf_map = dict(zip(nf["formula"], nf["n_new"]))

    def coverage(keyset: set[str], formulas: dict[str, str] | None = None) -> dict:
        n = len(keyset)
        miss = keyset - cur_set
        out = {"n": n, "in_current": n - len(miss), "missing_current": len(miss),
               "gain_any_new_db": len(miss & any_new)}
        for s, ss in src_sets.items():
            out[f"gain_{s}"] = len(miss & ss)
            out[f"in_{s}"] = len(keyset & ss)
        if formulas:
            fs = [formulas[k] for k in keyset if k in formulas]
            grow = [nf_map.get(f, 0) for f in fs]
            con.register("tf", pl.DataFrame({"formula": list(set(fs))}).to_arrow())
            cnt = dict(con.execute(f"""SELECT s.formula, count(*) FROM read_parquet('{args.structures}') s
                                      JOIN tf USING (formula) GROUP BY 1""").fetchall())
            base = [cnt.get(f, 0) for f in fs]
            out["truth_formula_pool_current_median"] = float(pl.Series(base).median()) if base else None
            out["truth_formula_new_structs_mean"] = float(pl.Series(grow).mean()) if grow else None
            out["truth_formula_rel_growth_median"] = float(
                pl.Series([g / b for g, b in zip(grow, base) if b]).median()) if base else None
        return out

    report["train_by_lib"] = {}
    for (lib,), g in tr.group_by("ingest_lib"):
        report["train_by_lib"][lib] = coverage(set(g["inchikey14"].to_list()),
                                                dict(zip(g["inchikey14"], g["molecular_formula"])))
    report["train_all"] = coverage(set(tr["inchikey14"].to_list()), dict(zip(tr["inchikey14"], tr["molecular_formula"])))

    # Why train identities are absent from the current DB: admission rules versus true absence.
    import re
    allowed = re.compile(r"(Cl|Br|C|H|N|O|P|S|F|I)\d*")
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    miss = tr.filter(~pl.col("inchikey14").is_in(list(cur_set))).unique("inchikey14")
    smi = (pl.scan_parquet(args.train).select("inchikey14", "normalized_smiles").unique("inchikey14")
           .filter(pl.col("inchikey14").is_in(miss["inchikey14"].implode())).collect())
    reasons = {}
    adm_missing = set()
    for k, sm in smi.iter_rows():
        m = Chem.MolFromSmiles(sm) if sm else None
        if m is None:
            r = "unparsable"
        else:
            f, w = CalcMolFormula(m), ExactMolWt(m)
            if "." in sm:
                r = "multi_component"
            elif not 90 <= w <= 1600:
                r = "mass_out_of_range"
            elif re.search(r"\[[0-9]+[A-Z]", sm):
                r = "isotope"
            elif not f.startswith("C") or allowed.sub("", f) != "":
                r = "charged_or_element"
            else:
                r = "admissible_absent"
                adm_missing.add(k)
        reasons[r] = reasons.get(r, 0) + 1
    report["train_missing_reasons"] = reasons
    report["train_admissible_absent_gain"] = {s: len(adm_missing & ss) for s, ss in src_sets.items()}
    report["train_admissible_absent_gain"]["any"] = len(adm_missing & any_new)
    by_lib_adm = {}
    for (lib,), g in tr.group_by("ingest_lib"):
        ks = set(g["inchikey14"].to_list()) & adm_missing
        by_lib_adm[lib] = {"admissible_absent": len(ks), "gain_any": len(ks & any_new)}
    report["train_admissible_absent_by_lib"] = by_lib_adm

    q = pl.read_parquet(args.queries, columns=["mol_id", "pool", "cls", "key", "smiles", "formula"])
    q = q.with_columns(ik14=pl.col("smiles").map_elements(ik14, return_dtype=pl.String))
    con.register("qk", q.select("ik14").unique().to_arrow())
    cur_set |= set(con.execute(f"SELECT DISTINCT ik14 FROM read_parquet('{args.structures}') JOIN qk USING (ik14)")
                   .pl()["ik14"].to_list())
    # Metric-key matches too (tautomer-equivalent entries in a new DB).
    mk_sets = {s: set(ext.filter(pl.col("source") == s)["metric_key"].drop_nulls().to_list()) for s in SOURCES}
    report["queries"] = {}
    for (pool, cls), g in q.group_by("pool", "cls"):
        c = coverage(set(g["ik14"].drop_nulls().to_list()), dict(zip(g["ik14"], g["formula"])))
        mk = set(g["key"].to_list())
        c["metric_key_in_any_new_db"] = len(mk & set().union(*mk_sets.values()))
        report["queries"][f"{pool}/{cls}"] = c
    args.out.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))

    newu.select("source", "source_id", "smiles", "ik14", "metric_key", "formula", "mono").write_parquet(
        args.out.parent / "external_new_vs_current.parquet")


if __name__ == "__main__":
    main()
