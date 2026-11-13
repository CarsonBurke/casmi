"""Parse newly allowed structure DB dumps into one normalized parquet per source.

Input files are untrusted downloads; they are read as data only (text/TSV/SDF property blocks), never
executed. Run with `uv run python -I scripts/data_survey/parse_dbs.py --raw data/raw --out data/db/external`.

Each output row: source, source_id, name, smiles (as deposited), ik14 (RDKit InChIKey first block, the
key data/db/structures.parquet uses), metric_key (casmi.chem.metric_key), formula, mono, charge,
admissible (passes the structure-DB admission rules of casmi.data.structure_db), plus per-source extras.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl

csv.field_size_limit(sys.maxsize)

MIN_MASS, MAX_MASS = 90.0, 1600.0
ALLOWED = re.compile(r"(Cl|Br|C|H|N|O|P|S|F|I)\d*")
ISOTOPE = re.compile(r"\[[0-9]+[A-Z]")


def sdf_records(stream: io.TextIOBase, fields: tuple[str, ...]):
    """Yield dicts of the requested SDF data fields; the molblock is skipped."""
    rec: dict[str, str] = {}
    key = None
    for line in stream:
        line = line.rstrip("\r\n")
        if line == "$$$$":
            yield rec
            rec, key = {}, None
        elif line.startswith("> "):
            m = re.match(r">\s*<([^>]+)>", line)
            key = m.group(1) if m and m.group(1) in fields else None
        elif key is not None:
            if line == "":
                key = None
            else:
                rec[key] = rec[key] + "\n" + line if key in rec else line


def read_npatlas(raw: Path) -> pl.DataFrame:
    df = pl.read_csv(raw / "npatlas/NPAtlas_download.tsv", separator="\t", quote_char=None, infer_schema=False)
    return df.select(
        source_id=pl.col("npaid"), name=pl.col("compound_name"), smiles=pl.col("compound_smiles"),
        source_inchikey=pl.col("compound_inchikey"), origin_type=pl.col("origin_type"), genus=pl.col("genus"),
    )


def read_hmdb(raw: Path) -> pl.DataFrame:
    fields = ("HMDB_ID", "GENERIC_NAME", "SMILES", "INCHI_KEY")
    with zipfile.ZipFile(raw / "hmdb/structures.zip") as z, z.open("structures.sdf") as f:
        rows = list(sdf_records(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), fields))
    return pl.DataFrame(
        {"source_id": [r.get("HMDB_ID") for r in rows], "name": [r.get("GENERIC_NAME") for r in rows],
         "smiles": [r.get("SMILES") for r in rows], "source_inchikey": [r.get("INCHI_KEY") for r in rows]},
        schema={c: pl.String for c in ("source_id", "name", "smiles", "source_inchikey")},
    )


def read_lipidmaps(raw: Path) -> pl.DataFrame:
    fields = ("LM_ID", "NAME", "SYSTEMATIC_NAME", "SMILES", "INCHI_KEY", "CATEGORY", "MAIN_CLASS")
    with zipfile.ZipFile(raw / "lipidmaps/LMSD.sdf.zip") as z, z.open("structures.sdf") as f:
        rows = list(sdf_records(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), fields))
    cols = {"source_id": "LM_ID", "smiles": "SMILES", "source_inchikey": "INCHI_KEY", "category": "CATEGORY",
            "main_class": "MAIN_CLASS"}
    data = {k: [r.get(v) for r in rows] for k, v in cols.items()}
    data["name"] = [r.get("NAME") or r.get("SYSTEMATIC_NAME") for r in rows]
    return pl.DataFrame(data, schema={c: pl.String for c in data})


def read_chebi(raw: Path) -> pl.DataFrame:
    comp = pl.read_csv(raw / "chebi/compounds.tsv.gz", separator="\t", infer_schema=False,
                       columns=["id", "name", "status_id", "chebi_accession", "stars"])
    rows = []
    with gzip.open(raw / "chebi/structures.tsv.gz", "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows.append((r["compound_id"], r["smiles"] or None, r["standard_inchi_key"] or None,
                         r["default_structure"]))
    st = pl.DataFrame(rows, schema=["compound_id", "smiles", "source_inchikey", "default_structure"], orient="row")
    st = st.filter(pl.col("smiles").is_not_null()).sort("default_structure", descending=True)
    st = st.unique("compound_id", keep="first")
    df = st.join(comp, left_on="compound_id", right_on="id", how="left")
    return df.select(
        source_id=pl.col("chebi_accession").fill_null("CHEBI:" + pl.col("compound_id")), name=pl.col("name"),
        smiles=pl.col("smiles"), source_inchikey=pl.col("source_inchikey"),
        stars=pl.col("stars").cast(pl.Int8, strict=False), status_id=pl.col("status_id"),
    )


READERS = {"npatlas": read_npatlas, "hmdb": read_hmdb, "chebi": read_chebi, "lipidmaps": read_lipidmaps}


def _chem(smiles: list[str | None]) -> list[tuple]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    from casmi.chem import metric_key

    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if s else None
        if mol is None:
            out.append((None, None, None, None, None))
            continue
        try:
            ik = Chem.MolToInchiKey(mol)[:14] or None
        except Exception:
            ik = None
        # ExactMolWt already accounts for the electron mass of a formal charge.
        formula, mono, charge = CalcMolFormula(mol), ExactMolWt(mol), Chem.GetFormalCharge(mol)
        ok = (MIN_MASS <= mono <= MAX_MASS and formula.startswith("C") and ALLOWED.sub("", formula) == ""
              and "." not in s and not ISOTOPE.search(s))
        # The tautomer-canonical metric key is costly; only admissible structures can be candidates.
        out.append((ik, metric_key(s) if ok else None, formula, mono, charge))
    return out


def annotate(df: pl.DataFrame, workers: int, chunk: int = 500) -> pl.DataFrame:
    smi = df["smiles"].to_list()
    parts = [smi[i:i + chunk] for i in range(0, len(smi), chunk)]
    with ProcessPoolExecutor(workers) as ex:
        res = [r for part in ex.map(_chem, parts) for r in part]
    chem = pl.DataFrame(res, schema={"ik14": pl.String, "metric_key": pl.String, "formula": pl.String,
                                     "mono": pl.Float64, "charge": pl.Int32}, orient="row")
    df = pl.concat([df, chem], how="horizontal")
    admissible = (
        pl.col("mono").is_between(MIN_MASS, MAX_MASS)
        & pl.col("formula").str.starts_with("C")
        & (pl.col("formula").str.replace_all(ALLOWED.pattern, "") == "")
        & ~pl.col("smiles").str.contains(".", literal=True)
        & ~pl.col("smiles").str.contains(ISOTOPE.pattern)
    )
    return df.with_columns(admissible=admissible.fill_null(False),
                           source_ik14=pl.col("source_inchikey").str.slice(0, 14))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=list(READERS))
    ap.add_argument("--shard", default="0/1", help="i/n: process rows i, i+n, ... (output <name>.<i>of<n>.parquet)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        i, n = map(int, args.shard.split("/"))
        df = READERS[name](args.raw)
        if n > 1:
            df = df.gather_every(n, offset=i)
        df = annotate(df, args.workers).with_columns(source=pl.lit(name))
        stem = name if n == 1 else f"{name}.{i}of{n}"
        df.write_parquet(args.out / f"{stem}.parquet", compression="zstd")
        print(name, df.height, "parsed", df["ik14"].is_not_null().sum(), "admissible", df["admissible"].sum(),
              "unique ik14 (admissible)", df.filter("admissible")["ik14"].n_unique(), flush=True)


if __name__ == "__main__":
    main()
