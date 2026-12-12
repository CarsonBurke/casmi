"""Unified candidate structure database: PubChem ∪ COCONUT ∪ LOTUS, one row per InChIKey14.

Each row carries a representative 2D SMILES, neutral formula, monoisotopic mass, source flags and
prior signals (PubChem literature / patent / synonym / deposited-substance counts, COCONUT NP-likeness and organism
counts, LOTUS organism counts). Rows are sorted by mass so a precursor window is a binary search.
A generation-bound drawing sidecar preserves omitted COCONUT and ChEBI competition identities.

    uv run python -m casmi.data.structure_db
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

ROOT = Path(__file__).resolve().parents[4]

MIN_MASS, MAX_MASS = 90.0, 1600.0
# A formula is admissible when only these elements remain after stripping (no charge, no mixtures).
ALLOWED = r"(Cl|Br|C|H|N|O|P|S|F|I)\d*"


def pubchem_cids(con: duckdb.DuckDBPyConnection, pc: Path) -> None:
    """Table `pc` (cid, formula, mono, smiles, ik14): the PubChem compounds the database admits."""
    con.execute(f"""
        CREATE OR REPLACE TABLE pc_mass AS
        SELECT cid, formula, mono FROM {tsv(pc / 'CID-Mass.gz', {'cid': 'BIGINT', 'formula': 'VARCHAR', 'mono': 'DOUBLE', 'exact': 'DOUBLE'})}
        WHERE mono BETWEEN {MIN_MASS} AND {MAX_MASS}
          AND formula LIKE 'C%'
          AND regexp_replace(formula, '{ALLOWED}', '', 'g') = ''
    """)
    print(con.execute("SELECT count(*) FROM pc_mass").fetchone())
    con.execute(f"""
        CREATE OR REPLACE TABLE pc AS
        SELECT m.cid, m.formula, m.mono, s.smiles, left(k.ikey, 14) AS ik14
        FROM pc_mass m
        JOIN {tsv(pc / 'CID-SMILES.gz', {'cid': 'BIGINT', 'smiles': 'VARCHAR'})} s USING (cid)
        JOIN {tsv(pc / 'CID-InChI-Key.gz', {'cid': 'BIGINT', 'inchi': 'VARCHAR', 'ikey': 'VARCHAR'})} k USING (cid)
        WHERE NOT regexp_matches(s.smiles, '\\[[0-9]+[A-Z]')  -- isotopically labelled
          AND strpos(s.smiles, '.') = 0                       -- mixtures and salts
    """)
    con.execute("DROP TABLE pc_mass")


def tsv(path: Path, cols: dict[str, str]) -> str:
    spec = ", ".join(f"'{k}': '{v}'" for k, v in cols.items())
    return f"read_csv('{path}', delim='\\t', header=false, quote='', escape='', columns={{{spec}}}, ignore_errors=true)"


def build_primary(con: duckdb.DuckDBPyConnection, raw: Path, coconut: Path, out: Path) -> None:
    pc = raw / "pubchem"

    print("pubchem compounds")
    pubchem_cids(con, pc)

    print("pubchem prior counts")
    con.execute(f"""
        CREATE OR REPLACE TABLE pc_lit AS
        SELECT cid, count(*) AS n FROM read_csv('{pc / 'cid_literature.tsv.gz'}', delim='\\t', header=true,
            columns={{'pclid': 'BIGINT', 'cid': 'BIGINT'}}) GROUP BY cid
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE pc_pat AS
        SELECT cid, count(*) AS n FROM {tsv(pc / 'CID-Patent.gz', {'cid': 'BIGINT', 'patent': 'VARCHAR'})} GROUP BY cid
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE pc_syn AS
        SELECT cid, count(*) AS n FROM {tsv(pc / 'CID-Synonym-filtered.gz', {'cid': 'BIGINT', 'syn': 'VARCHAR'})} GROUP BY cid
    """)
    con.execute("""
        CREATE OR REPLACE TABLE pc_ik AS
        SELECT p.ik14,
               min(p.cid) AS cid,
               arg_min(p.smiles, p.cid) AS smiles,
               arg_min(p.formula, p.cid) AS formula,
               arg_min(p.mono, p.cid) AS mono,
               count(*) AS pc_n_cids,
               coalesce(sum(l.n), 0) AS pc_literature,
               coalesce(sum(t.n), 0) AS pc_patents,
               coalesce(max(y.n), 0) AS pc_synonyms
        FROM pc p
        LEFT JOIN pc_lit l USING (cid)
        LEFT JOIN pc_pat t USING (cid)
        LEFT JOIN pc_syn y USING (cid)
        GROUP BY p.ik14
    """)
    con.execute("DROP TABLE pc; DROP TABLE pc_lit; DROP TABLE pc_pat; DROP TABLE pc_syn")
    print(con.execute("SELECT count(*) FROM pc_ik").fetchone())

    print("coconut")
    con.execute("""
        CREATE OR REPLACE TABLE coconut AS
        SELECT left(standard_inchi_key, 14) AS ik14,
               arg_min(canonical_smiles, identifier) AS smiles,
               arg_min(molecular_formula, identifier) AS formula,
               arg_min(exact_molecular_weight, identifier) AS mono,
               min(identifier) AS coconut_id,
               max(TRY_CAST(np_likeness AS DOUBLE)) AS np_likeness,
               max(CASE WHEN organisms IS NULL OR organisms = '' THEN 0
                        ELSE len(string_split(organisms, '|')) END) AS coconut_organisms,
               max(len(string_split(coalesce(collections, ''), '|'))) AS coconut_collections,
               arg_min(np_classifier_pathway, identifier) AS np_pathway,
               arg_min(np_classifier_superclass, identifier) AS np_superclass,
               arg_min(np_classifier_class, identifier) AS np_class
        FROM read_csv(?, header=true, all_varchar=true)
        WHERE standard_inchi_key IS NOT NULL
        GROUP BY 1
    """, [str(coconut)])

    print("lotus")
    con.execute(f"""
        CREATE OR REPLACE TABLE lotus AS
        SELECT left(structure_inchikey, 14) AS ik14,
               arg_min(structure_smiles_2D, structure_inchikey) AS smiles,
               arg_min(structure_molecular_formula, structure_inchikey) AS formula,
               arg_min(TRY_CAST(structure_exact_mass AS DOUBLE), structure_inchikey) AS mono,
               count(DISTINCT organism_name) AS lotus_organisms
        FROM read_csv('{raw / 'lotus/260413_frozen_metadata.csv.gz'}', header=true, all_varchar=true)
        WHERE structure_inchikey IS NOT NULL
        GROUP BY 1
    """)

    print("union")
    con.execute("""
        CREATE OR REPLACE TABLE db AS
        SELECT coalesce(p.ik14, c.ik14, l.ik14) AS ik14,
               coalesce(p.smiles, c.smiles, l.smiles) AS smiles,
               coalesce(p.formula, c.formula, l.formula) AS formula,
               coalesce(p.mono, TRY_CAST(c.mono AS DOUBLE), l.mono) AS mono,
               p.ik14 IS NOT NULL AS in_pubchem,
               c.ik14 IS NOT NULL AS in_coconut,
               l.ik14 IS NOT NULL AS in_lotus,
               p.cid, p.pc_n_cids, p.pc_literature, p.pc_patents, p.pc_synonyms,
               c.coconut_id, c.np_likeness, c.coconut_organisms, c.coconut_collections,
               c.np_pathway, c.np_superclass, c.np_class,
               l.lotus_organisms
        FROM pc_ik p
        FULL OUTER JOIN coconut c ON p.ik14 = c.ik14
        FULL OUTER JOIN lotus l ON coalesce(p.ik14, c.ik14) = l.ik14
    """)
    con.execute(f"""
        COPY (SELECT * FROM db
              WHERE mono BETWEEN {MIN_MASS} AND {MAX_MASS}
                AND formula LIKE 'C%'
                AND regexp_replace(formula, '{ALLOWED}', '', 'g') = ''
                AND strpos(smiles, '.') = 0
              ORDER BY mono)
        TO ? (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1000000)
    """, [str(out)])
    print(con.execute("""
        SELECT count(*), sum(in_pubchem::INT), sum(in_coconut::INT), sum(in_lotus::INT),
               sum((in_coconut AND NOT in_pubchem)::INT), sum((in_lotus AND NOT in_pubchem AND NOT in_coconut)::INT)
        FROM read_parquet(?)
    """, [str(out)]).fetchone())


def main() -> None:
    from casmi import usage
    from casmi.cache import locked
    from casmi.compile_cache import grant
    from casmi.data.catalogue_variants import FILENAME, build

    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=min(8, grant()))
    ap.add_argument("--memory", default="24GB")
    ap.add_argument("--variants-only", action="store_true", help="preserve the existing primary database bytes")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--database", type=Path)
    ap.add_argument("--variants-out", type=Path)
    args = ap.parse_args()
    data = args.data.resolve()
    database = args.database or data / "db/structures.parquet"
    output = args.variants_out or database.with_name(FILENAME)
    database.parent.mkdir(parents=True, exist_ok=True)
    raw = data / "raw"
    coconut = raw / "coconut/coconut_csv-10-2026.csv"
    chebi, compounds = raw / "chebi/structures.tsv.gz", raw / "chebi/compounds.tsv.gz"
    tmp = data / "tmp/duckdb"
    tmp.mkdir(parents=True, exist_ok=True)
    threads = max(1, min(args.threads, grant()))
    config = {"threads": threads, "memory_limit": args.memory, "temp_directory": str(tmp),
              "preserve_insertion_order": False}
    state = ":memory:" if args.variants_only else str(data / "tmp/structure_db.duckdb")
    with (usage.Scope() as scope, locked(database.with_name(".structure_db.lock")),
          duckdb.connect(state, config=config) as con):
        if args.variants_only:
            binding = build(con, database, coconut, chebi, compounds, output, min(threads, 8), data=data)
        else:
            if database.resolve() == output.resolve():
                ap.error("the primary database and drawing variants need different paths")
            output.parent.mkdir(parents=True, exist_ok=True)
            with (TemporaryDirectory(prefix=".database-", dir=database.parent) as db_stage,
                  TemporaryDirectory(prefix=".variants-", dir=output.parent) as variant_stage):
                primary = Path(db_stage) / database.name
                variants = Path(variant_stage) / output.name
                build_primary(con, raw, coconut, primary)
                binding = build(con, primary, coconut, chebi, compounds, variants, min(threads, 8), data=data)
                primary.replace(database)
                variants.replace(output)
    print(binding["config"]["counts"], scope.report())


if __name__ == "__main__":
    main()
