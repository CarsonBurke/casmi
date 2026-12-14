from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import polars as pl

from casmi.pipeline.crossfit import OUT, ROOT, roster

ALLOWED = r"(Cl|Br|C|H|N|O|P|S|F|I)\d*"
MIN_MASS, MAX_MASS = 90.0, 1600.0
OUT_PQ = OUT / "pubchem_charged_v1.parquet"


def _tsv(path: Path, cols: dict[str, str]) -> str:
    spec = ", ".join(f"'{k}': '{v}'" for k, v in cols.items())
    return f"read_csv('{path}', delim='\\t', header=false, quote='', escape='', columns={{{spec}}}, ignore_errors=true)"


def extract_pubchem_charged(threads: int = 4, memory: str = "8GB") -> dict:
    t0 = time.time()
    pc = ROOT / "data/raw/pubchem"
    tmp = ROOT / "data/tmp/duckdb_pc_charged"
    tmp.mkdir(parents=True, exist_ok=True)
    OUT_PQ.parent.mkdir(parents=True, exist_ok=True)

    cfg = {
        "threads": max(1, int(threads)),
        "memory_limit": memory,
        "temp_directory": str(tmp),
        "preserve_insertion_order": False,
    }
    with duckdb.connect(":memory:", config=cfg) as con:
        con.execute(
            f"""
            CREATE TABLE pc_chg_mass AS
            SELECT cid, formula, mono
            FROM {_tsv(pc / 'CID-Mass.gz', {'cid': 'BIGINT', 'formula': 'VARCHAR', 'mono': 'DOUBLE', 'exact': 'DOUBLE'})}
            WHERE mono BETWEEN {MIN_MASS} AND {MAX_MASS}
              AND formula LIKE 'C%'
              AND regexp_matches(regexp_replace(formula, '{ALLOWED}', '', 'g'), '^[+-][0-9]*$')
            """
        )
        n_mass = int(con.execute("SELECT count(*) FROM pc_chg_mass").fetchone()[0])
        print(f"[pc_charged] mass-filtered charged CIDs: {n_mass:,} ({time.time() - t0:.1f}s)", flush=True)

        con.execute(
            f"""
            CREATE TABLE pc_chg AS
            SELECT m.cid, m.formula, m.mono, s.smiles, left(k.ikey, 14) AS ik14
            FROM pc_chg_mass m
            JOIN {_tsv(pc / 'CID-SMILES.gz', {'cid': 'BIGINT', 'smiles': 'VARCHAR'})} s USING (cid)
            JOIN {_tsv(pc / 'CID-InChI-Key.gz', {'cid': 'BIGINT', 'inchi': 'VARCHAR', 'ikey': 'VARCHAR'})} k USING (cid)
            WHERE NOT regexp_matches(s.smiles, '\\[[0-9]+[A-Z]')
              AND strpos(s.smiles, '.') = 0
            """
        )
        con.execute("DROP TABLE pc_chg_mass")
        n_joined = int(con.execute("SELECT count(*) FROM pc_chg").fetchone()[0])
        print(f"[pc_charged] single-component non-isotopic CIDs: {n_joined:,} ({time.time() - t0:.1f}s)", flush=True)

        con.execute(
            f"""
            CREATE TABLE pc_lit AS
            SELECT l.cid, count(*) AS n
            FROM read_csv('{pc / 'cid_literature.tsv.gz'}', delim='\\t', header=true,
                          columns={{'pclid': 'BIGINT', 'cid': 'BIGINT'}}) l
            SEMI JOIN pc_chg p USING (cid)
            GROUP BY l.cid
            """
        )
        con.execute(
            f"""
            CREATE TABLE pc_pat AS
            SELECT t.cid, count(*) AS n
            FROM {_tsv(pc / 'CID-Patent.gz', {'cid': 'BIGINT', 'patent': 'VARCHAR'})} t
            SEMI JOIN pc_chg p USING (cid)
            GROUP BY t.cid
            """
        )
        con.execute(
            f"""
            CREATE TABLE pc_syn AS
            SELECT y.cid, count(*) AS n
            FROM {_tsv(pc / 'CID-Synonym-filtered.gz', {'cid': 'BIGINT', 'syn': 'VARCHAR'})} y
            SEMI JOIN pc_chg p USING (cid)
            GROUP BY y.cid
            """
        )
        con.execute(
            f"""
            COPY (
                SELECT p.ik14,
                       min(p.cid) AS cid,
                       arg_min(p.smiles, p.cid) AS smiles,
                       arg_min(p.formula, p.cid) AS formula,
                       arg_min(p.mono, p.cid) AS mono,
                       count(*) AS pc_n_cids,
                       coalesce(sum(l.n), 0) AS pc_literature,
                       coalesce(sum(t.n), 0) AS pc_patents,
                       coalesce(max(y.n), 0) AS pc_synonyms
                FROM pc_chg p
                LEFT JOIN pc_lit l USING (cid)
                LEFT JOIN pc_pat t USING (cid)
                LEFT JOIN pc_syn y USING (cid)
                GROUP BY p.ik14
                ORDER BY mono, ik14
            ) TO '{OUT_PQ}' (FORMAT parquet, COMPRESSION zstd)
            """
        )

    df = pl.read_parquet(OUT_PQ, columns=["ik14", "formula", "mono", "pc_literature", "pc_patents", "pc_synonyms"])
    r = roster.load()
    sd_keys = set(r.filter(pl.col("store_dropped"))["key"].drop_nulls().to_list())
    ab_chg_keys = set(r.filter((pl.col("absent") | (pl.col("truth_row") < 0)) & (pl.col("charge") != 0))["key"].drop_nulls().to_list())
    pc_iks = set(df["ik14"].drop_nulls().to_list())
    stats = {
        "n_mass_cids": n_mass,
        "n_single_comp_cids": n_joined,
        "unique_ik14": df.height,
        "with_lit_or_pat_or_syn": int(((df["pc_literature"] > 0) | (df["pc_patents"] > 0) | (df["pc_synonyms"] > 0)).sum()),
        "in_245_460_da": int(df["mono"].is_between(245.0, 460.0).sum()),
        "roster_store_dropped_hit_raw_ik14": len(sd_keys & pc_iks),
        "roster_store_dropped_total": len(sd_keys),
        "roster_absent_charged_hit_raw_ik14": len(ab_chg_keys & pc_iks),
        "roster_absent_charged_total": len(ab_chg_keys),
        "elapsed_s": round(time.time() - t0, 2),
    }
    OUT_PQ.with_suffix(".meta.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--memory", default="8GB")
    args = ap.parse_args()
    extract_pubchem_charged(threads=args.threads, memory=args.memory)


if __name__ == "__main__":
    main()
