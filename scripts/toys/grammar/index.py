"""Toy T-D, G1 index: the one-exchange transform grammar of the strict pre-2017 NP world as integer tables.

Reads the world's single cuts (`data/tmp/mmp_20261109/world/cuts-*.parquet`, built by `casmi.studies.mmp_reach
index`), the substituent vocabulary and the series transform rates (`rates.parquet`: rate(a -> b) = (cores
carrying both - 1) / cores carrying a). A cut is kept as a grammar site when its core is at least half of its
molecule (`n_core >= n_sub`), as in mmp_reach and transforms.py.

Writes OUT/:
- `subs.parquet`  sid, sub, fid, cores (distinct world cores the substituent is on), vocab (cores >= 5)
- `cores.parquet` cid, core, fid, heavy, m (distinct world molecules carrying the marked core)
- `cs.parquet`    cid, sid, m (distinct world molecules carrying core c with substituent a)
- `rates.parquet` a, b (sids), rate
- `formulas.parquet` fid, formula, and one Int16 column per element in `ELEMENTS`
- `index.json`    counts and the job's usage

    python index.py OUT
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import duckdb
import polars as pl

from casmi.usage import Scope, process

ROOT = Path("/home/marvin/Documents/repositories/casmi")
MMP = ROOT / "data/tmp/mmp_20261109"
ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B", "Se", "Na", "K", "As")
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse(formula: str) -> dict[str, int] | None:
    """Element counts of a Hill formula string; None when it holds an element outside `ELEMENTS` or a charge."""
    if not formula or not re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", formula):
        return None
    out: dict[str, int] = {}
    for el, n in _TOKEN.findall(formula):
        if el not in ELEMENTS:
            return None
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def formula_table(formulas: pl.Series) -> pl.DataFrame:
    rows = []
    for f in formulas.unique().sort().to_list():
        p = parse(f)
        if p is not None:
            rows.append({"formula": f, **{e: p.get(e, 0) for e in ELEMENTS}})
    t = pl.DataFrame(rows).with_row_index("fid").with_columns(pl.col("fid").cast(pl.Int32))
    return t.with_columns(pl.col(e).cast(pl.Int16) for e in ELEMENTS)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET threads=4; SET memory_limit='8GB'; SET temp_directory='/var/tmp'; SET preserve_insertion_order=false")
    w = MMP / "world"
    con.execute(f"""CREATE TABLE cut AS SELECT id, core, sub, core_formula, n_core
                    FROM read_parquet('{w}/cuts-*.parquet') WHERE n_core >= n_sub""")
    con.execute("""CREATE TABLE cores AS SELECT row_number() OVER (ORDER BY core) - 1 AS cid, core,
                   any_value(core_formula) AS core_formula, any_value(n_core) AS heavy, count(DISTINCT id) AS m
                   FROM cut GROUP BY core""")
    con.execute(f"""CREATE TABLE subs AS SELECT row_number() OVER (ORDER BY sub) - 1 AS sid, sub, formula, cores
                    FROM read_parquet('{MMP}/vocabulary.parquet')""")
    con.execute("""CREATE TABLE cs AS SELECT c.cid, s.sid, count(DISTINCT x.id) AS m
                   FROM cut x JOIN cores c USING (core) JOIN subs s USING (sub) GROUP BY ALL""")
    con.execute(f"""CREATE TABLE rates AS SELECT x.sid AS a, y.sid AS b, r.rate
                    FROM read_parquet('{MMP}/rates.parquet') r JOIN subs x ON x.sub = r.a JOIN subs y ON y.sub = r.b""")
    n_cut = con.execute("SELECT count(*) FROM cut").fetchone()[0]
    n_cut_unmatched = con.execute("SELECT count(*) FROM cut x ANTI JOIN subs s USING (sub)").fetchone()[0]
    con.execute("DROP TABLE cut")

    cores = con.execute("SELECT * FROM cores ORDER BY cid").pl()
    subs = con.execute("SELECT * FROM subs ORDER BY sid").pl()
    form = formula_table(pl.concat([cores["core_formula"], subs["formula"]]))
    fid = form.select("formula", "fid")
    cores = (cores.join(fid, left_on="core_formula", right_on="formula", how="left")
             .select(pl.col("cid").cast(pl.Int32), "core", "fid", pl.col("heavy").cast(pl.Int16), pl.col("m").cast(pl.Int32)))
    subs = (subs.join(fid, on="formula", how="left")
            .select(pl.col("sid").cast(pl.Int32), "sub", "fid", pl.col("cores").cast(pl.Int32),
                    vocab=pl.col("cores") >= 5))
    cores.write_parquet(out / "cores.parquet")
    subs.write_parquet(out / "subs.parquet")
    form.write_parquet(out / "formulas.parquet")
    con.execute(f"COPY (SELECT cid::INT AS cid, sid::INT AS sid, m::INT AS m FROM cs ORDER BY cid, sid) TO '{out}/cs.parquet' (FORMAT parquet)")
    con.execute(f"COPY (SELECT a::INT AS a, b::INT AS b, rate::FLOAT AS rate FROM rates ORDER BY a, b) TO '{out}/rates.parquet' (FORMAT parquet)")
    meta = {"cuts_kept": n_cut, "cuts_sub_not_in_vocabulary_table": n_cut_unmatched, "cores": cores.height,
            "cores_no_formula": int(cores["fid"].is_null().sum()), "subs": subs.height, "vocab": int(subs["vocab"].sum()),
            "formulas": form.height, "cs": con.execute("SELECT count(*) FROM cs").fetchone()[0],
            "rates": con.execute("SELECT count(*) FROM rates").fetchone()[0], "seconds": time.time() - t0}
    return meta


if __name__ == "__main__":
    out = Path(sys.argv[1])
    with Scope() as scope:
        meta = main(out)
    meta |= {"scope": scope.report(), "main": process()}
    (out / "index.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
