"""All neutral structures from selected public non-spectral PubChem depositors."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import polars as pl

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import source_selection_data as prior
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_inventory_inference_20261212")
DB = Path("data/db/structures.parquet")
PROOF = "a3f177efc7b966828d9eeb81340a8286aa62e978a5686c586c939b84f34d2584"
NAMES = (
    "ChemFaces",
    "BioCrick",
    "TargetMol",
    "Biopurify Phytochemicals",
    "Cayman Chemical",
    "LGC Standards",
    "Axon Medchem",
    "TCI (Tokyo Chemical Industry)",
    "Sigma-Aldrich",
    "Alfa Aesar",
    "ApexBio Technology",
    "Tocris Bioscience",
    "RIKEN Natural Products Depository (RIKEN NPDepo)",
    "The Natural Products Atlas",
    "ChEBI",
)


def aliases():
    t = pl.read_csv(
        prior.RAW / "Source-Names",
        separator="\t",
        has_header=False,
        quote_char=None,
        new_columns=["source", "alias", "date"],
        infer_schema=False,
        encoding="utf8-lossy",
    )
    target = pl.DataFrame({"alias": NAMES, "bit": [1 << i for i in range(len(NAMES))]})
    ids = t.select("source", "alias").unique().join(target, on="alias", how="inner")
    require(ids.height == len(NAMES) and ids["source"].n_unique() == len(NAMES), "indeterminate source")
    out = t.join(ids.select("source", "bit"), on="source", how="inner").select("alias", "bit").unique()
    require(out["alias"].n_unique() == len(out), "alias conflict")
    return out


def project(db, sid, keys, inventory):
    db.execute(f"""CREATE TEMP TABLE chosen AS SELECT s.cid,bit_or(a.bit)::INTEGER AS mask FROM {sid} s
    JOIN approved a USING(alias) WHERE s.cid>0 GROUP BY s.cid""")
    print("cid", db.sql("SELECT count(*) FROM chosen").fetchone(), usage.process(), flush=True)
    db.execute(f"""CREATE TEMP TABLE physical AS SELECT left(c.ikey,14) AS ik14,bit_or(p.mask)::INTEGER AS flag
    FROM {keys} c JOIN chosen p USING(cid) WHERE length(c.ikey)=27 GROUP BY 1""")
    n = db.sql("SELECT count(*) FROM physical").fetchone()[0]
    print("ik14", n, usage.process(), flush=True)
    frame = db.sql(f"""SELECT ik14,formula,mono,coalesce(pc_synonyms,0)::INTEGER AS synonyms,
      coalesce(pc_literature,0)::DOUBLE AS literature, coalesce(pc_sids,0)::INTEGER AS deposits,
      (in_coconut or in_lotus) AS np,flag
      FROM {inventory} s JOIN physical p USING(ik14) ORDER BY ik14""").pl()
    require(frame["ik14"].n_unique() == len(frame) and frame["formula"].null_count() == 0, "bad keys")
    return n, frame


def fixture(db):
    db.execute(
        "CREATE TEMP TABLE st AS SELECT * FROM (VALUES (1,'ChemFaces'),(2,'ChemFaces'),(2,'BioCrick'),(3,'forbidden')) AS s(cid,alias)"
    )
    db.execute(
        "CREATE TEMP TABLE kt AS SELECT * FROM (VALUES (1,'ABCDEFGHIJKLMN-XABCDEFGHI-X'),(2,'ABCDEFGHIJKLMN-YABCDEFGHI-X'),(3,'ZYXWVUTSRQPONM-YABCDEFGHI-X')) AS s(cid,ikey)"
    )
    db.execute(
        "CREATE TEMP TABLE it AS SELECT 'ABCDEFGHIJKLMN' AS ik14,'C2H2' AS formula,26.0 AS mono,2 AS pc_synonyms,3 AS pc_literature,12 AS pc_sids,true AS in_coconut,false AS in_lotus"
    )
    n, x = project(db, "st", "kt", "it")
    require(n == len(x) == 1 and x["flag"][0] == 3, "stereo source merge")
    db.execute("DROP TABLE chosen; DROP TABLE physical")


def run(profile, scope, temp):
    start = perf_counter()
    proof = json.loads(checked(prior.ROOT / "evidence.json", PROOF).read_bytes())
    files = ["SID-Map.gz", "CID-InChI-Key.gz", "Source-Names"]
    paths = [prior.RAW / i for i in files] + [DB]
    stamp = [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    require(all((prior.RAW / k).stat().st_size == prior.FILES[k] for k in files), "changed sizes")
    allow = aliases()
    limit = "LIMIT 2000000" if profile else ""
    sid = prior.table(
        paths[0], dict(sid="INTEGER", alias="VARCHAR", registry="VARCHAR", cid="INTEGER"), limit
    )
    keys = prior.table(paths[1], dict(cid="INTEGER", inchi="VARCHAR", ikey="VARCHAR"), limit)
    db_source = f"(SELECT * FROM read_parquet('{DB}') {limit})"
    print(allow.sort("alias").to_dicts(), flush=True)
    with duckdb.connect(
        config={
            "threads": grant(),
            "memory_limit": "1600MB",
            "temp_directory": temp,
            "preserve_insertion_order": False,
            "disabled_optimizers": "join_order,build_side_probe_side",
        }
    ) as db:
        db.register("approved", allow.to_arrow())
        if profile:
            fixture(db)
        n, frame = project(db, sid, keys, db_source)
    totals = {name: int(((frame["flag"] & (1 << i)) > 0).sum()) for i, name in enumerate(NAMES)}
    print("sources", len(frame), totals, perf_counter() - start, usage.process(), flush=True)
    if profile:
        return
    hashes = {p.name: digest(p) for p in paths}
    require(
        all(hashes[k] == proof["inputs"][k] for k in files)
        and stamp == [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths],
        "stale data",
    )
    path = ROOT / "inventory.parquet"
    require(not path.exists(), "already written")
    frame.write_parquet(path)
    path.chmod(0o444)
    prior.io.publish(
        ROOT / "inventory.json",
        scope,
        source=PROOF,
        program=digest(__file__),
        payload=digest(path),
        inputs=hashes,
        names=list(NAMES),
        totals=totals,
        linked=n,
        neutral=len(frame),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as temp:
        run(parser.parse_args().profile, scope, temp)
