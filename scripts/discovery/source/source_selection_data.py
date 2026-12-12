"""Public, non-spectral registration evidence. No owner truth or supplier library."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import numpy as np
import polars as pl

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import duplex_regate_writer as joint
from scripts.discovery import list_calibration_data as fit
from scripts.discovery import retrieval_agree_inputs as external
from scripts.discovery import retrieval_v13 as archive
from scripts.discovery import transfer_prior_lookup as pub
from scripts.discovery import writer_balanced as io
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_source_selection_20261212")
RAW = Path("data/raw/pubchem")
FILES = {
    "CID-InChI-Key.gz": 7370358430,
    "CID-Synonym-filtered.gz": 976534762,
    "SID-Map.gz": 3587138784,
    "Source-Names": 72106,
}
K = 16
PANELS = ("w1", "h1", "np500")
SOURCES = {
    "natural": ("ChemFaces", "BioCrick", "TargetMol", "TargetMol (Target Molecule Corp.)"),
    "reagent": ("Sigma-Aldrich", "TCI (Tokyo Chemical Industry)", "Alfa Aesar"),
    "standards": ("LGC Standards", "LGC Standards Product List", "Cayman Chemical", "Axon Medchem"),
    "regulatory": (
        "FDA Substance Registration System",
        "FDA Global Substance Registration System (GSRS)",
        "EPA DSSTox",
        "EPA Substance Registry Services",
    ),
}


def index():
    path = checked(pub.ISO / "ik14.npy", pub.provenance(False)["ik14"])
    return np.load(path, mmap_mode="r")


def censored(keys):
    excluded, flags = pub.mask_rows()
    frame = pl.read_parquet(checked(pub.CURATED, pub.CURATED_HASH), columns=["ik14", "metric_key"])[flags]
    return np.unique(
        np.r_[
            keys[excluded],
            frame["ik14"].to_numpy().astype("S14"),
            frame["metric_key"].to_numpy().astype("S14"),
        ]
    )


def w1():
    hist = archive.history
    q = pl.read_parquet(checked(hist.ROOT / "ledger.parquet", hist.SHA), columns=["qid"])
    frames = archive.archive
    f = (
        pl.scan_parquet(checked(frames.ROOT / "v13_slates.parquet", frames.SLATES))
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(q["qid"].implode()))
        .select("qid", "ik14", "member", "written", "mk", "formula", "score")
        .collect()
    )
    require(f.height == 421417 and q.height == 845, "wrong historical panel")
    return f


def axes(name):
    if name == "w1":
        return w1()
    return pl.read_parquet(
        checked(*external.PANELS[name][2]), columns=["qid", "ik14", "member", "written"]
    ).with_columns(pl.col("qid").cast(pl.Int64))


def row_codes(keys, sid):
    result = keys[sid.clip(min=0)]
    result[sid < 0] = b""
    return result


def roster():
    keys = index()
    blocked = censored(keys)
    menus = fit.fit_routes_menu.load(fit.MENU)
    sid = menus.sid[:, :K]
    rows = [row_codes(keys, sid).ravel()]
    proof = dict(fit=sha(sid.copy()), block=sha(blocked))
    db, _, _ = joint.sealed("prospective", fit.ISSUE)
    rows.append(row_codes(keys, db.sid).ravel())
    proof["prospective"] = sha(db.sid)
    for name in PANELS:
        frame = axes(name)
        cells = (frame["member"] & ~frame["written"]).to_numpy()
        words = frame["ik14"].to_numpy().astype("S14")
        if name == "w1":
            cells = cells & ~np.isin(words, blocked) & ~np.isin(frame["mk"].to_numpy().astype("S14"), blocked)
        proof[name] = binding(frame)
        rows.append(words[cells])
    union = np.unique(np.concatenate(rows))
    s = pl.Series("ik14", np.char.decode(union[union != b""], "ascii"))
    require(s.str.contains("^[A-Z]{14}$").all(), "invalid identifier")
    return s.to_frame().with_row_index("idx"), proof


def binding(frame):
    return sha(frame.select("qid", "ik14", "member", "written").hash_rows().to_numpy())


def table(path, columns, limit):
    return f"""(SELECT * FROM read_csv('{path}', delim='\t', header=false, quote='', escape='',
             auto_detect=false, null_padding=true, columns={columns}) {limit})"""


def synonyms(conn, source):
    # Do not retain or model any text. Only word shape, validated registry
    # numbers and explicit standardized name markers leave the SQL scope.
    return conn.sql(f"""
        WITH raw AS (
          SELECT idx, syn,
             CASE WHEN regexp_full_match(syn,'[1-9][0-9]{{1,6}}-[0-9]{{2}}-[0-9]')
               THEN replace(syn,'-','') END AS digits
          FROM {source} s JOIN chosen c USING(cid)
        ), numbers AS (
          SELECT *, CASE WHEN digits IS NOT NULL AND
             ({"+".join(f"{i} * coalesce(try_cast(substr(reverse(digits),{i + 1},1) AS INT),0)" for i in range(1, 10))}) % 10
             = try_cast(right(digits,1) AS INT) THEN try_cast(left(digits,len(digits)-3) AS INT) END AS reg
          FROM raw
        )
        SELECT idx,
          count(reg)::INTEGER AS cas_count, min(reg)::INTEGER AS oldest,
          countif(regexp_full_match(syn,'[A-Za-z]{{4,20}}'))::INTEGER AS ordinary,
          countif(regexp_full_match(syn,'[A-Za-z]{{2,12}}[ -][A-Za-z]{{2,12}}'))::INTEGER AS two_words,
          countif(regexp_matches(syn,'^(UNII-|DTXSID|DTXCID|CHEBI:|NSC[ -]?[0-9])'))::INTEGER AS registry,
          bool_or(regexp_matches(syn,' (\\[|\\()(INN|BAN|USAN|USP|INN-USAN|JAN|WHO)'))::INTEGER AS standard,
          countif(len(syn)>=50 OR regexp_matches(syn,'[0-9],[0-9]'))::INTEGER AS systematic
        FROM numbers GROUP BY idx
    """).pl()


def run(profile, tmp):
    t = perf_counter()
    snapshot = {k: (RAW / k).stat() for k in FILES}
    require({k: v.st_size for k, v in snapshot.items()} == FILES, "raw archive changed")
    targets, proof = roster()
    source = pl.read_csv(
        RAW / "Source-Names",
        separator="\t",
        has_header=False,
        quote_char=None,
        new_columns=["source", "alias", "date"],
        infer_schema=False,
        encoding="utf8-lossy",
    )
    names = {v: k for k, seq in SOURCES.items() for v in seq}
    require(set(names) <= set(source["alias"]), "source whitelist changed")
    approved = (
        source.filter(pl.col("alias").is_in(list(names)))
        .select("alias", "source", pl.col("alias").replace_strict(names).alias("category"))
        .unique("alias")
    )
    print("axes", len(targets), perf_counter() - t, usage.process(), flush=True)
    limit = "LIMIT 2000000" if profile else ""
    with duckdb.connect(
        config={
            "threads": grant(),
            "memory_limit": "1900MB",
            "temp_directory": str(tmp),
            "preserve_insertion_order": False,
            "disabled_optimizers": "join_order,build_side_probe_side",
        }
    ) as db:
        db.register("incoming", targets.to_arrow())
        db.register("approved", approved.to_arrow())
        keys = table(RAW / "CID-InChI-Key.gz", dict(cid="INTEGER", inchi="VARCHAR", ikey="VARCHAR"), limit)
        syn = table(RAW / "CID-Synonym-filtered.gz", dict(cid="INTEGER", syn="VARCHAR"), limit)
        sid = table(
            RAW / "SID-Map.gz", dict(sid="INTEGER", alias="VARCHAR", registry="VARCHAR", cid="INTEGER"), limit
        )
        db.execute(
            f"CREATE TEMP TABLE chosen AS SELECT cid,idx FROM {keys} p JOIN incoming i ON left(p.ikey,14)=i.ik14"
        )
        links = db.sql("SELECT count(*) FROM chosen").fetchone()[0]
        print("links", links, perf_counter() - t, usage.process(), flush=True)
        tags = synonyms(db, syn)
        print("names", len(tags), perf_counter() - t, usage.process(), flush=True)
        selections = ", ".join(
            f"count(DISTINCT source) FILTER(category='{name}')::INTEGER AS {name}_n" for name in SOURCES
        )
        deposit = db.sql(f"""SELECT idx,{selections} FROM {sid} s JOIN approved a USING(alias)
                           JOIN chosen c USING(cid) GROUP BY idx""").pl()
        print("deposits", len(deposit), perf_counter() - t, usage.process(), flush=True)
    result = (
        targets.join(tags, on="idx", how="left", validate="1:1", maintain_order="left")
        .join(deposit, on="idx", how="left", validate="1:1", maintain_order="left")
        .drop("idx")
        .fill_null(0)
    )
    stats = {k: int((result[k] > 0).sum()) for k in result.columns[1:]}
    print("present", stats, flush=True)
    if profile:
        return
    path = ROOT / "evidence.parquet"
    require(not path.exists(), "already released")
    result.write_parquet(path)
    path.chmod(0o444)
    hashes = {k: digest(RAW / k) for k in FILES}
    require(
        all(
            (RAW / k).stat() == v or (RAW / k).stat().st_mtime_ns == v.st_mtime_ns
            for k, v in snapshot.items()
        ),
        "stale source",
    )
    return dict(
        axes=proof,
        inputs=hashes,
        source=digest(__file__),
        payload=digest(path),
        n=len(result),
        present=stats,
        links=links,
        elapsed=perf_counter() - t,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        doc = run(args.profile, tmp)
        if doc:
            io.publish(ROOT / "evidence.json", scope, **doc)
        else:
            print(scope.report())
