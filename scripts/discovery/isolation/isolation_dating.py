"""A retrospective publication ledger. Reporting links never certify isolation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.csv as csv

from casmi import usage
from casmi.studies import temporal_reach as calendar
from scripts.discovery import fit_projection, fit_routes_target
from scripts.discovery import isolation_resolution as frozen
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_isolation_dating_20261212")
ATLAS = Path("data/raw/npatlas/NPAtlas_download.tsv")
C = pl.col
PERIODS = ((2009, 2012, 2014), (2013, 2016, 2018), (2017, 2020, 2024))
io = frozen.io


def stream(path, cols, n):
    chunks = []
    count = 0
    with csv.open_csv(
        path,
        read_options=csv.ReadOptions(block_size=4 << 20),
        parse_options=csv.ParseOptions(newlines_in_values=True),
        convert_options=csv.ConvertOptions(
            include_columns=list(cols),
            column_types={k: pa.string() for k in cols},
            strings_can_be_null=True,
            null_values=[""],
        ),
    ) as reader:
        for chunk in reader:
            size = len(chunk) if n is None else min(len(chunk), n - count)
            chunks.append(chunk.slice(0, size))
            count += size
            if count == n:
                break
    return pl.from_arrow(pa.Table.from_batches(chunks)).rename(cols)


def parse(frame):
    doi = (
        C("doi")
        .str.to_lowercase()
        .str.strip_chars()
        .str.replace(r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", "")
    )
    return frame.filter(C("key").str.contains("^[A-Z]{14}-[A-Z]{10}-[A-Z]$")).with_columns(
        key=C("key").str.head(14), doi=pl.when(doi.str.contains(r"^10\.\d{4,9}/[^\s|]+$")).then(doi)
    )


def archives(n):
    lotus = parse(
        stream(
            frozen.LOTUS,
            dict(
                structure_inchikey="key",
                structure_molecular_formula="formula",
                reference_doi="doi",
                reference_wikidata="work",
                organism_taxonomy_02kingdom="kingdom",
                organism_taxonomy_08genus="genus",
            ),
            n,
        )
    )
    coconut = parse(
        stream(frozen.COCONUT, dict(standard_inchi_key="key", molecular_formula="formula", dois="doi"), n)
        .with_columns(C("doi").str.split("|"))
        .explode("doi", empty_as_null=True)
    )
    cols = dict(
        compound_inchikey="key",
        compound_molecular_formula="formula",
        original_reference_year="refyear",
        original_reference_title="title",
        original_reference_doi="doi",
        original_reference_pmid="pmid",
    )
    atlas = parse(
        pl.read_csv(ATLAS, separator="\t", quote_char=None, infer_schema=False, columns=list(cols)).rename(
            cols
        )
    ).with_columns(
        refyear=C("refyear").cast(pl.Int16, strict=False),
        title=C("title").str.to_lowercase().str.replace_all("[^a-z0-9]", ""),
        pmid=C("pmid").str.extract("^(\\d+)$"),
    )
    return lotus, coconut, atlas


def conflicts(frame, field):
    clean = frame.filter(C("doi").is_not_null() & C(field).is_not_null() & (C(field) != ""))
    return (
        clean.filter((C(field).n_unique().over("doi") > 1) | (C("doi").n_unique().over(field) > 1))
        .select("doi")
        .unique()
    )


def dates(lotus, coconut, atlas):
    bad = (
        pl.concat(
            [conflicts(f, key) for f, key in [(lotus, "work"), (atlas, "pmid"), (atlas, "title")]]
            + [atlas.group_by("doi").agg(C("refyear").n_unique().alias("n")).filter(C("n") > 1).select("doi")]
        )
        .drop_nulls()
        .unique()
    )
    works = pl.concat([f.select("doi") for f in (lotus, coconut, atlas)]).drop_nulls().unique()
    explicit = atlas.select("doi", "refyear").drop_nulls().unique().join(bad, on="doi", how="anti")

    def rule(s):
        return next((i for i, (regex, _) in enumerate(calendar._DOI_YEARS) if regex.match(s)), -1)

    names = works["doi"].to_list()
    doc = (
        works.with_columns(
            proxy=pl.Series([calendar.doi_year(s) for s in names], dtype=pl.Int16),
            rule=pl.Series([rule(s) for s in names], dtype=pl.Int8),
        )
        .join(explicit, on="doi", how="left", validate="1:1")
        .with_columns(bad=C("doi").is_in(bad["doi"].implode()), diff=C("proxy") - C("refyear"))
    )
    rates = (
        doc.filter(C("diff").is_not_null())
        .group_by("rule")
        .agg(
            n=pl.len(),
            exact=(C("diff") == 0).sum(),
            early=(C("diff") < 0).sum(),
            near=(C("diff").abs() <= 1).sum(),
            far=(C("diff").abs() > 2).sum(),
            median=C("diff").median(),
        )
        .sort("rule")
    )
    accepted = rates.filter((C("n") >= 50) & (C("far") <= 0.02 * C("n")))["rule"]
    doc = doc.with_columns(
        year=pl.when(~C("bad") & (C("diff").abs() <= 2).fill_null(True)).then(
            pl.coalesce("refyear", pl.when(C("rule").is_in(accepted.implode())).then(C("proxy")))
        )
    )
    print("dates", len(doc), len(bad), rates.to_dicts(), accepted.to_list(), flush=True)
    return doc, dict(
        works=len(doc),
        conflict=len(bad),
        atlas=len(explicit),
        dated=doc["year"].count(),
        rules=rates.to_dicts(),
        accepted=accepted.to_list(),
    )


def ledger(archives, doc):
    frames = []
    counts = {}
    for f, kind in zip(archives, ("lotus", "coconut", "atlas"), strict=True):
        counts[kind] = dict(
            rows=len(f),
            blank=f["doi"].null_count(),
            works=f["doi"].drop_nulls().n_unique(),
            keys=f["key"].n_unique(),
        )
        frames.append(
            f.select(
                "key", "formula", "doi", *(["kingdom", "genus"] if kind == "lotus" else [])
            ).with_columns(pl.lit(kind).alias("source"))
        )
    allrows = pl.concat(frames, how="diagonal").with_columns(
        genus=C("genus").str.to_lowercase().str.extract("^([a-z]{3,})$")
    )
    frame = (
        allrows.group_by("key", "doi")
        .agg(
            *(C("source").eq(k).any().alias(k) for k in counts),
            formula=pl.when(C("formula").drop_nulls().n_unique() == 1).then(
                C("formula").drop_nulls().first()
            ),
            plant=C("kingdom").eq("Archaeplastida").any().fill_null(False),
            genera=C("genus").drop_nulls().unique().sort(),
        )
        .join(doc.select("doi", "year", "rule", "refyear"), on="doi", how="left", validate="m:1")
    )
    for kind in counts:
        s = frame.filter(C(kind))
        counts[kind].update(
            dated=s["year"].count(),
            dated_works=s.filter(C("year").is_not_null())["doi"].n_unique(),
            links=len(s),
            dated_keys=s.filter(C("year").is_not_null())["key"].n_unique(),
            plant=int(s["plant"].sum()),
        )
    counts.update(
        links=len(frame),
        keys=frame["key"].n_unique(),
        dated=frame["year"].count(),
        repeated=int((frame["lotus"] & frame["coconut"]).sum()),
    )
    print("inventory", counts, usage.process(), flush=True)
    return frame, counts


def strata(frame, fit):
    unknown = frame.filter(C("year").is_null()).select("key").unique()
    out = []
    for cutoff, start, end in PERIODS:
        target = frame.filter(C("lotus") & C("year").is_between(start, end))
        early = frame.filter(C("year") <= cutoff)
        known = early.filter(C("lotus"))
        old = frame.filter(C("year") < start)
        cross = (
            target.select("key", "genera")
            .explode("genera", empty_as_null=True)
            .drop_nulls()
            .join(
                known.select("key", "genera").explode("genera", empty_as_null=True).drop_nulls(),
                on=["key", "genera"],
                how="anti",
            )
            .join(known.filter(C("genera").list.len() > 0).select("key"), on="key", how="semi")
        )
        for kind, ids in [("all", target), ("fit", target.join(fit, on="key", how="semi"))]:
            keys = ids.select("key").unique()
            repeat = keys.join(known.select("key"), on="key", how="semi")
            first = keys.join(old.select("key"), on="key", how="anti")
            out.append(
                dict(
                    through=cutoff,
                    scope=kind,
                    n=len(keys),
                    works=ids["doi"].n_unique(),
                    events=len(ids),
                    recurrent=len(repeat),
                    other_genus=len(repeat.join(cross, on="key", how="semi")),
                    prior_any=len(keys.join(early, on="key", how="semi")),
                    first_upper=len(first),
                    first_strict=len(first.join(unknown, on="key", how="anti")),
                )
            )
    return out


def fit_ids():
    binding = fit_projection._binding()
    owners = np.frombuffer(
        fit_projection._read(fit_projection.ROOT / "owners", fit_projection.OWNERS_SHA, binding["n"] * 4),
        "<u4",
    )
    _, keys = fit_routes_target.addresses(owners)
    labels = fit_routes_target.load(frozen.source.data.fit.TARGET)
    require(len(np.unique(keys)) == len(keys), "ambiguous FIT keys")
    return pl.DataFrame(dict(key=np.char.decode(keys, "ascii"), fold=labels.folds, family=labels.family))


def run(profile):
    raw = archives(60000 if profile else None)
    doc, audit = dates(*raw)
    frame, counts = ledger(raw, doc)
    if profile:
        return
    del raw, doc
    banned = frozen.source.mask(frozen.source.data.index())
    frame = frame.filter(~C("key").is_in(pl.Series(np.char.decode(banned, "ascii")).implode()))
    fit = fit_ids()
    stats = strata(frame, fit)
    print("masked", len(frame), "windows", stats, flush=True)
    path = ROOT / "events.parquet"
    with path.open("xb") as f:
        frame.sort("key", "year", "doi").write_parquet(f)
    path.chmod(0o444)
    return dict(
        audit=audit,
        counts=counts,
        masked=len(frame),
        windows=stats,
        program=digest(__file__),
        calendar=digest(calendar.__file__),
        sources={str(p): digest(p) for p in (frozen.COCONUT, frozen.LOTUS, ATLAS)},
        block=sha(banned),
        fit=fit_projection.OWNERS_SHA,
        payload=digest(path),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        record = run(args.profile)
        if record:
            io.publish(ROOT / "issue.json", scope, **record)
        else:
            print(scope.report())
