"""Measure article breadth and stereochemical agreement on fixed members."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.csv as csv

from casmi import usage
from scripts.discovery import source_selection_grade as baseline
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_isolation_resolution_20261212")
COCONUT = Path("data/raw/coconut/coconut_csv-10-2026.csv")
LOTUS = Path("data/raw/lotus/260413_frozen_metadata.csv.gz")
source, io = baseline.issue, baseline.io
ARMS = ("strict", "broad", "unqualified", "manual", "quality", "union", "supplier", "combined")
CHECKS = (("strict", "broad"), ("strict", "unqualified"), ("combined", "supplier"))
C = pl.col


def derive(coconut, lotus):
    coconut = (
        coconut.filter(C("stereo").str.contains(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$"))
        .group_by("stereo")
        .agg(
            (
                (C("level") == "5")
                & C("cas").str.contains(r"^[0-9]{2,7}-[0-9]{2}-[0-9]$")
                & C("name").str.contains(r"^[a-zA-Z]{3,23}( [a-zA-Z0-9]{1,5})?$")
                & (C("name").str.to_lowercase() != C("iupac").str.to_lowercase())
            )
            .fill_null(False)
            .any()
            .alias("quality")
        )
        .with_columns(ik14=C("stereo").str.slice(0, 14))
    )
    lot = lotus.filter(C("stereo").str.contains(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")).select(
        "stereo",
        ik14=C("stereo").str.slice(0, 14),
        manual=(C("manual") == "Y").fill_null(False),
        assigned=(
            (C("total").cast(pl.Float32, strict=False) >= 0)
            & (C("unspecified").cast(pl.Float32, strict=False) == 0)
        ).fill_null(False),
        doi=C("doi").str.strip_chars().str.to_lowercase().str.extract(r"^(10\.[0-9]{4,9}/\S+)$", 1),
    )
    refs = lot.filter(C("doi").is_not_null()).group_by("doi").agg(width=C("ik14").n_unique())
    paired = lot.join(refs, on="doi", how="left", validate="m:1").join(
        coconut.select("stereo").with_columns(exact=pl.lit(True)), on="stereo", how="left", validate="m:1"
    )
    resolved = C("assigned") & C("exact").fill_null(False)
    items = paired.group_by("ik14").agg(
        strict=(resolved & (C("width") <= 8)).any(),
        broad=(resolved & (C("width") >= 32)).any(),
        reference=C("width").is_not_null().any(),
        manual=C("manual").any(),
    )
    names = coconut.group_by("ik14").agg(C("quality").any(), present=pl.lit(True))
    result = items.join(names, on="ik14", how="full", coalesce=True, validate="1:1").fill_null(False)
    result = result.with_columns(unqualified=C("reference") & C("present"), union=C("strict") | C("manual"))
    return result.select("ik14", *ARMS[:6]).sort("ik14"), dict(
        reports=len(refs),
        resolved_rows=int(paired.select(resolved.sum()).item()),
        narrow=int((refs["width"] <= 8).sum()),
        broad=int((refs["width"] >= 32).sum()),
    )


def evidence(n):
    def read(path, cols):
        options = csv.ConvertOptions(
            include_columns=list(cols),
            column_types={k: pa.string() for k in cols},
            strings_can_be_null=True,
            null_values=[""],
        )
        chunks = []
        count = 0
        with csv.open_csv(
            path,
            read_options=csv.ReadOptions(block_size=4 << 20),
            parse_options=csv.ParseOptions(newlines_in_values=True),
            convert_options=options,
        ) as reader:
            for chunk in reader:
                size = len(chunk) if n is None else min(n - count, len(chunk))
                chunks.append(chunk.slice(0, size))
                count += size
                if count == n:
                    break
        return pl.from_arrow(pa.Table.from_batches(chunks)).rename(cols)

    coconut = read(
        COCONUT,
        dict(
            standard_inchi_key="stereo", annotation_level="level", cas="cas", name="name", iupac_name="iupac"
        ),
    )
    lotus = read(
        LOTUS,
        dict(
            structure_inchikey="stereo",
            reference_doi="doi",
            manual_validation="manual",
            structure_stereocenters_total="total",
            structure_stereocenters_unspecified="unspecified",
        ),
    )
    result, stats = derive(coconut, lotus)
    stats.update(
        coconut=len(coconut),
        lotus=len(lotus),
        keys=len(result),
        support={k: int(result[k].sum()) for k in ARMS[:6]},
    )
    print(stats, usage.process(), flush=True)
    return result, stats


def cards(words, original, lookup, features):
    idx = np.searchsorted(lookup, words).clip(max=len(lookup) - 1)
    active = (lookup[idx] == words) & original.active
    values = {k: features[k][idx] & active for k in ARMS[:6]}
    values["supplier"] = (original.natural > 0) & active
    values["combined"] = values["union"].astype(np.uint8) + values["supplier"]
    return dict(active=active, **values)


def run(profile):
    t = perf_counter()
    frame, stats = evidence(60000 if profile else None)
    if profile:
        return
    keys = source.data.index()
    mask = source.mask(keys)
    lookup = frame["ik14"].to_numpy().astype("S14")
    require((lookup[1:] > lookup[:-1]).all(), "ambiguous metadata")
    features = {k: frame[k].to_numpy() for k in ARMS[:6]}
    reports = {}
    for name in source.PANELS:
        original, doc = baseline.release(name)
        words, _, axis = source.panel(name, doc["axes"], keys, mask)
        require(sha(mask) == doc["block"] and axis == doc["reports"][name]["binding"], "changed assignment")
        tape = cards(words, original, lookup, features)
        reports[name] = dict(
            axis=axis,
            payload=io.save(ROOT / (name + ".npz"), **tape),
            cells={k: int(np.count_nonzero(x)) for k, x in tape.items()},
        )
        print(name, reports[name]["cells"], flush=True)
    return dict(
        earlier=baseline.PIN,
        program=digest(__file__),
        sources={str(p): digest(p) for p in (COCONUT, LOTUS)},
        pricing=digest(source.__file__),
        archive=digest(baseline.__file__),
        reports=reports,
        arms=ARMS,
        checks=CHECKS,
        stats=stats,
        elapsed=perf_counter() - t,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        result = run(args.profile)
        if result:
            io.publish(ROOT / "issue.json", scope, **result)
        else:
            print(scope.report())
