"""Price a measured same-formula assignment panel on the frozen ksel S2 groups."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import usage
from casmi.cache import random_access
from casmi.data.mirrors import Mirrors
from casmi.receipt import file_digest
from casmi.spectra import LIBS

S2 = Path("data/e2s/ksel/s2.parquet")
KG = Path("data/e2s/kgroups")
ANCHORS = Path("data/e2s/isomers/anchors")
CE_TOL = 2.0
PRECURSOR_PPM = 30.0
PRECURSOR_MIN_DA = 0.003


def pair_scans(scans, spec, copies):
    """Return the scan pair selected per member pair. Input is one formula group's member scans."""
    by_protocol = {}
    for (mol, row, key), ids in scans:
        for s in ids:
            if not spec.kept[s] or abs(spec.charge[s]) != 1 or spec.off[s + 1] - spec.off[s] < 4:
                continue
            ce = np.sort(spec.ce[s][np.isfinite(spec.ce[s])])
            protocol = spec.lib_id[s], spec.domain_id[s], spec.adduct_id[s], len(ce)
            by_protocol.setdefault(protocol, []).append((mol, row, key, s, ce))
    best = {}
    for (*_, ce_count), within in by_protocol.items():
        for a, b in combinations(within, 2):
            m1, row1, key1, s1, ce1 = a
            m2, row2, key2, s2, ce2 = b
            if m1 == m2 or key1 == key2 or copies[s1] == copies[s2]:
                continue
            lowest = min(spec.precursor_mz[s1], spec.precursor_mz[s2])
            dprec = abs(spec.precursor_mz[s1] - spec.precursor_mz[s2])
            if not np.isfinite(lowest) or lowest <= 0 or dprec > max(PRECURSOR_MIN_DA, lowest * PRECURSOR_PPM * 1e-6):
                continue
            dce = float(np.max(np.abs(ce1 - ce2), initial=0))
            if dce > CE_TOL:
                continue
            rank = (ce_count == 0, dce, s1, s2)
            previous = best.get((m1, m2))
            if previous is None or rank < previous[0]:
                best[m1, m2] = (rank, (m1, m2, row1, row2, key1, key2, s1, s2, ce_count, dce))
    return [row for _, row in best.values()]


def run():
    s2 = pl.read_parquet(S2)
    members = (pl.scan_parquet(KG / "members.parquet").select("mol_id", "group", "formula", "split", "list_row", "spectra")
               .join(s2.select("mol_id", "group").lazy(), on=["mol_id", "group"], how="semi").collect(engine="streaming"))
    cands = (pl.scan_parquet(KG / "cands.parquet").filter(pl.col("kind") == 0).select("group", mol_id="owner", key="key")
             .join(s2.select("mol_id", "group").lazy(), on=["mol_id", "group"], how="semi").collect(engine="streaming"))
    roster = members.join(cands, on=["mol_id", "group"], validate="1:1")
    assert roster.height == s2.height
    assert roster.filter(pl.col("key") == "").is_empty()
    assert roster.group_by("group").agg(pl.col("formula").n_unique().alias("n")).filter(pl.col("n") != 1).is_empty()
    names = ("kept", "charge", "off", "ce", "lib_id", "domain_id", "adduct_id", "precursor_mz")
    columns = {name: np.load(KG / "spectra" / f"{name}.npy", mmap_mode="r") for name in names}
    for column in columns.values():
        random_access(column)
    spec = SimpleNamespace(**{name: np.asarray(column) for name, column in columns.items()})
    mirrors = Mirrors.open()
    copies = mirrors.group
    all_rows = []
    for (group, formula), g in roster.sort("mol_id").group_by("group", "formula"):
        scans = (((mol, row, key), ids) for mol, row, key, ids in g.select("mol_id", "list_row", "key", "spectra").iter_rows())
        all_rows.extend((group, formula, *row) for row in pair_scans(scans, spec, copies))
    pairs = pl.DataFrame(all_rows, schema=["group", "formula", "m1", "m2", "row1", "row2", "key1", "key2",
                                         "s1", "s2", "ce_count", "ce_error"], orient="row").sort("group", "m1", "m2")
    fp = np.load(ANCHORS / "fp.npy", mmap_mode="r")
    fp_status = np.load(ANCHORS / "status.npy", mmap_mode="r")
    m1, m2, s1 = (pairs[k].to_numpy() for k in ("m1", "m2", "s1"))
    a, b = fp[m1], fp[m2]
    count = np.bitwise_count(a & b).sum(axis=1)
    total = np.bitwise_count(a | b).sum(axis=1)
    sim = np.divide(count, total, where=total > 0, out=np.full(len(pairs), np.nan))
    sim[(fp_status[m1] != 0) | (fp_status[m2] != 0)] = np.nan
    pairs = pairs.with_columns(
        lib=pl.Series([LIBS[int(i)] for i in spec.lib_id[s1]]),
        tanimoto=pl.Series(sim).fill_nan(None),
        known_ce=pl.col("ce_count") > 0,
    ).with_columns(
        source=pl.when(pl.col("lib") == "enveda-180").then(pl.lit("e180")).otherwise(pl.lit("other")),
        band=pl.when(pl.col("tanimoto").is_null()).then(pl.lit("unavailable"))
        .when(pl.col("tanimoto") < .5).then(pl.lit("<.5"))
        .when(pl.col("tanimoto") < .7).then(pl.lit(".5 to <.7")).otherwise(pl.lit(">=.7")),
    )
    return pairs, {"roster_members": roster.height, "roster_groups": roster["group"].n_unique()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        pairs, info = run()
        summary = pairs.group_by("source", "known_ce", "band").agg(
            pairs=pl.len(), groups=pl.col("group").n_unique(), formulas=pl.col("formula").n_unique(),
        ).sort("source", "known_ce", "band")
        pairs.write_parquet(args.out / "pairs.parquet")
        summary.write_csv(args.out / "summary.tsv", separator="\t")
        paths = [S2, KG / "build.json", KG / "members.parquet", KG / "cands.parquet"]
        info["inputs"] = {str(p): file_digest(p) for p in paths}
    info.update(pairs=pairs.height, scope=scope.report(), main=usage.process())
    info["groups"] = pairs.group_by("source", "known_ce").agg(
        groups=pl.col("group").n_unique(), pairs=pl.len()).sort("source", "known_ce").to_dicts()
    (args.out / "usage.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
