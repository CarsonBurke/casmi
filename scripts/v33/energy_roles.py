"""One measurement of each owner per exact acquisition condition in the signed ion study."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.v33 import response_checks_run as audit

ROOT = Path("data/tmp/v33_energy_roles_20261211")
CHANNEL = ["lib", "domain", "adduct", "charge", "lib_id", "domain_id", "adduct_id"]
DOSE = [f"e{i}" for i in range(6)]
PAIR = ["pair", "owner_x", "owner_y", "row_x", "row_y", "formula", "component", "fold", "similarity"]


def conditions(measured, sp):
    ids = measured["scan_id"].to_numpy()
    require(sp.kept[ids].all() and measured["scan_id"].is_unique().all(), "bad acquisition")
    x = sp.ce[ids]
    require(x.shape == (len(ids), 6), "unexpected energy shape")
    ce = np.where(np.isfinite(x) & (x > 0), x, 0.0)
    ok = (ce.max(1) > 0) & (np.abs(sp.charge[ids]) == 1)
    fields = {key: getattr(sp, key)[ids] for key in ("charge", "domain_id", "adduct_id", "lib_id")}
    for name in ("domain_id", "adduct_id", "lib_id"):
        ok &= fields[name] >= 0
    return measured.with_columns(
        *(pl.Series(k, v) for k, v in fields.items()),
        *(pl.Series(k, v) for k, v in zip(DOSE, ce.T, strict=True)),
    ).filter(pl.Series(ok))


def nominate(pairs, scans):
    """One aligned pair, never a Cartesian product of independent replicates."""
    table = (
        scans.group_by("pair", *CHANNEL, *DOSE)
        .agg(
            pl.col("scan_id").filter(pl.col("side") == 0).min().cast(pl.Int64).alias("s"),
            pl.col("scan_id").filter(pl.col("side") == 1).min().cast(pl.Int64).alias("t"),
        )
        .drop_nulls(["s", "t"])
        .sort("pair", "s", "t")
    )
    anchor = table.unique("pair", keep="first", maintain_order=True)
    source = pairs.with_row_index("pair")
    require(
        anchor.select("pair", "s", "t", "domain", "lib").equals(
            source.select("pair", "s", "t", "domain", "lib")
        ),
        "missing or changed anchor",
    )
    require(pl.concat([table["s"], table["t"]]).is_unique().all(), "acquisition reuse")
    table = table.join(source.select(*PAIR), on="pair", validate="m:1", maintain_order="left")
    table = table.with_columns(
        pl.concat_list(*DOSE).alias("ce"),
        pl.sum_horizontal([(pl.col(c) > 0).cast(pl.UInt8) for c in DOSE]).alias("levels"),
    ).with_columns(
        (pl.sum_horizontal([pl.col(c).cast(pl.Float64) for c in DOSE]) / pl.col("levels")).alias("energy"),
        (pl.col("levels") > 1).alias("stepped"),
    )
    table = table.with_columns(
        (pl.col("s") == pl.col("s").first().over("pair")).alias("selected"),
        pl.all_horizontal([pl.col(k) == pl.col(k).first().over("pair") for k in CHANNEL]).alias(
            "same_channel"
        ),
        pl.any_horizontal([pl.col(k) != pl.col(k).first().over("pair") for k in DOSE]).alias(
            "different_energy"
        ),
        (pl.col("energy") != pl.col("energy").first().over("pair")).alias("distinct_mean"),
    )
    return table.select(
        *PAIR,
        "s",
        "t",
        *CHANNEL,
        "selected",
        "same_channel",
        "different_energy",
        "distinct_mean",
        "ce",
        "energy",
        "levels",
        "stepped",
    )


def collect():
    pairs, rows, _ = audit.load()
    sp = PackedSpectra.load(audit.SPECTRA)
    own = rows.select("pair", "mol_id").with_row_index("idx").with_columns(side=pl.col("idx") % 2)
    scans = (
        pl.scan_parquet(audit.EPOCH / "scan_meta.parquet")
        .filter(pl.col("mol_id").is_in(own["mol_id"].implode()) & ~pl.col("lib").str.contains("multiplex"))
        .select("mol_id", "scan_id", "lib", "domain", "adduct")
        .collect()
        .join(own, on="mol_id", validate="m:1")
    )
    table = nominate(pairs, conditions(scans, sp))
    ids = table.select("s", "t").to_numpy().ravel()
    source = (
        pl.scan_parquet(
            checked(audit.LIBRARY / "spectra_store/meta.parquet", audit.RAW), row_index_name="scan_id"
        )
        .filter(pl.col("scan_id").is_in(pl.Series(ids, dtype=pl.UInt32).implode()))
        .select(
            "scan_id", "mol_id", "lib", "domain", "adduct", "adduct_id", "domain_id", "lib_id", "precursor_mz"
        )
        .collect()
        .sort("scan_id")
    )
    order = np.argsort(ids)
    require(np.array_equal(source["scan_id"], ids[order]), "unresolved raw acquisitions")
    owner = table.select("owner_x", "owner_y").to_numpy().ravel()
    require(np.array_equal(source["mol_id"], owner[order]), "raw owner drift")
    for name in CHANNEL:
        if name != "charge":
            require(np.array_equal(source[name], table[name].to_numpy()[order // 2]), f"raw {name} drift")
    require(np.array_equal(source["precursor_mz"], sp.precursor_mz[ids[order]]), "precursor drift")
    raw_ce = np.load(audit.LIBRARY / "spectra_store/ce.npy", mmap_mode="r")
    require(np.array_equal(raw_ce[ids], sp.ce[ids], equal_nan=True), "physical dose drift")
    return table, sp


def census(rows):
    out = {}
    near = pl.col("similarity") >= 0.50
    held = pl.col("fold") == 0
    for name, query in (("fit", ~held), ("fit4", pl.col("fold") == 4), ("held", held), ("near", held & near)):
        block = rows.filter(query)
        extra = block.filter(~pl.col("selected"))
        same = extra.filter("same_channel")
        out[name] = {
            "pairs": block["pair"].n_unique(),
            "n": len(block),
            "selected": int(block["selected"].sum()),
            "alternate": len(extra),
            "with_alternate": extra["pair"].n_unique(),
            "additional_same": len(same),
            "with_same": same["pair"].n_unique(),
            "distinct_mean": same.filter("distinct_mean")["pair"].n_unique(),
            "stepped": int(block["stepped"].sum()),
        }
    return out


if __name__ == "__main__":
    scope = usage.Scope()
    table, _ = collect()
    ROOT.mkdir(exist_ok=True)
    require(not (ROOT / "nominations.parquet").exists(), "new destination required")
    table.write_parquet(ROOT / "nominations.parquet")
    report = {
        "cohort": audit.PAIR,
        "projection": audit.PROJECTION,
        "manifest": audit.MANIFEST,
        "metadata": audit.RAW,
        "rows": receipt.file_digest(ROOT / "nominations.parquet"),
        "groups": census(table),
        "source": receipt.file_digest(Path(__file__)),
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(ROOT / "nominations.json", report)
    print(receipt.file_digest(ROOT / "nominations.json"), report)
