"""Metadata-only alternatives, then a separate measurement-only reference test."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi.cache import random_access
from casmi.eval.replay import require
from casmi.retrieval import reflib_v2 as lib

CONDITION = ["pair", "lib", "domain", "adduct", "charge", "energy"]
ARMS = ("repeat", "energy", "external", "single")


def conditions(rows, sp):
    """Use the same positive energy vector and ion vocabulary as ion_pairs.population."""
    ids = rows["scan_id"].to_numpy()
    require(sp.kept[ids].all(), "outside packed spectrum support")
    ce = sp.ce[ids]
    ce = np.ascontiguousarray(np.where(np.isfinite(ce) & (ce > 0), ce, 0.0))
    nonempty = (
        (ce.max(1) > 0) & (np.abs(sp.charge[ids]) == 1) & (sp.domain_id[ids] >= 0) & (sp.adduct_id[ids] >= 0)
    )
    return rows.with_columns(
        charge=pl.Series(sp.charge[ids]),
        energy=pl.Series(ce.view(f"S{ce.strides[0]}").ravel().tolist(), dtype=pl.Binary),
    ).filter(nonempty)


def choose(originals, available):
    """One nomination per pair per condition. No peak values, roles or labels as tie breakers."""
    require(originals["mol_id"].is_unique().all(), "reused target owner")
    keys = ["pair", "side", "mol_id", "adduct", "charge"]
    index = originals.select(
        *keys,
        pl.col("scan_id").alias("original"),
        pl.col("lib").alias("source"),
        pl.col("energy").alias("ce"),
    )
    rows = available.join(index, on=["mol_id", "adduct", "charge"], how="inner", validate="m:1")
    rows = rows.filter(pl.col("original") != pl.col("scan_id")).with_columns(
        same_ce=pl.col("energy") == pl.col("ce"),
        public=~(pl.col("lib").str.contains("(?i)enveda") | (pl.col("domain") == "timstof")),
    )
    singles = (
        rows.filter("public")
        .sort("same_ce", "scan_id", descending=[True, False])
        .unique(["pair", "side"], keep="first")
        .select("pair", "side", "scan_id", "same_ce", "lib", "domain")
    )
    rows = rows.filter(pl.col("public") | (pl.col("source") == pl.col("lib")))
    rows = rows.group_by(*CONDITION, "same_ce", "public", "side").agg(pl.col("scan_id").min())
    cells = [*CONDITION, "same_ce", "public"]
    sides = [
        rows.filter(pl.col("side") == k).select(*cells, pl.col("scan_id").alias(name))
        for k, name in enumerate(("a", "b"))
    ]
    both = (
        sides[0]
        .join(sides[1], on=cells, validate="1:1")
        .with_columns(
            arm=pl.when("public")
            .then(pl.lit("external"))
            .when("same_ce")
            .then(pl.lit("repeat"))
            .otherwise(pl.lit("energy"))
        )
        .sort("same_ce", "a", "b", descending=[True, False, False])
        .unique(["pair", "arm"], keep="first")
    )
    return both.sort("pair", "arm"), singles.sort("pair", "side")


def observations(both, single, pairs):
    """Long table for the grader. Original order fixes orientation for each independent vote."""
    chosen = []
    for r in both.iter_rows(named=True):
        for side, k in enumerate(("a", "b")):
            chosen.append((r["pair"], r["arm"], side, r[k], r["lib"], r["domain"], r["same_ce"]))
    for r in single.iter_rows(named=True):
        chosen.append((r["pair"], "single", r["side"], r["scan_id"], r["lib"], r["domain"], r["same_ce"]))
    columns = ("pair", "arm", "side", "alternate", "lib", "domain", "same_ce")
    rows = pl.DataFrame(chosen, schema=columns, orient="row")
    anchor = pairs.with_row_index("pair").select("pair", "s", "t", "component", "similarity")
    return rows.join(anchor, on="pair", validate="m:1", maintain_order="left")


def bank(root, sp):
    def load(k):
        array = np.load(root / f"{k}.npy", mmap_mode="r")
        random_access(array)
        return array

    data = SimpleNamespace(
        precursor_mz=sp.precursor_mz,
        is_neg=sp.charge < 0,
        peak_off=load("peak_off"),
        peak_mz=load("mz"),
        peak_in=load("intensity"),
    )
    data._sims = lib.Reflib._sims.__get__(data)
    return data


def similarity(data, q, references):
    """Batch fragment entropy. Apply the production copy rule on every potentially matching edge."""
    scans = []
    for i in q:
        sl = slice(data.peak_off[i], data.peak_off[i + 1])
        scans.append(lib.Scan(data.peak_mz[sl], data.peak_in[sl], data.precursor_mz[i], data.is_neg[i]))
    observed = lib.prepare(scans)
    iq = np.repeat(np.arange(len(q)), references.shape[1])
    full, frag, _ = data._sims(observed, iq, references.ravel(), frag=True)
    potential = (np.maximum(full, frag) >= lib.COPY_SIM).reshape(references.shape)
    copy = np.zeros(len(q), bool)
    for i in np.flatnonzero(potential.any(1)):
        copy[i] = lib.is_query_copy_mask(data, observed, references[i], scan_idx=i).any()
    require(np.isfinite(frag).all(), "invalid measured similarities")
    return frag.reshape(references.shape), copy


def grade(rows, data):
    """Original scan versus two alternative references; reverse direction for external singletons."""
    single = (rows["arm"] == "single").to_numpy()
    side = rows["side"].to_numpy()
    anchors = rows.select("s", "t").to_numpy()
    alt = rows["alternate"].to_numpy()
    paired = anchors[~single]
    require(np.array_equal(paired[::2], paired[1::2]), "unaligned alternatives")
    require(np.array_equal(side[~single], np.tile([0, 1], len(paired) // 2)), "changed order")
    refs = anchors.copy()
    refs[~single] = np.repeat(alt[~single].reshape(-1, 2), 2, axis=0)
    q = np.where(single, alt, anchors[np.arange(len(rows)), side])
    require(not (q[:, None] == refs).any(), "acquisition reused")
    score, copy = similarity(data, q, refs)
    # Even an alternative observed for one side only must be separated
    # from both original measurements. Drop the whole pair for two-sided arms.
    copy[~single] = np.repeat(copy[~single].reshape(-1, 2).any(1), 2)
    if len(paired):
        _, same = similarity(data, alt[~single][::2], alt[~single][1::2, None])
        copy[~single] |= np.repeat(same, 2)
    margin = (score[:, 0] - score[:, 1]) * (1 - 2 * side.astype(np.int64))
    return rows.with_columns(
        copy=pl.Series(copy),
        margin=pl.Series(margin),
        earlier=pl.Series(alt < anchors[np.arange(len(rows)), side]),
    )


def summary(rows):
    report = {}
    for arm in ARMS:
        r = rows.filter(pl.col("arm") == arm)
        ok = r.filter(~pl.col("copy"))
        margin = ok["margin"].to_numpy()
        values = np.where(np.abs(margin) <= 1e-8, 0.5, (margin > 0).astype(float))
        out = dict(
            nominated=r["pair"].n_unique(),
            copies=int(r["copy"].sum()),
            n=len(ok),
            pairs=ok["pair"].n_unique(),
            components=ok["component"].n_unique(),
            earlier=int(ok["earlier"].sum()),
            matched_energy=int(ok["same_ce"].sum()),
            source=Counter(ok["lib"]),
            single=float(values.mean()) if len(ok) else None,
        )
        if len(ok) and arm != "single":
            out["both"] = float((values.reshape(-1, 2) == 1).all(1).mean())
        report[arm] = out
    return report
