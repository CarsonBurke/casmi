"""Build physically isolated blind queries, a negative control and fresh training data.

Only a single test.parquet and the two approved training files cross to an
inference experiment. Neither original and corrupted scans together nor any
parent directory is an allowed runtime input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import config, set_num_threads

from casmi import receipt, usage
from casmi.chem import parse_adduct, tanimoto
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.retrieval.reflib_v2 import (
    COPY_ADDUCT_DELTAS_NEG,
    COPY_ADDUCT_DELTAS_POS,
    COPY_ADDUCT_TOL,
    COPY_PREC,
    Reflib,
    Scan,
    is_query_copy_mask,
    prepare,
)
from scripts.discovery.far_panel import OBS, PARENT, PLAN, ROOT, SHARDS, VETO_SHA, identifier
from scripts.discovery.lineage import cached_bits
from scripts.discovery.lineage_core import THRESHOLD, check, nearest

POPULATION = "34adb0e0e6e5a2b99babefdc98b94066ba325a911831ba07a213ed3483b02646"
BUNDLE = ROOT / "frozen"


def inputs(population=POPULATION):
    plan = json.loads(checked(PARENT / "plan.json", PLAN).read_bytes())
    frozen = json.loads(checked(ROOT / "population.json", population).read_bytes())
    source = json.loads(checked(ROOT / "census.json", frozen["census"]).read_bytes())
    check(
        (source["fold"], source["plan"], source["quarantine"]) == (SHARDS, PLAN, VETO_SHA),
        "training source drift",
    )
    q = pl.read_parquet(checked(ROOT / "population.parquet", frozen["population"]["sha256"]))
    raw = pl.read_parquet(checked(PARENT / "inputs/test.parquet", plan["provenance"]["test_sha256"]))
    panel = q.filter("selected").sort("opaque")
    check(len(panel) == panel["opaque"].n_unique() == panel["truth_key"].n_unique() == 739, "cohort size")
    check(panel["closure"].explode(empty_as_null=False).is_unique().all(), "alias collision")
    disallowed = ["old_near", "old_alias", "old_skeleton", "old_scaffold", "is_e180_owner"]
    check(not panel.select(pl.any_horizontal(disallowed)).to_series().any(), "old family or source")
    check(
        panel["independent"].all() and panel["approved"].all() and panel["complete"].all(), "ineligible owner"
    )
    check((panel["regime"] == "C3").sum() == 483 and panel["naturally_absent"].sum() == 159, "role mismatch")
    return q, panel, raw


def project(raw, panel):
    check(raw.columns == ["spectrum_id", "molecule_id", *OBS.values()], "nonphysical fields")
    out = (
        raw.join(
            panel.select(pl.col("id").alias("molecule_id"), "opaque"),
            on="molecule_id",
            how="inner",
            maintain_order="left",
            validate="m:1",
        )
        .sort("opaque", maintain_order=True)
        .with_columns(pl.col("opaque").alias("molecule_id"))
        .drop("opaque")
    )
    out = out.with_columns(
        pl.Series("spectrum_id", [identifier("scan/" + name) for name in out["spectrum_id"]])
    )
    check(
        out["spectrum_id"].is_unique().all() and len(out) == panel["scan_ids"].list.len().sum(), "scan loss"
    )
    check(out["molecule_id"].unique(maintain_order=True).equals(panel["opaque"]), "owner loss")
    return out


def negative(frame):
    """Deterministic scan-only placebo. No identity or label is used."""
    stream = []
    for name, y in frame.select("spectrum_id", "ms2_normalized_intensities").iter_rows():
        seed = hashlib.sha256(("within-scan-v1/" + name).encode()).digest()
        stream.append(np.random.default_rng(int.from_bytes(seed[:16], "little")).permutation(y).tolist())
    return frame.with_columns(
        pl.Series("ms2_normalized_intensities", stream, dtype=frame.schema["ms2_normalized_intensities"])
    )


def observed(frame):
    scans = []
    for mz, y, pmz, adduct in frame.select(
        "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"
    ).iter_rows():
        check(len(mz) == len(y) > 0 and np.isfinite(pmz) and pmz > 0, "bad scan")
        scans.append(Scan(np.asarray(mz), np.asarray(y), pmz, adduct.strip().endswith("-")))
    return prepare(scans)


def library(frame):
    n = frame["ms2_mzs"].list.len().to_numpy()
    return SimpleNamespace(
        precursor_mz=frame["precursor_mz"].to_numpy(),
        is_neg=frame["adduct"].str.ends_with("-").to_numpy(),
        peak_off=np.r_[np.int64(0), np.cumsum(n, dtype=np.int64)],
        peak_mz=frame["ms2_mzs"].explode(empty_as_null=False).to_numpy(),
        peak_in=frame["ms2_normalized_intensities"].explode(empty_as_null=False).to_numpy(),
    )


def copy_indices(query, bank, available):
    """Mass-window index only powers candidate filtering. Use the common copy rule."""
    bank._sims = Reflib._sims.__get__(bank)
    blocked = np.zeros(len(bank.precursor_mz), bool)
    check(np.isfinite(bank.precursor_mz[available]).all(), "unresolved precursor")
    for neg, deltas in ((False, COPY_ADDUCT_DELTAS_POS), (True, COPY_ADDUCT_DELTAS_NEG)):
        pool = available[bank.is_neg[available] == neg]
        order = pool[np.argsort(bank.precursor_mz[pool])]
        mz = bank.precursor_mz[order]
        shifts = np.r_[0.0, -deltas, deltas]
        tol = np.full(len(shifts), COPY_ADDUCT_TOL)
        tol[0] = COPY_PREC
        for j in np.flatnonzero(query.neg == neg):
            centers = query.pmz[j] + shifts
            lo = mz.searchsorted(centers - tol - 1e-9)
            hi = mz.searchsorted(centers + tol + 1e-9)
            if np.array_equal(lo, hi):
                continue
            ids = np.unique(np.concatenate([order[a:b] for a, b in zip(lo, hi, strict=True) if b > a]))
            blocked[ids[is_query_copy_mask(bank, query, ids, scan_idx=j)]] = True
    return np.flatnonzero(blocked)


def components(panel, bits):
    """Family clusters for paired resampling, independent of the model."""
    parent = list(range(len(panel)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    def merge(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    for col in ("skeleton", "scaffold", "family_id"):
        first = {}
        for i, val in enumerate(panel[col]):
            if val:
                merge(i, first.setdefault(val, i))
    left, right = np.nonzero(np.triu(tanimoto(bits, bits) >= THRESHOLD, 1))
    for i, j in zip(left, right, strict=True):
        merge(int(i), int(j))
    return np.array([root(i) for i in range(len(parent))], np.int32)


def direct_mass_support(test, panel):
    labels = dict(panel.select("opaque", "truth_mass").iter_rows())
    hits = set()
    for owner, name, mz in test.select("molecule_id", "adduct", "precursor_mz").iter_rows():
        adduct = parse_adduct(name)
        if adduct is None:
            continue
        neutral = adduct.neutral_mass(mz)
        if abs(neutral - labels[owner]) <= max(neutral * 15e-6, 0.005):
            hits.add(owner)
    return panel["opaque"].is_in(hits).to_numpy()


def select_training(q, panel, raw, held):
    # The compact measured arm admits no external checkpoints, prior targets,
    # published candidate lists or library indexes. Every role is explicit.
    old = ["old_alias", "old_near", "old_scaffold", "old_skeleton"]
    pool = q.filter(pl.col("approved") & pl.col("complete") & ~pl.col("selected") & ~pl.any_horizontal(old))
    pooled = len(pool)
    targets = set(panel["closure"].explode(empty_as_null=False))
    collisions = pl.Series([not targets.isdisjoint(keys) for keys in pool["closure"]])
    sc = panel["scaffold"].filter(panel["scaffold"] != "").implode()
    conflict = (
        collisions
        | pool["scaffold"].is_in(sc)
        | pool["family_id"].is_in(panel["family_id"].implode())
        | pool["skeleton"].is_in(panel["skeleton"].implode())
    )
    pool = pool.filter(~conflict)
    bits = cached_bits(pool["smiles"])
    _, close = nearest(held, bits, np.ones((1, len(pool)), bool))
    pool = pool.filter(pl.Series(~close)).sort("opaque")
    train = project(raw, pool)
    cut = copy_indices(observed(project(raw, panel)), library(train), np.arange(len(train)))
    blocked = set(train[cut]["molecule_id"])
    keys = set(pool.filter(pl.col("opaque").is_in(blocked))["closure"].explode(empty_as_null=False))
    safe = pool.filter(pl.Series([keys.isdisjoint(names) for names in pool["closure"]]))
    check(
        len(safe) > 0
        and not set(safe["scan_ids"].explode(empty_as_null=False))
        & set(panel["scan_ids"].explode(empty_as_null=False)),
        "direct acquisition overlap",
    )
    train = project(raw, safe)
    truth = safe.select(pl.col("opaque").alias("molecule_id"), "truth_key", "smiles", "truth_formula")
    accounting = {
        "pool": pooled,
        "structural": int(conflict.sum()),
        "close": int(close.sum()),
        "copies": len(cut),
        "copy_owners": len(pool) - len(safe),
        "kept": len(safe),
        "scans": len(train),
    }
    return train, truth, accounting


def main(population):
    scope = usage.Scope()
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    q, panel, raw = inputs(population)
    bits = cached_bits(panel["smiles"])
    test = project(raw, panel)
    control = negative(test)
    train, supervision, details = select_training(q, panel, raw, bits)
    support = direct_mass_support(test, panel)
    check(np.array_equal(support, direct_mass_support(control, panel)), "placebo mass channel changed")
    group = components(panel, bits)
    judge = panel.select(
        "opaque", "truth_key", "regime", "naturally_absent", "is_np_owner", "multi_scan", "multi_pmz"
    ).with_columns(pl.Series("family", group), pl.Series("mass_supported", support))
    outputs = {
        "query/test.parquet": test,
        "placebo/test.parquet": control,
        "fit/scans.parquet": train,
        "fit/owners.parquet": supervision,
        "judge/targets.parquet": judge,
    }
    check(not BUNDLE.exists(), "frozen release exists")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        for name, table in outputs.items():
            path = stage / name
            path.parent.mkdir(exist_ok=True)
            table.write_parquet(path)
        stats = {
            "query": len(panel),
            "scans": len(test),
            "groups": len(np.unique(group)),
            "max_group": int(np.bincount(group).max()),
            "changed_scans": int(
                (test["ms2_normalized_intensities"] != control["ms2_normalized_intensities"]).sum()
            ),
            "mass_support": int(support.sum()),
            "natural_mass_support": int((support & panel["naturally_absent"].to_numpy()).sum()),
        }
        proof = {
            "population": population,
            "source": receipt.file_digest(Path(__file__)),
            "outputs": {key: receipt.file_digest(stage / key) for key in outputs},
            "train": details,
            "test": stats,
            "usage": scope.report(),
            "process": usage.process(),
        }
        receipt.write(stage / "release.json", proof)
        stage.rename(BUNDLE)
    print(stats, details, proof["process"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--population", default=POPULATION)
    main(cli.parse_args().population)
