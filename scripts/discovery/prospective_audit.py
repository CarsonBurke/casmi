"""Coverage and physical copy controls for the issued development draw. No model reads."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import usage
from casmi.data import corpus
from casmi.data.mirrors import N_MIN, PREC, PROCESSED_MIN_PEAKS, subset_copy
from casmi.isoformer.library_copy import SUBSET_PREC_TOL, _equal_peaks
from scripts.discovery import panel_inner_folds, panel_spectra, prospective
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_export as export
from scripts.discovery import prospective_frame as frame
from scripts.discovery import prospective_judge as judge
from scripts.discovery.prospective_frame import require, sha

LEDGER = Path("data/tmp/historical_exposure_20261211/ledger.parquet")
LEDGER_SHA = "06e12c1992355c9eef0780d87e976a42fa0fc50c10fd335e7c6a35e650a2641e"
OUTPUT = frame.ROOT / "audit.json"
COMPONENTS = ("fit", "development", "other_query")
MODES = ("mirrors", "processed", "short")


@dataclass(frozen=True)
class Peaks:
    group: np.ndarray
    pmz: np.ndarray
    mode: np.ndarray
    off: np.ndarray
    mz: np.ndarray
    intensity: np.ndarray


def metadata(scans, owners):
    require(sha(custody.META) == custody.PINS[custody.META], "changed spectrum metadata")
    columns = ["spec_id", "mol_id", "adduct_id", "high_res", "n_peaks", "ppm"]
    old = (
        pl.scan_parquet(custody.META)
        .with_row_index("scan")
        .filter(pl.col("spec_id").is_in(scans["row"].implode()))
        .select("scan", *columns)
        .collect()
    )
    meta = scans.join(
        old, left_on="row", right_on="spec_id", how="left", validate="1:1", maintain_order="left"
    )
    present = meta["scan"].is_not_null().to_numpy()
    require(
        np.array_equal(
            meta["mol_id"].to_numpy()[present],
            owners["mol_id"].to_numpy()[scans["group"].to_numpy()[present]],
        ),
        "raw-to-corpus owner mismatch",
    )
    return meta


def _indices(first, sizes):
    off = np.r_[0, sizes.cumsum(dtype=np.int64)]
    return np.repeat(first - off[:-1], sizes) + np.arange(off[-1], dtype=np.int64)


def query_peaks(meta, raw):
    """Read existing cleaned spans where present. Only clean scans missing in the corpus."""
    lengths = meta["n_peaks"].fill_null(0).to_numpy().astype(np.int64)
    known = np.flatnonzero(meta["scan"].is_not_null().to_numpy())
    missing = np.flatnonzero(meta["scan"].is_null().to_numpy())
    pmz = raw["precursor_mz"].to_numpy().astype(np.float64)
    require(np.isfinite(pmz).all() and (pmz > 0).all(), "unsupported physical precursor")
    if len(missing):
        mz, intensity = raw[missing].select("ms2_mzs", "ms2_normalized_intensities")
        require(mz.list.len().equals(intensity.list.len()), "different peak axes")
        new = corpus.clean_peaks(
            np.r_[0, mz.list.len().to_numpy().cumsum(dtype=np.int64)],
            mz.list.explode(empty_as_null=False).to_numpy(),
            intensity.list.explode(empty_as_null=False).to_numpy(),
            pmz[missing],
        )
        lengths[missing] = np.diff(new[0])
    off = np.r_[0, lengths.cumsum(dtype=np.int64)]
    mz = np.empty(off[-1], np.float64)
    intensity = np.empty(off[-1], np.float32)
    if len(missing):
        ix = _indices(off[missing], lengths[missing])
        mz[ix], intensity[ix] = new[1:]
    scans = meta["scan"].gather(known).to_numpy()
    old = panel_spectra._array(panel_spectra.CORPUS, "peak_off", "<i8")
    require(np.array_equal(old[scans + 1] - old[scans], lengths[known]), "unknown corpus spans")
    src = _indices(old[scans], lengths[known])
    dst = _indices(off[known], lengths[known])
    mz[dst] = panel_spectra._array(panel_spectra.CORPUS, "mz", "<f8")[src]
    intensity[dst] = panel_spectra._array(panel_spectra.CORPUS, "intensity", "<f4")[src]
    mode = raw["ionization_mode"].replace_strict({"positive": 1, "negative": -1}, default=0).to_numpy()
    return Peaks(meta["group"].to_numpy().astype(np.int64), pmz, mode.astype(np.int8), off, mz, intensity)


@njit(cache=True)
def _pairs(
    order,
    precursor,
    query_group,
    query_pmz,
    query_mode,
    query_off,
    query_mz,
    query_it,
    other_group,
    other_pmz,
    other_mode,
    other_off,
    other_mz,
    other_it,
    role,
    flags,
):
    """One direction for counts, both directions for ambiguous subset matches."""
    tested = 0
    for j in range(len(other_pmz)):
        low, high = other_off[j], other_off[j + 1]
        z = high - low
        if z == 0:
            continue
        left = np.searchsorted(precursor, other_pmz[j] - PREC)
        right = np.searchsorted(precursor, other_pmz[j] + PREC, side="right")
        for t in range(left, right):
            k = order[t]
            if query_group[k] == other_group[j]:
                continue
            if other_mode[j] * query_mode[k] < 0:
                continue
            a, b = query_off[k], query_off[k + 1]
            n = b - a
            tested += 1
            if n == z and _equal_peaks(query_mz[a:b], other_mz[low:high], query_it[a:b], other_it[low:high]):
                flags[role[j], k, 0 if z >= N_MIN else 2] = True
            if min(n, z) < PROCESSED_MIN_PEAKS or abs(query_pmz[k] - other_pmz[j]) > SUBSET_PREC_TOL:
                continue
            if subset_copy(query_mz[a:b], other_mz[low:high]) or (
                n == z and subset_copy(other_mz[low:high], query_mz[a:b])
            ):
                flags[role[j], k, 1] = True
    return tested


def contacts(query, other, role, flags, order):
    return _pairs(
        order,
        query.pmz[order],
        query.group,
        query.pmz,
        query.mode,
        query.off,
        query.mz,
        query.intensity,
        other.group,
        other.pmz,
        other.mode,
        other.off,
        other.mz,
        other.intensity,
        role,
        flags,
    )


def audit_contacts(query):
    order = np.argsort(query.pmz)
    masks = np.zeros((len(COMPONENTS), len(query.pmz), len(MODES)), bool)
    tested = contacts(query, query, np.full(len(query.pmz), 2, np.int8), masks, order)
    a = panel_inner_folds.Allocation()
    scans = np.zeros(2, np.int64)
    batches = panel_spectra.TrainingSpectra()
    for i, block in enumerate(batches):
        pos = a.pairs[:, 0].searchsorted(block.scan)
        require(np.array_equal(a.pairs[pos, 0], block.scan), "missing training scan")
        development = a.scan_fold[pos] == 0
        mode = np.array([1 if k.endswith("+") else -1 for k in block._vocab], np.int8)[block.adduct_id]
        role = development.astype(np.int8)
        scans += np.bincount(role, minlength=2)
        ref = Peaks(
            np.full(len(block), -1, np.int64),
            block.precursor_mz.astype(np.float64),
            mode,
            block.peak_off,
            block.mz,
            block.intensity,
        )
        tested += contacts(query, ref, role, masks, order)
        if i == 0:
            print("First contact block", len(block), tested, usage.process(), flush=True)
    require(np.array_equal(scans, [424020, 106004]), "changed train roles")
    return tested, masks


def historical(owners):
    require(sha(LEDGER) == LEDGER_SHA, "changed historic audit")
    old = pl.read_parquet(LEDGER, columns=["key", "truth_key", "truth_ik14"])
    keys = set(old["truth_key"])
    aliases = keys | set(old["key"]) | set(old["truth_ik14"])
    require(len(old) == 845 and None not in keys, "wrong historical scope")
    table = pl.read_parquet(custody.STRUCTURES, columns=["mol_id", "key", "train_ik14s"]).sort("mol_id")
    exposure = (
        table.select(
            (
                pl.col("key").is_in(aliases)
                | pl.col("train_ik14s").list.eval(pl.element().is_in(aliases)).list.any().fill_null(False)
            ).alias("exposure")
        )
        .to_series()
        .to_numpy()
    )
    family = export.roles()["family"]
    require(np.array_equal(table["mol_id"].to_numpy(), np.arange(len(family))), "wrong historical axis")
    return {
        "v13_primary_key": owners["metric_key"].is_in(keys).to_numpy(),
        "v13_with_alias": exposure[owners["mol_id"].to_numpy()],
        "v13_any_in_family": np.isin(owners["family"].to_numpy(), family[exposure]),
    }


def coverage(raw, meta, owners, contact):
    owner = meta["group"].to_numpy()
    vocab = frame.VOCAB.read_text().splitlines()
    supported = raw["adduct"].is_in(vocab).to_numpy()
    known = (meta["adduct_id"].fill_null(-1) >= 0).to_numpy()
    high = meta["high_res"].fill_null(False).to_numpy()
    peaks = (meta["n_peaks"].fill_null(0) >= 3).to_numpy()
    ppm = (meta["ppm"].abs() <= 20).fill_null(False).to_numpy()
    phenotypes = {
        "total": np.ones(len(meta), bool),
        "supported": supported,
        "dimer": raw["adduct"].str.starts_with("[2M").to_numpy(),
        "timsTOF": (raw["instrument_type"] == "timsTOF").fill_null(False).to_numpy(),
        "with_ce": (raw["collision_energy_ev"].list.len().fill_null(0) > 0).to_numpy(),
        "in_corpus": meta["scan"].is_not_null().to_numpy(),
        "known_adduct_in_corpus": known,
        "high_res_and_known": known & high,
        "high_res_known_3_peaks": known & high & peaks,
        "old_usable": known & high & peaks & ppm,
        **{
            group + "_" + name: contact[i, :, j]
            for i, group in enumerate(COMPONENTS)
            for j, name in enumerate(MODES)
        },
    }
    owner_flags = {
        "historical_exclusion": owners["historical"].to_numpy(),
        "historical_family_exclusion": owners["historical_family"].to_numpy(),
        "multi_scan": (owners["n_scans"] > 1).to_numpy(),
        **historical(owners),
    }
    summary = {}
    for name in ("all", *custody.NAMES):
        panel = np.ones(len(owners), bool) if name == "all" else (owners["source"] == name).to_numpy()
        rows = panel[owner]
        summary[name] = {
            "scans": {k: int(np.count_nonzero(v & rows)) for k, v in phenotypes.items()},
            "owners": {
                **{k: len(np.unique(owner[v & rows])) for k, v in phenotypes.items()},
                **{k: int(np.count_nonzero(v & panel)) for k, v in owner_flags.items()},
            },
        }
    return summary


def run(scope):
    require(not OUTPUT.exists(), "existing support report")
    raw = pl.read_parquet(prospective.load(judge.PIN))
    ids = raw["molecule_id"].unique(maintain_order=True).to_numpy()
    owners = judge.attach(ids, judge.PIN)
    _, scans = judge.private(judge.PIN)
    meta = metadata(scans, owners)
    query = query_peaks(meta, raw)
    tested, hit = audit_contacts(query)
    summary = coverage(raw, meta, owners, hit)
    report = dict(
        schema="casmi.raw.support.v1",
        producer=sha(__file__),
        labels=judge.PROOF,
        receipt=judge.PIN,
        train=panel_spectra.RECEIPT_SHA,
        historical=LEDGER_SHA,
        tested=int(tested),
        summary=summary,
        scope=scope.report(),
        process=usage.process(),
        allow_promotion=False,
    )
    with OUTPUT.open("x") as file:
        file.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("Support", sha(OUTPUT), tested, summary["all"], flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(usage.process(), scope.report())
