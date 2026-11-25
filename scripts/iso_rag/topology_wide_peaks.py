"""Sparse, physically addressed ion overlaps for certified wide-donor slots."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import polars as pl

from casmi.analog_ctx.alignment import align_peaks
from casmi.analogs import TOL_DA, _clean
from casmi.chem import MONOISOTOPIC, parse_adduct
from casmi.isoformer.library_data import _lookup
from casmi.isoformer.library_peaks import Ion, PreparedReference, prepare_reference
from casmi.spectra import AdductVocab

from .topology_sidecar import SignedInputs, physical_shift

MAX_SCAN_PAIRS = 12_288
SLOT_COLUMNS = ("bag_id", "rank", "lib_row")


def _physical_tasks(
    selected: pl.DataFrame, bags: pl.DataFrame, width: int, n_reference: int, max_scan_pairs: int,
) -> pl.DataFrame:
    slots = selected.select(*SLOT_COLUMNS).unique().sort("bag_id", "rank")
    if (any(slots.null_count().row(0)) or any(not dtype.is_integer() for dtype in slots.dtypes)
            or slots.select("bag_id", "rank").is_duplicated().any()
            or slots.filter(
                (pl.col("bag_id") < 0)
                | ~pl.col("rank").is_between(0, width, closed="left")
                | ~pl.col("lib_row").is_between(0, n_reference, closed="left")
            ).height):
        raise ValueError("each wide donor slot requires one physical admitted reference")
    tasks = slots.join(bags.select("bag_id", "spectra"), on="bag_id", how="left", validate="m:1")
    if not tasks.select(
        (pl.col("spectra").list.len() > 0)
        & (pl.col("spectra").list.len() == pl.col("spectra").list.n_unique())
        & (pl.col("spectra").list.drop_nulls().list.len() == pl.col("spectra").list.len())
    ).to_series().all(ignore_nulls=False):
        raise ValueError("each wide donor slot requires its unique signed query scans")
    if int(tasks.select(pl.col("spectra").list.len().sum()).item()) > 2 * max_scan_pairs:
        raise ValueError(f"wide topology exceeds the {max_scan_pairs:,} physical scan-pair budget")
    tasks = tasks.explode("spectra", empty_as_null=False).rename({"spectra": "query_row"})
    if tasks.select(pl.struct("query_row", "lib_row").n_unique()).item() > max_scan_pairs:
        raise ValueError(f"wide topology exceeds the {max_scan_pairs:,} physical scan-pair budget")
    return tasks.sort("query_row", "lib_row")


def _native_ions(q: PreparedReference, d: PreparedReference, neutral_delta: float) -> tuple[np.ndarray, np.ndarray]:
    if q.ion.charge * d.ion.charge <= 0 or not len(q.mz) or not len(d.mz):
        return np.empty(0, np.int64), np.empty((0, 3), np.float32)
    hits = align_peaks(q.mz, d.mz, neutral_delta or None, None).donor[:, :2]
    live = (hits >= 0).sum(axis=1) == 1
    direct, shifted = hits[live].T
    q_weight = q.weight[live]
    value = np.column_stack((
        q_weight * np.where(direct >= 0, d.weight[direct], 0.),
        q_weight * np.where(shifted >= 0, d.weight[shifted], 0.),
        np.where(shifted >= 0, neutral_delta, 0.),
    )).astype(np.float32)
    return q.indices[live], value


def pack_wide_peaks(
    source: SignedInputs,
    selected: pl.DataFrame,
    bags: pl.DataFrame,
    reference: pl.DataFrame,
    *,
    max_scan_pairs: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bind measured overlaps to each certified (bag, physical scan, peak, donor rank)."""
    cap = MAX_SCAN_PAIRS if max_scan_pairs is None else max_scan_pairs
    tasks = _physical_tasks(selected, bags, source.parent["width"], reference.height, cap)
    if not len(tasks):
        return np.empty((0, 4), np.int64), np.empty((0, 3), np.float32)

    def get(store, field):
        return np.asarray(np.load(source.store(store, f"{field}.npy"), mmap_mode="r", allow_pickle=False))

    packed = "packed"
    query_ref = "query_store"
    donor_ref = "reference_store"
    q_mz, q_weight, q_off, q_kept, q_aid, q_prec, q_charge, q_carrier = (
        get(packed, name) for name in ("mz", "w", "off", "kept", "adduct_id", "precursor_mz", "charge", "carrier_mass")
    )
    q_vocab, d_vocab = (
        AdductVocab(source.store(role, "adducts.txt").read_text().splitlines()) for role in (query_ref, donor_ref)
    )

    qry, ref = (tasks[col].to_numpy() for col in ("query_row", "lib_row"))
    if (not tasks.schema["query_row"].is_integer() or (qry < 0).any() or (qry >= len(q_kept)).any()
            or not q_kept[qry].all()):
        raise ValueError("wide topology addresses a query acquisition outside the packed store")
    if (q_off.shape != (len(q_kept) + 1,) or q_aid.shape != q_kept.shape or q_prec.shape != q_kept.shape
            or q_charge.shape != q_kept.shape or q_carrier.shape != q_kept.shape
            or q_off[0] != 0 or q_off[-1] != len(q_mz) or q_mz.shape != q_weight.shape
            or (q_off[qry] < 0).any() or (q_off[qry + 1] > len(q_mz)).any()):
        raise ValueError("wide query spectrum arrays differ from the native row space")
    scan_index, _ = _lookup(source.array("scan_keys"), tasks.select("bag_id", "query_row").to_numpy(), required="query scan")
    if not np.array_equal(q_off[qry + 1] - q_off[qry], source.array("scan_sizes")[scan_index]):
        raise ValueError("wide query peak offsets differ from the signed native scan sizes")

    q_adduct, d_adduct = q_aid[qry], reference["adduct_id"].to_numpy()[ref]
    q_precursor, d_precursor = q_prec[qry], reference["precursor_mz"].to_numpy()[ref]
    if ((q_adduct < 0).any() or (q_adduct >= len(q_vocab)).any()
            or (d_adduct < 0).any() or (d_adduct >= len(d_vocab)).any()
            or not all(np.isfinite(x).all() and (x > 0).all() for x in (q_precursor, d_precursor))):
        raise ValueError("wide topology requires recorded physical precursor ions")
    if (not np.array_equal(q_charge[qry], q_vocab.charge[q_adduct])
            or not np.array_equal(q_carrier[qry], q_vocab.carrier_mass[q_adduct], equal_nan=True)):
        raise ValueError("wide query adducts and packed carrier metadata differ")

    def adduct_properties(vocab, indices):
        unique, inverse = np.unique(indices, return_inverse=True)
        adducts = [parse_adduct(vocab.names[i]) for i in unique]
        if any(a is None for a in adducts):
            raise ValueError("wide topology requires parseable signed precursor adducts")
        monomer = np.array([a.n_mol == 1 for a in adducts])[inverse]
        charge = vocab.charge[indices]
        carrier = vocab.carrier_mass[indices]
        # The packed NaN sentinel denotes the default proton carrier.
        carrier = np.where(np.isnan(carrier), charge * MONOISOTOPIC["H"], carrier)
        return charge, carrier, monomer

    qa, qc, qm = adduct_properties(q_vocab, q_adduct)
    da, dc, dm = adduct_properties(d_vocab, d_adduct)
    comparable = (qa == da) & (np.abs(qa) == 1) & qm & dm
    same = np.abs(qc - dc) <= 2 * TOL_DA
    _, delta = physical_shift(
        np.column_stack((q_precursor, d_precursor)), np.column_stack((qc, dc)),
        np.column_stack((q_vocab.water[q_adduct], d_vocab.water[d_adduct])),
        comparable & ~same, comparable & same,
    )

    d_mz, d_intensity, d_off = (get(donor_ref, name) for name in ("mz", "intensity", "peak_off"))
    if (d_off.shape != (len(reference) + 1,) or d_off[0] != 0 or d_off[-1] != len(d_mz)
            or d_intensity.shape != d_mz.shape or (d_off[ref] > d_off[ref + 1]).any()
            or (d_off[ref] < 0).any() or (d_off[ref + 1] > len(d_mz)).any()):
        raise ValueError("wide donor peak offsets differ from the signed physical reference rows")

    @lru_cache(maxsize=1024)
    def query(row, ion):
        peak = slice(q_off[row], q_off[row + 1])
        return prepare_reference(q_mz[peak], q_weight[peak], ion)

    @lru_cache(maxsize=1024)
    def donor(row, ion):
        peak = slice(d_off[row], d_off[row + 1])
        clean = _clean(d_mz[peak], d_intensity[peak], ion.mz)
        return prepare_reference(clean[:, 0], np.sqrt(clean[:, 1]), ion)

    @lru_cache(maxsize=16)
    def aligned(qrow, drow, q_ion, d_ion, neutral_delta):
        return _native_ions(query(qrow, q_ion), donor(drow, d_ion), neutral_delta)

    key_parts, value_parts = [], []
    for i, (bag, slot, drow, qrow) in enumerate(tasks.select(*SLOT_COLUMNS, "query_row").iter_rows()):
        if qa[i] * da[i] <= 0:
            continue
        q_ion = Ion(float(q_precursor[i]), int(qa[i]), float(qc[i]), bool(qm[i]))
        d_ion = Ion(float(d_precursor[i]), int(da[i]), float(dc[i]), bool(dm[i]))
        idx, values = aligned(qrow, drow, q_ion, d_ion, delta[i])
        if len(idx):
            keys = np.empty((len(idx), 4), np.int64)
            keys[:, 0], keys[:, 1], keys[:, 2], keys[:, 3] = bag, qrow, idx, slot
            key_parts.append(keys)
            value_parts.append(values)

    if not key_parts:
        return np.empty((0, 4), np.int64), np.empty((0, 3), np.float32)
    keys = np.concatenate(key_parts)
    order = np.lexsort(keys.T[::-1])
    return keys[order], np.concatenate(value_parts)[order]
