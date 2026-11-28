"""Project signed measured analogs onto the SpecWorld Stage 1 acquisition roles."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt
from casmi.forward.refit import signed
from casmi.neuralms.data import GraphStore
from casmi.spectra import LIB_INDEX
from scripts.modifinder_align.donors import PACK, DonorBank
from scripts.neuralms.fitdata import SEED, V4_CORPUS

ROOT = Path("data/tmp/writer_analog_20261124")
WRITER = ROOT / "wpack2_p128_guarded"
BANK = ROOT / "analog_store_v4_clean"
L = 8
ANALOG_PEAKS = 96


class AnalogSpectra:
    def __init__(self, store, max_peaks=ANALOG_PEAKS):
        self.store, self.max_peaks = store, max_peaks
        self.peaks = lru_cache(maxsize=8192)(self._peaks)

    def _peaks(self, sid):
        mz, it = self.store.peaks(sid)
        live = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
        mz, it = mz[live], it[live]
        if len(mz) > self.max_peaks:
            hi = np.argpartition(it, -self.max_peaks)[-self.max_peaks:]
            mz, it = mz[hi], it[hi]
        return mz.astype(np.float32), np.sqrt(it)

    def batch(self, scan_rows, vocab):
        b, n = scan_rows.shape
        mz = np.zeros((b, n, self.max_peaks), dtype=np.float32)
        it = np.zeros_like(mz)
        pmz = np.zeros((b, n), np.float32)
        valid = scan_rows >= 0
        codes = np.full((b, n), -1, np.int64)
        adducts = self.store.adducts.names
        for i, j in zip(*np.nonzero(valid), strict=True):
            sid = int(scan_rows[i, j])
            mass, weight = self.peaks(sid)
            if not len(mass):
                valid[i, j] = False
                continue
            mz[i, j, :len(mass)] = mass
            it[i, j, :len(mass)] = weight
            pmz[i, j] = self.store.precursor_mz[sid]
            aid = self.store.adduct_id[sid]
            codes[i, j] = vocab.get(adducts[aid], -1) if aid >= 0 else -1
        valid &= codes >= 0
        return mz, it, pmz, valid, codes


def fit_donors(fit):
    manifest = V4_CORPUS / "manifest.json"
    inputs = json.loads(signed(manifest, fit.binding["corpus"]).read_text())["outputs"]
    path = signed(V4_CORPUS / "donor-members.parquet", inputs["donor-members.parquet"])
    scans = pl.read_parquet(path, columns=["spectra"])["spectra"].explode(empty_as_null=False).to_numpy()
    if (fit.scan_member[scans] < 0).any():
        raise ValueError("V4 donor role points outside the signed fit acquisitions")
    raw = fit.raw
    eligible = ((raw.lib_id[scans] != LIB_INDEX["enveda-180"])
                & (raw.lib_id[scans] != LIB_INDEX["unknown"]) & raw.high_res[scans]
                & (raw.adduct_id[scans] >= 0) & np.isfinite(raw.precursor_mz[scans])
                & (raw.precursor_mz[scans] > 0) & (raw.peak_off[scans + 1] > raw.peak_off[scans]))
    scans = scans[eligible]
    # For each owner and adduct retain the largest measured scan, then least row ID.
    owners, adducts = fit.scan_member[scans], raw.adduct_id[scans]
    size = raw.peak_off[scans + 1] - raw.peak_off[scans]
    order = np.lexsort((scans, -size, adducts, owners))
    owners, adducts, scans = owners[order], adducts[order], scans[order]
    first = np.r_[True, (owners[1:] != owners[:-1]) | (adducts[1:] != adducts[:-1])]
    by_adduct = np.full((len(fit.owners), len(fit.vocab)), -1, np.int32)
    by_adduct[owners[first], adducts[first]] = scans[first]

    path = signed(V4_CORPUS / "copy-components.npz", inputs["copy-components.npz"])
    roots = np.full(len(raw), -1, np.int64)
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["scan"], fit.scans) and not np.array_equal(np.sort(data["scan"]), np.sort(fit.scans)):
            raise ValueError("V4 copy closure and fitted spectrum roster differ")
        roots[data["scan"]] = data["root"]
    return by_adduct, roots, inputs


def writer_roles(fit, measured):
    """Crosswalk only archive endpoints whose complete aggregates are V4-admitted."""
    meta = json.loads((BANK / "meta.json").read_text())
    guard = json.loads((WRITER / "fit_guard.json").read_text())
    if (meta["version"] != "v4_clean_self_contained_modcos_modent"
            or Path(meta["pack"]).name != WRITER.name or meta["pack_cohort_sha256"] != guard["cohort_sha256"]
            or meta["audit"]["legacy_v1_v2_used"]
            or any(meta[f"{i}_sha256"] != guard["inputs"][i]["sha256"] for i in ("guard_rows", "guard_keys"))):
        raise ValueError("writer archive lacks matching guarded inputs")

    molecules = pl.read_parquet(WRITER / "molecules.parquet", columns=["mol_id", "key"])
    owner = molecules["mol_id"].to_numpy()
    rank = np.searchsorted(fit.owners, owner).clip(max=len(fit.owners) - 1)
    same = (fit.owners[rank] == owner) & (fit.keys[rank] == molecules["key"].to_numpy())
    tape = pl.read_parquet(WRITER / "spectra.parquet", columns=["spec_id", "mol"])
    roles = np.load(WRITER / "s_role.npy", mmap_mode="r", allow_pickle=False)
    pack_owner = np.load(WRITER / "s_mol.npy", mmap_mode="r", allow_pickle=False)
    clean = np.load(BANK / "clean_lib.npy", mmap_mode="r", allow_pickle=False)
    if (roles.shape != (len(tape),) or clean.shape != (len(owner),) or clean.dtype != bool
            or not np.array_equal(tape["mol"].to_numpy(), pack_owner)):
        raise ValueError("writer analog roles do not match their physical roster")
    active = (roles & 1) != 0
    # WriterPack's spec_id column is a physical SpectrumStore row ordinal.
    wr, scan = pack_owner[active], tape["spec_id"].to_numpy()[active]
    if (scan < 0).any() or (scan >= len(fit.raw)).any():
        raise ValueError("writer analog tape scan is outside the raw store")
    admitted = (fit.raw.mol_id[scan] == owner[wr]) & (fit.scan_member[scan] >= 0)
    measured_scan = np.zeros(len(fit.raw), dtype=bool)
    measured_scan[measured] = True
    donor_admitted = admitted & measured_scan[scan]
    live = np.bincount(wr, minlength=len(owner)) > 0
    query_ok = clean & same & live & (np.bincount(wr[~admitted], minlength=len(owner)) == 0)
    donor_ok = clean & same & live & (np.bincount(wr[~donor_admitted], minlength=len(owner)) == 0)
    to_pack = np.full(len(fit.owners), -1, np.int64)
    to_pack[rank[query_ok]] = np.flatnonzero(query_ok)
    to_fit = np.where(donor_ok, rank, -1)
    return to_pack, to_fit


@njit(cache=True, nogil=True)
def _select_analog_slots(owners, candidates, scans, valid, rows, identities,
                         roots, owner_scans, starts, counts, gather, picked):
    for i, owner in enumerate(owners):
        identity = identities[owner]
        first = starts[owner]
        last = first + counts[owner]
        selected = np.empty(L, identities.dtype)
        n = 0
        for j in range(candidates.shape[1]):
            if not valid[i, j]:
                continue
            donor = candidates[i, j]
            key = identities[donor]
            if key == identity:
                continue
            reused = False
            for k in range(n):
                if key == selected[k]:
                    reused = True
                    break
            if reused:
                continue
            scan = scans[i, j]
            root = roots[scan]
            for k in range(first, last):
                if root == roots[owner_scans[k]]:
                    reused = True
                    break
            if reused:
                continue
            selected[n] = key
            picked[i, n] = scan
            gather[i, n] = rows[donor]
            n += 1
            if n == L:
                break


class FitAnalogs:
    """At most eight measured donors from the certified part of the cached K32 nominations."""

    def __init__(self, fit, *, max_peaks=ANALOG_PEAKS):
        self.fit = fit
        self.spectra = AnalogSpectra(fit.raw, max_peaks)
        self.identities = np.unique(fit.keys, return_inverse=True)[1]
        self.by_adduct, self.roots, outputs = fit_donors(fit)
        # The aggregate eligibility test uses all signed measured donor scans;
        # one representative per owner/adduct is used solely for alignment.
        donor_file = signed(V4_CORPUS / "donor-members.parquet", outputs["donor-members.parquet"])
        scans = pl.read_parquet(donor_file, columns=["spectra"])["spectra"].explode(empty_as_null=False).to_numpy()
        lib = fit.raw.lib_id[scans]
        self.to_pack, self.to_fit = writer_roles(
            fit, scans[(lib != LIB_INDEX["enveda-180"]) & (lib != LIB_INDEX["unknown"])],
        )
        if not (self.to_pack >= 0).any() or not (self.to_fit >= 0).any():
            raise ValueError("no writer analog endpoints survived the V4 projection")
        self.neighbors = np.load(BANK / "train_nb.npy", mmap_mode="r", allow_pickle=False)
        self.similarity = np.load(BANK / "train_sim.npy", mmap_mode="r", allow_pickle=False)
        if (self.neighbors.shape != (len(self.to_fit), 32)
                or self.similarity.shape != (*self.neighbors.shape, 2)
                or self.neighbors.min() < -1 or self.neighbors.max() >= len(self.to_fit)):
            raise ValueError("invalid certified analog nomination array")
        self.rng = np.random.default_rng(SEED + 21)
        self.binding = {
            "rule": "guard-filtered rank order in published writer K32 cache, compatible signed raw measured scans",
            "v4_donors": outputs["donor-members.parquet"],
            "v4_copy_groups": outputs["copy-components.npz"],
            "sources": {str(p): receipt.file_digest(p) for p in (
                BANK / "meta.json", BANK / "train_nb.npy", BANK / "train_sim.npy",
                WRITER / "fit_guard.json", WRITER / "spectra.parquet", WRITER / "molecules.parquet",
                WRITER / "s_role.npy", WRITER / "s_mol.npy", BANK / "clean_lib.npy",
            )},
            "eligible_query_aggregates": int(np.count_nonzero(self.to_pack >= 0)),
            "eligible_donor_aggregates": int(np.count_nonzero(self.to_fit >= 0)),
        }

    def choose(self, owners, primaries, *, dropout, allowed_donors=None):
        raw, fit = self.fit.raw, self.fit
        picked = np.full((len(owners), L), -1, np.int64)
        gather = np.broadcast_to(fit.rows[owners, None], picked.shape).copy()
        pos = self.to_pack[owners]
        pack = self.neighbors[np.maximum(pos, 0)]
        candidates = self.to_fit[np.maximum(pack, 0)]
        sims = self.similarity[np.maximum(pos, 0), :, 0]
        radius = self.rng.uniform(.60, .90, len(owners)) if dropout else np.ones(len(owners)) * 1.01
        if dropout:
            radius = np.where(self.rng.random(len(owners)) < .5, 1.01, radius)
        adduct = raw.adduct_id[primaries]
        scans = self.by_adduct[np.maximum(candidates, 0), np.maximum(adduct, 0)[:, None]]
        valid = ((pos[:, None] >= 0) & (pack >= 0) & (candidates >= 0) & (scans >= 0)
                 & (adduct[:, None] >= 0) & np.isfinite(sims) & (sims > 0) & (sims < radius[:, None]))
        if allowed_donors is not None:
            valid &= allowed_donors[np.maximum(candidates, 0)]
        _select_analog_slots(owners, candidates, scans, valid, fit.rows, self.identities,
                             self.roots, fit.scans, fit.scan_starts, fit.scan_counts, gather, picked)
        return gather, picked

    def fit_batch(self, owners, primaries):
        rows, scans = self.choose(owners, primaries, dropout=True)
        return rows, self.spectra.batch(scans, self.fit.vocab)


class HeldAnalogs:
    """Read signed acquisition-bound Flash donors for every held right or permuted lane."""

    def __init__(self, data, held_keys, panels, inputs, *, max_peaks=ANALOG_PEAKS, max_analogs=L):
        self.donors = DonorBank(data, held_keys)
        self.spectra = AnalogSpectra(self.donors.store, max_peaks)
        self.max_analogs = max_analogs
        self.graph = GraphStore(data / PACK)
        self.lanes = {}
        self.similarities = {}
        for name, panel in panels.items():
            archive = {"w1": "w1", "np500-k128": "np500"}.get(name, name)
            ledger = self.donors.neighbors(archive, panel.bags)
            rows = {}
            similarities = {}
            q_adducts, r_adducts = panel.spectra.adducts.names, self.donors.store.adducts.names
            for qid, neighbors in ledger.items():
                chosen, sim, seen = [], [], set()
                for donor in neighbors:
                    qid_ad = panel.spectra.adduct_id[donor.query_row]
                    rid_ad = self.donors.store.adduct_id[donor.scan]
                    if (qid_ad < 0 or rid_ad < 0 or q_adducts[qid_ad] != r_adducts[rid_ad]
                            or donor.key in seen):
                        continue
                    seen.add(donor.key)
                    chosen.append((donor.packed_row, donor.scan))
                    sim.append(donor.similarity)
                    if len(chosen) == self.max_analogs:
                        break
                rows[int(qid)] = chosen
                similarities[int(qid)] = sim
            self.lanes[name] = rows
            self.similarities[name] = similarities
        for path in self.donors.inputs:
            inputs.bind(path)
        self.binding = {str(name): {
            "with_donor": sum(bool(x) for x in rows.values()),
            "with_eight": sum(len(x) >= 8 for x in rows.values()),
        } for name, rows in self.lanes.items()}

    def batch(self, contexts, vocab):
        rows = np.full((len(contexts), self.max_analogs), -1, np.int64)
        scans = np.full_like(rows, -1)
        for i, (lane, qid) in enumerate(contexts):
            pairs = self.lanes[lane].get(int(qid), ())
            if len(pairs):
                rows[i, :len(pairs)], scans[i, :len(pairs)] = np.asarray(pairs).T
        return rows, self.spectra.batch(scans, vocab)
