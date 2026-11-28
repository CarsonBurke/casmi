"""Signed graph-owner and spectrum roles for the SpecWorld latent flow."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import torch
from numba import njit

from casmi.forward.refit import signed
from casmi.specworld.contracts import SpecAnalogBatch, SpecWorldConfig
from scripts.specworld.analog_stage1 import V4_CORPUS, AnalogSpectra, FitAnalogs
from scripts.specworld.train_generator import ATOM_WIDTH_MULTIPLE, SEED
from scripts.specworld.train_graph_autoencoder import OracleGraphData
from scripts.specworld.train_stage1 import spectrum_arrays

FORMAT = "casmi-specworld-gen-v2-flow-data"


def _digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def _copy_roots(fit):
    """Read the complete signed closure even for a run without analogs."""
    manifest = V4_CORPUS / "manifest.json"
    outputs = json.loads(signed(manifest, fit.binding["corpus"]).read_text())["outputs"]
    proof = outputs["copy-components.npz"]
    roots = np.full(len(fit.raw), -1, np.int64)
    with np.load(signed(V4_CORPUS / "copy-components.npz", proof), allow_pickle=False) as archive:
        scans, groups = archive["scan"], archive["root"]
        if not np.array_equal(scans, fit.scans) and not np.array_equal(np.sort(scans), np.sort(fit.scans)):
            raise ValueError("V4 copy closure does not address the signed flow acquisition roster")
        roots[scans] = groups
    return roots, proof


def _key_roots(scans, scan_member, key_ids, roots):
    """Compact sorted copy-root unions over all owners of each metric key."""
    keys, groups = key_ids[scan_member[scans]], roots[scans]
    order = np.lexsort((groups, keys))
    keys, groups = keys[order], groups[order]
    first = np.r_[True, (keys[1:] != keys[:-1]) | (groups[1:] != groups[:-1])]
    counts = np.bincount(keys[first], minlength=int(key_ids.max()) + 1)
    return np.r_[0, counts.cumsum()], groups[first]


@njit(cache=True, nogil=True)
def _shared_roots(offsets, roots, query, donor):
    i, j = offsets[query], offsets[donor]
    while i < offsets[query + 1] and j < offsets[donor + 1]:
        a, b = roots[i], roots[j]
        if a == b:
            return True
        if a < b:
            i += 1
        else:
            j += 1
    return False


@njit(cache=True, nogil=True)
def _pick_donors(indices, adducts, to_pack, to_fit, neighbors, cosine, by_adduct,
                 key_ids, root_offsets, roots, limit):
    """Apply signed aggregate, adduct, key and copy filters before the L cutoff."""
    scans = np.full((len(indices), limit), -1, np.int64)
    kept_keys = np.empty(limit, np.int32)
    for i, query in enumerate(indices):
        packed, adduct = to_pack[query], adducts[i]
        if packed < 0 or adduct < 0:
            continue
        query_key = key_ids[query]
        n = 0
        for k, packed_donor in enumerate(neighbors[packed]):
            sim = cosine[packed, k]
            if packed_donor < 0 or not np.isfinite(sim) or not 0 < sim < 1.01:
                continue
            donor = to_fit[packed_donor]
            if donor < 0:
                continue
            scan, donor_key = by_adduct[donor, adduct], key_ids[donor]
            if scan < 0 or donor_key == query_key or _shared_roots(root_offsets, roots, query_key, donor_key):
                continue
            if donor_key in kept_keys[:n]:
                continue
            scans[i, n] = scan
            kept_keys[n] = donor_key
            n += 1
            if n == limit:
                break
    return scans


@dataclass(frozen=True)
class FlowBatch:
    indices: np.ndarray
    formulas: np.ndarray
    spectra: tuple[np.ndarray, ...]
    analog_adduct: np.ndarray | None
    donor_scans: np.ndarray | None
    query_scans: tuple[np.ndarray, ...]
    atom_width: int

    def spec_batch(self, device: torch.device | str = "cuda") -> SpecAnalogBatch:
        arrays = self.spectra if self.analog_adduct is None else (*self.spectra, self.analog_adduct)
        device = torch.device(device)
        if device.type == "cuda":
            tensors = tuple(torch.from_numpy(array).pin_memory().to(device, non_blocking=True) for array in arrays)
        else:
            tensors = tuple(torch.from_numpy(array).to(device) for array in arrays)
        if self.analog_adduct is None:
            return SpecAnalogBatch(*tensors)
        return SpecAnalogBatch(*tensors[:-1], analog_adduct=tensors[-1])


class FlowData:
    """Collate signed capped acquisitions without materializing graph or latent batches."""

    def __init__(self, max_scans=3, max_peaks=48, max_analogs=8, analog_peaks=48, *,
                 graph_data: OracleGraphData | None = None, analogs=True):
        if min(max_scans, max_peaks, max_analogs, analog_peaks) < 1:
            raise ValueError("flow acquisition caps must be positive")
        if max_analogs > SpecWorldConfig().max_analogs:
            raise ValueError("flow analog cap exceeds the SpecAnalogTrunk contract")
        data = graph_data if graph_data is not None else OracleGraphData()
        self.graph_data = data
        self.raw, self.binding, self.vocab = data.source.raw, data.binding, data.vocab
        self.owners, self.keys = (data.source.members[name].to_numpy() for name in ("mol_id", "key"))
        self.rows = data.rows
        self.scan_counts, self.scans = data.scan_counts, data.scan_positions
        self.scan_starts = data.scan_offsets[:-1]
        self.scan_member = np.full(len(self.raw), -1, np.int32)
        self.scan_member[self.scans] = np.repeat(np.arange(len(self.owners), dtype=np.int32), self.scan_counts)
        self.max_scans, self.max_peaks, self.max_analogs = max_scans, max_peaks, max_analogs
        self.analog_peaks = analog_peaks

        self.bank = FitAnalogs(self) if analogs else None
        if self.bank is None:
            roots, proof = _copy_roots(self)
        else:
            roots, proof = self.bank.roots, self.bank.binding["v4_copy_groups"]
        if (roots[self.scans] < 0).any():
            raise ValueError("a signed flow acquisition is missing its copy root")
        _, keys = np.unique(self.keys, return_inverse=True)
        self.key_ids = keys.astype(np.int32)
        held_owners = np.isin(self.key_ids, self.key_ids[data.held])
        in_held = held_owners[self.scan_member[self.scans]]
        held_roots = np.unique(roots[self.scans[in_held]])
        copy_overlap = np.isin(roots[self.scans], held_roots)
        cross_copy = copy_overlap & ~in_held
        affected = np.zeros(len(self.owners), dtype=bool)
        affected[self.scan_member[self.scans[cross_copy]]] = True
        clean = data.fit[~(held_owners | affected)[data.fit]]
        if not len(clean):
            raise ValueError("no flow fit owners survive held-key and copy closure")
        self.fit, self.selection, self.locked, self.held = clean, data.selection, data.locked, data.held

        analog_binding = None
        if self.bank is not None:
            self.analog_spectra = AnalogSpectra(self.raw, analog_peaks)
            self.root_offsets, self.key_copy_roots = _key_roots(self.scans, self.scan_member, self.key_ids, roots)
            allowed = np.zeros(len(self.owners), dtype=bool)
            allowed[clean] = True
            to_fit = self.bank.to_fit
            self.to_fit = np.where((to_fit >= 0) & allowed[np.maximum(to_fit, 0)], to_fit, -1)
            analog_binding = self.bank.binding | {
                "ranker": "archived K32 measured owner aggregates with exact-formula precursor/mass shortcut",
                "query_role": "all contributing writer-role scans signed, first capped raw scans for the trunk",
                "donor_role": "all contributing scans signed measured, only copy-clean flow gradient owners",
                "selection": "archive order with exact primary adduct, distinct metric keys and full key-copy exclusion",
                "eligible_gradient_donor_aggregates": int(np.count_nonzero(self.to_fit >= 0)),
                "admitted_donor_archive_rows_sha256": _digest(self.to_fit),
                "eligible_gradient_query_aggregates": int(np.count_nonzero(self.bank.to_pack[clean] >= 0)),
                "eligible_held_query_aggregates": int(np.count_nonzero(self.bank.to_pack[self.held] >= 0)),
            }

        bands = (data.atom_counts - 1) // ATOM_WIDTH_MULTIPLE
        offsets = self.raw.peak_off
        clipped = np.minimum(offsets[self.scans + 1] - offsets[self.scans], max_peaks)
        cumulative = np.r_[0, clipped.cumsum(dtype=np.int64)]
        self.peak_counts = (cumulative[self.scan_starts + np.minimum(self.scan_counts, max_scans)]
                            - cumulative[self.scan_starts])
        self.bands = bands
        self.binding = data.binding | {
            "flow_data_format": FORMAT, "analogs": analog_binding, "copy_components": proof,
            "flow_gradient_owners": len(clean), "flow_gradient_owners_sha256": _digest(self.owners[clean]),
            "flow_held_keys_sha256": _digest(np.unique(self.keys[held_owners]).astype("S14")),
            "held_copy_roots": len(held_roots), "held_copy_roots_sha256": _digest(held_roots),
            "held_root_cross_fit_scans": int(cross_copy.sum()),
            "removed_cross_root_fit_owners": int(affected[data.fit].sum()),
            "max_scans": max_scans, "max_peaks": max_peaks, "max_analogs": max_analogs,
            "analog_peaks": analog_peaks,
        }

    def _population(self, split):
        return {"fit": self.fit, "selection": self.selection, "locked": self.locked, "held": self.held}[split]

    def _donors(self, indices):
        bank = self.bank
        if bank is None:
            return None
        primaries = self.scans[self.scan_starts[indices]]
        return _pick_donors(indices, self.raw.adduct_id[primaries], bank.to_pack, self.to_fit,
                            bank.neighbors, bank.similarity[:, :, 0], bank.by_adduct, self.key_ids,
                            self.root_offsets, self.key_copy_roots, self.max_analogs)

    def coverage(self, split, batch_size=4096):
        """Audit nominated role coverage without touching spectra or target latents."""
        if batch_size < 1:
            raise ValueError("coverage batch size must be positive")
        population = self._population(split)
        counts = np.zeros(self.max_analogs + 1, dtype=np.int64)
        for start in range(0, len(population), batch_size):
            subset = population[start:start + batch_size]
            rows = self._donors(subset)
            if rows is None:
                counts[0] += len(subset)
            else:
                counts += np.bincount((rows >= 0).sum(axis=1), minlength=len(counts))
        return {"owners": len(population), "owners_with_donor": int(counts[1:].sum()),
                "nomination_histogram": counts.tolist(), "donor_slots": int(counts @ np.arange(len(counts)))}

    def batches(self, batch_size, *, split="fit", owner_indices=None, skip_batches=0):
        """One pass for held splits and repeated atom/peak-bucketed fit epochs."""
        if batch_size < 1:
            raise ValueError("flow batch size must be positive")
        if skip_batches < 0 or (skip_batches and split != "fit"):
            raise ValueError("only positive fit-batch offsets can be resumed")
        population = self._population(split)
        if owner_indices is not None:
            population = np.asarray(owner_indices)
            if (population.ndim != 1 or population.dtype.kind not in "iu"
                    or len(np.unique(population)) != len(population)
                    or not np.isin(population, self._population(split)).all()):
                raise ValueError("requested flow rows must be distinct signed members of the selected split")
        if not len(population):
            return
        held = split != "fit"
        rng = np.random.default_rng(SEED)
        while True:
            order = population if held else rng.permutation(population)
            order = order[np.lexsort((self.peak_counts[order], self.bands[order]))]
            bands = np.split(order, np.flatnonzero(np.diff(self.bands[order])) + 1)
            groups = [band[at:at + batch_size] for band in bands for at in range(0, len(band), batch_size)]
            if not held:
                rng.shuffle(groups)
            if skip_batches >= len(groups):
                skip_batches -= len(groups)
                continue
            start_group, skip_batches = skip_batches, 0
            for indices in groups[start_group:]:
                query = tuple(self.scans[start:start + min(count, self.max_scans)]
                              for start, count in zip(self.scan_starts[indices], self.scan_counts[indices], strict=True))
                arrays = spectrum_arrays(self.raw, query, self.vocab,
                                         max_scans=self.max_scans, max_peaks=self.max_peaks)
                donors = self._donors(indices)
                analog_adduct = None
                if donors is not None:
                    *analog, analog_adduct = self.analog_spectra.batch(donors, self.vocab)
                    arrays = (*arrays, *analog)
                width = int(self.bands[indices[0]] + 1) * ATOM_WIDTH_MULTIPLE
                yield FlowBatch(indices, self.graph_data.counts[indices], arrays, analog_adduct, donors, query, width)
            if held:
                return
