"""Score whole slates, including generated drawings, with the catalogue inverse.

Only anonymous scan features and exact drawing bytes cross into the model.
No formula, identity, rank or proposal flag is required. Use `from_observations`
for live Direct menus, or `score` for a preprojected multi-query batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.compile_cache import grant
from casmi.inverse import fingerprint, refit
from casmi.spectra import AdductVocab
from casmi.v33.live_writer import MAX_CE_VALUES, _groups
from scripts.discovery import panel_spectra, refit_spectra, refit_spectra_features
from scripts.discovery import refit_model_data as model_data
from scripts.discovery.refit_model_data import require
from scripts.discovery.refit_structure_build import _packed


def acquisitions(groups, vocab):
    """Keep every acquisition. Ascending positive peaks are required by isotope cursors."""
    names = tuple(vocab)
    require(len(names) == len(set(names)) and bool(names), "invalid adduct vocabulary")
    ids = AdductVocab(list(names))
    offsets = [0]
    batch = []
    keys = set()
    for raw in groups:
        require(len(raw) > 0, "empty query")
        scans = list(_groups(raw, ids, cap=len(raw)))
        require(len(scans) == 1 and scans[0][0] not in keys, "repeated or mixed query")
        keys.add(scans[0][0])
        for pmz, ad, mz, value, energies in scans[0][1]:
            positive = value > 0
            mz, value = mz[positive], value[positive]
            if np.any(mz[1:] < mz[:-1]):
                order = np.argsort(mz, kind="stable")
                mz, value = mz[order], value[order]
            batch.append((pmz, ad, mz, value, energies))
        offsets.append(len(batch))
    require(bool(batch), "no observations")
    pmz, ad, mz, value, energies = zip(*batch, strict=True)
    ce = np.full((len(batch), MAX_CE_VALUES), np.nan, np.float32)
    for i, energy in enumerate(energies):
        ce[i, : len(energy)] = energy
    return panel_spectra.TrainingBatch(
        scan=np.arange(len(batch), dtype=np.uint32),
        mol_id=np.repeat(np.arange(len(groups), dtype=np.uint32), np.diff(offsets)),
        precursor_mz=np.array(pmz, np.float64),
        adduct_id=np.array(ad, np.int16),
        lib_id=np.zeros(len(batch), np.int32),
        domain_id=np.zeros(len(batch), np.int32),
        high_res=np.zeros(len(batch), bool),
        owner_offsets=np.array(offsets, np.int64),
        ce=ce,
        peak_off=np.r_[0, np.cumsum([len(z) for z in mz], dtype=np.int64)],
        mz=np.concatenate(mz),
        intensity=np.concatenate(value),
        _vocab=names,
    )


def adducts(path=None):
    path = Path(path) if path is not None else panel_spectra.CORPUS / "adducts.txt"
    require(model_data.digest(path) == panel_spectra.ADDUCTS_SHA, "adduct order changed")
    return tuple(path.read_text().splitlines())


def observations(batch, smooth=False, *, original=None):
    ptr, idx, val = refit_spectra_features.encode(batch) if original is None else original
    refit_spectra._validate_csr(ptr, idx, val, len(batch.owners))
    if smooth:
        from scripts.discovery import continuous_spectra_issue

        original = refit_spectra.Spectra(
            *(
                np.asarray(array, dtype=dtype).tobytes()
                for array, dtype in zip(
                    (batch.owners, batch.owner_offsets, batch.scan, ptr, idx, val),
                    refit_spectra.TYPES.values(),
                    strict=True,
                )
            ),
            "live",
        )
        ptr, idx, val, *_ = continuous_spectra_issue.encode(batch, original, 0)
        refit_spectra._validate_csr(ptr, idx, val, len(batch.owners))
    return ptr, idx, val


def structures(names, short, *, base, overlay):
    """Pack a literal only once. The read-only store and append-only overlay are disjoint."""
    names = np.asarray(names)
    require(
        names.ndim == 1 and len(names) > 0 and all(isinstance(s, str) and s for s in names), "missing drawing"
    )
    require(
        short.shape == (len(names), 256) and short.dtype == np.uint8 and short.any(1).all(),
        "bad radius-two features",
    )
    unique, first, position = np.unique(names, return_index=True, return_inverse=True)
    position = position.reshape(-1)
    require(
        np.array_equal(short[first][position], short), "inconsistent radius-two features on repeated drawing"
    )
    packed = np.empty((len(unique), 1152), np.uint8)
    packed[:, :256] = short[first]
    names = pl.Series("smiles", unique)
    if base is None:
        known = np.zeros(len(names), bool)
    else:
        known = names.is_in(base.found(names)["smiles"].implode()).to_numpy()
    for source, mask in ((base, known), (overlay, ~known)):
        if not mask.any():
            continue
        subset = names.filter(pl.Series(mask))
        if source is overlay:
            require(
                overlay is not None and (base is None or overlay.root.resolve() != base.root.resolve()),
                "missing or shared overlay",
            )
            overlay.rows(subset, workers=min(grant(), 2))
        part = np.empty((len(subset), 896), np.uint8)
        _packed(subset, source, part, True)
        packed[mask, 256:] = part
    return packed, position


@dataclass(frozen=True)
class Projection:
    indptr: np.ndarray
    indices: np.ndarray
    values: np.ndarray
    bits: np.ndarray
    drawing: np.ndarray
    owner: np.ndarray

    @property
    def owners(self):
        return np.arange(len(self.indptr) - 1)

    width = refit.WIDTH

    def validate(self):
        n = len(self.owners)
        require(
            n > 0
            and self.indptr.dtype == np.int64
            and self.indices.dtype == np.int32
            and self.values.dtype == np.float32,
            "bad spectrum types",
        )
        refit_spectra._validate_csr(self.indptr, self.indices, self.values, n)
        require(
            self.owner.ndim == 1
            and self.drawing.shape == self.owner.shape
            and self.drawing.dtype == self.owner.dtype == np.int64
            and np.all(np.diff(self.owner) >= 0)
            and np.array_equal(np.unique(self.owner), self.owners),
            "empty or misaligned offers",
        )
        require(
            self.bits.ndim == 2
            and self.bits.shape[1] == refit.BITS // 8
            and self.bits.dtype == np.uint8
            and np.array_equal(np.unique(self.drawing), np.arange(len(self.bits)))
            and self.bits[:, :256].any(1).all()
            and self.bits[:, 256:768].any(1).all(),
            "incomplete drawing axis",
        )


def from_observations(groups, offers, *, overlay, base=None, vocab=None, smooth=False):
    """One mapping of metric keys to (literal SMILES, R2 bytes) per raw group.

    Map order defines the score order. An overlay holds only cache misses. Supply
    the mounted global FpCache as base to reuse it, or a private serving store.
    """
    require(len(groups) == len(offers) and all(offers), "one nonempty offer set per acquisition group")
    names = []
    small = []
    for slate in offers:
        for name, packed in slate.values():
            require(isinstance(packed, bytes) and len(packed) == 256, "bad R2 bytes")
            names.append(name)
            small.append(packed)
    short = np.frombuffer(b"".join(small), np.uint8).reshape(-1, 256)
    bits, drawing = structures(names, short, base=base, overlay=fingerprint.FpCache(Path(overlay)))
    physical = acquisitions(groups, adducts() if vocab is None else vocab)
    owner = np.repeat(np.arange(len(groups), dtype=np.int64), list(map(len, offers)))
    return Projection(*observations(physical, smooth), bits, drawing, owner)


@torch.inference_mode()
def score(model, projection, *, chunk=4096):
    """Project each drawn molecule once and compare only its requested queries."""
    require(not model.training and chunk > 0, "need a frozen encoder and positive block size")
    projection.validate()
    device = model.mass.device
    obs = model_data.Inputs(projection, np.empty((0, 0), np.uint8), np.empty(0, np.int64), {})
    table = model_data.Device(obs, device=device)
    vectors = []
    for rows in torch.arange(len(projection.owners), device=device).split(model_data.BATCH):
        idx, val = table.observations(rows)
        vectors.append(model.spectrum(idx, val.float(), kernel="dense")[0])
    q = torch.cat(vectors)
    packed = torch.as_tensor(projection.bits, device=device)
    order = np.argsort(projection.drawing, kind="stable")
    boundaries = np.arange(0, len(packed) + chunk, chunk)
    offsets = np.searchsorted(projection.drawing[order], boundaries)
    gather = torch.as_tensor(projection.drawing[order], device=device)
    owners = torch.as_tensor(projection.owner[order], device=device)
    result = torch.empty(len(order), device=device)
    for i, slab in enumerate(packed.split(chunk)):
        bits = refit.unpack(slab, table.shifts).float()
        candidates = model.candidate(bits)
        # Slots sharing a drawing reuse the projection. Expand only this block.
        lo, hi = offsets[i : i + 2]
        result[lo:hi] = (q[owners[lo:hi]] * candidates[gather[lo:hi] - i * chunk]).sum(1)
    scores = np.empty(len(order), np.float32)
    scores[order] = result.cpu().numpy()
    require(np.isfinite(scores).all(), "invalid live energies")
    return scores
