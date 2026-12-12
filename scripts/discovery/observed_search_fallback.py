"""Retain measured ions when the precursor is a multimer or multiply charged.

A partition alternative changes the loss reference only. The precursor, peak
list, precursor charge, ion tuples and acquisition counts remain measured.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from casmi import chem
from scripts.discovery import refit_spectra_features as fe
from scripts.discovery import rel_ions_encode as rel


@dataclass(frozen=True, slots=True)
class Carrier:
    parent: chem.Adduct
    unit: chem.Adduct
    index: int


def carrier(name, vocabulary):
    """Require exact carrier and polarity conservation for the elementary ion."""
    parent = chem.parse_adduct(name)
    if parent is None or parent.n_mol < 1 or not parent.charge:
        raise ValueError("invalid ion")
    if name in vocabulary:
        if parent.n_mol != 1:
            raise ValueError("reader vocabulary must be elementary")
        return Carrier(parent, parent, vocabulary.index(name))
    z = abs(parent.charge)
    choices = []
    for j, species in enumerate(vocabulary):
        unit = chem.parse_adduct(species)
        if (
            unit is not None
            and unit.n_mol == 1
            and z * unit.charge == parent.charge
            and tuple((e, z * n) for e, n in unit.delta) == parent.delta
        ):
            choices.append(Carrier(parent, unit, j))
    if len(choices) != 1:
        raise ValueError("ambiguous or unsupported charge partition")
    return choices[0]


@njit(cache=True)
def _loss_reference(weight, precursor, charge, mz, intensity):
    """Add the loss channels under one allowed charge and neutral partition."""
    scale = 0.0
    for v in intensity:
        scale += v
    scale = 1.0 / np.sqrt(scale)
    for i, x in enumerate(mz):
        loss = (precursor - x) * abs(charge)
        if loss > 0.55:
            w = np.sqrt(float(intensity[i])) * scale
            weight[fe.BASE[1] + fe._fine(loss, 250, 600, 16384)] += 0.85 * w
            weight[fe.BASE[3] + min(2047, int(loss + 0.5))] += 0.45 * w


def _compress(weight):
    """Exact strongest-token and tie convention of the signed sparse reader."""
    indices, values = [], []
    norm = 0.0
    for c, k in enumerate(fe.BUDGET):
        local = weight[fe.BASE[c] : fe.BASE[c + 1]]
        idx = local.nonzero()[0]
        if len(idx) > k:
            idx = np.sort(idx[np.argsort(-local[idx], kind="stable")[:k]])
        indices.append(idx + fe.BASE[c])
        values.append(local[idx])
        for w in values[-1]:
            norm += w * w
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("empty spectrum")
    x = np.concatenate(values).astype(np.float32)
    x /= np.sqrt(norm)
    return np.concatenate(indices).astype(np.int32), x


def _csr(rows):
    ids, values = zip(*rows, strict=True)
    return np.r_[np.int64(0), np.cumsum(list(map(len, ids)))], np.concatenate(ids), np.concatenate(values)


def projections(batch, vocabulary):
    """Return sparse intact and partition inputs and a shared direct ion tensor."""
    if len(vocabulary) != rel.ADDUCTS or not len(batch):
        raise ValueError("bad reader vocabulary or missing input")
    selected = np.unique(batch.adduct_id)
    if selected[0] < 0 or selected[-1] >= len(batch._vocab):
        raise ValueError("unknown precursor species")
    channels = {i: carrier(batch._vocab[i], vocabulary) for i in selected}
    mapping = np.zeros((len(batch._vocab), 2), np.int32)
    for i, c in channels.items():
        mapping[i] = c.index, np.sign(c.parent.charge)
    rows = rel._select(
        batch.owner_offsets,
        batch.peak_off,
        batch.precursor_mz.astype(np.float64),
        mapping[batch.adduct_id],
        batch.ce,
        np.asarray(batch.mz, np.float64),
        batch.intensity,
    )
    intact, partition = [], []
    for begin, end in zip(batch.owner_offsets[:-1], batch.owner_offsets[1:], strict=True):
        occupied = np.zeros(len(fe.BUDGET), np.int64)
        loc = np.empty(fe.WIDTH, np.int32)
        weight = np.zeros(fe.WIDTH, np.float64)
        loss = np.zeros_like(weight)
        for s in range(begin, end):
            a = channels[batch.adduct_id[s]]
            pmz = float(batch.precursor_mz[s])
            neutral = a.parent.neutral_mass(pmz)
            sl = slice(*batch.peak_off[s : s + 2])
            mz, intensity = batch.mz[sl], batch.intensity[sl]
            if not (
                pmz > 0
                and neutral > 0
                and np.isfinite(neutral)
                and len(mz)
                and np.isfinite(mz).all()
                and (mz > 0).all()
                and np.isfinite(intensity).all()
                and (intensity > 0).all()
            ):
                raise ValueError("invalid physical signal")
            fe._spectrum(
                (occupied, loc, weight), pmz, a.index, a.parent.charge, neutral, batch.ce[s], mz, intensity
            )
            reference = pmz if a.parent == a.unit else a.unit.ion_mz(neutral)
            _loss_reference(loss, reference, a.unit.charge, mz, intensity)
        intact.append(_compress(weight))
        for c in (1, 3):
            sl = slice(fe.BASE[c], fe.BASE[c + 1])
            weight[sl] = (weight[sl] + loss[sl]) * 0.5
        partition.append(_compress(weight))
    return _csr(intact), _csr(partition), rows
