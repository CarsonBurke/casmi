"""Peak-wise candidate explanations for a spectrum-conditioned judge.

The adapter uses the registered cleavage graph and native forward mass matcher. It
keeps each physical peak and the types of its possible explanations. It can score
generated structures without reading the generating model's scores.
"""

from __future__ import annotations

import numpy as np
import torch
from numba import njit
from torch import nn

from casmi.chem import ELEMENT_INDEX
from casmi.forward.data import I_H, I_O, ITEMS, MATCH_ABS, MATCH_PPM, N_CARRIER, N_LOSS, item_table, match_peaks

CUTS = 3
# Ion families: intact fragment, hydrogen transfer, and water loss.
FAMILIES = 3
CONTACT_WIDTH = CUTS * FAMILIES * 2
PEAK_WIDTH = 7
CARBON = ELEMENT_INDEX["C"]
HYDROGEN = ELEMENT_INDEX["H"]


@njit(cache=True)
def cut_contacts(n_formulas, frag_formula, frag_cuts, frag_cut_bonds, bonds, elements):
    """Per formula and cut depth: fragment count and heteroatom bond-cleavage evidence."""
    counts = np.zeros((n_formulas, CUTS), np.float32)
    hetero = np.zeros_like(counts)
    for f, formula in enumerate(frag_formula):
        n_cuts = frag_cuts[f]
        if not 1 <= n_cuts <= CUTS:
            continue
        counts[formula, n_cuts - 1] += 1
        for j in range(n_cuts):
            a, b = bonds[frag_cut_bonds[f, j]]
            ea, eb = elements[a], elements[b]
            if (ea != CARBON and ea != HYDROGEN) or (eb != CARBON and eb != HYDROGEN):
                hetero[formula, n_cuts - 1] += 1. / n_cuts
    return counts, hetero


@njit(cache=True)
def peak_contacts(n_peaks, peak, item, counts, hetero):
    """At each peak pool alternative graph explanations by ion family and cut depth."""
    pooled = np.zeros((n_peaks, FAMILIES, CUTS), np.float32)
    polar = np.zeros_like(pooled)
    for p, i in zip(peak, item):
        formula, ion = divmod(i, ITEMS)
        h, water = divmod(ion // N_CARRIER, N_LOSS)
        family = 2 if water else int(h != 3)
        for k in range(CUTS):
            pooled[p, family, k] += counts[formula, k]
            polar[p, family, k] += hetero[formula, k]
    result = np.empty((n_peaks, CONTACT_WIDTH), np.float32)
    for p in range(n_peaks):
        for family in range(FAMILIES):
            for k in range(CUTS):
                j = family * CUTS + k
                n = pooled[p, family, k]
                result[p, j] = np.log1p(n)
                result[p, FAMILIES * CUTS + j] = polar[p, family, k] / n if n else 0
    return result


class FragmentExplanation:
    """One drawing's fragment summaries, reused for all its requested acquisitions."""

    def __init__(self, store, row):
        self.formulas, self.masses = store.formula_table(row)
        self.order = np.argsort(self.masses)
        _, _, cuts, cut_bonds, frag_formula = store.fragments(row)
        bonds, _ = store.bond_arrays(row)
        self.counts, self.hetero = cut_contacts(len(self.masses), frag_formula, cuts, cut_bonds, bonds, store.atoms(row)[:, 0])
        self.tables = {}

    def match(self, mz, precursor, charge, carrier_mass, carrier_h, adduct):
        # Distinct experimental sources can assign different ion conditions to the same adduct ID.
        key = (adduct, charge, None if np.isnan(carrier_mass) else carrier_mass, carrier_h)
        if key not in self.tables:
            self.tables[key] = item_table(self.masses, self.formulas[:, I_H], self.formulas[:, I_O],
                                             charge, carrier_mass, carrier_h, N_LOSS - 1)
        item_mz, valid = self.tables[key]
        cap = precursor + max(MATCH_ABS, MATCH_PPM * 1e-6 * precursor)
        peak, item, _ = match_peaks(item_mz, valid & (item_mz <= cap), self.masses, self.order, mz, MATCH_PPM, MATCH_ABS)
        return peak_contacts(len(mz), peak, item, self.counts, self.hetero)


def scan_peaks(spectra, scan):
    """Native non-precursor peak coordinates, query features and the original sqrt-intensity weights."""
    precursor = spectra.precursor_mz[scan]
    lo, hi = spectra.off[scan:scan + 2]
    mz = spectra.mz[lo:hi]
    kept = abs(mz - precursor) > max(MATCH_ABS, MATCH_PPM * 1e-6 * precursor)
    mz, weight = mz[kept], spectra.w[lo:hi][kept]
    ce = spectra.ce[scan]
    ce = ce[np.isfinite(ce)]
    query = np.empty((len(mz), PEAK_WIDTH), np.float32)
    query[:, 0] = mz / precursor
    query[:, 1] = np.log1p(np.maximum(precursor - mz, 0)) / 7
    query[:, 2] = np.log1p(mz) / 7
    query[:, 3] = np.log(np.maximum(weight, 1e-8)) / 8
    query[:, 4] = np.log1p(np.maximum(ce, 0)).mean() / 5 if ce.size else 0
    query[:, 5] = ce.size / spectra.ce.shape[1]
    query[:, 6] = spectra.charge[scan]
    return mz, query, weight


class PeakExplanationHead(nn.Module):
    """A query-gated, typed peak explanation readout with an explicit unmatched reference."""

    def __init__(self, width=32):
        super().__init__()
        self.query = nn.Linear(PEAK_WIDTH, width)
        self.contact = nn.Linear(CONTACT_WIDTH, width, bias=False)
        self.gate = nn.Linear(PEAK_WIDTH, 1)
        self.out = nn.Linear(width, 1, bias=False)

    def forward(self, query, relation, weight, owner, n_scans):
        condition = self.query(query)
        # The same peak with no explanation contributes zero. This also removes a query-only score.
        evidence = self.out(torch.tanh(condition + self.contact(relation)) - torch.tanh(condition)).squeeze(-1)
        evidence = evidence * torch.sigmoid(self.gate(query)).squeeze(-1) * weight
        return evidence.new_zeros(n_scans).index_add_(0, owner, evidence)


def assignment_margin(scores):
    """AA + BB - AB - BA from each quartet in (AA, AB, BA, BB) order."""
    return (scores[:, 0] - scores[:, 1]) + (scores[:, 3] - scores[:, 2])
