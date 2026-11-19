"""Formula-conditioned spectrum evidence for every possible sequence, with a conditional-logit fit."""

from dataclasses import dataclass
from functools import cache

import numpy as np
from peptide_grammar import BLOCKS, ELEMENTS, alternatives, vocabulary
from scipy.optimize import minimize

from casmi.chem import MONOISOTOPIC, PROTON

WATER = 2 * MONOISOTOPIC["H"] + MONOISOTOPIC["O"]
NH3 = 3 * MONOISOTOPIC["H"] + MONOISOTOPIC["N"]
CO = MONOISOTOPIC["C"] + MONOISOTOPIC["O"]
ALPHABET = list(BLOCKS)
N_RESIDUES = len(ALPHABET)
GENERIC = 11
PRIOR = 3 * N_RESIDUES
N_FEATURES = GENERIC + PRIOR + 5 * N_RESIDUES


@dataclass
class Paths:
    names: list
    masses: np.ndarray
    idx: np.ndarray
    cuts: np.ndarray
    left: np.ndarray
    right: np.ndarray
    prior: np.ndarray


@cache
def paths(formula):
    names = alternatives(formula)
    mass = {k: v @ [MONOISOTOPIC[e] for e in ELEMENTS] for k, v in vocabulary()[1].items()}
    targets = []
    prior = np.zeros((len(names), PRIOR))
    cuts, left, right = [], [], []
    for i, seq in enumerate(names):
        aa = np.array([ALPHABET.index(c) for c in seq])
        prior[i, :N_RESIDUES] = np.bincount(aa, minlength=N_RESIDUES)
        prior[i, N_RESIDUES + aa[0]] = 1
        prior[i, 2 * N_RESIDUES + aa[-1]] = 1
        prefix = np.cumsum([mass[c] for c in seq])
        for j, (u, v) in enumerate(zip(aa[:-1], aa[1:], strict=True)):
            b, y = prefix[j] + PROTON, prefix[-1] - prefix[j] + WATER + PROTON
            targets.append(
                [
                    b,
                    y,
                    b - CO,
                    b - WATER,
                    b - NH3,
                    y - WATER,
                    y - NH3,
                    mass[seq[j]] + PROTON - CO,
                    mass[seq[j + 1]] + PROTON - CO,
                ]
            )
            cuts.append(i)
            left.append(u)
            right.append(v)
    peaks, idx = np.unique(np.round(targets, 6), return_inverse=True)
    idx = idx.reshape(-1, 9)
    return Paths(names, peaks, idx, np.asarray(cuts), np.asarray(left), np.asarray(right), prior)


def features(formula, spectra):
    layout = paths(formula)
    evidence = np.zeros(len(layout.masses))
    complete = np.zeros(len(layout.names), dtype=bool)
    starts = np.r_[0, np.flatnonzero(np.diff(layout.cuts)) + 1]
    distinct = np.abs(layout.masses[layout.idx[:, 0]] - layout.masses[layout.idx[:, 1]]) > 0.04
    for mz, w in spectra:
        per_spectrum = np.zeros_like(evidence)
        # Top-64 pack intensities are sqrt(base-peak-normalized abundance).
        for lo, hi, weight in zip(
            np.searchsorted(layout.masses, mz - 0.02),
            np.searchsorted(layout.masses, mz + 0.02, side="right"),
            w,
            strict=True,
        ):
            if hi > lo:
                per_spectrum[lo:hi] = np.maximum(per_spectrum[lo:hi], weight)
        both = (per_spectrum[layout.idx[:, :2]] > 0.05).all(axis=1) & distinct
        complete |= np.logical_and.reduceat(both, starts)
        evidence += per_spectrum
    evidence /= len(spectra)
    ions = evidence[layout.idx]
    coupled = np.column_stack([ions, np.minimum(ions[:, 0], ions[:, 1]), np.maximum(ions[:, 0], ions[:, 1])])
    x = np.zeros((len(layout.names), N_FEATURES))
    np.add.at(x[:, :GENERIC], layout.cuts, coupled)
    x[:, GENERIC : GENERIC + PRIOR] = layout.prior
    start = GENERIC + PRIOR
    for column, aa, v in [
        (0, layout.left, ions[:, 0]),
        (1, layout.right, ions[:, 1]),
        (2, layout.left, ions[:, 2]),
        (3, layout.left, ions[:, 7]),
        (4, layout.right, ions[:, 8]),
    ]:
        np.add.at(x, (layout.cuts, start + column * N_RESIDUES + aa), v)
    return x, complete


def gate_features(x, spectra):
    generic = x[:, :GENERIC]
    score = generic[:, [0, 1, 2, 9]].sum(axis=1)
    s = np.sort(score)
    return np.r_[
        generic.max(axis=0),
        np.max(score),
        s[-1] - s[max(0, len(s) - 2)],
        np.mean(score),
        np.mean([len(mz) for mz, _ in spectra]) / 64,
    ]


def fit(matrices, truth, columns):
    """Exact normalized conditional likelihood, one weight per molecule and L2 coefficient .004."""
    rows = np.concatenate([x[:, columns] for x in matrices])
    lengths = np.array([len(x) for x in matrices])
    offsets = np.r_[0, lengths.cumsum()[:-1]]
    target = rows[offsets + truth].sum(axis=0)
    q = len(matrices)

    def loss(w):
        score = rows @ w
        peak = np.maximum.reduceat(score, offsets)
        shifted = np.exp(score - np.repeat(peak, lengths))
        total = np.add.reduceat(shifted, offsets)
        obj = (np.sum(np.log(total) + peak) - target @ w) / q + 0.002 * (w @ w)
        prob = shifted / np.repeat(total, lengths)
        return obj, (rows.T @ prob - target) / q + 0.004 * w

    opt = minimize(
        loss,
        np.zeros(len(columns)),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 2e-7, "ftol": 1e-13, "maxiter": 500},
    )
    grad = float(np.abs(opt.jac).max())
    if not opt.success or grad > 1e-5:
        raise RuntimeError(f"conditional fit failed: {opt.message}, gradient {grad}")
    weights = np.zeros(N_FEATURES)
    weights[columns] = opt.x
    return weights, dict(iterations=int(opt.nit), gradient=grad, loss=float(opt.fun))


def metrics(score, where):
    tied = np.isclose(score, score[where], atol=1e-9, rtol=0)
    better = np.count_nonzero((score > score[where]) & ~tied)
    rank = np.arange(better + 1, better + tied.sum() + 1)
    return (
        float(np.mean(rank == 1)),
        float(np.mean(np.where(rank <= 25, 1 / rank, 0))),
        float(np.mean(rank <= 25)),
    )
