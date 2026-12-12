"""Toy inputs the inverse model's test modules share (a test module imports no other: tests/core/test_suite_rules.py):
the SMILES rows, spectra and a MoleculeData stand-in, and the fingerprint store of the SMILES."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi.inverse.data import FingerprintStore, build_fp_store
from casmi.spectra import MAX_CE_VALUES

SMILES = ["CCO", "c1ccccc1O", "CC(=O)O", "CCN", "O=C(O)c1ccccc1", "not a smiles", "CCCCCC"]


def fp_store(out: Path) -> FingerprintStore:
    """The fingerprint store of SMILES, built at `out` (a fresh directory)."""
    build_fp_store(SMILES, out, workers=2, chunk=2)
    return FingerprintStore.load(out)


class ToySpectra:
    def __init__(self, n: int, rng: np.random.Generator, max_len: int = 40):
        counts = rng.integers(3, max_len, n)
        self.peak_off = np.r_[0, np.cumsum(counts)]
        self.mz = np.concatenate([np.sort(rng.uniform(50, 400, k)) for k in counts])
        self.intensity = rng.uniform(0.01, 1, self.peak_off[-1]).astype(np.float32)
        self.precursor_mz = rng.uniform(400, 500, n)
        self.adduct_id = rng.integers(0, 3, n)
        self.domain_id = rng.integers(0, 3, n).astype(np.int8)
        self.lib_id = rng.integers(0, 3, n).astype(np.int8)
        self.ce = np.full((n, MAX_CE_VALUES), np.nan, np.float32)
        self.ce[::2, 0] = 30.0
        # [M+H]+, [M-H]-, [M+Na]+
        self.adducts = SimpleNamespace(charge=np.array([1, -1, 1]), carrier_mass=np.array([np.nan, np.nan, 22.98977]))

    def peaks(self, s: int):
        sl = slice(self.peak_off[s], self.peak_off[s + 1])
        return self.mz[sl], self.intensity[sl]


class ToyMolecules:
    """A MoleculeData stand-in: structures 0..n-1 (formula m // 4, so four per formula; hash m), each with five
    generated, three hard and six mined same-formula rows and a formula decoy pool, hashes unique per row."""

    def __init__(self, n: int = 12, store: FingerprintStore | None = None):
        self.n, self.store = n, store
        self.formulas = [np.repeat(np.arange(n) // 4, 1)[:, None].astype(np.int16)] + [None] * 5
        self.hashes = [np.arange(n), 1000 + np.arange(40 * n), np.zeros(0, np.int64), 2000 + np.arange(3 * n),
                       3000 + np.arange(6 * n), 4000 + np.arange(5 * n)]
        self.enabled_sources = frozenset(range(6))
        self.ok = {k: np.ones(len(h), bool) for k, h in enumerate(self.hashes)}
        self.ok[5][::5] = False  # every structure's first generated row is held out

    @property
    def formula(self):
        return self.formulas[0]

    def _per_source(self, table, src, rows):
        return np.array([table[s][r] for s, r in zip(src.tolist(), rows.tolist(), strict=True)], np.int64)

    def molecule_hashes(self, src, rows):
        return self._per_source(self.hashes, src, rows)

    def owned_rows(self, source, m, train=True, same_formula=False):
        per = {3: 3, 4: 6, 5: 5}[source]
        rows = np.arange(per * m, per * m + per)
        return rows[self.ok[source][rows]] if train else rows

    def hard_rows(self, m, train=True):
        return self.owned_rows(3, m, train)

    def decoy_rows(self, m, train=True):
        f = m // 4
        return np.arange(40 * 4 * f, 40 * 4 * f + 40)
