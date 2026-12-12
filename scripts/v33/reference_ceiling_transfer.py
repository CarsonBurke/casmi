"""Two label-free reference votes for a same-formula choice, no answer references."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from casmi.eval.replay import require
from casmi.retrieval import reflib_v2 as ref
from scripts.discovery.lineage_core import _popcount


@njit(cache=True, parallel=True)
def _closest(rows, counts, fp, pop, modes, available, identity, raw, blocked, k):
    """Stream the library once per query with safe T bounds and stable first-row ties."""
    out = np.full((len(rows), k), -1, np.int32)
    strength = np.zeros((len(rows), k))
    for i in prange(len(rows)):
        n = counts[i]
        if not n:
            continue
        for j in range(len(fp)):
            if not (available[j] & modes[i]):
                continue
            m = pop[j]
            worst = strength[i, k - 1]
            if min(n, m) < worst * max(n, m):
                continue
            shared = np.uint64(0)
            for h in range(32):
                shared += _popcount(rows[i, h] & fp[j, h])
            score = shared / (n + m - shared)
            if score <= worst:
                continue
            key = identity[j]
            if (
                key == blocked[i, 0]
                or key == blocked[i, 1]
                or raw[j] == blocked[i, 0]
                or raw[j] == blocked[i, 1]
            ):
                continue
            slot = k - 1
            for u in range(k):
                if out[i, u] < 0:
                    break
                if identity[out[i, u]] == key:
                    slot = u
                    break
            if score <= strength[i, slot]:
                continue
            while slot > 0 and score > strength[i, slot - 1]:
                strength[i, slot] = strength[i, slot - 1]
                out[i, slot] = out[i, slot - 1]
                slot -= 1
            strength[i, slot] = score
            out[i, slot] = j
    return out, strength


@dataclass
class Inventory:
    lib: ref.Reflib
    allowed: np.ndarray
    available: np.ndarray
    raw: np.ndarray
    fp: np.ndarray
    aliases: dict[bytes, int]

    @classmethod
    def make(cls, lib, allowed):
        require(allowed.dtype == bool and allowed.shape == (lib.n_spec,), "invalid library mask")
        available = np.zeros(len(lib.mol_mk), dtype=np.uint8)
        for neg in (0, 1):
            available[lib.spec_mol[allowed & (lib.is_neg == neg)]] |= 1 << neg
        # Raw IK14s absent from the metric alphabet still need distinct veto IDs.
        aliases = dict(lib.mk_id)

        def index(x):
            return aliases.setdefault(x, len(lib.mk_keys) + len(aliases))

        raw = np.fromiter((index(a) for a in lib.mol_ik14.tolist()), dtype=np.int64)
        fp = np.asarray(lib.mol_fp_u8).view(np.uint64)
        require(fp.shape == (len(raw), 32), "wrong FP encoding")
        return cls(lib, allowed, available, raw, fp, aliases)

    def nearest(self, bits, modes, omit, k=8):
        rows = np.asarray(bits, dtype=np.uint64)
        require(rows.shape == (len(modes), 32) and len(rows) == len(omit), "unaligned structures")
        # Existing Morgan caches and the served library both use MSB-first packing.
        counts = np.bitwise_count(rows).sum(axis=1, dtype=np.int64)
        excluded = np.array(
            [[self.aliases.get(q.encode(), -1) for q in pair] for pair in omit], dtype=np.int64
        )
        require(k > 0 and excluded.shape == (len(rows), 2), "invalid exclusion shape")
        return _closest(
            rows,
            counts,
            self.fp,
            np.asarray(self.lib.mol_fp_pop),
            np.asarray(modes, np.uint8),
            self.available,
            self.lib.mol_mk,
            self.raw,
            excluded,
            k,
        )

    def donor_rows(self, q, nominations, offered):
        """Retrieve spectra for nominated *drawings*, applying copy guard before scoring."""
        mols = np.unique(nominations[nominations >= 0])
        if not len(mols):
            return np.empty(0, np.int64)
        lib = self.lib
        keys = lib.mol_metric_key[mols]
        legal(keys, lib.mol_ik14[mols], offered)
        refs = np.concatenate([lib.spectra_of(k, neg) for k in keys for neg in np.unique(q.neg)])
        refs = refs[np.isin(lib.spec_mol[refs], mols) & self.allowed[refs]]
        return refs[~ref.is_query_copy_mask(lib, q, refs)]

    def donors(self, scans, nominations, offered):
        q = ref.prepare(scans)
        return self.score_rows(scans, q, self.donor_rows(q, nominations, offered))

    def score_rows(self, scans, q, refs):
        lib = self.lib
        if not len(refs):
            return [], np.empty(0)
        strongest = np.zeros(len(refs))
        for i, scan in enumerate(scans):
            mz, y = ref._clean(scan)
            fr = mz < scan.precursor_mz - ref.FRAG_MARGIN
            mode = lib.is_neg[refs] == scan.is_neg
            if not mode.any() or not fr.any():
                continue
            values = ref._analog_scores(lib, q, i, mz[fr], y[fr], refs[mode])
            strongest[mode] = np.maximum(strongest[mode], values)
        retained, idx = np.unique(lib.spec_mol[refs], return_inverse=True)
        score = np.zeros(len(retained))
        np.maximum.at(score, idx, strongest)
        return retained, score


def legal(keys, raw_keys, offered):
    blocked = {k.encode() for k in offered}
    require(not blocked.intersection(keys) and not blocked.intersection(raw_keys), "offered key in donors")


def tanimoto(bits, fp):
    rows = np.asarray(bits, np.uint64)[:, None, :]
    inter = np.bitwise_count(rows & fp).sum(axis=2)
    total = np.bitwise_count(rows | fp).sum(axis=2)
    return inter / np.maximum(1, total)


def query_vote(lib, templates, offered, bits):
    """Spectrum-first. One vote per independent key among the selected template records."""
    kept, score, seen = [], [], set()
    excluded = {k.encode() for k in offered}
    for hit in templates:
        mol = hit["mol"]
        key = lib.mol_metric_key[mol]
        if key in seen or key in excluded or lib.mol_ik14[mol] in excluded:
            continue
        seen.add(key)
        kept.append(mol)
        score.append(hit["sim"])
    if not kept:
        return 0.0
    a, b = tanimoto(bits, lib.mol_fp_u8[kept].view(np.uint64))
    return float(np.average(a - b, weights=np.square(score)))


def transfer(tan, sim):
    """Compare within-candidate expected match quality, attenuating distant templates."""
    if len(sim) < 2:
        return 0.0
    require(tan.shape == (2, len(sim)) and np.isfinite(sim).all(), "invalid transfer inputs")
    weights = tan**4
    volume = weights.sum(1)
    if volume.min() == 0:
        return 0.0
    a, b = (weights @ np.square(sim)) / volume
    return float(a - b)


def contrast(inventory, scans, nominated, offered, bits):
    mols, sim = inventory.donors(scans, nominated, offered)
    if not len(mols):
        return dict(typed=0.0, density=0.0, support=0.0)
    tan = tanimoto(bits, inventory.fp[mols])
    best = tan.max(axis=1)
    return dict(typed=transfer(tan, sim), density=float(best[0] - best[1]), support=float(best.max()))
