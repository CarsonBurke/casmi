"""Training-only pair checks. All pair arrays preserve the original left/right order."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.eval.replay import require
from casmi.retrieval import reflib_v2 as lib
from scripts.discovery.lineage_core import _popcount


def endpoints(pairs):
    """Bind both sides by explicit keys in pair-row order."""
    for key in ("formula", "component"):
        require(pairs.group_by(key).agg(pl.col("fold").n_unique())["fold"].max() == 1, f"shared {key}")
    columns = []
    for side, scan in zip("xy", "st", strict=True):
        columns.append(
            pairs.select(
                "formula",
                "lib",
                "domain",
                "component",
                "fold",
                pl.col(f"owner_{side}").alias("mol_id"),
                pl.col(f"row_{side}").alias("row"),
                pl.col(scan).cast(pl.UInt32).alias("scan_id"),
            ).with_row_index("pair")
        )
    owners = pl.concat(columns).sort("pair", maintain_order=True)
    for key in ("scan_id", "row", "mol_id"):
        require(owners[key].is_unique().all(), f"duplicate {key}")
    return owners


def shared_aliases(owners):
    names = pl.concat_list("key", "train_ik14s").list.drop_nulls().list.unique()
    alias = owners.select("mol_id", names.alias("alias")).explode("alias", empty_as_null=False)
    require(alias["alias"].str.contains("^[A-Z]{14}$").all(), "malformed alias")
    duplicate = alias.filter(pl.len().over("alias") > 1)
    return duplicate["mol_id"].n_unique()


def verify_acquisition(rows, sp):
    ids = rows["scan_id"].to_numpy()
    require(sp.kept[ids].all(), "unretained scan")
    energies = sp.ce[ids]
    ce = np.where(np.isfinite(energies) & (energies > 0), energies, 0.0)
    require((ce.max(1) > 0).all(), "missing collision energy")
    require((np.abs(sp.charge[ids]) == 1).all(), "charge")
    for key in ("charge", "adduct_id", "lib_id", "domain_id"):
        v = getattr(sp, key)[ids]
        require(np.array_equal(v[::2], v[1::2]), f"unmatched {key}")
        if key != "charge":
            require((v >= 0).all(), f"unknown {key}")
    require(np.array_equal(ce[::2], ce[1::2]), "unmatched energy")
    raw_equal = np.all(
        (energies[::2] == energies[1::2]) | (np.isnan(energies[::2]) & np.isnan(energies[1::2])), 1
    )
    return raw_equal


@njit(cache=True, inline="always")
def _tanimoto(a, b, total):
    count = np.uint64(0)
    for k in range(32):
        count += _popcount(a[k] & b[k])
    return count / (total - int(count))


@njit(cache=True, parallel=True)
def _transfer(test, fit, qa, qb):
    """No pair matrix. Each of the four endpoint comparisons is used twice."""
    out = np.zeros((len(test), 3))
    for i in prange(len(test)):
        left, right, linked = 0.0, 0.0, 0.0
        for j in range(len(fit)):
            ac = _tanimoto(test[i, 0], fit[j, 0], qa[i, 0] + qb[j, 0])
            ad = _tanimoto(test[i, 0], fit[j, 1], qa[i, 0] + qb[j, 1])
            bc = _tanimoto(test[i, 1], fit[j, 0], qa[i, 1] + qb[j, 0])
            bd = _tanimoto(test[i, 1], fit[j, 1], qa[i, 1] + qb[j, 1])
            left, right = max(left, ac, ad), max(right, bc, bd)
            linked = max(linked, min(ac, bd), min(ad, bc))
        out[i, 0], out[i, 1], out[i, 2] = left, right, linked
    return out


def transfer(fp, held, expected):
    require(fp.dtype == np.uint64 and fp.shape == (2 * len(held), 32), "fingerprint shape")
    bits = fp.reshape(-1, 2, 32)
    n = np.bitwise_count(bits).sum(axis=2, dtype=np.int64)
    require((n > 0).all() and held.any() and (~held).any(), "empty comparison")
    common = np.bitwise_count(bits[:, 0] & bits[:, 1]).sum(axis=1, dtype=np.int64)
    require(np.array_equal(expected, common / (n.sum(axis=1) - common)), "within-pair T changed")
    out = _transfer(bits[held], bits[~held], n[held], n[~held])
    require((out[:, 2] <= out[:, :2].min(axis=1)).all(), "invalid correspondence")
    return out


def seen_in_fit(values, held, unknown=0):
    require(len(values) == len(held) * 2, "invalid side count")
    test = np.repeat(held, 2)
    hit = (values[test] != unknown) & np.isin(values[test], values[~test])
    return hit.reshape(-1, 2).any(axis=1)


def copies(pmz, neg, mz, intensity, offsets, held):
    """Check each held measurement against raw fit scans and against its own competitor."""
    chosen = np.flatnonzero(np.repeat(held, 2))
    train = np.flatnonzero(np.repeat(~held, 2))
    bank = SimpleNamespace(precursor_mz=pmz, is_neg=neg, peak_off=offsets, peak_mz=mz, peak_in=intensity)
    bank._sims = lib.Reflib._sims.__get__(bank)
    scans = []
    for q in chosen:
        sl = slice(offsets[q], offsets[q + 1])
        scans.append(lib.Scan(mz[sl], intensity[sl], pmz[q], neg[q]))
    prepared = lib.prepare(scans)
    fit = np.zeros(len(chosen), bool)
    partner = np.zeros(len(chosen), bool)
    for sign, shifts in ((True, lib.COPY_ADDUCT_DELTAS_NEG), (False, lib.COPY_ADDUCT_DELTAS_POS)):
        train_side = train[neg[train] == sign]
        order = train_side[pmz[train_side].argsort()]
        sorted_mz = pmz[order]
        delta = np.r_[0.0, shifts, -shifts]
        tol = np.full(len(delta), lib.COPY_ADDUCT_TOL + 1e-9)
        tol[0] = lib.COPY_PREC + 1e-9
        for i in np.flatnonzero(neg[chosen] == sign):
            q = chosen[i]
            center = pmz[q] + delta
            lo, hi = sorted_mz.searchsorted(center - tol), sorted_mz.searchsorted(center + tol, "right")
            match = [order[a:b] for a, b in zip(lo, hi, strict=True) if b > a]
            ids = np.concatenate(([q ^ 1], *match))
            result = lib.is_query_copy_mask(bank, prepared, ids, scan_idx=i)
            partner[i], fit[i] = result[0], result[1:].any()
    return fit.reshape(-1, 2).any(1), partner.reshape(-1, 2).any(1)


def by_order(values, mask):
    """How often a smaller value identifies X across both acquisitions, half credit for exact ties."""
    x, y = np.asarray(values).reshape(-1, 2)[mask].T
    require(np.isfinite(x).all() and np.isfinite(y).all(), "invalid order feature")
    return {"x_smaller": float(np.mean((x < y) + 0.5 * (x == y))), "ties": int(np.sum(x == y))}


def rates(sim, subset):
    x, y, linked = sim[subset].T
    report = {"n": len(x)}
    for label, values in (("either", np.maximum(x, y)), ("both", np.minimum(x, y)), ("pair", linked)):
        report[label] = {str(t): int(np.sum(values >= t)) for t in (0.50, 0.65, 0.85, 1.0)}
    return report
