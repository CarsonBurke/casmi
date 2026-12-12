"""Capacity and synthetic held comparisons on eligible 36878 training records only.

Run with python -m scripts.discovery.panel_capacity. Use allocate_panel for an
in-memory simulation split. No model, grade, catalogue edit or deployment asset.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import ndtri
from scipy.stats import binom

from casmi import receipt, usage
from casmi.eval.replay import require
from scripts.discovery import panel_capacity_cohort as source
from scripts.discovery import panel_power as power

# Fixed estimates from 36940. Do not load outcomes or recalibrate the design here.
SCALES = (0.4293923776414878, 0.26220674070058564)
CRITICAL = {"fresh": power.Z95, "enlarged": 3.908328711092055}
QUOTAS = {k: power.allocate(SCALES, c, required_endpoints=4) for k, c in CRITICAL.items()}


def quotas(effect, design):
    i = power.EFFECT.tolist().index(effect)
    q = QUOTAS[design]
    return q["member_families"][i], q["masked_families"][i]


def probability(n, m, effect, critical):
    """Exact discrete power for the bounded, shared-family two-point simulation.

    Condition on the member positive-sign count. Both mixtures must pass, so
    the larger implied cutoff on the masked count suffices. Independent prior
    views then require two successes. The decision uses the fixed planning SE.
    """
    require(n > 0 and m > 0 and critical > 0, "invalid sample")
    a, b = SCALES
    k = np.arange(n + 1)
    member_noise = a * (2 * k / n - 1)
    cut = np.full(n + 1, -1.0)
    for w in power.WEIGHTS:
        se = np.hypot((1 - w) * a / np.sqrt(n), w * b / np.sqrt(m))
        required = (critical * se - effect - (1 - w) * member_noise) / (w * b)
        cut = np.maximum(cut, np.floor((1 + required) * (m / 2)))
    single = float(binom.pmf(k, n, 0.5) @ binom.sf(cut, m, 0.5))
    return single**2


def priority(ids):
    """A stable random order keyed only by IDs, independent of row order and outcomes."""
    # SplitMix64 finalizer, vectorized with unsigned wraparound.
    x = np.asarray(ids, np.uint64) + np.uint64(36940)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def detectable(n, m, design):
    """Largest of the two mixture thresholds at 95% marginal power for four outcomes."""
    a, b = SCALES
    worst = max(((1 - w) * a) ** 2 / n + (w * b) ** 2 / m for w in power.WEIGHTS)
    return float((CRITICAL[design] + ndtri(0.95)) * sqrt(worst))


@dataclass(frozen=True)
class Slots:
    """One eligible representative per unit per stratum, before choosing distinct units."""

    unit: np.ndarray
    members: np.ndarray
    absent: np.ndarray
    mixed: np.ndarray

    @classmethod
    def collect(cls, frame, eligible, unit="family"):
        group = frame[unit].to_numpy()
        owners = frame["mol_id"].to_numpy()
        scans = frame["scan"].to_numpy()
        ix = np.flatnonzero(eligible)
        # Choose an owner uniformly within each family, then one recording
        # within its owner. A large bag has no extra tickets in the family draw.
        rank = np.lexsort((priority(scans[ix]), priority(owners[ix]), priority(group[ix])))
        ix = ix[rank]
        missing = frame["missing"].to_numpy()[ix]

        def first(rows):
            if len(rows) == 0:
                return rows
            ordered = group[rows]
            return rows[np.r_[True, ordered[1:] != ordered[:-1]]]

        members, absent = first(ix[~missing]), first(ix[missing])
        mixed = np.isin(group[absent], group[members])
        return cls(group, members, absent, mixed)

    @property
    def total(self):
        return len(self.members) + len(self.absent) - int(self.mixed.sum())

    def feasible(self, n, m, natural):
        if not natural:
            return n + m <= len(self.members)
        return n <= len(self.members) and m <= len(self.absent) and n + m <= self.total

    def select(self, n, m, *, natural):
        """Two-category matching. Admit shared units only while enough member slots remain."""
        require(n > 0 and m > 0 and self.feasible(n, m, natural), "insufficient independent capacity")
        if natural:
            spare = len(self.members) - n
            choices = self.absent[(~self.mixed) | (self.mixed.cumsum() <= spare)][:m]
            remaining = self.members[~np.isin(self.unit[self.members], self.unit[choices])]
            selected = np.r_[remaining[:n], choices]
        else:
            selected = self.members[: n + m]
        require(np.unique(self.unit[selected]).size == n + m, "duplicate unit")
        return selected

    def best(self, count, design, natural):
        """Best attainable integer mix at fixed total. Only two neighbors can minimize."""
        bottom = max(1, count - len(self.absent)) if natural else 1
        top = min(len(self.members), count - 1)
        require(bottom <= top and self.feasible(top, count - top, natural), "invalid family budget")
        x = QUOTAS[design]["member_fraction"] * count
        n = min(top, max(bottom, int(x)))
        return min((detectable(i, count - i, design), i, count - i) for i in range(n, min(top, n + 1) + 1))

    def minimum(self, effect, design, natural):
        """Minimal feasible total by monotonicity of the variance envelope."""
        lo, hi = 2, self.total if natural else len(self.members)
        if not self.feasible(1, 1, natural) or self.best(hi, design, natural)[0] > effect:
            return None
        while lo < hi:
            mid = (lo + hi) // 2
            if self.best(mid, design, natural)[0] <= effect:
                hi = mid
            else:
                lo = mid + 1
        return self.best(lo, design, natural)[1:]


def observations(owners, scans):
    f = scans.join(
        owners.select("mol_id", "family", "gnps", "enveda", "np_known", "np_like", "missing"),
        on="mol_id",
        validate="m:1",
        maintain_order="left",
    )
    require(len(f) == f["scan"].n_unique() == len(scans), "acquisition without a unique owner")
    require(f["mol_id"].n_unique() == len(owners), "owner without acquisition")
    require(f.group_by("copy_root").agg(pl.col("family").n_unique())["family"].max() == 1, "split copy group")
    return f


def scopes(f):
    g, e, np_like = (f[k].to_numpy() for k in ("gnps", "enveda", "np_like"))
    tims = (f["domain"] == "timstof").to_numpy()
    return {
        "all": np.ones(len(f), dtype=bool),
        "outside_both": ~(g | e),
        "gnps_only": g & ~e & f["lib"].str.contains("gnps").to_numpy(),
        "enveda_only": e & ~g & f["lib"].str.contains("enveda").to_numpy(),
        "timstof": tims,
        "timstof_without_enveda": tims & ~e,
        "np_like": np_like,
        "np_like_timstof": np_like & tims,
        "np_like_timstof_without_enveda": np_like & tims & ~e,
    }


def split(frame, rows, n, unit="family"):
    """Return the proposed held rows and a permitted complement inside the clean fit."""
    roles = frame.select("scan", "mol_id", "copy_root", "family", "missing")[rows].with_columns(
        pl.Series("test_absence", np.arange(len(rows)) >= n)
    )
    fit = frame.filter(~pl.col(unit).is_in(roles[unit].implode()))
    overlap = {k: int(roles[k].is_in(fit[k].implode()).sum()) for k in ("copy_root", "mol_id", "family")}
    if unit == "family":
        require(not any(overlap.values()), "family contamination")
    return roles, fit, overlap


def _exclude_sources(owners, fit, subset):
    libraries = subset["lib"].unique().to_list()
    banned = pl.col("libs").list.set_intersection(libraries).list.len() > 0
    for source_group in ("enveda", "gnps"):
        if any(source_group in lib for lib in libraries):
            banned |= pl.col(source_group)
    allowed = owners.filter(~banned)
    return fit.join(allowed.select("mol_id"), on="mol_id", how="semi")


def allocate_panel(
    owners, scans, scope, *, effect=0.03, design="fresh", natural=True, rebalance=False, hold_sources=False
):
    """Return one held owner per family with eligible recordings and the fit complement.

    The 'test_absence' flag specifies the simulation role. For artificial
    masking, no actual catalogue has been modified. A new real comparison
    would additionally need a global catalogue veto and exposure-free refits.
    """
    frame = observations(owners, scans)
    eligible = scopes(frame)[scope]
    slots = Slots.collect(frame, eligible)
    counts = slots.minimum(effect, design, natural) if rebalance else quotas(effect, design)
    require(counts is not None, "insufficient independent capacity")
    n, m = counts
    held, fit, _ = split(frame, slots.select(n, m, natural=natural), n)
    subset = frame.filter(pl.Series(eligible))
    if hold_sources:
        fit = _exclude_sources(owners, fit, subset)
    require(len(fit) > 0, "no remaining training observations")
    bags = subset.group_by("mol_id").agg(pl.col("scan").sort().alias("scans"))
    return held.join(bags, on="mol_id", validate="1:1", maintain_order="left"), fit


def _profile(owners, frame, name, eligible):
    slots = Slots.collect(frame, eligible)
    subset = frame.filter(pl.Series(eligible))
    active = subset.select("mol_id", "missing").unique()
    support = {
        "scans": len(subset),
        "copy_roots": subset["copy_root"].n_unique(),
        "owners": len(active),
        "absent_owners": int(active["missing"].sum()),
        "np_known": subset.filter("np_known")["mol_id"].n_unique(),
        "families": slots.total,
        "member_families": len(slots.members),
        "absent_families": len(slots.absent),
        "mixed_families": int(slots.mixed.sum()),
    }
    out = {}
    for natural in (True, False):
        entry = {}
        for design in QUOTAS:
            entry[design] = [float(d) for d in power.EFFECT if slots.feasible(*quotas(d, design), natural)]
            entry[design + "_minimum"] = {str(d): slots.minimum(d, design, natural) for d in power.EFFECT}
        if slots.feasible(1, 1, natural):
            size = slots.total if natural else len(slots.members)
            entry["best_case_mde_and_counts"] = slots.best(size, "fresh", natural)
        original = quotas(0.03, "fresh")
        counts = original if slots.feasible(*original, natural) else entry["fresh_minimum"]["0.03"]
        if counts is not None:
            n, m = counts
            rows = slots.select(n, m, natural=natural)
            held, fit, _ = split(frame, rows, n)
            require(held["missing"].sum() == m * natural, "wrong absence roles")
            sample = {
                "held": receipt.frame_digest(held.select("scan", "mol_id", "family")),
                "members": n,
                "absent": m,
                "power": probability(n, m, 0.03, CRITICAL["fresh"]),
                "fit_owners": fit["mol_id"].n_unique(),
                "fit_scans": len(fit),
                "sources": frame["lib"].gather(rows).value_counts().sort("lib").rows(),
            }
            # Stronger whole-library holdout, using full owner library lists
            # even where a second source's recordings failed the scan filter.
            if name in ("gnps_only", "enveda_only", "outside_both"):
                hold_source = _exclude_sources(owners, fit, subset)
                sample.update(
                    source_fit_owners=hold_source["mol_id"].n_unique(), source_fit_scans=len(hold_source)
                )
            entry["fresh_03" if counts == original else "rebalanced_03"] = sample
        out["natural" if natural else "masked"] = entry
    return dict(**support, **out)


def _leakage(frame, eligible):
    n, m = quotas(0.03, "fresh")
    result = {}
    for unit in ("scan", "mol_id", "family"):
        slots = Slots.collect(frame, eligible, unit)
        for natural, label in ((True, "natural"), (False, "masked")):
            if not slots.feasible(n, m, natural):
                continue
            rows = slots.select(n, m, natural=natural)
            held, _, overlap = split(frame, rows, n, unit)
            result[f"{unit}/{label}"] = dict(
                observed_owners=held["mol_id"].n_unique(),
                observed_families=held["family"].n_unique(),
                held_rows_also_in_fit=overlap,
            )
    return result


def simulation():
    rows = {}
    for design, c in CRITICAL.items():
        for d in power.EFFECT:
            n, m = quotas(d, design)
            rows[f"{design}/{d}"] = dict(
                member=n,
                absent=m,
                null=probability(n, m, 0.0, c),
                power=probability(n, m, d, c),
            )
    return rows


def report():
    owners, scans, audit = source.cohort()
    frame = observations(owners, scans)
    masks = scopes(frame)
    return dict(
        scope="Synthetic changes on existing training roles only. No independent model evidence.",
        allow_promotion=False,
        sources=dict(
            census=source.CENSUS,
            routes=source.MANIFEST,
            labels=source.LABEL_SHA,
            code=receipt.file_digest(Path(__file__)),
            projection_code=receipt.file_digest(Path(source.__file__)),
        ),
        audit=audit,
        simulation=simulation(),
        capacity={k: _profile(owners, frame, k, mask) for k, mask in masks.items()},
        split_contamination=_leakage(frame, masks["all"]),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = report()
    print(json.dumps(dict(result, process=usage.process(), usage=scope.report()), allow_nan=False))
