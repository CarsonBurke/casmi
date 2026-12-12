"""Label-free projection audit on the public placeholder inputs of the 39303 path.

No scores, outcomes, challenge choices, roles or private observations. The
single-occurrence perturbations are in-memory counterfactuals, never outputs.
"""

from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numba as nb
import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import inverse_live as live
from scripts.discovery import observed_ion_tail as tail
from scripts.discovery import observed_ion_tail_issue as layout
from scripts.discovery import observed_search as search
from scripts.discovery import refit_spectra_features as sparse
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_prospective_observation_loss_20261212")
INPUT = ROOT / "input"
PIN = "cc9de80c4bc9669809bc78fcf26cdaf419cd21133ef37f9c58a91c882f4bbc1a"
PAIR_FIELDS = (
    "compare",
    "match",
    "keep",
    "both_missing",
    "no_fine_mz",
    "no_fine_either",
    "null",
    "null_keep",
)
DENY = dict(allow_training=False, allow_evaluation=False, allow_promotion=False)


def provenance():
    return dict(
        **DENY,
        input=PIN,
        test=search.DATA["test"][1],
        issuer=sha(__file__),
        helper={m.__name__: sha(m.__file__) for m in (live, tail, layout, search, sparse)},
    )


def panel():
    x = search.load("test", PIN)
    require(
        len(x.ids) == 400 and x.raw == search.TEST and x.binding["raw"] == search.DATA["test"][1],
        "wrong physical input",
    )
    batch = x.batch
    require(
        np.array_equal(x.observed, np.diff(batch.owner_offsets)) and (x.observed > 0).all(),
        "unsupported owner",
    )
    return x, batch


def metadata(x, b):
    data = pl.read_parquet(search.TEST)
    ids = pl.DataFrame({"molecule_id": x.ids}).with_row_index("q")
    r = data.join(ids, on="molecule_id", how="left", maintain_order="left", validate="m:1").sort(
        "q", maintain_order=True
    )
    require(
        not r["q"].null_count() and len(r) == int((x.observed + x.unsupported).sum()),
        "misaligned public roster",
    )
    supported = r.filter(pl.col("adduct").is_in(b._vocab))
    require(
        np.array_equal(supported["precursor_mz"].to_numpy(), b.precursor_mz)
        and np.array_equal(supported["q"].to_numpy(), b.mol_id)
        and np.array_equal(np.array(b._vocab)[b.adduct_id], supported["adduct"].to_numpy()),
        "misaligned measurements",
    )
    values = supported["ms2_normalized_intensities"].explode(empty_as_null=False).to_numpy()
    bpi = supported["base_peak_intensity"].to_numpy()
    valid = np.isfinite(bpi) & (bpi > 0)
    current = np.sum(b.intensity)
    require(int((values > 0).sum()) == len(b.mz) and current > 0, "changed power support")
    low = np.minimum.reduceat(np.where(valid, bpi, np.inf), b.owner_offsets[:-1])
    high = np.maximum.reduceat(np.where(valid, bpi, 0), b.owner_offsets[:-1])
    span = np.repeat(b.precursor_mz, np.diff(b.peak_off))
    excess = np.add.reduceat(b.mz > span + 2, b.peak_off[:-1])
    width = np.diff(b.peak_off)
    affected = (width > 512) | (excess > 0)
    ad = sparse._adducts(b._vocab)
    require((np.abs(ad[:, 0]) == 1).all(), "unexpected multi-charge acquisition")
    return dict(
        owners=len(x),
        measured=len(r),
        observed=len(b),
        unsupported=int(x.unsupported.sum()),
        multi=int((x.observed > 1).sum()),
        multi_adduct=int(
            sum(
                len(set(b.adduct_id[i:j])) > 1
                for i, j in zip(b.owner_offsets[:-1], b.owner_offsets[1:], strict=True)
            )
        ),
        different_pmz=int(
            sum(
                len(set(b.precursor_mz[i:j])) > 1
                for i, j in zip(b.owner_offsets[:-1], b.owner_offsets[1:], strict=True)
            )
        ),
        raw_positive=len(b.mz),
        width_quantiles=np.percentile(width, [0, 50, 95, 99, 100]).tolist(),
        scans_over_512=int((width > 512).sum()),
        above_2_peaks=int(excess.sum()),
        above_2_scans=int((excess > 0).sum()),
        both=int(((width > 512) & (excess > 0)).sum()),
        max_delta=float((b.mz - span).max()),
        max_above_2=int(excess.max()),
        corpus_affected_scans=int(affected.sum()),
        corpus_affected_owners=len(np.unique(b.mol_id[affected])),
        corpus_lost=int((width - np.minimum(512, width - excess)).sum()),
        raw_nonpositive=int((values <= 0).sum()),
        dropped_fields=sorted(set(data.columns) - search.live_writer._RAW),
        valid_bpi=int(valid.sum()),
        bpi_ratio_over10=int((high > 10 * low).sum()),
        bpi_ratio_over100=int((high > 100 * low).sum()),
        known_energy=int(np.any(b.ce > 0, axis=1).sum()),
        multiple_energy=int((np.sum(b.ce > 0, axis=1) > 1).sum()),
        route_rows=len(x.routes.owner),
        route_positions=int(x.routes.visible.sum()),
        missing_routes=int(x.routes.unknown.sum()),
    )


@nb.njit(cache=True)
def fine(m, pmz):
    return sparse._fine(m, 500, 1200, 32768), (
        32768 + sparse._fine(pmz - m, 250, 600, 16384) if pmz - m > 0.55 else -1
    )


@nb.njit(cache=True)
def visibility(scans, off, pmz, mz, ptr, idx):
    keep = np.zeros(len(mz), np.uint8)
    tokens = np.full((2, len(mz)), -1, np.int64)
    for q in range(len(scans) - 1):
        active = idx[ptr[q] : ptr[q + 1]]
        for s in range(scans[q], scans[q + 1]):
            for i in range(off[s], off[s + 1]):
                a, b = fine(mz[i], pmz[s])
                for k, z in enumerate((a, b)):
                    if z < 0:
                        continue
                    tokens[k, i] = q * 65536 + z
                    j = np.searchsorted(active, z)
                    if j < len(active) and active[j] == z:
                        keep[i] |= 1 << k
    return tokens, keep


def memberships(x, b, t):
    ptr, idx, _ = x.sparse
    tokens, present = visibility(t.scans, t.peaks, b.precursor_mz, b.mz, ptr, idx)
    q = np.repeat(np.arange(len(x)), np.diff(ptr))
    held = q * 65536 + idx
    stats = {}
    full = np.repeat(b.precursor_mz, np.diff(b.peak_off))
    for k, label in enumerate(("mz", "loss")):
        codes = tokens[k]
        names, rows = np.unique(codes[codes >= 0], return_inverse=True)
        ids = np.flatnonzero(codes >= 0)
        mass = (b.mz if k == 0 else full - b.mz)[ids]
        selected = np.isin(names, held)
        kept = np.flatnonzero((present & (1 << k)) != 0)
        require(
            np.array_equal(kept, ids[selected[rows]])
            and selected.sum() == ((idx >= sparse.BASE[k]) & (idx < sparse.BASE[k + 1])).sum(),
            "sparse token mismatch",
        )
        low = np.full(len(names), np.inf)
        high = np.zeros(len(names))
        np.minimum.at(low, rows, mass)
        np.maximum.at(high, rows, mass)
        spread = high - low > 5e-6 * high
        stats[label] = dict(
            occurrences=len(ids),
            tokens=len(names),
            retained=int(selected.sum()),
            covered=len(kept),
            merged_5ppm=int((spread & selected).sum()),
            merged_occurrences=int((spread[rows] & selected[rows]).sum()),
        )
    extra = t.flags & tail.RETAINED == 0
    stats.update(
        no_fine_or_exact=int((extra & (present == 0)).sum()),
        recurrent_without_either=int((extra & (present == 0) & (t.flags & tail.REPEAT != 0)).sum()),
    )
    return stats, present


@nb.njit(cache=True)
def _pairs(a, b, c, d, pm, other, mz, flags, present, delta, out, null):
    if not null:
        out[0] += 1
    j = c
    for i in range(a, b):
        if mz[i] > pm - 0.55:
            break
        target = mz[i] + delta
        width = 5e-6 * target
        while j < d and mz[j] < target - width:
            j += 1
        if j == d or mz[j] > other - 0.55:
            break
        if mz[j] > target + width or (j + 1 < d and mz[j + 1] <= target + width):
            continue
        tol = 5e-6 * mz[j]
        if (
            abs(target - mz[j]) > tol
            or (i > a and mz[i - 1] + delta >= mz[j] - tol)
            or (i + 1 < b and mz[i + 1] + delta <= mz[j] + tol)
        ):
            continue
        both = bool((flags[i] & flags[j]) & tail.RETAINED)
        if null:
            out[6] += 1
            out[7] += both
            continue
        miss = not ((flags[i] | flags[j]) & tail.RETAINED)
        out[1] += 1
        out[2] += both
        out[3] += miss
        out[4] += miss and ((present[i] | present[j]) & 1) == 0
        out[5] += miss and (present[i] | present[j]) == 0


@nb.njit(cache=True)
def relations(scans, off, pmz, mz, ad, ions, flags, present):
    out = np.zeros((len(scans) - 1, 3, 8), np.int64)
    for q in range(len(scans) - 1):
        for s in range(scans[q], scans[q + 1]):
            for t in range(scans[q], s):
                same = ad[s] == ad[t]
                if same:
                    if abs(pmz[s] - pmz[t]) > 1e-5 * pmz[s]:
                        continue
                else:
                    x = pmz[s] + ions[ad[s], 1]
                    y = pmz[t] + ions[ad[t], 1]
                    if ions[ad[s], 0] != ions[ad[t], 0] or abs(x - y) > max(0.004, 2e-5 * max(x, y)):
                        continue
                for k in range(0 if same else 1, 1 if same else 3):
                    for null in (False, True):
                        shift = (pmz[t] - pmz[s] if k == 2 else 0.0) + (0.0112334 if null else 0.0)
                        _pairs(
                            off[s],
                            off[s + 1],
                            off[t],
                            off[t + 1],
                            pmz[s],
                            pmz[t],
                            mz,
                            flags,
                            present,
                            shift,
                            out[q, k],
                            null,
                        )
    return out


@nb.njit(cache=True)
def perturb(scans, off, pmz, mz, flags, partner):
    """One deterministic counterfactual per owner, no peak reordering."""
    result = mz.copy()
    changed = np.full(len(scans) - 1, -1, np.int64)
    for q in range(len(changed)):
        for s in range(scans[q], scans[q + 1]):
            for i in range(off[s], off[s + 1]):
                if partner[i] < 0 or flags[i] & tail.RETAINED:
                    continue
                x = mz[i]
                y = mz[partner[i]]
                step = max(0.0002, 1.2e-5 * x)
                for sign in (1, -1):
                    z = np.rint((x + sign * step) * 10000) * 0.0001
                    if not (
                        0 < z < pmz[s] - 0.55 and abs(z - y) > 5e-6 * max(z, y) and abs(z - x) > 5e-6 * x
                    ):
                        continue
                    if (i > off[s] and z <= mz[i - 1]) or (i + 1 < off[s + 1] and z >= mz[i + 1]):
                        continue
                    if fine(z, pmz[s]) != fine(x, pmz[s]):
                        continue
                    result[i] = z
                    changed[q] = i
                    break
                if changed[q] >= 0:
                    break
            if changed[q] >= 0:
                break
    return result, changed


def witness(x, b, t):
    altered, idx = perturb(t.scans, t.peaks, b.precursor_mz, b.mz, t.flags, t.partner)
    synthetic = replace(b, mz=altered)
    ions = tail.observations.encode(synthetic).values
    ptr, indices, values = live.observations(synthetic)
    old, a, v = x.sparse
    equal = np.zeros(len(x), bool)
    for q in np.flatnonzero(idx >= 0):
        orig = slice(old[q], old[q + 1])
        new = slice(ptr[q], ptr[q + 1])
        equal[q] = (
            np.array_equal(ions[q], x.ions.values[q])
            and np.array_equal(indices[new], a[orig])
            and np.array_equal(values[new], v[orig])
        )
    return dict(
        attempted=int((idx >= 0).sum()),
        confirmed=int(equal.sum()),
        differing_ce=int((t.flags[idx[equal]] & tail.CE_REPEAT != 0).sum()),
        both_missing=int((t.flags[t.partner[idx[equal]]] & tail.RETAINED == 0).sum()),
    )


def audit(x, b, t):
    info = metadata(x, b)
    stats, present = memberships(x, b, t)
    pair = relations(
        t.scans, t.peaks, b.precursor_mz, b.mz, b.adduct_id, sparse._adducts(b._vocab), t.flags, present
    )
    require(
        np.array_equal(pair[:, 0, [0, 1, 2, 3, 6, 7]], t.pairs[:, [0, 1, 2, 9, 3, 4]]), "reciprocal mismatch"
    )
    scan, weighted, pages = layout._statistics(
        t.scans, t.peaks, t.flags, b.intensity, t.total, t.offsets, t.extra
    )
    events = {
        name: dict(count=counts.tolist(), scan_current=weight.tolist())
        for name, counts, weight in zip(layout.EVENTS, scan.sum(0), weighted, strict=True)
    }
    return dict(
        metadata=info,
        sparse=stats,
        witness=witness(x, b, t),
        events=events,
        pair=dict(zip(tail.PAIR_FIELDS, t.pairs.sum(0).tolist(), strict=True)),
        relation={
            k: dict(zip(PAIR_FIELDS, v.tolist(), strict=True))
            for k, v in zip(("same", "invariant", "loss"), pair.sum(0), strict=True)
        },
        page_counts=pages.sum(0).tolist(),
        max_pages=pages.max(0).tolist(),
        extra_by_owner=np.percentile(np.diff(t.offsets), [0, 25, 50, 75, 95, 99, 100]).tolist(),
        scans_without_prefix=int((scan[:, 0, 1] == 0).sum()),
    )


def run(scope):
    ROOT.mkdir(exist_ok=True)
    require(not INPUT.exists(), "already measured")
    proof = provenance()
    x, b = panel()
    print("Test projection", len(x), len(b), len(b.mz), usage.process(), flush=True)
    t = tail.measure(b, b.owner_offsets, x.ions.values)
    metrics = audit(x, b, t)
    require(proof == provenance(), "different input")
    with TemporaryDirectory(dir=ROOT) as d:
        out = Path(d) / "input"
        out.mkdir()
        np.savez(out / "occurrences.npz", **{f.name: getattr(t, f.name) for f in fields(t)})
        doc = dict(
            binding=proof,
            metrics=metrics,
            occurrences=sha(out / "occurrences.npz"),
            process=usage.process(),
            scope=scope.report(),
        )
        (out / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        require(not INPUT.exists() and not INPUT.is_symlink(), "changed output")
        out.rename(INPUT)
    print(sha(INPUT / "receipt.json"), metrics, doc["process"], doc["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
