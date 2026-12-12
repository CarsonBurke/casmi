"""Count blind Writer V5 measurement losses before annotations or neural scoring."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.analog_retrieval import ADDUCT_SHIFTS, pack_queries
from casmi.aligned.analog_store import adduct_carrier_table
from casmi.aligned.pack import Acquired
from casmi.aligned.synth import adduct_lines
from casmi.aligned.wdata import copy_peaks_lossless, hypothesis_rows, measured_neutral_mass, no_aug
from casmi.aligned.writer import ABSENT, WriterConfig
from casmi.spectra import SpectrumStore
from scripts.discovery.issue_blind import BUNDLE, TEST, bound, check

MANIFEST = "54727b31aa5a339bc1a372526a6482d998121e543257db9f3ddee8568bfeb51f"
RAW = Path("data/tmp/v33_masked_20261211/inputs/test.parquet")
# Checkpoint metadata only, verified in 37606. No model or donor load.
FIT = "8bed6d3381a0c9372ab2792330ca34e14d4ce29db7ae7096719aef08c4cf108b"
CONFIG = WriterConfig(
    adducts=22,
    spectra=9,
    peaks=182,
    energies=6,
    sources=2,
    lossless=True,
    context=4,
    context_v2=True,
    formula_head=True,
)


def load():
    manifest = bound(BUNDLE / "manifest.json", MANIFEST)
    check(manifest["raw"] == TEST == receipt.file_digest(RAW)["sha256"], "measurement drift")
    files = manifest["files"]
    check(files["fit/best.pt"]["sha256"] == FIT, "unbound configuration")
    for name in (
        "queries.parquet",
        "fit/best.pt",
        "raw/meta.parquet",
        "raw/adducts.txt",
        "raw/peak_off.npy",
        "raw/mz.npy",
        "raw/intensity.npy",
        "raw/ce.npy",
    ):
        path = BUNDLE / name
        check(not path.is_symlink() and receipt.file_digest(path) == files[name], f"changed {name}")
    sp = SpectrumStore(BUNDLE / "raw")
    lines = adduct_lines(sp.adducts)
    # Only the small calibration buffer is relevant to the formula read.
    with ZipFile(BUNDLE / "fit/best.pt") as fit:
        check(
            any(
                f.file_size == lines.nbytes and fit.read(f) == lines.tobytes()
                for f in fit.infolist()
                if "/data/" in f.filename
            ),
            "precursor calibration drift",
        )
    table = pl.read_parquet(BUNDLE / "queries.parquet")
    rows = [np.array(ids, np.int64) for ids in table["spectra"].to_list()]
    raw = pl.read_parquet(
        RAW,
        columns=[
            "molecule_id",
            "spectrum_id",
            "adduct",
            "ionization_mode",
            "precursor_mz",
            "collision_energy_ev",
            "collision_energy_orig",
            "instrument_type",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    )
    check(
        len(raw) == len(sp) == raw["spectrum_id"].n_unique() == 2053
        and table["molecule_id"].n_unique() == len(rows) == 845
        and np.array_equal(np.concatenate(rows), np.arange(len(sp)))
        and np.array_equal(
            np.repeat(table["molecule_id"].to_numpy(), list(map(len, rows))), raw["molecule_id"].to_numpy()
        ),
        "acquisition axis",
    )
    check(
        len(sp.adducts) == CONFIG.adducts
        and (sp.adduct_id >= 0).all()
        and np.array_equal(np.array(sp.adducts.names)[sp.adduct_id], raw["adduct"].to_numpy())
        and np.array_equal(sp.precursor_mz, raw["precursor_mz"].to_numpy())
        and np.isfinite(sp.precursor_mz).all()
        and (sp.precursor_mz > 0).all(),
        "carrier projection",
    )
    for key, values in (("ms2_mzs", sp.mz), ("ms2_normalized_intensities", sp.intensity)):
        check(
            np.array_equal(np.diff(sp.peak_off), raw[key].list.len().to_numpy())
            and np.array_equal(values, raw[key].explode(empty_as_null=False).to_numpy()),
            key,
        )
    return sp, rows, raw


@dataclass(frozen=True)
class Peaks:
    slots: np.ndarray
    mz: np.ndarray
    sw: np.ndarray

    def __len__(self):
        return len(self.slots)


def aligned(acq, ids, per_scan, total):
    """Actual V5 packer with independently varied input and output bounds."""
    k = len(ids)
    caps, floors, _ = no_aug(k, per_scan)
    slots = np.full((1, total), ABSENT, np.uint8)
    mz = np.zeros((1, total), np.float32)
    sw = np.zeros((1, total, k), np.float32)
    copy_peaks_lossless(
        0,
        ids,
        caps,
        floors,
        acq.peak_off,
        acq.p_mz,
        acq.p_w,
        acq.s_adduct,
        acq.s_ce,
        acq.s_pmz,
        np.empty((1, k), np.int16),
        np.empty((1, k, acq.s_ce.shape[1]), np.float32),
        np.empty((1, k), np.float32),
        slots,
        mz,
        np.empty_like(mz),
        sw,
    )
    keep = slots[0] != ABSENT
    return Peaks(slots[0, keep], mz[0, keep], sw[0, keep])


def supplement(native: Peaks, pool: Peaks, adduct, cutoff, total):
    """Fill only vacancies with strictly sub-quota detections. Leave all native rows in place."""
    sw = native.sw.copy()

    # Match on the representative (scan, m/z), refusing every ambiguous key.
    def keys(rows):
        return list(zip(rows.slots, rows.mz, strict=True))

    old, extra = keys(native), keys(pool)
    unique = Counter(old)
    offered = Counter(extra)
    positions = {k: i for i, k in enumerate(old) if unique[k] == offered[k] == 1}
    weak = (pool.sw > 0) & (pool.sw < cutoff)
    for j in np.flatnonzero(weak.any(1) & ~((pool.sw == 0) | weak).all(1)):
        i = positions.get(extra[j])
        if i is not None and np.all((sw[i] == 0) | (sw[i] == pool.sw[j])):
            sw[i, weak[j]] = pool.sw[j, weak[j]]
    # A new token may contain only unused detections. Exclude nearby
    # representatives conservatively, even when a doublet was resolved.
    fresh = weak.any(1) & ((pool.sw == 0) | weak).all(1)
    if len(native) < total and fresh.any():
        for carrier in np.unique(adduct):
            q = np.flatnonzero(fresh & (adduct[pool.slots] == carrier))
            ref = np.sort(native.mz[adduct[native.slots] == carrier])
            if len(ref) and len(q):
                x = pool.mz[q].astype(float)
                p = ref.searchsorted(x)
                for match in (ref[p.clip(max=len(ref) - 1)], ref[(p - 1).clip(min=0)]):
                    fresh[q] &= np.abs(x - match) > 2 * np.maximum(0.002, 10e-6 * np.maximum(x, match))
        q = np.flatnonzero(fresh)
        order = np.lexsort((-pool.sw[q].max(1), -(pool.sw[q] > 0).sum(1)))
        sw = np.vstack((sw, pool.sw[q[order[: total - len(native)]]]))
    baseline = sw[: len(native)]
    check(np.all((native.sw == 0) | (native.sw == baseline)), "displaced detection")
    return sw


def additions(result, native, sw):
    before = counts(native.sw)
    after = counts(sw)
    delta = after["observations"] - before["observations"]
    result.update(
        observations=delta,
        owners=int(delta > 0),
        on_native_rows=int(np.count_nonzero(sw[: len(native)])) - before["observations"],
        ions=after["ions"] - before["ions"],
        repeated=after["repeated"] - before["repeated"],
        intensity=after["intensity"] - before["intensity"],
    )


def counts(sw):
    seen = sw > 0
    detected = seen.sum(axis=1)
    return Counter(
        observations=int(detected.sum()),
        ions=int((detected > 0).sum()),
        repeated=int((detected >= 2).sum()),
        intensity=float(np.square(sw, dtype=np.float64).sum()),
        scans_with_peaks=int(seen.any(axis=0).sum()),
    )


def peak_audit(sp, rows, cfg, src, ev):
    """Re-align after each quota. The final token selection alone leaves clusters fixed."""
    sizes = np.diff(sp.peak_off)
    ceiling = int(sizes.max())
    full = Acquired.of(sp, np.arange(len(sizes)), src.vocab, peaks=ceiling) if ceiling > cfg.peaks else src
    cap = int(no_aug(1)[0][0])
    check(cap <= cfg.peaks, "unexpected per-scan quota")
    stages = {k: Counter() for k in ("raw", "prefix", "acquired", "quota", "native", "relaxed")}
    effect = Counter()
    extra = {"acquired": Counter(), "raw": Counter()}
    cutoff = np.zeros(len(sizes), np.float32)
    for j in np.flatnonzero(sizes > cap):
        x = src.p_w[src.peak_off[j] : src.peak_off[j + 1]]
        cutoff[j] = np.partition(x, -cap)[-cap]
    for i, all_ids in enumerate(rows):
        ids = all_ids[: cfg.spectra]
        n = int(sizes[all_ids].sum())
        raw = aligned(full, all_ids, ceiling, n)
        prefix = raw if len(ids) == len(all_ids) else aligned(full, ids, ceiling, n)
        acquired = prefix if sizes[ids].max() <= cfg.peaks else aligned(src, ids, cfg.peaks, n)
        quota = acquired if sizes[ids].max() <= cap else aligned(src, ids, cap, n)
        kept = ev["p_slot"][i] != ABSENT
        native = Peaks(ev["p_slot"][i, kept], ev["p_mz"][i, kept], ev["p_sw"][i, kept, : len(ids)])
        if len(quota) <= cfg.peaks:
            check(np.array_equal(quota.sw, native.sw), "uncapped rows differ from actual input")
        relaxed = (
            native
            if quota is acquired
            else acquired
            if len(acquired) <= cfg.peaks
            else aligned(src, ids, cfg.peaks, cfg.peaks)
        )
        if quota is not acquired:
            for label, pool in (("acquired", acquired), ("raw", prefix)):
                sw = supplement(native, pool, src.s_adduct[ids], cutoff[ids], cfg.peaks)
                additions(extra[label], native, sw)
        old, new = counts(native.sw), counts(relaxed.sw)
        for name, peaks in zip(stages, (raw, prefix, acquired, quota, native, relaxed), strict=True):
            stages[name].update(counts(peaks.sw))
        effect.update(
            scans_over_acquisition=int((sizes[ids] > cfg.peaks).sum()),
            scans_over_quota=int((sizes[ids] > cap).sum()),
            owners_over_quota=int(quota is not acquired),
            quota_with_free_memory=int(quota is not acquired and len(native) < cfg.peaks),
            overflow=int(len(quota) > cfg.peaks),
            missing_observations=int((raw.sw > 0).sum() > old["observations"]),
            fewer_repeated=int(((raw.sw > 0).sum(1) >= 2).sum() > old["repeated"]),
        )
        for key in ("observations", "ions", "repeated"):
            delta = new[key] - old[key]
            if delta:
                effect[f"{key}_{'gained' if delta > 0 else 'lost'}"] += 1
                effect[f"{key}_gross_{'gain' if delta > 0 else 'loss'}"] += abs(delta)
    check(stages["raw"]["observations"] == np.count_nonzero(sp.intensity > 0), "raw count mismatch")
    return dict(per_scan=cap, stages=stages, owners=effect, additive=extra)


def acquisition_audit(sp, raw, ids, ev):
    active = ev["s_adduct"] >= 0
    matched = np.concatenate(ids)
    check(
        np.array_equal(sp.adduct_id[matched], ev["s_adduct"][active])
        and np.array_equal(sp.precursor_mz[matched].astype(np.float32), ev["s_pmz"][active])
        and np.array_equal(sp.ce[matched], ev["s_ce"][active], equal_nan=True),
        "packed scan drift",
    )
    ce = np.full(sp.ce.shape, np.nan)
    for i, energies in enumerate(raw["collision_energy_ev"].to_list()):
        vals = [e for e in energies or [] if e is not None]
        ce[i, : len(vals)] = vals
    check(np.array_equal(ce.astype(np.float32), sp.ce, equal_nan=True), "energy projection")
    present = np.isfinite(ce)
    original = np.array([bool(str(e or "").strip()) for e in raw["collision_energy_orig"]])
    polarity = np.where(sp.adducts.charge[sp.adduct_id] > 0, "positive", "negative")
    mode = raw["ionization_mode"].str.to_lowercase().to_numpy()
    known = np.isin(mode, ("positive", "negative"))
    return dict(
        scans=int(len(sp.adduct_id)),
        admitted=int(len(matched)),
        adducts=Counter(raw["adduct"]),
        instruments=Counter(raw["instrument_type"]),
        mode=Counter(mode),
        inferred_polarity=Counter(polarity),
        unknown_polarity=int((~known).sum()),
        polarity_conflicts=int((known & (mode != polarity)).sum()),
        mixed_polarity=sum(len(set(polarity[q])) > 1 for q in ids),
        ce_missing=int((~present.any(1)).sum()),
        ce_original_only=int((~present.any(1) & original).sum()),
        ce_multiple=int((present.sum(1) > 1).sum()),
        ce_negative=int((ce < 0).sum()),
        ce_negative_scans=int((ce < 0).any(1).sum()),
        ce_values=int(present.sum()),
        ce_packed=int(np.isfinite(ev["s_ce"]).sum()),
        ce_rounded=int((present & (ce != sp.ce)).sum()),
    )


def analog_input(src, ids, carrier):
    scans = []
    for q in ids:
        rows = []
        for i in q:
            a, b = src.peak_off[i : i + 2]
            rows.append((carrier[i], src.p_mz[a:b], src.p_w[a:b], src.s_pmz[i]))
        scans.append(rows)
    s1, _, _, s2, *_, neutral = pack_queries(scans, max_s1=32)
    return neutral, dict(
        search_peaks=int(s1[-1]),
        match_peaks=int(s2[-1]),
        empty_search=int((np.diff(s1[:: len(ADDUCT_SHIFTS)]) == 0).sum()),
        empty_match=int((np.diff(s2[:: len(ADDUCT_SHIFTS)]) == 0).sum()),
    )


def precision(values):
    delta = np.abs(values - values.astype(np.float32))
    return dict(
        rounded=int((delta > 0).sum()),
        total=int(len(delta)),
        max_da=float(delta.max()),
        max_ppm=float(np.max(1e6 * delta / values)),
    )


def mass_audit(sp, src, ids, ev):
    lines = adduct_lines(sp.adducts)
    centers = measured_neutral_mass(ev["s_adduct"], ev["s_pmz"], lines)
    per_scan = measured_neutral_mass(sp.adduct_id[:, None], sp.precursor_mz[:, None], lines)
    carrier = adduct_carrier_table(sp.adducts.names)[sp.adduct_id]
    approx = sp.precursor_mz - ADDUCT_SHIFTS[carrier]
    analog_mass, analog = analog_input(src, ids, carrier)
    analog["carrier_error_gt_1da"] = Counter(
        np.array(sp.adducts.names)[sp.adduct_id[np.abs(approx - per_scan) > 1.0]]
    )
    stats = Counter()
    for q, center, a in zip(ids, centers, analog_mass, strict=True):
        neutral = per_scan[q]
        inside = np.abs(neutral - center) <= max(0.005, center * 15e-6)
        adducts = len(set(sp.adduct_id[q]))
        stats.update(
            multiple_scans=int(len(q) > 1),
            distinct_mz=int(len(set(sp.precursor_mz[q])) > 1),
            multiple_adducts=int(adducts > 1),
            neutral_span_gt_5mda=int(np.ptp(neutral) > 0.005),
            neutral_span_gt_50mda=int(np.ptp(neutral) > 0.05),
            window_excludes_any=int(not inside.all()),
            window_excludes_all=int(not inside.any()),
            carrier_collision=int(len(set(carrier[q])) < adducts),
            analog_vs_median_gt_1da=int(abs(a - np.median(neutral)) > 1),
        )
    before = np.array([per_scan[q].mean() for q in ids])
    return dict(
        owners=stats,
        analog=analog,
        precursor=precision(sp.precursor_mz),
        raw_mz=precision(sp.mz),
        mean_max_error_da=float(np.abs(centers - before).max()),
    )


def run(sp, rows, raw, cfg):
    ids = [q[: cfg.spectra] for q in rows]
    src = Acquired.of(sp, np.arange(len(sp.adduct_id)), SimpleNamespace(pad=cfg.pad), peaks=cfg.peaks)
    ev = hypothesis_rows(src, cfg, ids, None)
    return dict(
        acquisition=acquisition_audit(sp, raw, ids, ev),
        mass=mass_audit(sp, src, ids, ev),
        peaks=peak_audit(sp, rows, cfg, src, ev),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run(*load(), CONFIG)
    print(json.dumps(result, indent=2, allow_nan=False))
    print(usage.process(), scope.report())
