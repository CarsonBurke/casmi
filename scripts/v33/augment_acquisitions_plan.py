"""Select complementary measured acquisitions without labels or retrieval outcomes."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import formula_mass, parse_formula
from casmi.eval.replay import require
from casmi.retrieval.reflib_v2 import Reflib, Scan, is_query_copy_mask, prepare
from casmi.usage import process
from casmi.v32.input import sanitize_scan
from scripts.v33 import augment_acquisitions as acq
from scripts.v33 import training_slates as train

GUARD = "61a05afa6246aae0b265a18095d6ccc13542f6f74a5ffba76ddc4433ea446582"
CENSUS = "f32777d0266275abe79f9ddf33e4da441f9daf9973d37768b0ef0ceb2a4a2b56"


def excluded(panel):
    ledger = acq.ROOT / "quarantine.json"
    train._check_hash(ledger, GUARD)
    table = json.loads(ledger.read_bytes())
    ids = set(table["excluded"])
    require(
        table["plan_sha256"] == acq.PLAN
        and table["allow_promotion"] is False
        and set(map(str, panel["owner_id"])) > ids
        and len(panel) - len(ids) == table["n_eligible"]
        and table["n_owners"] == len(panel),
        "invalid acquisition quarantine",
    )
    return ids


@dataclass(frozen=True, slots=True)
class Record:
    sid: int
    pmz: float
    domain: str
    lib: str
    adduct: str
    ce: tuple

    @property
    def neg(self):
        return self.adduct.endswith("-")


def _catalogue(panel):
    census = acq.ROOT / "census.json"
    train._check_hash(census, CENSUS)
    ref = json.loads(census.read_bytes())
    for path, digest in ref["hashes"].items():
        train._check_hash(Path(path), digest)
    base, board, stats = acq._eligible(panel)
    require(
        stats == ref["availability"]
        and stats["control_orig_rows_in_epoch"]["scans"]
        == stats["n_control_orig_rows"]
        == stats["n_baseline_sanitized"],
        "control observation not bound to the clean epoch",
    )
    ce = np.load(acq.STORE / "ce.npy", mmap_mode="r")
    masses = {
        i: formula_mass(parse_formula(f)) for i, f in panel.select("owner_id", "truth_formula").iter_rows()
    }
    recs = {}
    by_owner = defaultdict(list)
    allowed = set(board["scan_id"])
    for i, sid, mz, d, lib, ad in base.select(
        "mol_id", "scan_id", "precursor_mz", "domain", "lib", "adduct"
    ).iter_rows():
        recs[sid] = Record(sid, mz, d, lib, ad, tuple(abs(float(c)) for c in ce[sid] if np.isfinite(c)))
        if sid in allowed and abs(mz / acq.parse_adduct(ad).ion_mz(masses[i]) - 1) <= 20e-6:
            by_owner[i].append(sid)
    ext = (
        pl.scan_parquet(acq.EXTERNAL)
        .filter(pl.col("high_res"))
        .with_row_index("external_id")
        .filter(pl.col("metric_key").is_in(panel["truth_key"].implode()))
        .join(
            panel.lazy().select("truth_key", "owner_id", "truth_formula", "train_ik14s"),
            left_on="metric_key",
            right_on="truth_key",
            validate="m:1",
        )
        .collect()
    )
    extra = {}
    for r in ext.iter_rows(named=True):
        ad = r["adduct"]
        if ad not in acq.BOARD_ADDUCTS or r["truth_formula"] != r["formula"]:
            continue
        if not {r["ik14"], r["key"]} <= {r["metric_key"], *r["train_ik14s"]}:
            continue
        if abs(r["precursor_mz"] / acq.parse_adduct(ad).ion_mz(masses[r["owner_id"]]) - 1) > 20e-6:
            continue
        sid = -1 - r["external_id"]
        recs[sid] = Record(
            sid,
            r["precursor_mz"],
            r["domain"],
            r["source"],
            ad,
            tuple(abs(c) for c in r["ce"] or [] if c is not None and np.isfinite(c)),
        )
        extra[sid] = (r["mz"], r["intensity"])
        by_owner[r["owner_id"]].append(sid)
    return recs, by_owner, extra


class Peaks:
    """Stream spectra for a single owner, retaining only numeric row ordinals after selection."""

    def __init__(self, extra):
        self.extra = extra
        self.off, self.mz, self.it = (
            np.load(acq.STORE / f"{k}.npy", mmap_mode="r") for k in ("peak_off", "mz", "intensity")
        )
        require(self.off[-1] == len(self.mz) == len(self.it), "unaligned spectrum store")

    def read(self, r):
        if r.sid < 0:
            x, y = self.extra[r.sid]
        else:
            a, b = self.off[r.sid : r.sid + 2]
            x, y = self.mz[a:b].tolist(), self.it[a:b].tolist()
        return sanitize_scan(
            dict(
                precursor_mz=r.pmz,
                ms2_mzs=x,
                ms2_normalized_intensities=y,
                adduct=r.adduct,
                instrument_type=r.domain,
                collision_energy_ev=r.ce,
            )
        )


def _scan(s):
    return Scan(s.raw_mzs, s.raw_ints, s.precursor_mz, s.adduct.endswith("-"))


class _WithinOwner(Reflib):
    """The production entropy copy predicate over only this owner's candidate records."""

    def __init__(self, scans):
        self.is_neg = np.array([s.is_neg for s in scans])
        self.precursor_mz = np.array([s.precursor_mz for s in scans])
        self.peak_off = np.cumsum([0, *[len(s.mz) for s in scans]], dtype=np.int64)
        self.peak_mz = np.concatenate([s.mz for s in scans])
        self.peak_in = np.concatenate([s.intensity for s in scans])


def _repeats(rows):
    """Count exact known condition repeats and stepped recordings fully covered by singles."""
    singles = defaultdict(set)
    settings = Counter()
    for r in rows:
        if len(r.ce) == 1:
            singles[r.adduct, r.domain].update(r.ce)
        if r.ce:
            settings[r.adduct, r.domain, tuple(sorted(r.ce))] += 1
    return (
        sum(c - 1 for c in settings.values()),
        sum(len(r.ce) > 1 and set(r.ce) <= singles[r.adduct, r.domain] for r in rows),
    )


def _multi(rows):
    return max(r.pmz for r in rows) - min(r.pmz for r in rows) > 0.05


def _alternatives(base, candidates, read, counts):
    """Two admissible branches, with and without a new precursor in the packed inputs."""
    current = _multi(base[:4])
    same_domains = {r.domain for r in base}
    live = all((a := acq.parse_adduct(r.adduct)) and abs(a.charge) == 1 and a.n_mol == 1 for r in base)
    cand = [
        r
        for r in candidates
        if r.domain in same_domains
        and live
        and all(r.adduct != old.adduct or abs(r.pmz - old.pmz) <= 0.05 for old in base)
    ]
    counts["same_instrument_records"] += len(cand)
    if len(base) >= 4 and (current or _multi(base)):
        cand = []
    if not current and _multi(base):
        # These are already observed and globally hidden, only the packing order changes.
        j = next(i for i in range(4, len(base)) if _multi([*base[:3], base[i]]))
        return base, [*base[:3], base[j], *base[3:j], *base[j + 1 :]]
    if len(base) >= 4:
        cand = [r for r in cand if _multi([*base[:3], r])]
    if not cand:
        return base, None
    scans = [_scan(read(r)) for r in cand]
    lib = _WithinOwner(scans)
    ok = ~is_query_copy_mask(lib, prepare([_scan(read(r)) for r in base]), np.arange(len(cand)))
    counts["copies_of_existing"] += int((~ok).sum())
    checks = _repeats(base)
    labs = {(r.domain, r.lib) for r in base}
    usable = []
    for i, r in enumerate(cand):
        if not ok[i] or not scans[i].mz.size:
            continue
        repeated, step = _repeats([*base, r])
        counts["known_condition_repeat"] += int(repeated > checks[0])
        counts["stepped_redundancy"] += int(step > checks[1])
        if repeated > checks[0] or step > checks[1]:
            continue
        usable.append(i)
    usable.sort(
        key=lambda i: (
            (cand[i].domain, cand[i].lib) not in labs,
            not cand[i].ce,
            len(cand[i].ce) > 1,
            cand[i].sid,
        )
    )

    def fill(alternate):
        chosen = base.copy()
        remaining = usable.copy()
        if alternate:
            i = next((j for j in remaining if _multi([*base[:3], cand[j]])), None)
            if i is None:
                return None
            chosen.insert(min(3, len(base)), cand[i])
            remaining.remove(i)
        else:
            remaining = [i for i in remaining if cand[i].adduct in {r.adduct for r in base}]
        while len(chosen) < 4 and remaining:
            if len(chosen) > len(base):
                mask = is_query_copy_mask(lib, prepare([scans[i]]), np.array(remaining))
                remaining = [j for j, bad in zip(remaining, mask, strict=True) if not bad]
            i = next(
                (
                    j
                    for j in remaining
                    if cand[j].adduct in {r.adduct for r in chosen} and _repeats([*chosen, cand[j]]) == checks
                ),
                None,
            )
            if i is None:
                break
            chosen.append(cand[i])
            remaining.remove(i)
        return chosen

    return fill(False), None if current else fill(True)


def allocate(choices, records):
    """Approach target margins using one bag per owner, monotone in baseline scan count."""
    n = len(choices)
    target = round(0.27 * n)
    options = [k for k, (_, _, alt) in choices.items() if alt]

    def priority(uid):
        orig, same, alt = choices[uid]
        labs = {(records[t].lib, records[t].domain) for t in orig}
        same_lab = all((records[t].lib, records[t].domain) in labs for t in alt)
        return (len(same) > 1, not same_lab, len(orig) >= 4, uid)

    active = sum(_multi([records[t] for t in ids[:4]]) for ids, _, _ in choices.values())
    selected = set(sorted(options, key=priority)[: max(0, target - active)])
    chosen = {k: alt if k in selected else same for k, (_, same, alt) in choices.items()}
    for threshold, share in [(4, 0.3725), (3, 0.62)]:
        above = sum(len(x) >= threshold for x in chosen.values())
        removable = sorted(
            k
            for k, x in chosen.items()
            if len(x) >= threshold
            and len(choices[k][0]) < threshold
            and (k not in selected or len(choices[k][0]) + 1 < threshold)
        )
        for k in removable[: max(0, above - round(n * share))]:
            chosen[k] = chosen[k][: threshold - 1]
    return chosen, dict(
        pmz_target=target,
        pmz_baseline=active,
        pmz_available=active + len(options),
        multi_scan_available=sum(bool(len(same) > 1 or alt) for _, same, alt in choices.values()),
    )


def _summarize(ids, records):
    counts = Counter()
    for group in ids:
        live = [records[s] for s in group[:4]]
        counts["n_owners"] += 1
        counts["n_scans"] += len(live)
        counts[f"n_{len(live)}_scan"] += 1
        counts["n_multi_scan"] += len(live) > 1
        counts["n_multi_pmz"] += _multi(live)
        counts["n_mixed_polarity"] += len({r.neg for r in live}) > 1
        counts["n_domain_mix"] += len({r.domain for r in live}) > 1
        counts["n_step"] += sum(len(r.ce) > 1 for r in live)
        rep, step = _repeats(live)
        counts["n_known_condition_repeats"] += rep
        counts["n_redundant_step"] += step
    return dict(counts)


def design():
    from numba import set_num_threads

    set_num_threads(1)
    _, panel, _ = acq._original()
    quarantine = excluded(panel)
    records, pool, ext = _catalogue(panel)
    peaks = Peaks(ext)
    counts = Counter()
    choices = {}
    order = {}
    for uid, owner, orig in panel.select("id", "owner_id", "scan_ids").iter_rows():
        order[uid] = orig
        if str(owner) in quarantine:
            continue
        base = [records[s] for s in orig]
        cand = [records[s] for s in pool[owner] if s not in orig]
        same, alt = _alternatives(base, cand, peaks.read, counts)
        choices[uid] = (orig, [s.sid for s in same], [s.sid for s in alt] if alt else None)
    del peaks
    selected, frontier = allocate(choices, records)
    baseline = [order[k] for k in choices]
    report = dict(
        eligible_before=_summarize(baseline, records),
        eligible_after=_summarize(selected.values(), records),
        n_external_candidates=len(ext),
        checks=dict(counts),
        **frontier,
    )
    added = set()
    for uid, chosen in selected.items():
        require(
            set(order[uid]) <= set(chosen) and len(chosen) == len(set(chosen)), "lost or repeated acquisition"
        )
        added.update(set(chosen) - set(order[uid]))
    report.update(
        n_added=len(added),
        n_external_added=sum(i < 0 for i in added),
        n_changed=sum(order[k] != v for k, v in selected.items()),
    )
    population = [selected.get(k, v) for k, v in order.items()]
    design = pl.DataFrame(
        {"id": list(order), "scan_ids": population}, schema={"id": pl.String, "scan_ids": pl.List(pl.Int64)}
    )
    require(design["scan_ids"].explode(empty_as_null=False).is_unique().all(), "scan used by multiple owners")
    path = acq.ROOT / "allocation.parquet"
    require(not path.exists(), "existing design")
    design.write_parquet(path)
    report.update(
        all_after=_summarize(population, records),
        plan_sha256=acq.PLAN,
        guard_sha256=GUARD,
        census_sha256=CENSUS,
        allow_promotion=False,
        allocation_sha256=train._sha(path),
    )
    train._write(acq.ROOT / "allocation_v2.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(dict(design(), usage=process()), indent=2, allow_nan=False))
