"""Audit measured precursor rescue on the signed development roster, without ranking.

Run under cpujob as python -m scripts.discovery.precursor_rescue. Issue one
extra window from measurements alone before opening the historical ledger.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import Adduct, formula_mass, formula_vector, parse_adduct, parse_formula
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.physics.sirius_formula_dp import DEFAULT_COMMON_LOSS_BONUSES
from casmi.retrieval.precursor_hypotheses import ISO_C13_SHIFT, ISO_HAL_SHIFT
from casmi.usage import Scope, process
from casmi.v32.input import CleanQueryBag, CleanScan, load_test_bags
from scripts.discovery.upstream_loss_physics import Target, hypotheses, matches
from scripts.v33.masked_policy import opaque
from scripts.v33.masked_replay import INPUTS, PINS

OWNERS = Path("data/tmp/discovery_upstream_loss_20261211/owners.parquet")
OWNER_SHA = "693e4da18e465bce7664304c23163bea8af5ccdbecc26f91ec33b1f9aba20447"
ADDUCTS = Path("data/corpus/spectra_store/adducts.txt")
ADDUCT_SHA = "154a3879e57401fd0c7229edbfcfa232cbde5903c299003a767072d74b0eadb6"
OUT = Path("data/tmp/discovery_precursor_rescue_20261211")
LOSSES = {"intact": 0.0, **{k: formula_mass(parse_formula(k)) for k in DEFAULT_COMMON_LOSS_BONUSES}}


@dataclass(frozen=True)
class Proposal:
    scan: int
    anchors: tuple[str, ...]
    signal: float
    change: float
    center: float
    mirror: float


def propose(bag: CleanQueryBag) -> Proposal | None:
    """One scan, one declared carrier, one vote per independent source loss."""
    offers = []
    for i, scan in enumerate(bag.scans):
        pmz = scan.precursor_mz
        carrier = parse_adduct(scan.adduct)
        if not pmz or not carrier or abs(carrier.charge) != 1 or carrier.n_mol != 1:
            continue
        possible = []
        for loss, shift in LOSSES.items():
            lo, hi = np.searchsorted(
                scan.raw_mzs, (pmz - shift - 0.5, np.nextafter(pmz - shift + 0.5, np.inf))
            )
            for j in range(lo, hi):
                if scan.raw_ints[j] >= 0.02:
                    possible.append((float(scan.raw_mzs[j] + shift - pmz), loss, float(scan.raw_ints[j])))
        # Require the entire set to agree to the stated tolerance, not a
        # chain of single-linkage hits extending beyond that tolerance.
        possible.sort()
        for start, (x, _, _) in enumerate(possible):
            votes = {}
            for delta, label, strength in possible[start:]:
                if delta - x > max(0.004, pmz * 10e-6):
                    break
                if label not in votes or strength > votes[label][0]:
                    votes[label] = (strength, delta)
            if len(votes) == 1 and "intact" not in votes:
                continue
            shift = float(np.median([v[1] for v in votes.values()]))
            offers.append(
                Proposal(
                    i,
                    tuple(sorted(votes)),
                    sum(v[0] for v in votes.values()),
                    shift,
                    carrier.neutral_mass(pmz + shift),
                    carrier.neutral_mass(pmz - shift),
                )
            )
    return max(offers, key=lambda p: (len(p.anchors), p.signal, -abs(p.change)), default=None)


@dataclass(frozen=True)
class Catalogue:
    mass: np.ndarray
    offsets: np.ndarray
    removed: np.ndarray

    @classmethod
    def load(cls):
        mask = json.loads(
            checked(INPUTS / "catalogue.json", PINS["catalogue_exclusions_sha256"]).read_bytes()
        )
        require(mask["sha256"]["test_pq"] == PINS["test_sha256"], "mismatched input and mask")
        arrays = []
        for name in ("group_mass.npy", "group_off.npy"):
            path = checked(Path("data/e2s/isomers") / name, mask["sha256"]["isomers/" + name])
            arrays.append(np.load(path, mmap_mode="r"))
        removed = np.asarray(mask["isomer_rows"], np.int64)
        require((np.diff(removed) > 0).all(), "invalid exclusions")
        return cls(*arrays, removed)

    def count(self, centers) -> int:
        """Union of 20 ppm / 4 mDa windows in the masked physical row space."""
        total = previous = 0
        for center in sorted(centers):
            dm = max(center * 20e-6, 0.004)
            a, b = np.searchsorted(self.mass, [center - dm, np.nextafter(center + dm, np.inf)])
            lo, hi = max(previous, int(self.offsets[a])), int(self.offsets[b])
            if hi > lo:
                x, y = np.searchsorted(self.removed, [lo, hi])
                total += hi - lo - int(y - x)
                previous = hi
        return total


def interpretations(atoms: dict, carrier: Adduct):
    """Only the external judge uses the target element inventory."""
    ions = atoms.copy()
    for k, delta in carrier.delta:
        ions[k] = ions.get(k, 0) + delta
        if ions[k] < 0:
            return
    yield "M", 0.0
    carbon = ions.get("C", 0)
    if carbon:
        yield "C13", ISO_C13_SHIFT
    if carbon >= 2:
        yield "C13x2", 2 * ISO_C13_SHIFT
    if ions.get("Br", 0) or ions.get("Cl", 0):
        yield "halogen", ISO_HAL_SHIFT
        if carbon:
            yield "halogen+C13", ISO_HAL_SHIFT + ISO_C13_SHIFT


def near_centroids(scan: CleanScan):
    """The oracle can use even weak ions in the recorded isolation region."""
    near = np.abs(scan.raw_mzs - scan.precursor_mz) <= 0.5
    return scan.raw_mzs[near].tolist()


def oracle(bag, atoms, carriers, proposal):
    """Evaluate alternative assignments of measured ions, never feed these back to propose."""
    target = formula_mass(atoms)
    options = []
    for i, scan in enumerate(bag.scans):
        pmz = scan.precursor_mz
        measurements = [("recorded", pmz), *(("peak", q) for q in near_centroids(scan))]
        if proposal and proposal.scan == i:
            measurements.append(("sensor", pmz + proposal.change))
        for carrier in carriers:
            if carrier.name[-1] != scan.adduct[-1]:
                continue
            for iso, isotope in interpretations(atoms, carrier):
                for source, mz in measurements:
                    center = carrier.neutral_mass(mz - isotope)
                    options.append(
                        (abs(center - target), i, carrier.name, iso, source, mz, matches(target, center))
                    )
    require(options, "no usable ion hypotheses")
    recorded = [r for r in options if r[4] == "recorded"]
    peak = [r for r in options if r[4] == "peak" and r[2] == bag.scans[r[1]].adduct and r[3] == "M"]
    best = min(options)
    return dict(
        peak_formula=any(r[-1] for r in peak),
        carrier_formula=any(r[-1] and r[3] == "M" for r in recorded),
        isotope_formula=any(r[-1] and r[2] == bag.scans[r[1]].adduct for r in recorded),
        recorded_oracle=any(r[-1] for r in recorded),
        joint_oracle=any(r[-1] for r in options),
        best_recorded_da=min(recorded)[0],
        best_oracle_da=best[0],
        best_ion=best[2],
        best_isotope=best[3],
        best_source=best[4],
        best_scan=best[1],
    )


def rounding_compatible(scan: CleanScan, mass: float) -> bool:
    """Compatibility with display precision is a bound, never a proposed correction."""
    mz = scan.precursor_mz
    expected = parse_adduct(scan.adduct).ion_mz(mass)
    return any(mz == round(mz, d) and abs(expected - mz) <= 0.5 * 10**-d for d in range(4))


def judge(row, bag, proposal, index, carriers):
    atoms = parse_formula(row["formula"])
    target = formula_mass(atoms)
    formula = Target([(target, formula_vector(atoms))], [])
    hyps = hypotheses(bag)
    centers = [h.neutral_mass for h in hyps if not h.is_alt]
    n = index.count(centers)
    require(n == row["rows20"], "masked row budget drift")
    require(len(bag.scans) == row["n_clean"], "different scan roster")
    for alt, name in ((False, "declared_formula"), (True, "alt_formula")):
        require(row[name] == any(formula.eligible(h) for h in hyps if h.is_alt == alt), "window drift")
    scan_masses = [parse_adduct(s.adduct).neutral_mass(s.precursor_mz) for s in bag.scans]
    require(any(matches(target, m) for m in scan_masses) == row["all_scan_formula"], "carrier drift")
    d = dict(
        **row,
        sensor=proposal is not None,
        anchors=",".join(proposal.anchors) if proposal else "",
        sensor_change_da=proposal.change if proposal else None,
        sensor_formula=bool(proposal and matches(target, proposal.center)),
        mirror_formula=bool(proposal and matches(target, proposal.mirror)),
        sensor_extra=index.count([*centers, proposal.center]) - n if proposal else 0,
        mirror_extra=index.count([*centers, proposal.mirror]) - n if proposal else 0,
        declared_residual_da=min(abs(m - target) for m in scan_masses),
        nominal=any(rounding_compatible(s, target) for s in bag.scans),
        scans=[f"{s.adduct} {s.precursor_mz:.8f}" for s in bag.scans],
    )
    if abs(row["raw_ppm"]) > 10:
        d.update(oracle(bag, atoms, carriers, proposal))
    return d


def classify(row):
    """Disjoint evidence labels. No rank, species or annotation is inferred from the residual alone."""
    if row["final_primary"]:
        if not row["declared_formula"]:
            return "canonical key already present"
        if not matches(row["mass"], row["raw_mass"]):
            return "scan cluster already present"
        return "standard window already present"
    if row["final_hit"]:
        return "retained by existing alternate"
    if row["sensor_formula"]:
        return "blind MS2 window"
    if row["recorded_oracle"]:
        return "alternate ion compatible"
    if row["joint_oracle"]:
        return "measured peak oracle only"
    if row["nominal"]:
        return "rounding compatible only"
    if row["declared_residual_da"] <= 0.5:
        return "sub-Da error without measured rescue"
    return "inconsistent with ion menu"


def summarize(rows):
    counts = {
        name: sum(r[name] for r in rows)
        for name in (
            "declared_formula",
            "declared_key",
            "final_primary",
            "final_hit",
            "sensor",
            "rows20",
            "sensor_extra",
            "mirror_extra",
            "rows50",
            "rows100",
            "rows_alt",
        )
    }
    counts["n"] = len(rows)
    for kind in ("sensor", "mirror"):
        counts[kind + "_new_formula"] = sum(r[kind + "_formula"] and not r["declared_formula"] for r in rows)
        counts[kind + "_new_rows_owners"] = sum(r[kind + "_extra"] > 0 for r in rows)
        counts[kind + "_lost_if_replace"] = sum(
            r["declared_formula"] and r["sensor"] and not r[kind + "_formula"] for r in rows
        )
    return counts


def issue():
    bags = load_test_bags(checked(INPUTS / "test.parquet", PINS["test_sha256"]))
    issued = {b.molecule_id: propose(b) for b in bags}
    require(len(issued) == len(bags) == 845, "incomplete or repeated measurements")
    frozen = {k: asdict(p) if p else None for k, p in issued.items()}
    digest = hashlib.sha256(json.dumps(frozen, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return bags, issued, digest


def audit():
    bags, issued, digest = issue()
    # Only after all choices are frozen can evidence meet the external judge.
    cols = [
        "uid",
        "cell",
        "pool",
        "mass",
        "formula",
        "raw_mass",
        "raw_ppm",
        "instrument",
        "n_clean",
        "charged",
        "final_primary",
        "final_hit",
        "declared_key",
        "declared_formula",
        "alt_key",
        "alt_key_types",
        "alt_formula",
        "primary_only_formula",
        "all_scan_formula",
        "broad50_key",
        "broad100_key",
        "db_inventory",
        "db_formula_inventory",
        "rows20",
        "rows50",
        "rows100",
        "rows_alt",
    ]
    owners = pl.read_parquet(checked(OWNERS, OWNER_SHA), columns=cols).filter(pl.col("cell") != "extra")
    labels = {opaque(r["uid"]): r for r in owners.iter_rows(named=True)}
    require(
        len(labels) == len(owners) == 845 and labels.keys() == issued.keys(), "unmatched development owners"
    )
    index = Catalogue.load()
    carriers = [parse_adduct(x) for x in checked(ADDUCTS, ADDUCT_SHA).read_text().splitlines()]
    require(all(c and abs(c.charge) == c.n_mol == 1 for c in carriers), "unexpected ion vocabulary")
    rows = [judge(labels[b.molecule_id], b, issued[b.molecule_id], index, carriers) for b in bags]
    high = [r for r in rows if abs(r["raw_ppm"]) > 10]
    require(len(high) == 33 and all(r["pool"] == "pub" for r in high), "changed high-error cell")
    for r in high:
        r["evidence"] = classify(r)
    lost = [r for r in high if not r["final_hit"]]
    result = dict(
        inputs={"raw": PINS["test_sha256"], "owners": OWNER_SHA, "proposal_sha256": digest},
        all=summarize(rows),
        within10=summarize([r for r in rows if abs(r["raw_ppm"]) <= 10]),
        high=summarize(high),
        unsupported=summarize(lost),
        recovery={
            k: [r["uid"] for r in lost if r[k]]
            for k in (
                "alt_key",
                "all_scan_formula",
                "broad50_key",
                "broad100_key",
                "nominal",
                "sensor_formula",
                "mirror_formula",
                "peak_formula",
                "carrier_formula",
                "isotope_formula",
                "recorded_oracle",
                "joint_oracle",
            )
        },
    )
    return result, sorted(high, key=lambda r: r["raw_ppm"])


if __name__ == "__main__":
    with Scope() as scope:
        result, high = audit()
        OUT.mkdir(exist_ok=False)
        (OUT / "controls.json").write_text(json.dumps(high, indent=2, allow_nan=False))
        (OUT / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))
    print(process(), scope.report())
