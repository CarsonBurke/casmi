"""Measure formula and graph mass support on the four signed development rosters."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import ELEMENT_MASSES, adduct_carrier, formula_vector, parse_adduct
from casmi.compile_cache import grant
from casmi.data.splits import CLASS_MIX
from casmi.forward.data import I_H, MATCH_ABS, MATCH_PPM
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore
from scripts.multistep_tic.formula import subformula_support
from scripts.multistep_tic.isotope_box import isotope_box_support
from scripts.multistep_tic.support import Ion, counts, ion_masses
from scripts.multistep_tic.topology import native_two_cut

W1_DISJOINT = "c33ec6a1ae824c054a0ccee927d26b609953c8798b51fc7664fa06668e9cced5"
BAGS = ("qid", "truth_key", "truth_formula", "truth_smiles", "spectra", "family", "mass", "cls")
N_BAGS = {"w1-disjoint": 1713, "np500": 500, "h1": 154, "z_np": 204}
GRAPH_ARMS = ("two_cut", "two_cut_water", "forward_v4")


@dataclass(frozen=True)
class Panel:
    name: str
    bags: pl.DataFrame
    spectra: SpectrumStore


class Inputs:
    def __init__(self):
        self.digests = {}
        self.array_identity = {}
        self.graph_cache = {}

    def bind(self, path, expected=None):
        path = path.resolve()
        if str(path) not in self.digests:
            self.digests[str(path)] = receipt.file_digest(path)
        stamp = self.digests[str(path)]
        if isinstance(expected, dict):
            expected = {key: expected[key] for key in ("sha256", "bytes")}
        if expected is not None and expected != (stamp["sha256"] if isinstance(expected, str) else stamp):
            raise ValueError(f"input changed: {path}")
        return path

    def manifest(self, path, expected=None):
        return json.loads(self.bind(path, expected).read_text())

    def table(self, root, item):
        return pl.scan_parquet(self.bind(root / item["path"], item["digest"]))

    def raw(self, root, files):
        for name in ("meta.parquet", "adducts.txt"):
            self.bind(root / name, files.get(name))
        for name in ("mz.npy", "intensity.npy", "peak_off.npy"):
            path = (root / name).resolve()
            self.array_identity[str(path)] = receipt.file_identity(path)
        return SpectrumStore(root)


def _panel(data, inputs, name, lane):
    evaluation = data / "tmp/iso_unified_20261124/eval" / lane
    source = data / "tmp/iso_rag_20261125/wide-donors" / f"{lane}-input"
    seal = inputs.manifest(evaluation / "eval.json")
    wide = inputs.manifest(source / "input.json")
    query = pl.scan_parquet(inputs.bind(evaluation / "bags.parquet", seal["outputs"]["bags.parquet"])).filter(
        variant="primary"
    ).collect()
    raw = wide["stores"]["query_store"]
    physical = inputs.table(source, wide["tables"]["bags"]).select("bag_id", "spectra").collect()
    physical = physical.join(query.select("bag_id"), on="bag_id", how="semi")
    if not query.select("bag_id", "spectra").sort("bag_id").equals(physical.sort("bag_id")):
        raise ValueError(f"{name}: query and native acquisition ordinals disagree")
    if lane == "w1":
        guard = inputs.bind(data / "tmp/lead_ideas_20261126/error_budget_w1.parquet", W1_DISJOINT)
        disjoint = (pl.scan_parquet(guard).filter(pl.col("guarded") & ~pl.col("any_candidate_identity_donor"))
                    .select("qid", "bag_id", "truth_key").collect())
        query = query.join(disjoint, on=["qid", "bag_id", "truth_key"], validate="1:1")
    else:
        query = query.with_columns(cls=pl.lit(None, dtype=pl.String))
    return Panel(name, query.select(*BAGS), inputs.raw(source / raw["path"], raw["files"]))


def _z_panel(data, inputs, spectra):
    root = data / "tmp/c3_search_20261124/inputs"
    proof = inputs.manifest(root / "panels.json")
    for name in ("queries.parquet", "truths.parquet"):
        inputs.bind(root / name, proof["outputs"][name])
    keys = ["panel", "pool", "qid", "formula"]
    query = (pl.scan_parquet(root / "queries.parquet").filter(panel="clean_z", pool="z_np")
             .join(pl.scan_parquet(root / "truths.parquet"), on=keys, validate="1:1")
             .select("qid", "spectra", truth_formula="formula", truth_smiles="smiles", truth_key="mkey")
             .collect())
    path = spectra.path / "meta.parquet"
    inputs.bind(path, proof["inputs"][str(path.resolve())])
    masses = [float(counts(f) @ ELEMENT_MASSES) for f in query["truth_formula"]]
    query = query.with_columns(family=pl.col("truth_key"), cls=pl.lit("C3"), mass=pl.Series(masses))
    return Panel("z_np", query.select(*BAGS), spectra)


def panels(data, inputs):
    w1 = _panel(data, inputs, "w1-disjoint", "w1")
    selected = (w1, _panel(data, inputs, "np500", "np500-k128"), _panel(data, inputs, "h1", "h1-k128"),
                _z_panel(data, inputs, w1.spectra))
    for p in selected:
        if len(p.bags) != N_BAGS[p.name] or p.bags["qid"].n_unique() != len(p.bags):
            raise ValueError(f"{p.name}: incomplete physical roster")
    return selected


@cache
def ion_for(name):
    adduct = parse_adduct(name)
    if adduct is None or adduct.n_mol != 1 or abs(adduct.charge) != 1:
        return None
    _, carrier = adduct_carrier(name)
    delta = None if carrier is None else formula_vector(carrier).astype(np.int64)
    mass = None if delta is None else float(delta @ ELEMENT_MASSES)
    return Ion(adduct.charge, mass, 0 if delta is None else int(delta[I_H]),
               name, None if delta is None else tuple(delta))


def structural_masses(geometry, ion):
    """Native Forward-v4 and its cascade have the same fixed item table."""
    two, two_mass, native, native_mass = geometry
    base = []
    for formulas, masses, water in ((two, two_mass, 0), (two, two_mass, 2), (native, native_mass, 2)):
        proton = ion_masses(formulas, masses, ion, water_max=water)
        carrier = ion_masses(formulas, masses, ion, water_max=water, retention=True)
        base.append(np.sort(np.concatenate((proton, carrier))) if len(carrier) else proton)
    return base


def lattice_masks(parent, mz, precursor, ion, ppm, absolute):
    """Match every elemental daughter allowed by the signed precursor composition."""
    box = parent.astype(np.int64) + formula_vector(dict(parse_adduct(ion.name).delta))
    if (box < 0).any():
        return np.zeros_like(mz, dtype=bool), np.zeros_like(mz, dtype=bool)
    # Carrier-retained and carrier-lost masses are both present when indexing
    # final ion formulas. Distinct carrier paths with equal ion composition
    # have equal mass. H shifts make the interval [0, H+2]. The matching
    # helper always adds the (de)protonation column, so leave its +H in the
    # positive upper bound exactly once.
    box[I_H] += 2 - (ion.charge > 0)
    zero = np.zeros(len(box), dtype=np.int64)
    mono = subformula_support(box, mz, precursor, ion.charge, 0., 0, ppm, absolute, carrier_delta=zero)
    isotope = mono.copy()
    if not mono.all():
        isotope[~mono] = isotope_box_support(box, mz[~mono], precursor, ion.charge, 0., 0, ppm, absolute,
                                            carrier_delta=zero)
    return mono, isotope


def _metrics(arm, mask, intensity, bright):
    return {f"{arm}_tic": float(intensity[mask].sum() / intensity.sum()),
            f"{arm}_bright": float(np.count_nonzero(mask & bright) / np.count_nonzero(bright))}


def scan_metrics(mz, intensity, precursor, adducts, ion, parent, support):
    good = np.isfinite(mz) & np.isfinite(intensity) & (mz > 1.) & (intensity > 0.)
    if not good.any() or not np.isfinite(precursor) or precursor <= 1. or ion is None:
        return {}
    mz, intensity = mz[good].astype(np.float64), intensity[good].astype(np.float64)
    bright = intensity > .01 * intensity.max()
    neutral = float(parent @ ELEMENT_MASSES)
    expected = parse_adduct(ion.name).ion_mz(neutral)
    output = {}
    for scope, ppm, absolute in (("native", MATCH_PPM, MATCH_ABS), ("tight", 5., .001)):
        tolerance = np.maximum(mz * ppm * 1.e-6, absolute)
        p_tol = max(precursor * ppm * 1.e-6, absolute)
        cap = precursor + p_tol
        mzhi = np.minimum(mz + tolerance, cap)
        lower = mz - tolerance
        mono, isotope = lattice_masks(parent, mz, precursor, ion, ppm, absolute)
        partition = {
            "lattice": mono, "lattice_isotope": isotope,
            "outside_lattice": ~mono, "outside_lattice_isotope": ~isotope,
            "above_precursor": (~isotope & (lower > cap)),
        }
        if support is not None:
            for label, masses in zip(GRAPH_ARMS, support, strict=True):
                partition[label] = np.searchsorted(masses, lower) < np.searchsorted(masses, mzhi, side="right")
        discrepant = abs(expected - precursor) > p_tol
        alternative = discrepant and any(
            other and other.charge == ion.charge and abs(other.ion_mz(neutral) - precursor) <= p_tol
            for other in adducts
        )
        partition["inconsistent_precursor"] = ~isotope & discrepant
        partition["alternate_adduct"] = ~isotope & alternative
        partition["consistent_residual"] = ~isotope & ~partition["above_precursor"] & (not discrepant)
        row = {metric: value for arm, mask in partition.items()
               for metric, value in _metrics(arm, mask, intensity, bright).items()}
        for kind in ("tic", "bright"):
            if f"forward_v4_{kind}" in row:
                row[f"lattice_minus_v4_{kind}"] = row[f"lattice_{kind}"] - row[f"forward_v4_{kind}"]
            row[f"isotope_gain_{kind}"] = row[f"lattice_isotope_{kind}"] - row[f"lattice_{kind}"]
        output.update({f"{scope}_{key}": value for key, value in row.items()})
    return output


def measure(selected, inputs):
    # Invert once, so repeated physical truth drawings across panels are measured
    # together without retaining a second fragment store or copy of spectra.
    requests = defaultdict(list)
    for panel in selected:
        for bag in panel.bags.iter_rows(named=True):
            requests[bag["truth_smiles"]].append((panel, bag))
    cache_store = mol_cache()
    drawings = pl.Series("smiles", sorted(requests, key=lambda s: (requests[s][0][1]["truth_formula"], s)))
    index = cache_store.rows(drawings, workers=grant())
    inputs.graph_cache = {"root": str(cache_store.root.resolve()), "generation": cache_store.generation()}
    store = MolStore(cache_store)
    rows = []
    for drawing, idx in zip(drawings, index, strict=True):
        record = store.record(idx)
        geometry = None
        if record.status != 2 and len(record.formulas):
            two = native_two_cut(record)
            geometry = (two, two @ ELEMENT_MASSES, record.formulas, record.formula_mass)
        ions = {}
        for panel, bag in requests[drawing]:
            raw = panel.spectra
            parent = counts(bag["truth_formula"])
            mass_bin = "550+" if bag["mass"] >= 550 else ("350–549" if bag["mass"] >= 350 else "<350")
            for scan in bag["spectra"]:
                if scan < 0 or scan >= len(raw):
                    raise ValueError(f"{panel.name}: invalid physical scan {scan}")
                adduct_id = int(raw.adduct_id[scan])
                adduct = raw.adducts.names[adduct_id] if adduct_id >= 0 else "unknown"
                ion = ion_for(adduct)
                if ion is not None and geometry is not None and adduct not in ions:
                    ions[adduct] = structural_masses(geometry, ion)
                peaks = scan_metrics(*raw.peaks(scan), raw.precursor_mz[scan],
                                     [parse_adduct(name) for name in raw.adducts.names],
                                     ion, parent, ions.get(adduct))
                rows.append({
                    **{key: bag[key] for key in ("qid", "truth_key", "cls")},
                    "panel": panel.name, "family": str(bag["family"]), "scan": scan, "adduct": adduct,
                    "mass_bin": mass_bin, "status": int(record.status), **peaks,
                })
    if any(stamp != receipt.file_identity(Path(path)) for path, stamp in inputs.array_identity.items()):
        raise ValueError("raw spectra changed during read")
    return pl.DataFrame(rows, infer_schema_length=None).sort("panel", "qid", "scan")


def estimate(bags, mix=None, draws=2000):
    """Share family resample weights across metrics and fixed board class means."""
    if bags.is_empty():
        return None
    names = [name for name in bags.columns if name.startswith(("native_", "tight_"))]
    families, inverse = np.unique(bags["family"].to_numpy(), return_inverse=True)
    classes = dict(mix) if mix is not None else {None: 1.}
    if mix is not None and set(classes) - set(bags["cls"]):
        return None
    rng = np.random.default_rng(76)
    bootstrap = rng.multinomial(len(families), np.full(len(families), 1. / len(families)), size=draws)
    point = np.zeros(len(names))
    samples = np.zeros((draws, len(names)))
    denominators = {}
    values = bags.select(names).to_numpy()
    for label, weight in classes.items():
        take = np.ones(len(bags), dtype=bool) if label is None else bags["cls"].to_numpy() == label
        valid = np.isfinite(values[take])
        sums = np.zeros((len(families), len(names)))
        n = np.zeros_like(sums)
        np.add.at(sums, inverse[take], np.nan_to_num(values[take], nan=0.))
        np.add.at(n, inverse[take], valid)
        totals = n.sum(axis=0)
        denominators[label or "all"] = dict(zip(names, totals.astype(int).tolist(), strict=True))
        with np.errstate(invalid="ignore", divide="ignore"):
            point += weight * (sums.sum(axis=0) / totals)
            samples += weight * ((bootstrap @ sums) / (bootstrap @ n))
    results = {}
    for i, name in enumerate(names):
        good = np.isfinite(samples[:, i])
        if good.any() and np.isfinite(point[i]):
            pp = [float(point[i]), *np.quantile(samples[good, i], [.025, .975]).tolist()]
            results[name] = pp
    return {"n": len(bags), "families": len(families), "denominators": denominators, "metrics": results}


def summarize(scans, roster):
    names = [name for name in scans.columns if name.startswith(("native_", "tight_"))]
    output = {}
    for panel, total in roster.items():
        subset = scans.filter(panel=panel)
        base = ["qid", "family", "cls", "mass_bin"]
        aggregate = [pl.col(name).mean() for name in names]
        q = subset.group_by(base).agg(*aggregate).sort("qid")
        record = {"eligible_bags": total, "scans": len(subset), "overall": estimate(q),
                  "mass": {label[0]: estimate(s) for label, s in q.partition_by("mass_bin", as_dict=True).items()}}
        by_adduct = subset.group_by(*base, "adduct").agg(*aggregate).sort("qid")
        record["adduct_mass"] = {}
        for label, adduct in by_adduct.partition_by("adduct", as_dict=True).items():
            record["adduct_mass"][label[0]] = {
                "all": estimate(adduct),
                **{k[0]: estimate(s) for k, s in adduct.partition_by("mass_bin", as_dict=True).items()},
            }
        if panel == "w1-disjoint":
            record["board"] = estimate(q, CLASS_MIX)
            record["class"] = {label[0]: estimate(s) for label, s in q.partition_by("cls", as_dict=True).items()}
        output[panel] = record
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs = Inputs()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        selected = panels(args.data, inputs)
        scans = measure(selected, inputs)
        scans.write_parquet(args.out / "physics-scans.parquet")
        report = summarize(scans, N_BAGS)
    receipt.write(args.out / "physics.json", {
        "panels": report, "inputs": inputs.digests, "array_identity": inputs.array_identity,
        "graph_cache": inputs.graph_cache, "support_aliases": {"cascade": "forward_v4"},
        "usage": {"scope": scope.report(), "process": usage.process()},
        "output": receipt.file_digest(args.out / "physics-scans.parquet"),
    })
    print({name: {**{k: r[k] for k in ("eligible_bags", "scans")},
                   "overall": {k: v for k, v in r["overall"]["metrics"].items() if k.startswith("native")}}
           for name, r in report.items()}, flush=True)


if __name__ == "__main__":
    main()
