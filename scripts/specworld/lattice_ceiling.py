"""Audit product-ion TIC on the signed right-spectrum panels without fitting a model."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.chem import ELECTRON, ELEMENT_MASSES, adduct_carrier, formula_vector, parse_adduct, parse_formula
from casmi.forward.data import H_SHIFTS, I_H, I_O, MATCH_ABS, MATCH_PPM, N_LOSS
from casmi.forward.isotopes import ISOTOPES
from casmi.specworld.lattice_geometry import LatticeGeometry, _weights_shifts, ion_carriers
from scripts.frag_physics.roster import Inputs, read
from scripts.frontier_autopsy.physics import _raw_to_packed
from scripts.iso_unified.evaluate import paired
from scripts.specworld.evaluate_stage1 import W1_LEDGER, W1_SHA
from scripts.specworld.physics_data import FEATURES, Panel, open_panel

PANELS = ("w1", "np500-k128", "h1-k128")
ARMS = ("two_cut", "cascade", "lattice")
PEAK_SCOPES = ("raw", "retained")
NULL_SHIFT = -.5
H_TRANSFER = int(H_SHIFTS.max())


@njit(cache=True)
def cut_ions(formulas, mass, depths, charge, carriers):
    """Sort natural order-0/1/2 ions by m/z, carrying their minimum cut depth."""
    maximum = len(formulas) * len(carriers) * len(H_SHIFTS) * N_LOSS * 3
    masses = np.empty(maximum, np.float64)
    cuts = np.empty(maximum, np.int8)
    size = 0
    # Reuse a packed neutral composition's exact abundance sums across its item variants.
    carrier_masses = carriers.astype(np.float64) @ ELEMENT_MASSES
    carrier_sums = carriers.astype(np.float64) @ ISOTOPES
    for i in range(len(formulas)):
        counts = formulas[i]
        base = counts.astype(np.float64) @ ISOTOPES
        for c in range(len(carriers)):
            carrier = carriers[c]
            nonnegative = True
            for e in range(len(counts)):
                if e != I_H and e != I_O and counts[e] + carrier[e] < 0:
                    nonnegative = False
                    break
            if not nonnegative:
                continue
            for loss in range(min(N_LOSS, counts[I_O] + 1)):
                if counts[I_O] + carrier[I_O] < loss:
                    continue
                for shift in H_SHIFTS:
                    dh = shift - 2 * loss
                    if counts[I_H] + carrier[I_H] + dh < 0:
                        continue
                    mono = (mass[i] + carrier_masses[c] + dh * ELEMENT_MASSES[I_H]
                            - loss * ELEMENT_MASSES[I_O] - charge * ELECTRON) / abs(charge)
                    if mono <= 1:
                        continue
                    r, s, rr, sr, r2, s2 = base + carrier_sums[c] + dh * ISOTOPES[I_H] - loss * ISOTOPES[I_O]
                    for order in range(3):
                        weight, offset = _weights_shifts(r, s, rr, sr, r2, s2, order)
                        if weight > 0.:
                            masses[size], cuts[size] = mono + offset / abs(charge), depths[i]
                            size += 1
    order = np.argsort(masses[:size])
    return masses[order], cuts[order]


@njit(cache=True)
def match_cut_depths(mz, ions, cuts):
    """Find the minimum supported cut depth for each measured peak."""
    result = np.full(len(mz), 4, np.int8)
    for i, mass in enumerate(mz):
        width = max(MATCH_PPM * 1e-6 * mass, MATCH_ABS)
        lo = np.searchsorted(ions, mass - width)
        hi = np.searchsorted(ions, mass + width, side="right")
        for j in range(lo, hi):
            result[i] = min(result[i], cuts[j])
    return result


@lru_cache(maxsize=128)
def ion_contract(name):
    adduct = parse_adduct(name)
    if adduct is None or adduct.n_mol != 1 or abs(adduct.charge) != 1:
        return None
    _, retained = adduct_carrier(name)
    proton = {"H": adduct.charge}
    vectors = [formula_vector(proton)]
    if retained is not None and retained != proton:
        vectors.append(formula_vector(retained))
    return adduct.charge, np.stack(vectors)


def truth_cut_formulas(store, rows):
    """Take the support union across signed drawings of this exact truth metric key."""
    formulas, masses, depths = [], [], []
    for row in rows:
        _, _, cut, _, ids = store.fragments(row)
        counts, mass = store.formula_table(row)
        if not len(ids) or not len(counts) or np.any((ids < 0) | (ids >= len(counts))):
            raise ValueError("invalid signed fragment-to-formula coordinates")
        minimum = np.full(len(counts), 4, np.int8)
        np.minimum.at(minimum, ids, cut)
        used = minimum <= 3
        formulas.append(counts[used])
        masses.append(mass[used])
        depths.append(minimum[used])
    if not formulas:
        return None
    return np.concatenate(formulas), np.concatenate(masses), np.concatenate(depths)


def roster(panel: Panel, data: Path, inputs: Inputs) -> pl.DataFrame:
    bags = panel.bags
    if panel.name == "w1":
        flags = pl.read_parquet(inputs.bind(data / W1_LEDGER.relative_to("data"), W1_SHA))
        flags = flags.filter(pl.col("guarded") & ~pl.col("any_candidate_identity_donor"))
        keys = ("bag_id", "qid", "truth_key")
        if flags.height != 1713:
            raise ValueError("signed W1 disjoint count changed")
        bags = bags.join(flags.select(*keys), on=keys, how="semi")
    expected = {"w1": 1713, "np500-k128": 500, "h1-k128": 154}
    if bags.height != expected[panel.name]:
        raise ValueError(f"{panel.name}: truth roster differs from the signed denominator")
    truth_rows = (
        panel.rows.select("bag_id", "qid", "key", "row")
        .join(bags.select("bag_id", "qid", "truth_key"),
              left_on=["bag_id", "qid", "key"], right_on=["bag_id", "qid", "truth_key"], how="semi")
        .group_by("bag_id", "qid").agg(pl.col("row").unique().sort().alias("truth_rows"))
    )
    return bags.join(truth_rows, on=["bag_id", "qid"], validate="1:1", how="left")


def score_panel(panel, bags, lattice, packed_weights):
    store, raw = panel.graph.store, panel.spectra.store
    packed = panel.spectra.native_features
    output = []
    for bag in bags.iter_rows(named=True):
        formula = formula_vector(parse_formula(bag["truth_formula"]))
        h_limit = int(formula[I_H])
        formula[I_H] += H_TRANSFER
        if len(set(bag["spectra"])) != len(bag["spectra"]):
            raise ValueError("duplicate acquisitions in signed query")
        row_ids = [r for r in bag["truth_rows"] or [] if store.status[r] < 2]
        fragments = truth_cut_formulas(store, row_ids)
        ion_cache = {}
        for scan in bag["spectra"]:
            adduct_id = int(raw.adduct_id[scan])
            if adduct_id < 0:
                raise ValueError("signed scan lacks an adduct")
            adduct = raw.adducts.names[adduct_id]
            pmz = float(raw.precursor_mz[scan])
            names = {"panel": panel.name, "bag_id": bag["bag_id"], "qid": bag["qid"], "scan": scan,
                     "truth_formula": bag["truth_formula"], "heavy": bag["mass"] >= 550.,
                     "adduct": adduct, "status": "supported"}
            geometry = ion_contract(adduct)
            if geometry is None:
                output.append(names | {"status": "unsupported_adduct"})
                continue
            mz, intensity = raw.peaks(scan)
            if not np.isfinite(pmz) or pmz <= 1 or not np.isfinite(mz).all() or not np.isfinite(intensity).all():
                raise ValueError(f"{panel.name}: non-finite signed precursor or product coordinates")
            a, b = packed.packed_off[scan:scan + 2]
            retained = (_raw_to_packed(mz, intensity, packed.packed_mz[a:b], packed_weights[a:b])
                        if b > a else np.zeros(len(mz), bool))
            product = (mz > 1.) & (mz < pmz - max(pmz * MATCH_PPM * 1e-6, MATCH_ABS)) & (intensity > 0.)
            if not product.any():
                output.append(names | {"status": "no_product_tic"})
                continue
            mass, tic, kept = mz[product], intensity[product].astype(np.float64), retained[product]
            # The same masses shifted by half a dalton give a mass-defect negative control.
            # Interleave the two views to share a single lattice geometry read.
            coordinates = np.concatenate((mass, mass + NULL_SHIFT))
            order = np.argsort(coordinates, kind="stable")
            matched = lattice.match(formula, adduct, coordinates[order], precursor_mz=pmz)
            lattice_mask = np.zeros(len(coordinates), bool)
            lattice_mask[order[matched.peak]] = True
            strict_mask = np.zeros(len(coordinates), bool)
            strict = matched.counts[matched.node, I_H] <= h_limit
            strict_mask[order[matched.peak[strict]]] = True
            charge, carriers = geometry
            all_carriers, _ = ion_carriers(adduct)
            native = (all_carriers[:, None] == carriers).all(-1).any(1)
            native_edge = strict & native[matched.carrier[matched.node]]
            native_mask = np.zeros(len(coordinates), bool)
            native_mask[order[matched.peak[native_edge]]] = True
            masks = {"lattice": strict_mask[:len(mass)], "null_lattice": strict_mask[len(mass):],
                     "h_granted_lattice": lattice_mask[:len(mass)], "native_carrier_lattice": native_mask[:len(mass)]}
            if fragments is not None:
                if adduct_id not in ion_cache:
                    ion_cache[adduct_id] = cut_ions(*fragments, charge, carriers)
                depth = match_cut_depths(mass, *ion_cache[adduct_id])
                masks |= {"two_cut": depth <= 2, "cascade": depth <= 3}
            scores = {}
            for scope, subset in (("raw", np.ones(len(tic), bool)), ("retained", kept)):
                total = tic[subset].sum()
                for arm, reached in masks.items():
                    scores[f"{scope}_{arm}"] = float(tic[subset & reached].sum() / total) if total > 0. else None
            output.append(names | scores | {
                "product_peaks": len(mass), "retained_product_peaks": int(kept.sum()),
                "cascade_overflow": bool(row_ids) and all(store.status[r] == 1 for r in row_ids),
                "signed_truth_drawings": len(row_ids),
            })

    types = {"product_peaks": pl.Int64, "retained_product_peaks": pl.Int64, "cascade_overflow": pl.Boolean,
             "signed_truth_drawings": pl.Int64} | {f"{scope}_{arm}": pl.Float64 for scope in PEAK_SCOPES for arm in (*ARMS, "null_lattice", "h_granted_lattice", "native_carrier_lattice")}
    return pl.from_dicts(output, schema_overrides=types, infer_schema_length=None)


def summarize(scans):
    def query_means(column_names):
        return scans.group_by("bag_id", "truth_formula").agg(pl.col(column_names).mean())

    data = {"scans": scans.height, "queries": scans["bag_id"].n_unique(),
            "status": dict(scans.group_by("status").len().iter_rows())}
    for scope in PEAK_SCOPES:
        columns = [f"{scope}_{arm}" for arm in ARMS]
        live = scans.filter(pl.col(columns[-1]).is_not_null())
        shared = live.filter(pl.col(columns[0]).is_not_null() & pl.col(columns[1]).is_not_null())
        null = f"{scope}_null_lattice"
        grant = f"{scope}_h_granted_lattice"
        native = f"{scope}_native_carrier_lattice"
        by_bag = query_means([*columns, null, grant, native]).filter(pl.col(columns[-1]).is_not_null())
        # Every paired score must use the same physical scans, even when the graph is unavailable.
        paired_bags = shared.group_by("bag_id", "truth_formula").agg(pl.col([*columns, native]).mean())
        gains = {}
        if paired_bags.height:
            for ref, alt in ((0, 1), (1, 2), (0, 2)):
                diff = (paired_bags[columns[alt]] - paired_bags[columns[ref]]).to_numpy()
                gains[f"{ARMS[alt]}_minus_{ARMS[ref]}"] = paired(diff, paired_bags["truth_formula"].to_numpy())
            formulas = paired_bags["truth_formula"].to_numpy()
            gains["native_carrier_lattice_minus_cascade"] = paired((paired_bags[native] - paired_bags[columns[1]]).to_numpy(), formulas)
            gains["lattice_minus_native_carrier_lattice"] = paired((paired_bags[columns[-1]] - paired_bags[native]).to_numpy(), formulas)
        data[scope] = {
            "all_lattice_mean": by_bag[columns[-1]].mean(), "null_lattice_mean": by_bag[null].mean(),
            "h_granted_lattice_mean": by_bag[grant].mean(), "all_lattice_queries": by_bag.height,
            "native_carrier_lattice_paired_mean": paired_bags[native].mean(),
            "all_lattice_scans": live.height, "paired_queries": paired_bags.height, "paired_scans": shared.height,
            "three_cut_overflow_scans": int(shared["cascade_overflow"].sum() or 0),
            "paired_tic": {arm: paired_bags[col].mean() for arm, col in zip(ARMS, columns, strict=True)},
            "paired_gains": gains,
        }
    return data


def run(data: Path, out: Path) -> dict:
    inputs = Inputs()
    lattice = LatticeGeometry()
    panel_reports = {}
    out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        for name in PANELS:
            panel = open_panel(name, inputs, data, max_cuts=3)
            bags = roster(panel, data, inputs)
            # The signed peak sidecar binds the packed w.npy backing its exact retained product scope.
            sidecar = FEATURES / ("np500-table" if name == "np500-k128" else name) / "manifest.json"
            manifest = read(inputs.bind(data / sidecar))
            weights = np.load(Path(manifest["packed_path"]) / "w.npy", mmap_mode="r", allow_pickle=False)
            scans = score_panel(panel, bags, lattice, weights)
            subsets = {"all": scans, "sodium": scans.filter(pl.col("adduct") == "[M+Na]+"),
                       "heavy_ge_550": scans.filter("heavy")}
            result = {key: summarize(rows) for key, rows in subsets.items()}
            output = out / f"{name}-scans.parquet"
            scans.write_parquet(output)
            panel_reports[name] = {"summary": result, "output": receipt.file_digest(output),
                                   "physical_graph": panel.physical}
            del panel, bags, scans, subsets
    report = {
        "format": "casmi-specworld-lattice-ceiling-v1", "panels": panel_reports,
        "match": {"ppm": MATCH_PPM, "absolute_da": MATCH_ABS, "orders": [0, 1, 2]},
        "product_scope": "finite positive peaks below precursor minus its matching window, raw linear TIC",
        "null_mass_shift_da": NULL_SHIFT, "lattice_h_transfer_sensitivity": H_TRANSFER,
        "lattice_carriers": "default (de)protonated, intact retained, bare charge and partial retained",
        "average": "equal scans within query, equal queries within cohort; sodium uses sodium scans only",
        "cut_scope": "truth metric-key support union of signed candidate drawings and native 0–3-cut fragments",
        "inputs": inputs.digests, "source": receipt.source_digests(), "usage": scope.report(),
    }
    receipt.write(out / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
