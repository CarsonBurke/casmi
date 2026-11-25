"""Decompose parameter-free H1 kinetic matches on preserved physical scans."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.chem import ELECTRON, ELEMENT_MASSES
from casmi.compile_cache import grant
from casmi.e2s import gpumatch
from casmi.e2s.kpack import PackedSpectra
from casmi.e2s.ktrain import keys_of
from casmi.forward import kinetics
from casmi.forward.data import I_H, I_O, ITEMS, MATCH_ABS, MATCH_PPM
from casmi.forward.isotopes import ISOTOPES, centroids, weights
from casmi.omni.evaluate import readable_spectra
from casmi.spectra import SpectrumStore
from scripts.iso_rag.c1_census import checked, read

PACK = Path("tmp/omni_np_20261124/eval/h1")
RAW = Path("tmp/lead/h1e2e/run/tree/data/test/spectra_store")
ARCHIVE = Path("tmp/lead/h1e2e/run/stage2/3308800-0.parquet")
FROZEN = Path("tmp/simdata_20261124/h1-compact")
IDS = ("qid", "ik14")
BATCH = 16
EXPLICIT_FREE_CARRIER = ("[M+NH4]+", "[M+Na]+", "[M+K]+", "[M+CH2O2-H]-", "[M+Cl]-")
TIGHT_MATCH_PPM, TIGHT_MATCH_ABS = 5.0, 0.001


def select_comparators(rows: pl.DataFrame) -> pl.DataFrame:
    """Use the strongest archived representative of the exact truth and strongest distinct-key isomer."""
    valid = rows.filter(pl.col("ok") & pl.col("row").ge(0))
    ranked = valid.with_columns(
        kin2_sort=pl.when(pl.col("omni_total").is_finite()).then("omni_total").otherwise(None)
    ).sort(["qid", "kin2_sort", "ik14", "row"], descending=[False, True, False, False], nulls_last=True)
    truth = ranked.filter("is_true").unique("qid", keep="first", maintain_order=True)
    same_formula = ranked.join(truth.select("qid", "formula"), on=["qid", "formula"], how="semi")
    rivals = same_formula.filter(~pl.col("is_true")).unique("qid", keep="first", maintain_order=True)
    return pl.concat([
        truth.with_columns(role=pl.lit("truth")),
        rivals.with_columns(role=pl.lit("kin2_rival")),
    ]).drop("kin2_sort").sort("qid", "role")


class Drawings:
    """Only the columns needed by the registered geometric match and its cut-depth witness."""

    def __init__(self, path: Path):
        self.paths = [path / f"{name}.npy" for name in (
            "formula_off", "formula_mass", "formulas", "frag_off", "frag_formula", "frag_cuts"
        )]
        for field in self.paths:
            setattr(self, field.stem, np.asarray(np.load(field, mmap_mode="r", allow_pickle=False)))
        if not read(path / "packed.json")["formulas_sorted_by_mass"]:
            raise ValueError("native formula rows must be sorted by mass")
        self.cache = {}

    def candidate(self, row: int) -> tuple[np.ndarray, ...]:
        if row not in self.cache:
            a, b = self.formula_off[row:row + 2]
            c, d = self.frag_off[row:row + 2]
            masses, formulas = self.formula_mass[a:b], self.formulas[a:b]
            if not len(masses):
                raise ValueError(f"missing native formula rows for drawing {row}")
            cuts = np.full(len(masses), 127, np.int16)
            np.minimum.at(cuts, self.frag_formula[c:d], self.frag_cuts[c:d])
            if np.any(cuts == 127) or cuts[-1] != 0 or np.count_nonzero(cuts == 0) != 1:
                raise ValueError(f"formula support does not bind to a unique precursor in drawing {row}")
            self.cache[row] = (masses, formulas, cuts)
        return self.cache[row]


def whole_batch(scans: list[dict], draws: Drawings, native: PackedSpectra) -> tuple[dict, np.ndarray, np.ndarray]:
    """Stage unpadded peaks and packed formula rows with one final dummy instance."""
    ids = np.asarray([s["spectrum"] for s in scans], np.int64)
    values = [draws.candidate(s["row"]) for s in scans]
    formulas = np.concatenate([v[1] for v in values])
    masses = np.concatenate([v[0] for v in values])
    cuts = np.concatenate([v[2] for v in values])
    n = len(ids)
    row_spec = np.repeat(np.arange(n), [len(v[0]) for v in values])
    peak_spec = np.repeat(np.arange(n), [len(s["mz"]) for s in scans])
    spectrum = np.r_[ids, ids[0]]
    bx = {
        "spec_valid": np.arange(n + 1) < n,
        "spec_charge": native.charge[spectrum],
        "spec_pmz": native.precursor_mz[spectrum],
        "spec_carrier_mass": native.carrier_mass[spectrum],
        "spec_carrier_h": native.carrier_h[spectrum],
        "adduct_id": native.adduct_id[spectrum],
        "formula_vec": formulas,
        "row_formula": np.arange(len(masses)),
        "row_mass": masses,
        "row_spec": row_spec,
        "row_h": formulas[:, I_H],
        "row_o": formulas[:, I_O],
        "peak_spec": np.r_[peak_spec, n],
        "peak_mz": np.r_[np.concatenate([s["mz"] for s in scans]), 0.0],
    }
    return {k: torch.from_numpy(v) for k, v in bx.items()}, cuts, peak_spec


def with_sentinel(fields: dict, dummy: int) -> dict:
    """The sorted row geometry plus the dummy row gpumatch writes one valid item onto."""
    fields = {name: values for name, values in fields.items() if name not in ("iso_perm", "iso_inv")}
    for name in ("row_mass", "row_spec", "row_h", "row_o", "row_shift", "row_cols"):
        values = fields[name]
        fields[name] = torch.cat((values, values.new_tensor([dummy if name == "row_spec" else 0])))
    return fields


def matches(bx: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use the same exact GPUMatch item/precursor/window semantics with a bounded real-window allocation."""
    _, _, lo, hi, _, _, real = gpumatch._search(bx, MATCH_PPM, MATCH_ABS)
    capacity = max(int(((hi - lo) * real).sum()), 1)
    output, stats = gpumatch.match(bx, capacity, window_capacity=capacity)
    if int(stats["hit_overflow"]) or int(stats["edge_overflow"]):
        raise RuntimeError("geometry match allocation overflow")
    n = int(stats["edges"])
    return tuple(output[name][:n].numpy() for name in ("e_peak", "e_item", "e_dmz"))


def edge_errors(mz: np.ndarray, peak: np.ndarray, dmz: np.ndarray) -> dict[str, np.ndarray]:
    """Count physically tight edges within the native match set and retain the nearest native error."""
    ion_mz = mz[peak]
    error = np.abs(dmz)
    tight = error <= np.maximum(ion_mz * TIGHT_MATCH_PPM * 1e-6, TIGHT_MATCH_ABS)
    min_ppm = np.full(len(mz), np.inf)
    np.minimum.at(min_ppm, peak, error / ion_mz * 1e6)
    min_ppm[np.isinf(min_ppm)] = np.nan
    return {
        "tight_edge_count": np.bincount(peak[tight], minlength=len(mz)).astype(np.uint32),
        "native_edge_count": np.bincount(peak, minlength=len(mz)).astype(np.uint32),
        "min_abs_error_ppm": min_ppm,
    }


def separated_protons(bx: dict, carrier: torch.Tensor, has_carrier: torch.Tensor) -> dict:
    """Additional plain-ion isotope rows where native kinetics suppresses this column entirely."""
    sign = torch.sign(bx["spec_charge"][bx["row_spec"]])
    adduct = bx["adduct_id"][bx["row_spec"]]
    formula = bx["formula_vec"].to(torch.float64)
    proton = formula.clone()
    proton[:, I_H] += sign
    natural = torch.as_tensor(ISOTOPES, dtype=torch.float64)
    plain_sums = kinetics._sum_rows(natural, proton)
    carrier_sums = kinetics._sum_rows(natural, formula + carrier[adduct])
    plain, own = (torch.stack(centroids(x)) for x in (plain_sums, carrier_sums))
    suppressed = (has_carrier[adduct] & (torch.stack(weights(plain_sums)) > kinetics.SATELLITE_MIN)
                  & ((own - plain).abs() > kinetics.CENTROID_TOL))
    _, row = torch.where(suppressed)
    shift = plain[suppressed]
    mass = bx["row_mass"][row] + shift
    spec = bx["row_spec"][row]
    order = torch.argsort(spec.to(torch.float64) * gpumatch.SCALE + mass, stable=True)
    return {
        "row_mass": mass[order], "row_spec": spec[order], "row_shift": shift[order],
        "row_h": bx["row_h"][row[order]], "row_o": bx["row_o"][row[order]],
        "row_cols": torch.full((len(row),), gpumatch.COL_PROTON, dtype=torch.int8),
    }


def matched_masks(
    n_peak: int, peaks: np.ndarray, items: np.ndarray, orig: np.ndarray, cuts: np.ndarray,
    has_carrier: np.ndarray, emits_neutral_ligand: np.ndarray,
) -> dict[str, np.ndarray]:
    """Flag peak support even when several physical alternatives match the same peak."""
    row, col = np.divmod(items, ITEMS)
    precursor = cuts[orig[row] % len(cuts)] == 0
    mono = orig[row] < len(cuts)
    shifts, waters, carriers = (x.numpy() for x in gpumatch.columns("cpu", torch.int64))
    carrier = carriers[col] == 1
    water = waters[col] > 0
    h_shift = shifts[col] != 0
    plain = mono & ~h_shift & ~water
    flags = {
        "matched": np.ones(len(peaks), bool),
        "carrier": carrier,
        "proton": ~carrier,
        "isotopic": ~mono,
        "water": water,
        "h_shift": h_shift,
        "unadjusted_mono": plain,
        "fragment_edge": ~precursor,
        "multicut": cuts[orig[row] % len(cuts)] >= 2,
        "intact_solvent_loss": plain & precursor & ~carrier & emits_neutral_ligand[peaks],
    }
    masks = {}
    for name, keep in flags.items():
        mask = np.zeros(n_peak, bool)
        mask[peaks[keep]] = True
        masks[name] = mask
    for key, keep in {
        "carrier_only": masks["carrier"] & ~masks["proton"],
        "proton_only": masks["proton"] & ~masks["carrier"] & has_carrier,
        "both_carrier_and_proton": masks["carrier"] & masks["proton"],
        "isotope_rescue": ~np.isin(np.arange(n_peak), peaks[mono]) & masks["isotopic"],
        "water_rescue": ~np.isin(np.arange(n_peak), peaks[~water]) & masks["water"],
        "h_shift_rescue": ~np.isin(np.arange(n_peak), peaks[~h_shift]) & masks["h_shift"],
    }.items():
        masks[key] = keep
    return masks


def native_peak_mask(mz: np.ndarray, intensity: np.ndarray, native: PackedSpectra, scan: int) -> np.ndarray:
    """Bind the raw file to the frozen packed peaks, including equal-intensity tie handling."""
    a, b = native.off[scan:scan + 2]
    cut = b - a
    keep = np.ones(len(mz), bool)
    if cut < len(mz):
        keep[:] = False
        keep[np.argpartition(-intensity, cut)[:cut]] = True
    weights_ = np.sqrt(intensity[keep].astype(np.float64))
    if (not np.array_equal(native.mz[a:b], mz[keep])
            or not np.array_equal(native.w[a:b], (weights_ / weights_.sum()).astype(np.float32))):
        raise ValueError(f"frozen native spectrum {scan} differs from registered raw peaks or truncation")
    return keep


def coverage(name: str, mask: np.ndarray, kept: np.ndarray, intensity: np.ndarray) -> dict:
    """Retain counts and intensity sums so readers can aggregate over scans or queries."""
    closed = mask & kept
    return {f"{name}_raw_peaks": int(mask.sum()), f"{name}_kept_peaks": int(closed.sum()),
            f"{name}_raw_intensity": float(intensity[mask].sum()), f"{name}_kept_intensity": float(intensity[closed].sum())}


def compare(
    scans: list[dict], draws: Drawings, native: PackedSpectra, chemistry: dict[str, np.ndarray], ledger: dict[int, int],
) -> tuple[list[dict], pl.DataFrame]:
    bx, cuts, peak_spec = whole_batch(scans, draws, native)
    dummy = len(scans)
    carrier = torch.from_numpy(chemistry["carrier"])
    has = torch.from_numpy(chemistry["has_carrier"])
    isotope = kinetics.isotope_rows(bx, carrier, has, torch.as_tensor(ISOTOPES, dtype=torch.float64))
    fields = bx | with_sentinel(isotope, dummy)
    peaks, items, dmz = matches(fields)
    all_kept = np.concatenate([s["kept"] for s in scans])
    adduct = bx["adduct_id"].numpy()[:-1]
    is_minor = chemistry["has_carrier"][adduct]
    solvent = np.isin(chemistry["cls"][adduct], (2, 4))
    masks = matched_masks(len(all_kept), peaks, items, isotope["iso_perm"].numpy(), cuts,
                          is_minor[peak_spec], (is_minor & solvent)[peak_spec])
    raw_mz = bx["peak_mz"].numpy()[:-1]
    residuals = edge_errors(raw_mz, peaks, dmz)
    masks["tight_match"] = residuals["tight_edge_count"] > 0
    edges = np.bincount(peak_spec[peaks], minlength=dummy)
    kept_edges = np.bincount(peak_spec[peaks[all_kept[peaks]]], minlength=dummy)
    keys = keys_of([s["row"] for s in scans], [s["spectrum"] for s in scans])
    if not np.array_equal(kept_edges, [ledger[int(k)] for k in keys]):
        raise ValueError(f"native packed edge counts disagree with signed ledger for keys {keys.tolist()}")

    separate = separated_protons(bx, carrier, has)
    restored = np.zeros(len(all_kept), bool)
    if len(separate["row_mass"]):
        restored[matches(bx | with_sentinel(separate, dummy))[0]] = True
    masks["separate_proton_isotope_rescue"] = restored & ~masks["matched"]

    neutral = np.asarray([draws.candidate(s["row"])[0][-1] for s in scans])
    delta = chemistry["delta"][adduct] @ ELEMENT_MASSES - bx["spec_charge"].numpy()[:-1] * ELECTRON
    theoretical = neutral + delta
    correction = bx["spec_pmz"].numpy()[:-1] - theoretical
    loss_frame = torch.from_numpy(np.r_[raw_mz - correction[peak_spec], 0.0])
    recentered = np.zeros(len(all_kept), bool)
    recentered[matches(fields | {"peak_mz": loss_frame})[0]] = True
    masks["loss_frame_rescue"] = recentered & ~masks["matched"]
    masks["loss_frame_lost"] = masks["matched"] & ~recentered

    carrier_mz = chemistry["carrier"][adduct] @ ELEMENT_MASSES - bx["spec_charge"].numpy()[:-1] * ELECTRON
    explicit = np.asarray([s["adduct"] in EXPLICIT_FREE_CARRIER for s in scans])
    tol = np.maximum(raw_mz * MATCH_PPM * 1e-6, MATCH_ABS)
    free = explicit[peak_spec] & (np.abs(raw_mz - carrier_mz[peak_spec]) <= tol)
    masks["free_carrier_mono"] = free
    masks["free_carrier_mono_rescue"] = free & ~masks["matched"]
    pmz = bx["spec_pmz"].numpy()[:-1]
    masks["measured_precursor"] = np.abs(raw_mz - pmz[peak_spec]) <= tol
    masks["matched_excluding_precursor"] = masks["matched"] & ~masks["measured_precursor"]
    # Satellites above the monoisotopic precursor can still match natively.
    prec_tol = np.maximum(pmz * MATCH_PPM * 1e-6, MATCH_ABS)
    masks["above_native_precursor"] = raw_mz > (pmz + prec_tol)[peak_spec]
    masks["above_native_precursor_unmatched"] = masks["above_native_precursor"] & ~masks["matched"]

    off = np.r_[0, np.cumsum([len(s["mz"]) for s in scans])]
    out = []
    for i, scan in enumerate(scans):
        section = slice(off[i], off[i + 1])
        kept, intensity = scan["kept"], scan["intensity"].astype(np.float64)
        record = {name: val for name, val in scan.items() if name not in {"mz", "kept", "intensity"}}
        record |= {
            "raw_peaks": len(kept), "kept_peaks": int(kept.sum()),
            "raw_intensity": float(intensity.sum()), "kept_intensity": float(intensity[kept].sum()),
            "raw_edges": int(edges[i]), "kept_edges": int(kept_edges[i]),
            "precursor_mz": float(pmz[i]), "theoretical_precursor_mz": float(theoretical[i]),
            "precursor_error_da": float(correction[i]), "precursor_error_ppm": float(correction[i] / theoretical[i] * 1e6),
        }
        for name, mask in masks.items():
            record.update(coverage(name, mask[section], kept, intensity))
        out.append(record)
    peak_table = pl.DataFrame({
        "qid": np.asarray([s["qid"] for s in scans], np.uint32)[peak_spec],
        "scan": np.asarray([s["spectrum"] for s in scans], np.int64)[peak_spec],
        "role": pl.Series([s["role"] for s in scans]).gather(peak_spec),
        "raw_pos": (np.arange(len(all_kept)) - off[peak_spec]).astype(np.uint32),
        "keep_native": all_kept,
    } | masks | residuals).with_columns(pl.col("min_abs_error_ppm").fill_nan(None))
    return out, peak_table


def run(data: Path, out: Path) -> dict:
    pack, raw, frozen = (data / directory for directory in (PACK, RAW, FROZEN))
    build = read(pack / "build.json")
    registered = build["inputs"]
    panel = checked(frozen / "panel.parquet", registered["panel"])
    query_file = checked(frozen / "queries.parquet", registered["queries"])
    checked(raw / "meta.parquet", registered["spectrum_release"])
    checked(raw / "adducts.txt", registered["adducts"])
    count = read(pack / "count.json")
    if count["basis"]["build"] != receipt.file_digest(pack / "build.json")["sha256"]:
        raise ValueError("registered H1 edge counts address another build")
    original, native = SpectrumStore(raw), PackedSpectra.load(pack / "spectra")
    if tuple(count["basis"]["adducts"]) != tuple(original.adducts.names):
        raise ValueError("H1 kinetic edge vocabulary differs from the raw acquisitions")
    if not np.array_equal(np.flatnonzero(native.kept), np.flatnonzero(readable_spectra(original, True))):
        raise ValueError("native spectra differ from the original readable scans")
    queries = pl.read_parquet(pack / "queries.parquet").sort("qid")
    original_q = pl.read_parquet(query_file).sort("qid")
    if not queries.select("qid", "mol_id", "spectra").equals(original_q.select("qid", "mol_id", "spectra")):
        raise ValueError("registered H1 acquisition lists differ from staged rows")
    roster = queries.select("qid", "mol_id", "spectra").explode("spectra", empty_as_null=False)
    if (not np.array_equal(original.mol_id[roster["spectra"].to_numpy()], roster["mol_id"])
            or roster["spectra"].n_unique() != len(original) or roster.height != len(original)):
        raise ValueError("the exact raw acquisitions do not bind to the registered distinct owners")
    for field in ("adduct_id", "precursor_mz"):
        if not np.array_equal(getattr(original, field), getattr(native, field)):
            raise ValueError(f"native spectrum {field} differs from raw")

    table = pl.read_parquet(pack / "table.parquet")
    ids = (*IDS, "mkey", "is_true")
    if not table.select(ids).sort(IDS).equals(pl.read_parquet(panel, columns=ids).sort(IDS)):
        raise ValueError("packed H1 candidates differ from the registered H1 roster")
    archive = pl.read_parquet(data / ARCHIVE, columns=[*IDS, "query_mass", "formula", "omni_total"])
    joined = table.join(archive, on=IDS, validate="1:1")
    if joined.height != table.height:
        raise ValueError("archived Kin2 rows do not cover the packed H1 candidates")
    selected = select_comparators(joined)
    if selected.filter(pl.col("formula").is_null() | pl.col("query_mass").is_null()).height:
        raise ValueError("counterpart H1 archive does not identify selected formula and neutral masses")
    instances = (selected.join(queries.select("qid", "spectra"), on="qid", validate="m:1")
                 .explode("spectra", empty_as_null=False).rename({"spectra": "spectrum"}))
    graph = Drawings(pack / "packed")
    scan_ids = instances["spectrum"].to_numpy()
    adduct = [original.adducts.names[i] for i in original.adduct_id[scan_ids]]
    physical = {}
    for s, scan in enumerate(original.meta["adduct"]):
        mz, intensity = original.peaks(s)
        if int(native.off[s + 1] - native.off[s]) != min(kinetics.MAX_PEAKS, len(mz)):
            raise ValueError(f"unexpected frozen native peak cap at scan {s}")
        physical[s] = {"adduct": scan, "mz": mz, "intensity": intensity,
                       "kept": native_peak_mask(mz, intensity, native, s)}
    if adduct != instances.with_columns(pl.col("spectrum").replace_strict(
            {i: s["adduct"] for i, s in physical.items()}).alias("adduct"))["adduct"].to_list():
        raise ValueError("kinetic adduct vocabulary and raw recorded labels disagree")

    with np.load(pack / "edges.npz", allow_pickle=False) as archive_edges:
        edge_keys, edge_total = (archive_edges[key] for key in ("keys", "edges"))
    requested = keys_of(instances["row"], instances["spectrum"])
    positions = np.searchsorted(edge_keys, requested)
    if np.any(positions >= len(edge_keys)) or not np.array_equal(edge_keys[positions], requested):
        raise ValueError("the registered H1 edge ledger does not cover the selected instances")
    ledger = {int(key): int(n) for key, n in zip(requested, edge_total[positions], strict=True)}
    names = tuple(original.adducts.names)
    chemistry = kinetics.adduct_tables(names)
    scans = [row | physical[row["spectrum"]] for row in instances.iter_rows(named=True)]
    rows, peak_tables = [], []
    for i in range(0, len(scans), BATCH):
        measurements, peak_table = compare(scans[i:i + BATCH], graph, native, chemistry, ledger)
        rows.extend(measurements)
        peak_tables.append(peak_table)

    files = [pack / child for child in ("count.json", "build.json", "table.parquet", "queries.parquet", "edges.npz",
                                         "packed/packed.json")]
    files += [query_file, panel, data / ARCHIVE, *graph.paths, *sorted((pack / "spectra").glob("*.npy")),
              *[raw / child for child in ("meta.parquet", "adducts.txt", "ce.npy", "mz.npy", "intensity.npy", "peak_off.npy")]]
    qpanel = queries.select("qid", "mol_id", "spectra").join(
        archive.select("qid", "query_mass").unique(), on="qid", validate="1:1"
    ).join(
        selected.filter(pl.col("role") == "truth").select("qid", truth_row="row"),
        on="qid", how="left", validate="1:1",
    )
    summary = {
        "panel_queries": len(qpanel), "native_raw_scans": len(original),
        "truth_flagged_rows": table.filter("is_true").height,
        "truth_flagged_queries": table.filter("is_true")["qid"].n_unique(),
        "truth_geometry_queries": selected.filter(pl.col("role") == "truth").height,
        "paired_rival_queries": selected.filter(pl.col("role") == "kin2_rival").height,
        "truth_geometry_unavailable_qids": qpanel.filter(pl.col("truth_row").is_null())["qid"].to_list(),
        "native_edge_totals_verified": len(scans), "raw_peaks_matched_against": int(sum(len(s["mz"]) for s in scans)),
    }
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        stage = Path(tmp) / "read"
        stage.mkdir()
        pl.DataFrame(rows).write_parquet(stage / "instances.parquet")
        qpanel.write_parquet(stage / "queries.parquet")
        pl.concat(peak_tables).write_parquet(stage / "peaks.parquet")
        receipt.write(stage / "manifest.json", {
            "format": "iso-rag-h1-kinetic-physics-v2", "summary": summary,
            "inputs": {str(path.relative_to(data)): receipt.file_digest(path) for path in files},
            "outputs": {name: receipt.file_digest(stage / name) for name in ("instances.parquet", "queries.parquet", "peaks.parquet")},
            "source": receipt.source_digests(), "match_ppm": MATCH_PPM, "match_abs_da": MATCH_ABS,
            "tight_match_ppm": TIGHT_MATCH_PPM, "tight_match_abs_da": TIGHT_MATCH_ABS,
            "scope": "Native graph-formula edge geometry, no learned intensities or ranking refit. "
                     "The physical tight core filters native edge residuals without changing precursor validity. "
                     "Loss-frame matches subtract the measured minus theoretical precursor error from observed ions. "
                     "Free-carrier matches are exact mono masses and give no candidate-specific evidence.",
        })
        stage.rename(out)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(grant(), 2))
    with usage.Scope() as scope:
        print(run(args.data, args.out))
    print(scope.report())


if __name__ == "__main__":
    main()
