"""Read shared and candidate-exclusive product support without fitting or resynthesis."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.forward.data import I_H, I_O, MATCH_ABS, MATCH_PPM, N_LOSS, item_table
from casmi.forward.refit import signed
from casmi.forward.resident_data import sealed_stamp
from casmi.spectra import SpectrumStore

WIDE = Path("tmp/iso_rag_20261125/wide-donors")
VERIFIER = Path("tmp/verifier_20261122/np500")
CASE_COLUMNS = ("qid", "winner_ik14", "winner_key")
PARTS = ("truth_only", "rival_only", "shared", "unexplained")
TIGHT_PPM, TIGHT_ABS = 5., .001
BRIGHT_SHARE = .05


def _raw_to_packed(mz: np.ndarray, intensity: np.ndarray, target_mz: np.ndarray,
                   target_weight: np.ndarray) -> np.ndarray:
    """Rebind packed peaks to raw linear TIC using the native top-intensity rule."""
    n = len(target_mz)
    if len(mz) != len(intensity) or not 0 < n <= len(mz):
        raise ValueError("packed peak count is inconsistent with its raw acquisition")
    take = np.arange(len(mz))
    if n < len(mz):
        take = np.sort(np.argpartition(-intensity, n)[:n])
    sqrt = np.sqrt(intensity[take].astype(np.float64))
    if (not np.array_equal(mz[take], target_mz)
            or not np.array_equal(target_weight, (sqrt / sqrt.sum()).astype(np.float32))):
        raise ValueError("packed peak coordinates or native weights disagree with raw data")
    kept = np.zeros(len(mz), dtype=bool)
    kept[take] = True
    return kept


def _support(products: np.ndarray, mz: np.ndarray, precursor: float, ppm: float, absolute: float) -> np.ndarray:
    """Range-existence check on sorted monoisotopic items with the native precursor cap."""
    cap = precursor + max(precursor * MATCH_PPM * 1.e-6, MATCH_ABS)
    tol = np.maximum(mz * ppm * 1.e-6, absolute)
    left = products.searchsorted(mz - tol)
    right = products.searchsorted(np.minimum(mz + tol, cap), side="right")
    return left < right


def _parts(t: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, ...]:
    return t & ~r, r & ~t, t & r, ~(t | r)


def _ion_lattice(pack: PackedStore, row: int, charge: int, carrier_mass: float, carrier_h: int) -> np.ndarray:
    formula, mass = pack.formula_table(row)
    mz, ok = item_table(mass, formula[:, I_H], formula[:, I_O], charge, carrier_mass, carrier_h, N_LOSS - 1)
    return np.unique(mz[ok])


def _geometry(panel, data: Path) -> tuple[Path, Path, list[Path]]:
    if panel.name.startswith("np500-table"):
        label = "table_perm" if panel.name.endswith("_perm") else "table"
        root = data / VERIFIER / label
        files = [root / name for name in ("build.json", "count.json", "table.parquet", "queries.parquet")]
        candidates = pl.scan_parquet(root / "table.parquet").select("qid", "ik14", "row", "formula", "ok")
        bags = pl.read_parquet(root / "queries.parquet", columns=["qid", "spectra"])
        pack, spectra = root / "packed", root / "spectra"
        # The native count receipt locks the build and adduct vocabulary.
        basis = json.loads((root / "count.json").read_text())["basis"]
        if (receipt.file_digest(root / "build.json")["sha256"] != basis["build"]
                or (panel.spectra / "adducts.txt").read_text().splitlines() != basis["adducts"]):
            raise ValueError(f"{panel.name}: historical count refers to a different packed release")
    else:
        tag = "w1" if panel.name == "w1-disjoint" else panel.name
        root = data / WIDE / f"{tag}-input"
        path = root / "input.json"
        seal = json.loads(path.read_text())
        if seal["format"] != "iso-rag-input-v1":
            raise ValueError(f"{panel.name}: the packed binding is not a native IsoFormer input")
        stores = seal["stores"]
        pack = root / stores["graph"]["path"]
        spectra = root / stores["packed"]["path"]
        raw = root / stores["query_store"]["path"]
        if raw.resolve() != panel.spectra.resolve():
            raise ValueError(f"{panel.name}: packed spectra refer to another acquisition store")
        files = [path, signed(pack / "packed.json", stores["graph"]["files"]["packed.json"])]
        paths = {}
        for role in ("bags", "candidates"):
            item = seal["tables"][role]
            paths[role] = signed(root / item["path"], item["digest"])
            files.append(paths[role])
        for name in ("off.npy", "mz.npy", "w.npy"):
            files.append(signed(spectra / name, stores["packed"]["files"][name]))
        cols = ("bag_id", "qid", "ik14", "row", "formula", "ok")
        candidates = pl.scan_parquet(paths["candidates"]).select(*cols)
        bags = (pl.read_parquet(paths["bags"], columns=["bag_id", "spectra"])
                .join(panel.queries.select("qid", "bag_id"), on="bag_id", how="semi")
                .join(panel.queries.select("qid", "bag_id"), on="bag_id", validate="1:1").select("qid", "spectra"))
    expected = panel.queries.select("qid", "spectra").sort("qid")
    actual = bags.cast(expected.schema).sort("qid")
    if not actual.equals(expected):
        raise ValueError(f"{panel.name}: physical diagnostic bags differ from the signed ranking read")
    identity = ("qid", "ik14") if panel.name.startswith("np500-table") else ("bag_id", "qid", "ik14")
    cols = (*identity, "row", "formula", "ok")
    expected = panel.rows.select(*cols).sort(identity)
    actual = (candidates.cast(expected.schema)
              .join(expected.lazy().select(identity), on=identity, how="semi")
              .collect().sort(identity))
    if not actual.equals(expected):
        raise ValueError(f"{panel.name}: scorer endpoints use different packed drawing coordinates")
    return pack, spectra, files + [pack / "packed.json", panel.spectra / "meta.parquet", panel.spectra / "adducts.txt"]


def _read_spectrum(raw: SpectrumStore, packed: PackedSpectra, scan: int) -> tuple[np.ndarray, ...] | None:
    if not packed.kept[scan]:
        return None
    precursor = float(raw.precursor_mz[scan])
    if not np.isfinite(precursor) or precursor <= 1.:
        return None
    if (raw.adduct_id[scan] != packed.adduct_id[scan]
            or precursor != float(packed.precursor_mz[scan])):
        raise ValueError(f"raw acquisition {scan} and packed condition do not match")
    charge = int(packed.charge[scan])
    if abs(charge) != 1:
        return None
    a, b = packed.off[scan:scan + 2]
    mz, intensity = raw.peaks(scan)
    if a == b:
        return None
    kept = _raw_to_packed(mz, intensity, packed.mz[a:b], packed.w[a:b])
    product = ((mz > 1.) & (mz < precursor - max(precursor * MATCH_PPM * 1.e-6, MATCH_ABS))
               & np.isfinite(mz) & np.isfinite(intensity) & (intensity > 0.))
    if not (kept & product).any():
        return None
    return mz[product], intensity[product].astype(np.float64), kept[product]


def _peak_class(truth_only: int, rival_only: int, shared: int) -> str:
    if truth_only or rival_only:
        return ("both_exclusive" if rival_only else "truth_exclusive") if truth_only else "rival_exclusive"
    return "shared_only" if shared else "no_lattice_support"


def _aggregate(scans: list[tuple[np.ndarray, ...]]) -> dict:
    out = {}
    counts = np.zeros((2, len(PARTS)), dtype=np.int64)
    counts_raw = np.zeros_like(counts)
    linear = np.zeros((2, len(PARTS)), dtype=np.float64)
    linear_raw = np.zeros_like(linear)
    bright = np.zeros((2, 2), dtype=bool)
    kept_tic = 0.
    for intensity, kept, left, right, left_tight, right_tight in scans:
        raw_weight = intensity / intensity.sum()
        retained = intensity[kept]
        weight = retained / retained.sum()
        kept_tic += raw_weight[kept].sum()
        for j, (t, r) in enumerate(((left, right), (left_tight, right_tight))):
            for i, category in enumerate(_parts(t, r)):
                seen = category[kept]
                counts[j, i] += np.count_nonzero(seen)
                counts_raw[j, i] += np.count_nonzero(category)
                linear[j, i] += weight[seen].sum()
                linear_raw[j, i] += raw_weight[category].sum()
                if i < 2:
                    bright[j, i] |= bool(np.any(retained[seen] >= BRIGHT_SHARE * retained.max()))
    for j, prefix in enumerate(("", "tight_")):
        for i, name in enumerate(PARTS):
            out[prefix + name + "_peaks"] = int(counts[j, i])
            out[prefix + name + "_raw_peaks"] = int(counts_raw[j, i])
            out[prefix + name + "_tic"] = float(linear[j, i] / len(scans))
            out[prefix + name + "_raw_tic"] = float(linear_raw[j, i] / len(scans))
            if i < 2:
                out[prefix + name + "_bright"] = bool(bright[j, i])
        out[prefix + "peak_class"] = _peak_class(*counts[j, :3])
    out["retained_product_tic"] = kept_tic / len(scans)
    return out


MEASURED_SCHEMA = {
    **{f"{prefix}{name}_{kind}": pl.Int64 if kind.endswith("peaks") else pl.Float64
       for prefix in ("", "tight_") for name in PARTS for kind in ("peaks", "raw_peaks", "tic", "raw_tic")},
    **{f"{prefix}{name}_bright": pl.Boolean
       for prefix in ("", "tight_") for name in PARTS[:2]},
    "peak_class": pl.String, "tight_peak_class": pl.String, "retained_product_tic": pl.Float64,
}


def physics(panel, cases: pl.DataFrame, data: Path) -> tuple[pl.DataFrame, dict, list[Path]]:
    """Return one geometric autopsy row per named truth/blocker comparison.

    Partitions measured product TIC over broad and tight signed mass windows.
    Equal mean over physical acquisitions prevents high-scale scans from
    controlling the bag. Missing endpoints or unsupported packs abstain.
    """
    if not set(CASE_COLUMNS) <= set(cases.columns):
        raise ValueError(f"expected case endpoint columns {CASE_COLUMNS}")
    pack_path, spec_path, inputs = _geometry(panel, data)
    pack = PackedStore(pack_path)
    packed = PackedSpectra.load(spec_path)
    raw = SpectrumStore(panel.spectra)
    if len(raw) != len(packed.kept):
        raise ValueError("packed geometry does not cover the raw acquisition address space")
    valid_pack = (np.diff(pack.formula_off) > 0) & (pack.status != 2)
    scope = panel.queries.select("qid", "spectra", "truth_key")
    if cases.join(scope, on="qid", how="anti").height:
        raise ValueError("physical probe contains queries outside the frozen panel")
    candidate = panel.rows.select("qid", "ik14", "key", "row", "formula", "ok", "is_true")
    truth = (candidate.filter("is_true").sort("qid", "ok", "ik14", descending=[False, True, False])
             .unique("qid", keep="first").select("qid", truth_row="row", truth_formula="formula", truth_ok="ok"))
    rivals = candidate.select("qid", winner_ik14="ik14", winner_key="key",
                              rival_row="row", rival_formula="formula", rival_ok="ok")
    targets = (cases.select(CASE_COLUMNS).unique(maintain_order=True).join(scope, on="qid", validate="m:1")
               .join(truth, on="qid", how="left", validate="m:1")
               .join(rivals, on=CASE_COLUMNS, how="left", validate="m:1"))
    if targets.filter(pl.col("winner_key") == pl.col("truth_key")).height:
        raise ValueError("a selected blocker has the truth metric key")
    conditions: dict[int, int] = {}
    lattice = lru_cache(maxsize=128)(lambda row, carrier: _ion_lattice(
        pack, row, int(packed.charge[carrier]), float(packed.carrier_mass[carrier]), int(packed.carrier_h[carrier])
    ))
    response = []
    for group in targets.partition_by("qid", maintain_order=True):
        ids = group["spectra"][0]
        if len(ids) != len(set(ids)) or any(s < 0 or s >= len(raw) for s in ids):
            raise ValueError("signed physical acquisitions must have unique in-bounds ordinals")
        scans = {}
        for s in ids:
            value = _read_spectrum(raw, packed, s)
            if value is not None:
                scans[s] = value
                conditions.setdefault(int(packed.adduct_id[s]), s)
        cache = {}

        def supports(row: int, scan: int) -> tuple[np.ndarray, ...]:
            key = row, scan
            if key not in cache:
                mz = scans[scan][0]
                # Group lattice by carrier chemistry shared by scans of this bag.
                carrier = conditions[int(packed.adduct_id[scan])]
                ions = lattice(row, carrier)
                precursor = packed.precursor_mz[scan]
                cache[key] = (_support(ions, mz, precursor, MATCH_PPM, MATCH_ABS),
                              _support(ions, mz, precursor, TIGHT_PPM, TIGHT_ABS))
            return cache[key]

        for target in group.iter_rows(named=True):
            out = {column: target[column] for column in CASE_COLUMNS}
            t, r = target["truth_row"], target["rival_row"]
            status = "ok"
            if t is None:
                status = "truth_outside_native"
            elif r is None:
                status = "rival_outside_native"
            elif not target["truth_ok"] or not 0 <= t < len(valid_pack) or not valid_pack[t]:
                status = "truth_pack_unsupported"
            elif not target["rival_ok"] or not 0 <= r < len(valid_pack) or not valid_pack[r]:
                status = "rival_pack_unsupported"
            elif not scans:
                status = "no_packed_product_scans"
            else:
                observed = []
                for s, (_, intensity, kept) in scans.items():
                    tl, tt = supports(t, s)
                    rl, rt = supports(r, s)
                    observed.append((intensity, kept, tl, rl, tt, rt))
                out.update(_aggregate(observed))
            out.update(physics_status=status, n_scans=len(ids), n_physics_scans=len(scans),
                       truth_frag_status=int(pack.status[t]) if t is not None and 0 <= t < len(pack) else None,
                       rival_frag_status=int(pack.status[r]) if r is not None and 0 <= r < len(pack) else None,
                       same_formula=(target["truth_formula"] == target["rival_formula"]) if t is not None and r is not None else None)
            response.append(out)
    schema = {**{x: cases.schema[x] for x in CASE_COLUMNS}, "physics_status": pl.String,
              "n_scans": pl.Int64, "n_physics_scans": pl.Int64, "same_formula": pl.Boolean,
              "truth_frag_status": pl.Int64, "rival_frag_status": pl.Int64, **MEASURED_SCHEMA}
    table = pl.DataFrame(response, schema=schema)
    output = cases.join(table, on=CASE_COLUMNS, validate="m:1", nulls_equal=True, maintain_order="left")
    bin_fields = ["formula_off.npy", "formulas.npy", "formula_mass.npy", "status.npy"]
    audit = {
        "case_rows": len(cases), "distinct_pairs": len(table),
        "support": dict(table.group_by("physics_status").len().iter_rows()),
        "match_rule": "archived monoisotopic H/water/carrier items; precursor excluded; no learned intensities or isotopes",
        "broad_ppm": MATCH_PPM, "broad_abs": MATCH_ABS, "tight_ppm": TIGHT_PPM, "tight_abs": TIGHT_ABS,
        "brightness_fraction": BRIGHT_SHARE,
        "array_binding": {n: sealed_stamp(pack_path / n) for n in bin_fields} | {
            "packed/" + n: sealed_stamp(spec_path / n) for n in ("mz.npy", "w.npy", "off.npy")},
    }
    return output, audit, sorted(set(inputs))
