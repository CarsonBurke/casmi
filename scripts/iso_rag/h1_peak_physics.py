"""Audit measured acquisition, peak selection, and formula annotation on frozen H1."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.batchbuf import views
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, parse_adduct
from casmi.e2s.kpack import PackedSpectra
from casmi.inverse.annotate import (
    A_ERR,
    A_KIND,
    A_MATCHED,
    A_MATCHES,
    KIND_CARRIER,
    MAX_MATCHES,
    N_ANN,
    TOL_ABS,
    TOL_PPM,
    annotate,
    formula_counts,
    ion_deltas,
)
from casmi.isoformer.data import precompute_peak_bag_cpu
from casmi.omni.contracts import OmniShape
from casmi.omni.data import write_slots
from casmi.omni.startup import file_identity
from casmi.spectra import SpectrumStore
from scripts.iso_unified.evaluate import signed
from scripts.omni_np.evaluate import H1, H1_DOMINANT_ADDUCTS, SIMDATA, acquisitions_match, frozen_panel

PACK = Path("tmp/omni_np_20261124/eval/h1")
EVAL = Path("tmp/iso_unified_20261124/eval/h1-full")
EVIDENCE = Path("tmp/iso_unified_20261124/scorer-input-v2/h1-full/evidence.json")
SPECTRA = H1 / "tree/data/test/spectra_store"
ARCHIVE = H1 / "stage2/3308800-0.parquet"
P_MAX = 160
S_MAX = 12
RELAXED_P_MAX = 256
PACK_CAP = 128


def raw_packed_ordinals(mz: np.ndarray, intensity: np.ndarray, packed_mz: np.ndarray, packed_w: np.ndarray) -> np.ndarray:
    """Replay PackedSpectra._peaks' index choice and verify the signed m/z and weight bytes."""
    if len(mz) > PACK_CAP:
        rows = np.sort(np.argpartition(-intensity, PACK_CAP)[:PACK_CAP])
    else:
        rows = np.arange(len(mz))
    if not len(rows):
        raise ValueError("a readable H1 acquisition has no peaks")
    weight = intensity[rows].astype(np.float32).astype(np.float64) ** 0.5
    expected = (weight / weight.sum()).astype(np.float32)
    if not np.array_equal(mz[rows], packed_mz) or not np.array_equal(expected, packed_w):
        raise ValueError("packed H1 peaks differ from the top-128 native physical replay")
    return rows


def annotate_scan(formula: np.ndarray, mz: np.ndarray, charge: int, carrier_mass: float,
                  precursor_mz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read exact annotation fields and the availability of the two allowed ion modes."""
    deltas = ion_deltas(1 if charge >= 0 else -1, carrier_mass)
    all_mz = np.r_[mz, precursor_mz].astype(np.float64, copy=False)
    total = np.zeros((len(all_mz), N_ANN), np.int16)
    annotate(formula, all_mz, deltas, total)
    if not np.isfinite(deltas[1]):
        return total, total[:, A_MATCHED] > 0, np.zeros(len(total), dtype=bool)
    isolated = []
    for mode in range(2):
        shift = np.full(2, np.nan)
        shift[mode] = deltas[mode]
        out = np.zeros_like(total)
        annotate(formula, all_mz, shift, out)
        isolated.append(out[:, A_MATCHED] > 0)
    if not np.array_equal(total[:, A_MATCHED] > 0, isolated[0] | isolated[1]):
        raise ValueError("isolated ion modes disagree with the shared formula annotator")
    return total, *isolated


def selection(sp: PackedSpectra, bags: list[list[int]], formulas: np.ndarray, carrier: np.ndarray) -> dict:
    """Run the scorer's own collation and peak selection with one formula-only cell per owner."""
    sizes = np.array(list(map(len, bags)), np.int64)
    scans = np.concatenate(bags).astype(np.int64)
    nq, ns = len(bags), len(scans)
    npk = int(np.diff(sp.off)[scans].sum())
    sh = OmniShape(
        rows=1, row_len=1, chunks=1, chunk_len=1, mols=nq, atoms=1, bonds=1,
        formulas=nq, frags=1, codes=1, uspectra=ns, upeaks=npk, spectra=ns + 1,
        item_rows=1, pairs=1, peaks=npk + 1, edges=1, units=nq, cands=1, queries=nq,
    )
    layout, size = sh.layout()
    buffer = np.zeros(size, np.uint8)
    v = views(buffer, layout)
    v["n"][:] = (nq, ns)
    v["q_n"][:] = 1
    v["q_query"][:] = v["q_mol"][:] = np.arange(nq)
    v["m_formulas"][:] = 1
    v["formulas"][:] = formulas
    slots = write_slots(v, sp, scans, np.repeat(np.arange(nq), sizes), nq, sh)
    if not np.array_equal(slots, scans):
        raise ValueError("native H1 collation changed physical acquisition order")
    result = {}
    for name, p_max, s_max in (
        ("p160", P_MAX, S_MAX), ("p256", RELAXED_P_MAX, S_MAX), ("all_scans_p160", P_MAX, int(sizes.max())),
    ):
        native = name == "p160"
        pre = precompute_peak_bag_cpu(
            torch.from_numpy(buffer), sh, p_max=p_max, s_max=s_max,
            compute_ann=native, adduct_carrier=carrier, layout=layout,
        )
        valid = pre.bag_valid.numpy()
        b, p = np.where(valid)
        scan_slots = pre.scan_slot.numpy()
        scan_groups = slots[scan_slots[pre.scan_valid.numpy()]]
        scan = slots[scan_slots[b, pre.bag_scan_idx.numpy()[b, p]]]
        local = pre.bag_local_pos.numpy()[b, p]
        ids = sp.off[scan] + local
        kept = np.zeros(len(sp.mz), bool)
        kept[ids] = True
        used_scans = np.zeros(len(sp.kept), bool)
        used_scans[scan_groups] = True
        if not np.array_equal(slots[pre.all_slot.numpy()[pre.all_valid.numpy()]], slots):
            raise ValueError("the native all-scan likelihood lanes changed")
        result[name] = {"kept": kept, "scan": used_scans}
        if native:
            result[name] |= {"native_ids": ids, "native_ann": pre.ann_table.numpy()[pre.cand_ann_idx.numpy()[b, 0, p]]}
    return result


def inputs(data: Path) -> tuple[SpectrumStore, PackedSpectra, pl.DataFrame, np.ndarray, dict]:
    root = data / PACK
    native = data / EVAL
    ev_path = data / EVIDENCE
    ev = json.loads(ev_path.read_text())
    protocol = native / "eval.json"
    signed(protocol, ev["slate"])
    frozen = json.loads(protocol.read_text())
    bags_path = signed(native / "bags.parquet", frozen["outputs"]["bags.parquet"])
    panel_path, query_path = frozen_panel(data / SIMDATA / "h1-compact")
    table_path = signed(root / "table.parquet", frozen["inputs"]["packed_rows"])
    pack_queries = signed(root / "queries.parquet", frozen["inputs"]["packed_queries"])
    archive = signed(data / ARCHIVE, frozen["inputs"]["stage2"])
    raw_path = data / SPECTRA
    raw_meta = signed(raw_path / "meta.parquet", frozen["inputs"]["spectrum_metadata"])
    for role, value in ev["table_files"].items():
        if role.startswith(("spectra/", "packed/formula")) and file_identity(root / role) != value:
            raise ValueError(f"native H1 evidence changed: {role}")
    raw = SpectrumStore(raw_path)
    sp = PackedSpectra.load(root / "spectra")
    bag_columns = ["qid", "mol_id", "spectra", "truth_key", "truth_formula", "mass", "bag_has_truth"]
    bags = pl.read_parquet(bags_path).filter(pl.col("variant") == "primary").select(bag_columns).sort("qid")
    native_q = acquisitions_match(pl.read_parquet(query_path), pl.read_parquet(pack_queries), raw_path)
    if len(bags) != 154 or not bags.select("qid", "spectra").equals(native_q):
        raise ValueError("native H1 bags differ from the signed physical acquisition roster")
    scan_ids = np.concatenate(bags["spectra"].to_list())
    expected_owners = np.repeat(bags["mol_id"].to_numpy(), bags["spectra"].list.len().to_numpy())
    if len(scan_ids) != 1997 or not np.array_equal(np.sort(scan_ids), np.arange(len(raw))):
        raise ValueError("H1 physical acquisition denominator changed")
    if not np.array_equal(raw.mol_id[scan_ids], expected_owners):
        raise ValueError("a frozen H1 scan belongs to a different owner")
    packed_rows = pl.read_parquet(table_path)
    candidate_columns = ["qid", "ik14", "mkey", "is_true"]
    if len(packed_rows) != 76_600 or not packed_rows.select(candidate_columns).sort("qid", "ik14").equals(
        pl.read_parquet(panel_path, columns=candidate_columns).sort("qid", "ik14")
    ):
        raise ValueError("H1 candidate rows differ from the signed roster")
    reached = (packed_rows.filter(pl.col("is_true") & pl.col("ok"))
               .join(bags.select("qid", "truth_key"), on="qid", validate="m:1"))
    if reached.filter(pl.col("mkey") != pl.col("truth_key")).height:
        raise ValueError("H1 native truth candidate was assigned the wrong metric key")
    scores = pl.read_parquet(archive, columns=["qid", "ik14", "query_mass", "omni_total"])
    masses = scores.select("qid", "query_mass").unique()
    bags = bags.join(masses, on="qid", validate="1:1", maintain_order="left")
    reached = reached.join(scores.select("qid", "ik14", "omni_total"), on=["qid", "ik14"],
                           how="left", validate="1:1").with_columns(
        kin2_sort=pl.when(pl.col("omni_total").is_finite()).then("omni_total").otherwise(None)
    ).sort(["qid", "kin2_sort", "ik14", "row"], descending=[False, True, False, False], nulls_last=True)
    if len(bags) != 154 or not bags["query_mass"].is_finite().all():
        raise ValueError("H1 neutral-mass archive changed")
    truth_f = formula_counts(bags["truth_formula"].to_list())
    if (truth_f.sum(axis=1) <= 0).any():
        raise ValueError("a measured H1 formula uses unsupported elements")
    off = np.load(root / "packed/formula_off.npy", mmap_mode="r")
    table = np.load(root / "packed/formulas.npy", mmap_mode="r")
    projections = {}
    for qid, group in reached.group_by("qid"):
        rows = group["row"].unique(maintain_order=True).to_numpy()
        forms = [(int(r), table[off[r] : off[r + 1]].max(axis=0)) for r in rows]
        projections[qid[0]] = forms
    model_f, candidates, alternatives, chosen_rows = truth_f.copy(), [], [], []
    for index, qid in enumerate(bags["qid"]):
        forms = projections.get(qid, [])
        if forms:
            model_f[index] = forms[0][1]
        chosen_rows.append(forms[0][0] if forms else None)
        candidates.append(len(forms))
        alternatives.append(len({f.tobytes() for _, f in forms}))
    assert_reached = bags["bag_has_truth"].to_numpy()
    if not np.array_equal(np.asarray(candidates) > 0, assert_reached):
        raise ValueError("true-key candidate presence differs between native H1 releases")
    bags = bags.with_columns(
        pl.Series("packed_truth_drawings", candidates, dtype=pl.UInt16),
        pl.Series("truth_row", chosen_rows, dtype=pl.Int64),
        pl.Series("packed_truth_formulas", alternatives, dtype=pl.UInt16),
        max_formula_mass=model_f @ ELEMENT_MASSES,
        formula_matches_truth=(model_f == truth_f).all(axis=1),
    )
    bindings = {"protocol": protocol, "bags": bags_path, "panel": panel_path, "registered_queries": query_path,
                "native_queries": pack_queries, "native_table": table_path, "kin2_archive": archive, "evidence": ev_path,
                "store_meta": raw_meta, "raw_peaks": [raw_path / f for f in ("mz.npy", "intensity.npy", "peak_off.npy",
                                                                            "ce.npy", "adducts.txt")],
                "native_peak_files": sorted((root / "spectra").glob("*.npy"))}
    return raw, sp, bags, model_f, bindings


def audit(raw: SpectrumStore, sp: PackedSpectra, bags: pl.DataFrame, formulas: np.ndarray) -> tuple:
    plans = selection(sp, bags["spectra"].to_list(), formulas, raw.adducts.carrier_mass)
    primary = plans["p160"]
    neutral_columns = ["qid", "truth_key", "truth_formula", "mass", "query_mass", "bag_has_truth",
                       "max_formula_mass", "formula_matches_truth", "truth_row", "packed_truth_drawings", "packed_truth_formulas"]
    peaks, scans, query_rows = [], [], []
    native_gold = np.zeros((len(sp.mz), N_ANN + 2), np.int16)
    dtype = {"qid": pl.UInt32, "scan": pl.UInt32, "raw_pos": pl.UInt16, "packed_pos": pl.Int32,
             "rank": pl.UInt16, "packed_rank": pl.Int32, "annotation_matches": pl.UInt16}
    h_idx = ELEMENT_INDEX["H"]
    heavy_indices = np.arange(len(ELEMENT_MASSES)) != h_idx
    for i, row in enumerate(bags.iter_rows(named=True)):
        scan_ids = row["spectra"]
        modes = [raw.adducts.names[int(sp.adduct_id[s])] for s in scan_ids]
        modal = Counter(modes).most_common(1)[0][0]
        common = {name: row[name] for name in neutral_columns} | {
            "modal_adduct": modal, "heavy": row["query_mass"] >= 550, "minor": modal not in H1_DOMINANT_ADDUCTS,
            "heavy_formula_combinations": int(np.prod(formulas[i, heavy_indices].astype(np.int64) + 1)),
        }
        query_rows.append(common)
        for s, adduct in zip(scan_ids, modes, strict=True):
            start, end = sp.off[s : s + 2]
            sl = slice(start, end)
            mz, intensity = raw.peaks(s)
            packed_pos = raw_packed_ordinals(mz, intensity, sp.mz[sl], sp.w[sl])
            weights = intensity.astype(np.float64) ** 0.5
            weights /= weights.sum()
            rank = np.empty(len(mz), np.int64)
            rank[np.argsort(-intensity, kind="stable")] = np.arange(len(mz))
            p_rank = np.full(len(mz), -1, np.int64)
            p_rank[packed_pos[np.argsort(-sp.w[sl], kind="stable")]] = np.arange(end - start)
            p_index = np.full(len(mz), -1, np.int32)
            p_index[packed_pos] = np.arange(end - start)
            carrier_mass = float(sp.carrier_mass[s])
            charge = int(sp.charge[s])
            if adduct != raw.adducts.names[int(raw.adduct_id[s])] or raw.precursor_mz[s] != sp.precursor_mz[s]:
                raise ValueError("packed H1 conditions changed")
            pmz = float(sp.precursor_mz[s])
            annotation, prot, carrier = annotate_scan(formulas[i].astype(np.int64), mz, charge, carrier_mass, pmz)
            prec_matches, prec_error = annotation[-1, [A_MATCHED, A_ERR]]
            native_gold[sl, :N_ANN] = annotation[packed_pos]
            native_gold[sl, N_ANN:] = (prec_matches, prec_error)
            values = {name: bool(item["scan"][s]) for name, item in plans.items()}
            retained = {}
            for name, plan in plans.items():
                mask = np.zeros(len(mz), bool)
                mask[packed_pos] = plan["kept"][sl]
                retained[f"keep_{name}"] = mask
            parsed = parse_adduct(adduct)
            if parsed is None or parsed.charge != charge or parsed.n_mol != 1:
                raise ValueError(f"unsupported adduct entered H1 readable store: {adduct}")
            # Full candidate mass under the original precursor stoichiometry, including recorded water losses.
            calc_pmz = parsed.ion_mz(float(row["max_formula_mass"]))
            ce = sp.ce[s][np.isfinite(sp.ce[s])]
            scans.append({"qid": row["qid"], "scan": s, "adduct": adduct, "precursor_mz": pmz,
                          "ce_mean": float(ce.mean()) if len(ce) else None, "n_peaks_raw": len(mz),
                          "n_peaks_packed": int(end - start), "charge": charge,
                          "precursor_annotated": bool(prec_matches), "precursor_error_tenth_ppm": int(prec_error),
                          "precursor_proton_supported": bool(prot[-1]), "precursor_carrier_supported": bool(carrier[-1]),
                          "intact_precursor_error_ppm": (pmz - calc_pmz) / pmz * 1e6,
                          **{f"scan_{k}": v for k, v in values.items()}})
            annotated = annotation[:-1, A_MATCHED] > 0
            peaks.append(pl.DataFrame({
                "qid": row["qid"], "scan": s, "raw_pos": np.arange(len(mz)), "packed_pos": p_index,
                "mz": mz, "intensity": intensity, "raw_weight": weights, "rank": rank, "packed_rank": p_rank,
                "matched": annotated, "proton_supported": prot[:-1], "carrier_supported": carrier[:-1],
                "winning_carrier": annotated & (annotation[:-1, A_KIND] == KIND_CARRIER),
                "annotation_matches": annotation[:-1, A_MATCHES],
                "annotation_error_tenth_ppm": annotation[:-1, A_ERR],
                **retained,
            }, schema_overrides=dtype))
    if not np.array_equal(native_gold[primary["native_ids"]], primary["native_ann"]):
        raise ValueError("full-scan formula projection differs from exact Stage 3 cells at retained coordinates")
    return (pl.DataFrame(query_rows, schema_overrides={"qid": pl.UInt32}), pl.DataFrame(scans, schema_overrides=dtype),
            pl.concat(peaks), plans)


def query_rollup(queries: pl.DataFrame, peaks: pl.DataFrame) -> pl.DataFrame:
    valid = {
        "raw": pl.lit(True), "packed": pl.col("packed_pos") >= 0, "p160": pl.col("keep_p160"),
        "p256": pl.col("keep_p256"), "all_scans_p160": pl.col("keep_all_scans_p160"),
    }
    features = {
        "annotated": pl.col("matched"), "unannotated": ~pl.col("matched"),
        "proton_only": pl.col("proton_supported") & ~pl.col("carrier_supported"),
        "carrier_only": pl.col("carrier_supported") & ~pl.col("proton_supported"),
        "both": pl.col("carrier_supported") & pl.col("proton_supported"),
        "ambiguous": pl.col("annotation_matches") > 1, "capped": pl.col("annotation_matches") >= MAX_MATCHES,
    }
    fields = []
    for level, flag in valid.items():
        fields.extend((flag.sum().alias(f"{level}_n"), pl.when(flag).then("raw_weight").otherwise(0.0).sum().alias(
            f"{level}_weight")))
        for kind, feature in features.items():
            fields.extend(((flag & feature).sum().alias(f"{level}_{kind}_n"),
                           pl.when(flag & feature).then("raw_weight").otherwise(0.0).sum().alias(
                               f"{level}_{kind}_weight")))
    # A scalar true literal has a length of one under GroupBy.sum.
    fields[0] = pl.len().alias("raw_n")
    return queries.join(peaks.group_by("qid").agg(fields), on="qid", validate="1:1", maintain_order="left")


def run(data: Path, out: Path) -> dict:
    raw, sp, bags, formulas, bindings = inputs(data)
    queries, scans, peaks, plans = audit(raw, sp, bags, formulas)
    rollup = query_rollup(queries, peaks)
    config = {"p_max": P_MAX, "s_max": S_MAX, "relaxed_p_max": RELAXED_P_MAX, "packed_cap_per_scan": PACK_CAP,
              "pack_weight_power": 0.5, "subformula_tol_ppm": TOL_PPM, "subformula_tol_abs_da": TOL_ABS,
              "max_matches": MAX_MATCHES}
    results = {
        "queries": len(rollup), "scans": len(scans), "raw_peaks": len(peaks), "packed_peaks": len(sp.mz),
        "formula_grounding_live_queries": rollup["bag_has_truth"].sum(),
        "formula_projection_mismatch": rollup.filter(pl.col("bag_has_truth") & ~pl.col("formula_matches_truth")).height,
        "native_cells_verified": len(plans["p160"]["native_ids"]),
        "formula_peak_comparisons_before_cutoff": int(scans.join(
            queries.select("qid", "heavy_formula_combinations"), on="qid", validate="m:1"
        ).select((pl.col("n_peaks_raw") * pl.col("heavy_formula_combinations")).sum()).item()),
    }
    for name, values in plans.items():
        results[f"{name}_peaks"] = int(values["kept"].sum())
        results[f"{name}_scans"] = int(values["scan"].sum())
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as directory:
        stage = Path(directory) / out.name
        stage.mkdir()
        outputs = {}
        for name, table in (("queries", rollup), ("scans", scans), ("peaks", peaks)):
            path = stage / f"{name}.parquet"
            table.write_parquet(path)
            outputs[path.name] = receipt.file_digest(path)
        inputs_receipt = receipt.receipt(bindings, config)
        receipt.write(stage / "manifest.json", {"format": "iso-rag-h1-peak-physics-v1", "results": results,
                                                "outputs": outputs, **inputs_receipt})
        stage.rename(out)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    with usage.Scope() as scope:
        result = run(args.data, args.out)
    print(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(scope.report(), sort_keys=True))


if __name__ == "__main__":
    main()
