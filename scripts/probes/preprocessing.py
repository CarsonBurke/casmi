"""Audit peak removal on the frozen plain-W1 listed blocker edges."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.cache import random_access
from casmi.e2s.kpack import PackedSpectra
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.forward.spectrum_subset import SpectrumSubset
from casmi.molstore import mol_cache
from casmi.receipt import file_digest
from scripts.physics.placebo_support import listed_endpoints
from scripts.physics.placement_support import TIERS, Reader

LEDGER = Path("data/tmp/rerank_20261119/listed_placebo/edges.parquet")
ROWS = Path("data/eval_lists/v1/rows.parquet")
STORE = Path("data/corpus/spectra_store")
PHYSICAL = Path("data/tmp/toys_20261119/astra/challenge_information/physical")
LIB = Path("data/library")
MASKS = ("writer_cap64", "restored_at128", "physics_cap128", "precursor_peak",
         "analog_precursor_window", "analog_floor", "analog_precentroid", "full")


def removal_masks(mz, intensity, precursor):
    """Return masks in original peak order; the analog floor is tested before centroiding."""
    top64 = np.argsort(-intensity, kind="stable")[:64]
    cap64 = np.ones(len(mz), bool)
    cap64[top64] = False
    cap128 = np.zeros(len(mz), bool)
    if len(mz) > 128:
        cap128[np.argpartition(-intensity, 128)[128:]] = True
    ceiling = mz.astype(np.float32) > precursor - 1.6
    floor = np.zeros(len(mz), bool)
    if (~ceiling).any():
        floor[~ceiling] = intensity[~ceiling] < .01 * intensity[~ceiling].max()
    precursor_peak = abs(mz - precursor) <= max(MATCH_PPM * 1e-6 * precursor, MATCH_ABS)
    return np.array([cap64, cap64 & ~cap128, cap128, precursor_peak, ceiling,
                     floor, ceiling | floor, np.ones(len(mz), bool)])


def exclusive(t, r, dropped, w):
    """Per tier, mask and direction, return exclusive peak counts and full-scan sqrt weight."""
    flags = np.stack((t & ~r, r & ~t), axis=-1)  # tier, peak, direction
    return (np.einsum("tkd,mk->tmd", flags, dropped, dtype=np.int32),
            np.einsum("tkd,mk,k->tmd", flags, dropped, w))


def graph_support(edges):
    pair_subset = listed_endpoints(edges.filter("same_formula"))
    queries = pair_subset.select("qid", "spectra").unique("qid")
    physical_ids = np.unique(queries["spectra"].explode(empty_as_null=False).to_numpy())
    vocab_hash = hashlib.sha256((STORE / "adducts.txt").read_bytes()).hexdigest()
    spectra = SpectrumSubset(STORE, physical_ids, expected_vocabulary_sha256=vocab_hash)
    admitted = (spectra.adduct_id >= 0) & spectra.high_res & np.isfinite(spectra.precursor_mz)
    admitted &= np.abs(np.asarray(spectra.adducts.charge)[np.maximum(spectra.adduct_id, 0)]) == 1
    packed = PackedSpectra.build(spectra, np.flatnonzero(admitted), max_peaks=512)
    cache = mol_cache()
    reader = Reader(cache, packed)
    exact_spellings = pl.concat([pair_subset[c] for c in ("target_smiles", "rival_smiles")]).alias("smiles").unique()
    rows = dict(cache.found(exact_spellings).iter_rows())
    shape = (edges.height, len(TIERS), len(MASKS), 2)
    counts = np.zeros(shape, np.int32)
    masses = np.zeros(shape, np.float64)
    state = np.full(edges.height, "different_formula", dtype="U25")
    scans = {}
    peak_inventory = []
    n_draw_scans = 0
    for (qid,), group in pair_subset.group_by("qid", maintain_order=True):
        ids = physical_ids.searchsorted(group["spectra"][0])
        if not len(ids) or any(not admitted[s] or packed.off[s] == packed.off[s + 1] for s in ids):
            state[group["edge_id"].to_numpy()] = "unsupported_acquisition"
            continue
        scan_masks, weights = [], []
        for s in ids:
            if s not in scans:
                mz, intensity = spectra.peaks(s)
                w = packed.w[packed.off[s]:packed.off[s + 1]]
                if len(w) != len(mz) or not np.isfinite(w).all():
                    raise ValueError("Packed spectra lost native peaks")
                scans[s] = removal_masks(mz, intensity, packed.precursor_mz[s]), w
                mask = scans[s][0]
                peak_inventory.append((qid, int(physical_ids[s]), len(mz), mask.sum(1), mask @ w))
            mask, w = scans[s]
            scan_masks.append(mask)
            weights.append(w)
        draws = {}
        for edge, target, rival in group.select("edge_id", "target_smiles", "rival_smiles").iter_rows():
            t, r = rows.get(target), rows.get(rival)
            if t is None or r is None:
                state[edge] = "missing_fragments"
                continue
            if reader.columns["status"][t] != 0 or reader.columns["status"][r] != 0:
                state[edge] = "incomplete_fragments"
                continue
            for row in (t, r):
                if row not in draws:
                    draws[row], _ = reader.read(row, ids)
                    n_draw_scans += len(ids)
            for truth, blocker, mask, w in zip(draws[t], draws[r], scan_masks, weights, strict=True):
                c, m = exclusive(truth, blocker, mask, w)
                counts[edge] += c
                masses[edge] += m
            masses[edge] /= len(ids)
            state[edge] = "scored"
    info = {"n_draw_scans": n_draw_scans, "exact_spellings": len(exact_spellings), "cached_spellings": len(rows),
            "fragment_store": cache.root.name, "fragment_generation": cache.generation(),
            "native_spectrum_stamps": spectra.source_stamps, "adduct_vocab_sha256": vocab_hash}
    return counts, masses, state, peak_inventory, info


def empirical_matches(edges):
    """Rebind existing strict-source physical comparisons to exact W1 keys and exact CE values."""
    runs = PHYSICAL
    refs = pl.scan_parquet(runs / "acquisitions.parquet").select(
        "row", "group", "lib", "instrument", "domain", "adduct", "mode", "ce_units", "ce")
    compatible = ["lib", "instrument", "domain", "adduct", "mode", "ce_units", "ce"]
    same = pl.scan_parquet(runs / "events.parquet").filter(pl.col("same_source") & pl.col("qid").is_not_null())
    native = (edges.select("qid", "mol_id", "spectra").unique("qid").explode("spectra", empty_as_null=False)
              .select("qid", mol_id=pl.col("mol_id").cast(pl.UInt32), row=pl.col("spectra").cast(pl.UInt32)).lazy())
    # Match the native acquisition by its physical owner and scan, which also binds independently archived qids.
    query = (same.select("evt", "mol_id", "row", "within", archived_qid="qid")
             .join(native, on=["mol_id", "row"], validate="m:1")
             .join(refs, on="row", validate="m:1"))
    self_ref = (query.explode("within", empty_as_null=False)
                .join(refs.rename({"row": "within", "group": "ref_group"}), on=["within", *compatible])
                .filter(pl.col("group") != pl.col("ref_group"))
                .sort("evt", "within").unique("evt", keep="first")
                .rename({"within": "own", "ref_group": "own_group"}))
    identity = pl.scan_parquet(LIB / "structures.parquet").select(
        other=pl.col("mol_id").cast(pl.UInt32), rival_metric_key="key")
    cross = pl.scan_parquet(runs / "rivals.parquet").join(identity, on="other", validate="m:1")
    endpoints = edges.filter("same_formula").select("edge_id", "qid", "rival_metric_key",
                                                     mol_id=pl.col("mol_id").cast(pl.UInt32)).lazy()
    matches = (self_ref.join(endpoints, on=["qid", "mol_id"])
               .join(cross, on=["evt", "rival_metric_key"])
               .join(refs.rename({"row": "reference", "group": "rival_group"}), on=["reference", *compatible])
               .filter((pl.col("group") != pl.col("rival_group")) & (pl.col("own_group") != pl.col("rival_group")))
               .select("edge_id", "qid", "row", "own", "reference", "archived_qid")
               .sort("edge_id", "row", "own", "reference").unique(["edge_id", "row"], keep="first").collect())
    valid_native = {(q, s) for q, ids in edges.select("qid", "spectra").unique("qid").iter_rows() for s in ids}
    if any((q, s) not in valid_native for q, s in matches.select("qid", "row").iter_rows()):
        raise ValueError("Physical reference assignments include a non-native query scan")
    return matches.sort("edge_id", "row")


def peak_present(peaks, ref):
    """Existential presence in the fwd-v2 high-resolution mass window."""
    tol = np.maximum(MATCH_PPM * 1e-6 * peaks, MATCH_ABS)
    i = np.searchsorted(ref, peaks - tol, side="left")
    return i < np.searchsorted(ref, peaks + tol, side="right")


def empirical_support(matches, native_info):
    path = LIB / "spectra_store"
    arrays = [np.load(path / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "peak_off")]
    for array in arrays:
        random_access(array)
    mz, intensity, offsets = arrays
    masks_by_scan = {}
    presence = {}

    def peaks(row):
        sl = slice(offsets[row], offsets[row + 1])
        return mz[sl]

    def present(row, ref):
        key = row, ref
        if key not in presence:
            presence[key] = peak_present(peaks(row), peaks(ref))
        return presence[key]

    results = []
    for edge, qid, row, own, rival in matches.select("edge_id", "qid", "row", "own", "reference").iter_rows():
        precursor = native_info.get(row)
        if precursor is None:
            continue
        if row not in masks_by_scan:
            ints = intensity[offsets[row]:offsets[row + 1]]
            w = np.sqrt(ints.astype(np.float64))
            masks_by_scan[row] = removal_masks(peaks(row), ints, precursor), w / w.sum()
        mask, w = masks_by_scan[row]
        counts, masses = exclusive(present(row, own)[None, :], present(row, rival)[None, :], mask, w)
        results.append((edge, qid, row, own, rival, counts[0], masses[0]))
    return results


def summaries(edges, counts, masses, state, tiers):
    groups = [("all", np.ones(edges.height, bool))]
    for col in ("pool", "cls"):
        values = edges[col].to_numpy()
        groups += [(str(v), values == v) for v in np.unique(values)]
    rows = []
    for label, cell in groups:
        j = edges["judge_loss"].to_numpy()
        tested = cell & (state == "scored")
        if not tested.any():
            continue
        for i, tier in enumerate(tiers):
            all_differ = counts[:, i, -1].sum(axis=1)
            for k, mask in enumerate(MASKS):
                c = counts[:, i, k]
                n = c.sum(axis=1)
                m = masses[:, i, k]
                any_lost = tested & (n > 0)
                all_lost = any_lost & (n == all_differ)
                rows.append(dict(
                    cohort=label, tier=tier, mask=mask, edges=int(cell.sum()),
                    same_formula_edges=int((cell & edges["same_formula"].to_numpy()).sum()),
                    scored=int(tested.sum()), debit=float(j[cell].sum()), scored_debit=float(j[tested].sum()),
                    any_lost=int(any_lost.sum()), all_differential_lost=int(all_lost.sum()),
                    lost_debit=float(j[any_lost].sum()), all_differential_lost_debit=float(j[all_lost].sum()),
                    truth_any=int((tested & (c[:, 0] > 0)).sum()), rival_any=int((tested & (c[:, 1] > 0)).sum()),
                    truth_removed_count=int(c[tested, 0].sum()), rival_removed_count=int(c[tested, 1].sum()),
                    truth_removed_sqrt_mean=float(m[tested, 0].mean()), rival_removed_sqrt_mean=float(m[tested, 1].mean()),
                ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with usage.Scope(interval=.10) as scope:
        edges = pl.read_parquet(LEDGER, columns=[
            "edge_id", "qid", "mol_id", "pool", "cls", "band", "spectra", "same_formula", "judge_loss",
            "rival_metric_key", "rival_ik14", "rival_issued_sid", "truth_metric_key", "truth_ik14", "truth_issued_sid",
        ]).rename({"rival_metric_key": "rival_key", "truth_metric_key": "truth_key"}).sort("edge_id")
        if not np.array_equal(edges["edge_id"].to_numpy(), np.arange(edges.height)):
            raise ValueError("Blocker rows are not dense and unique")
        counts, masses, state, inventory, info = graph_support(edges)
        pl.DataFrame(summaries(edges, counts, masses, state, TIERS)).write_csv(args.out / "graph.tsv", separator="\t")
        inputs = {
            str(p): file_digest(p) for p in (LEDGER, ROWS, LIB / "structures.parquet",
                                             *(PHYSICAL / k for k in ("acquisitions.parquet", "events.parquet", "rivals.parquet")))
        }
        scan_rows = np.unique(edges["spectra"].explode(empty_as_null=False).to_numpy()).astype(np.int64)
        native = (pl.scan_parquet(STORE / "meta.parquet").with_row_index("row")
                  .filter(pl.col("row").is_in(scan_rows)).select("row", "precursor_mz").collect())
        matches = empirical_matches(edges.rename({"rival_key": "rival_metric_key"}))
        refs = empirical_support(matches, dict(native.iter_rows()))
        info["empirical_archived_qid_reassignments"] = matches.filter(pl.col("archived_qid") != pl.col("qid")).height
        ec = np.zeros((edges.height, 1, len(MASKS), 2), np.int32)
        em = np.zeros_like(ec, np.float64)
        en = np.zeros(edges.height, np.int32)
        for edge, _, _, _, _, c, m in refs:
            ec[edge, 0] += c
            em[edge, 0] += m
            en[edge] += 1
        em /= np.maximum(en[:, None, None, None], 1)
        empirical = summaries(edges, ec, em, np.where(en > 0, "scored", "missing_reference"), ("exact_measured",))
        if empirical:
            pl.DataFrame(empirical).write_csv(args.out / "empirical.tsv", separator="\t")
        pl.DataFrame([x[:5] for x in refs], schema=["edge_id", "qid", "row", "truth_ref", "rival_ref"],
                     orient="row").write_parquet(args.out / "references.parquet")
        peak_n = sum(z[2] for z in inventory)
        info["availability"] = [
            dict(mask=mask, dropped_peaks=int(sum(z[3][i] for z in inventory)),
                 affected_scans=int(sum(z[3][i] > 0 for z in inventory)),
                 sqrt_mass_mean=float(np.mean([z[4][i] for z in inventory])))
            for i, mask in enumerate(MASKS)
        ]
        info.update(
            native_scans=len(inventory), native_peaks=peak_n, empirical_edge_scans=len(refs),
            state=edges.with_columns(state=pl.Series(state)).group_by("pool", "state").agg(
                edges=pl.len(), queries=pl.col("qid").n_unique(), debit=pl.col("judge_loss").sum()).sort("pool", "state").to_dicts(),
            inputs=inputs,
        )
    info["scope"] = scope.report()
    info["process"] = usage.process()
    (args.out / "receipt.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
