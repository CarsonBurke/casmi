"""Freeze inverse audit/evaluation inputs; run substantial work through mlq.

    mlq submit --name inverse-architecture-audit --max-parallel-runs 1 \\
      --time-limit 2h --cwd REPO -- .venv/bin/python scripts/inverse_architecture/prepare.py

Historical W1 supplies real candidates, never truth-inserted files. Existing FCP
development IDs remain previously inspected and its outer is only selection-
reserved: upstream W1 learned dependencies were not nested.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl

import casmi
from casmi.eval.candidates import LEGACY_KEY_CACHE as KEY_CACHE
from casmi.eval.candidates import metric_keys
from casmi.forward.ranking import CELLS, query_ranks, ranking_metrics, sha256
from casmi.fragments import enumerate_fragments
from casmi.inverse.annotate import ion_deltas
from casmi.inverse.data import cross_top, spectrum_peaks
from casmi.inverse.fragments import MAX_FRAGMENTS, _record_fragments
from casmi.molgraph import HEADER, encode
from casmi.molstore import N_ATOM_FEAT
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from casmi.studies.inverse_architecture_audit import (
    PEAK_FIELDS,
    capacity_report,
    energy_signature,
    exact_peak_evidence,
    heavy_composition,
    paired_precision,
)

ROOT = Path.cwd().resolve()
SOURCE_ROOT = Path(casmi.__file__).resolve().parents[2]


def entry(path: Path) -> dict:
    return {"path": str(path.resolve().relative_to(ROOT)), "sha256": sha256(path)}


def keyed(frame: pl.DataFrame, workers: int) -> pl.DataFrame:
    smiles = frame["smiles"].unique(maintain_order=True).to_list()
    keys = metric_keys(smiles, workers).rename({"key": "metric_key"})
    return frame.join(keys, on="smiles", how="left", maintain_order="left", validate="m:1")


def freeze_inputs(args, source):
    """Validate inherited preparation hashes and freeze full/formula-filtered lists."""
    for name in ("dev_queries", "dev_queries_including_c1", "outer_queries", "dev_candidates",
                 "excluded_equivalents", "train_excluded_mols", "train_excluded_spectra", "metric_implementation"):
        frozen = source["inputs"][name]
        if sha256(ROOT / frozen["path"]) != frozen["sha256"]:
            raise ValueError(f"Inherited frozen input changed: {name}")
    queries = {}
    for split, name in (("dev", "dev_queries"), ("dev_including_c1", "dev_queries_including_c1"),
                        ("outer", "outer_queries")):
        frame = pl.read_parquet(ROOT / source["inputs"][name]["path"])
        frame.write_parquet(args.out / f"{split}_queries.parquet")
        queries[split] = frame
    if set(queries["dev_including_c1"]["metric_key"]) & set(queries["outer"]["metric_key"]):
        raise ValueError("Metric-equivalent development/outer overlap")
    stress = read_queries(ROOT / "data/splits/queries.parquet").filter(pl.col("pool") == "e180")
    stress = keyed(stress, args.workers).with_columns((pl.col("pool") + pl.col("cls")).alias("cell"))
    stress.write_parquet(args.out / "e180_queries.parquet")
    queries["e180"] = stress
    incoming = pl.read_parquet(args.shortlist)
    for split in ("dev", "outer", "e180"):
        candidates = incoming.join(queries[split].select("qid"), on="qid", maintain_order="left")
        candidates = keyed(candidates, args.workers)
        candidates.write_parquet(args.out / f"{split}_candidates_all.parquet")
        same = candidates.join(queries[split].select("qid", pl.col("formula").alias("truth_formula")),
                               on="qid", maintain_order="left").filter(
            pl.col("formula") == pl.col("truth_formula")).drop("truth_formula")
        same.write_parquet(args.out / f"{split}_candidates.parquet")
        if split == "dev":
            expected = pl.read_parquet(ROOT / source["inputs"]["dev_candidates"]["path"])
            if not same.equals(expected):
                raise ValueError("Frozen development shortlist differs from exact inherited ordered W1 filter")
    return queries


def stress_identity_audit(args, queries, spectra):
    excluded = np.load(ROOT / "data/splits/train_excluded_mols.npy")
    excluded_spectra = np.load(ROOT / "data/splits/train_excluded_spectra.npy")
    possible_train = ~np.isin(spectra.mol_id, excluded)
    possible_train[excluded_spectra] = False
    structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles", "key", "formula"])
    structures = keyed(structures, args.workers)
    structures.write_parquet(args.out / "corrected_corpus_metric_keys.parquet")
    stress_keys = set(queries["e180"]["metric_key"]) - {None}
    equivalents = structures.filter(pl.col("metric_key").is_in(sorted(stress_keys)))
    exposed = equivalents.filter(pl.col("mol_id").is_in(np.unique(spectra.mol_id[possible_train]).tolist()))
    exposed.write_parquet(args.out / "e180_possible_supervised_overlap.parquet")
    report = {"queries": queries["e180"].height, "unique_metric_identities": len(stress_keys),
            "development_metric_overlap": len(stress_keys & set(queries["dev_including_c1"]["metric_key"])),
            "outer_metric_overlap": len(stress_keys & set(queries["outer"]["metric_key"])),
            "possible_supervised_overlap_molecules": exposed.height,
            "possible_supervised_overlap_metric_keys": exposed["metric_key"].unique().to_list(),
            "method": "Exact corrected corpus metric keys; supervised overlap conservatively uses all spectra surviving split masks before stricter training eligibility.",
            "selection_role": "Stress diagnostic only; excluded from selection and adoption objective"}
    return report, structures


def negative_identity_audit(args, structures):
    """Audit exact cached corrected keys; compute missing keys in the new namespace."""
    excluded = np.load(ROOT / "data/splits/train_excluded_mols.npy")
    held = structures.filter(pl.col("mol_id").is_in(excluded.tolist()))
    held_keys = set(held["metric_key"].drop_nulls())
    held_stored = set(held["key"].drop_nulls())
    held_composition = {heavy_composition(form) for form in held["formula"]}
    all_equivalents = structures.filter(pl.col("metric_key").is_in(sorted(held_keys)))
    missing = all_equivalents.filter(~pl.col("mol_id").is_in(excluded.tolist()))
    missing.write_parquet(args.out / "corrected_additional_heldout_mols.parquet")
    exclusion_dir = args.out / "corrected_negative_exclusions"
    exclusion_dir.mkdir()
    corrected_splits = args.out / "corrected_splits"
    corrected_splits.mkdir()
    np.save(corrected_splits / "train_excluded_mols.npy", np.unique(np.r_[excluded, missing["mol_id"].to_numpy()]))
    for name in ("train_excluded_spectra.npy", "val_spectra.npy"):
        shutil.copyfile(ROOT / "data/splits" / name, corrected_splits / name)
    shutil.copyfile(ROOT / "data/splits/queries.parquet", corrected_splits / "queries.parquet")
    results = {"heldout_metric_keys": len(held_keys), "additional_corpus_equivalent_molecules": missing.height,
               "corpus_stored_key_mismatches": structures.filter(pl.col("key") != pl.col("metric_key")).height,
               "corrected_splits": {path.name: entry(path) for path in sorted(corrected_splits.glob("*"))},
               "sources": {}}
    (args.out / "baseline_heldout_metric_keys.json").write_text(json.dumps(sorted(held_keys)) + "\n")
    for name in ("decoys", "foreign", "hard"):
        path = ROOT / f"data/decoys/{name}.parquet"
        frame = pl.read_parquet(path, columns=["smiles", "formula", "key"]).with_row_index("row")
        formula_values = frame["formula"].unique().to_list()
        compositions = {f: heavy_composition(f) for f in formula_values}
        possible = frame.filter(pl.col("formula").is_in(
            [f for f in formula_values if compositions[f] in held_composition or compositions[f] is None]))
        checked = keyed(possible, args.workers)
        equivalents = checked.filter(pl.col("metric_key").is_in(sorted(held_keys)))
        currently_allowed = equivalents.filter(~pl.col("key").is_in(sorted(held_stored)))
        currently_allowed.write_parquet(args.out / f"{name}_heldout_negative_conflicts.parquet")
        mask = np.zeros(frame.height, dtype=bool)
        mask[equivalents["row"].to_numpy()] = True
        np.save(exclusion_dir / f"{name}.npy", mask)
        mismatch_sample = keyed(frame.unique(subset="smiles", maintain_order=True).head(1024), args.workers)
        mismatch_sample.write_parquet(args.out / f"{name}_stored_key_sample.parquet")
        results["sources"][name] = {"rows": frame.height, "freshly_keyed_prefilter_rows": checked.height,
            "heldout_equivalent_rows": equivalents.height, "allowed_by_historical_key_exclusion": currently_allowed.height,
            "same_heavy_composition_stored_key_mismatches": checked.filter(pl.col("key") != pl.col("metric_key")).height,
            "sample_unique_smiles": mismatch_sample.height,
            "sample_stored_key_mismatches": mismatch_sample.filter(pl.col("key") != pl.col("metric_key")).height,
            "table": entry(path), "corrected_exclusion_mask": entry(exclusion_dir / f"{name}.npy")}
        print(f"negative identity audit {name}: {results['sources'][name]}", flush=True)
    (args.out / "negative_identity_audit.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def acquisition_audit(queries, spectra, out):
    records, groups, collision_rows = [], [], []
    for split, frame in queries.items():
        if split == "dev_including_c1":
            continue
        for row in frame.iter_rows(named=True):
            sid = row["spectra"]
            energies, adducts = set(), set()
            for s in sid:
                mz, intensity = spectra.peaks(s)
                order = np.argsort(-intensity, kind="stable")
                total = float(intensity.sum())
                signature, summary = energy_signature(spectra.ce[s])
                energies.update(signature)
                adducts.add(int(spectra.adduct_id[s]))
                records.append({"split": split, "qid": row["qid"], "cell": row["cell"], "spec_id": s,
                                "n_peaks": len(mz), "ce_count": len(signature), "ce_values": list(signature),
                                "ce_mean": summary[0] if summary else None, "ce_range": summary[1] if summary else None,
                                "adduct_id": int(spectra.adduct_id[s]), "domain_id": int(spectra.domain_id[s]),
                                "discarded_raw_intensity_128": 1 - float(intensity[order[:128]].sum()) / total if total else 0.0,
                                "discarded_raw_intensity_64": 1 - float(intensity[order[:64]].sum()) / total if total else 0.0,
                                "invalid_intensity": bool(not np.isfinite(intensity).all() or (intensity < 0).any() or total <= 0)})
            groups.append({"split": split, "qid": row["qid"], "cell": row["cell"], "n_spectra": len(sid),
                           "n_adducts": len(adducts), "n_known_energies": len(energies), "spectra": sid})
    acquisition = pl.DataFrame(records)
    acquisition.write_parquet(out / "acquisition_audit.parquet")
    pl.DataFrame(groups).write_parquet(out / "acquisition_groups.parquet")
    by_summary = {}
    for row in records:
        if row["ce_mean"] is not None:
            by_summary.setdefault((row["ce_mean"], row["ce_range"]), set()).add(tuple(row["ce_values"]))
    collisions = {key: values for key, values in by_summary.items() if len(values) > 1}
    for key, values in collisions.items():
        for valueset in sorted(values):
            collision_rows.append({"mean": key[0], "range": key[1], "values": list(valueset)})
    (out / "ce_summary_collisions.json").write_text(json.dumps(collision_rows, indent=2) + "\n")
    return {"spectra": len(records), "groups": len(groups), "ce_summary_collision_buckets": len(collisions),
            "spectra_in_ce_summary_collision_buckets": sum((r["ce_mean"], r["ce_range"]) in collisions for r in records),
            "unknown_ce_spectra": sum(r["ce_count"] == 0 for r in records),
            "multiple_ce_values_spectra": sum(r["ce_count"] > 1 for r in records),
            "ce_raw_storage_semantics": "Recorded set/list only; cannot infer stepped versus energy-resolved measurements without source metadata.",
            "discarded_raw_intensity_128_mean": float(acquisition["discarded_raw_intensity_128"].mean()),
            "discarded_raw_intensity_64_mean": float(acquisition["discarded_raw_intensity_64"].mean())}


def fragment_audit(args, queries, spectra):
    candidates = pl.read_parquet(args.out / "dev_candidates.parquet")
    selected = []
    truths = dict(queries.select("qid", "metric_key").iter_rows())
    # Frozen incoming order gives a label-independent competitor sample. Add any
    # existing truth for the truth-vs-competitor diagnostic, never insert one.
    for key, rows in candidates.partition_by("qid", as_dict=True, maintain_order=True).items():
        qid = key[0]
        sample = rows.head(args.competitors)
        truth = rows.filter(pl.col("metric_key") == truths[qid])
        selected.append(pl.concat([sample, truth]).unique(subset=["qid", "smiles"], maintain_order=True))
    sample = pl.concat(selected)
    sample.write_parquet(args.out / "fragment_audit_candidates.parquet")
    query_map = {r["qid"]: r for r in queries.iter_rows(named=True)}
    evidence, pairs, molecule_records = [], [], []
    fragments = {}
    for smile in sample["smiles"].unique(maintain_order=True):
        graph = encode(smile)
        n = int(graph[0])
        overflow, fallback = False, False
        if n:
            m = int(graph[1]) + 256 * int(graph[2])
            bonds = graph[HEADER + n * N_ATOM_FEAT:HEADER + n * N_ATOM_FEAT + 2 * m].reshape(m, 2)
            _, _, _, _, overflow = enumerate_fragments(n, bonds[:, 0].astype(np.int64),
                                                       bonds[:, 1].astype(np.int64), 2, MAX_FRAGMENTS)
            fallback = bool(overflow)
            masses, cuts, masks = _record_fragments(graph, 0, 2)
        else:
            masses, cuts, masks = np.empty(0), np.empty(0, np.uint8), np.empty((0, 2), np.uint64)
        fragments[smile] = masses, cuts, masks, n
        molecule_records.append({"smiles": smile, "atoms": n, "fragment_count": len(masses),
                                 "two_cut_overflow": bool(overflow), "lower_cut_fallback": fallback})
    pl.DataFrame(molecule_records).write_parquet(args.out / "fragment_molecule_audit.parquet")
    for i, row in enumerate(sample.iter_rows(named=True)):
        query = query_map[row["qid"]]
        masses, cuts, masks, n = fragments[row["smiles"]]
        for s in query["spectra"]:
            mz, intensity = spectrum_peaks(spectra, s, 128)
            top = cross_top(intensity, 64)
            mz = np.r_[spectra.precursor_mz[s], mz]
            peak_intensity = np.r_[0.0, intensity]
            cross_selected = np.zeros(len(mz), dtype=bool)
            cross_selected[0] = True
            cross_selected[top + 1] = True
            adduct = int(spectra.adduct_id[s])
            if adduct < 0:
                delta = np.array([np.nan, np.nan])
            else:
                delta = ion_deltas(int(spectra.adducts.charge[adduct]), spectra.adducts.carrier_mass[adduct])
            stats = exact_peak_evidence(masses, cuts, masks, mz, delta)
            truth = row["metric_key"] == query["metric_key"]
            base = {"qid": row["qid"], "cell": query["cell"], "spec_id": s, "candidate_order": i,
                    "truth": truth, "atoms": n, "domain_id": int(spectra.domain_id[s])}
            for q, values in enumerate(stats):
                evidence.append(base | {"query_peak": q, "precursor": q == 0, "cross_selected": bool(cross_selected[q]),
                                        "peak_mz": float(mz[q]), "intensity_sqrt": float(peak_intensity[q])}
                                | dict(zip(PEAK_FIELDS, values.tolist(), strict=True)))
            pairs.append(base | {"n_alternatives": int(stats[cross_selected, 1].sum()),
                                 "matched_peaks": int(((stats[1:, 1] > 0) & cross_selected[1:]).sum()),
                                 "ambiguous_peaks": int(((stats[1:, 1] > 1) & cross_selected[1:]).sum()),
                                 "discarded_matched_peaks": int(((stats[:, 1] > 0) & ~cross_selected).sum())})
        if (i + 1) % 100 == 0:
            print(f"fragment audit candidates {i + 1}/{sample.height}", flush=True)
    peak_frame, pair_frame = pl.DataFrame(evidence), pl.DataFrame(pairs)
    peak_frame.write_parquet(args.out / "fragment_peak_audit.parquet")
    pair_frame.write_parquet(args.out / "fragment_pair_audit.parquet")
    observed = peak_frame.filter(~pl.col("precursor") & pl.col("cross_selected"))
    matched = observed.filter(pl.col("best_explanations") > 0)
    ambiguous = observed.filter(pl.col("best_explanations") > 1)
    union_invalid = ambiguous.filter(pl.col("union_is_explanation") == 0)
    discarded = peak_frame.filter(~pl.col("cross_selected"))
    disagreement = peak_frame.filter(~pl.col("precursor")).group_by(
        "qid", "spec_id", "query_peak", "cross_selected").agg(
            (pl.col("best_explanations") > 0).min().alias("all_candidates_match"),
            (pl.col("best_explanations") > 0).max().alias("any_candidate_matches"))
    disagreement = disagreement.filter(pl.col("all_candidates_match") != pl.col("any_candidate_matches"))
    result = {"sample_rule": f"first {args.competitors} incoming W1 candidates per query plus existing truth; all acquisitions",
              "candidates": sample.height, "unique_molecules": len(fragments), "peak_pairs": observed.height,
              "unmatched_rate": 1 - matched.height / observed.height,
              "ambiguous_rate": ambiguous.height / observed.height,
              "union_not_individual_explanation_rate": union_invalid.height / observed.height,
              "ambiguous_sqrt_intensity_share": float(ambiguous["intensity_sqrt"].sum() / observed["intensity_sqrt"].sum()),
              "two_cut_overflow_molecules": sum(r["two_cut_overflow"] for r in molecule_records),
              "unsupported_molecules": sum(r["atoms"] == 0 for r in molecule_records),
              "peak_selection": {"discarded_tower_peak_pairs": discarded.height,
                                 "discarded_matched_peak_pairs": discarded.filter(pl.col("best_explanations") > 0).height,
                                 "candidate_match_disagreement_peaks": disagreement.height,
                                 "discarded_candidate_match_disagreement_peaks": disagreement.filter(~pl.col("cross_selected")).height,
                                 "scope": "Fragment support among sampled candidates; no evidence of ranking damage without controlled scoring."},
              "capacity": capacity_report(pair_frame["n_alternatives"].to_numpy()),
              "strata": {}}
    for column in ("cell", "truth", "domain_id"):
        result["strata"][column] = []
        for key, rows in observed.partition_by(column, as_dict=True).items():
            result["strata"][column].append({"value": key[0], "peak_pairs": rows.height,
                "ambiguous_rate": float((rows["best_explanations"] > 1).mean()),
                "union_not_explanation_rate": float(((rows["best_explanations"] > 1) & (rows["union_is_explanation"] == 0)).mean())})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/tmp/inverse_architecture")
    parser.add_argument("--source-protocol", type=Path, default=ROOT / "data/tmp/fcp/protocol.json")
    parser.add_argument("--shortlist", type=Path, default=ROOT / "data/eval_v2g/shortlist_v3_frag_nosid_f.parquet")
    parser.add_argument("--scores", type=Path, default=ROOT / "data/eval_v2g/scores/inv_v3_frag.parquet")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--competitors", type=int, default=4)
    parser.add_argument("--submission-manifest", type=Path)
    args = parser.parse_args()
    if args.submission_manifest:
        submitted = json.loads(args.submission_manifest.read_text())
        for path, expected in submitted["file_sha256"].items():
            if sha256(Path(path)) != expected:
                raise ValueError(f"Queued source or bound input changed: {path}")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "protocol.json").exists():
        raise ValueError("Preserve completed audit; choose a new output directory")
    source_paths = sorted((SOURCE_ROOT / "src/casmi").rglob("*.py")) + [Path(__file__).resolve()]
    source_hashes = {str(path.relative_to(SOURCE_ROOT)): sha256(path) for path in source_paths}
    snapshot = args.out / "audit_source_snapshot"
    if snapshot.exists():
        raise ValueError("Preserve existing source snapshot; choose a new output directory")
    for path in source_paths:
        destination = snapshot / path.relative_to(SOURCE_ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    (args.out / "audit_source_hashes.json").write_text(json.dumps(source_hashes, indent=2) + "\n")
    source = json.loads(args.source_protocol.read_text())
    queries = freeze_inputs(args, source)
    spectra = SpectrumStore()
    stress, structures = stress_identity_audit(args, queries, spectra)
    negatives = negative_identity_audit(args, structures)
    acquisitions = acquisition_audit(queries, spectra, args.out)
    fragments = fragment_audit(args, queries["dev"], spectra)
    baseline = {}
    scores = pl.read_parquet(args.scores)
    for split in ("dev", "outer", "e180"):
        candidates = pl.read_parquet(args.out / f"{split}_candidates.parquet")
        rows = candidates.join(scores, on=["qid", "ik14"], how="left", maintain_order="left", validate="1:1")
        for column in ("joint_mean", "joint_max"):
            query_ranks(queries[split], candidates, rows[column].to_numpy()).write_parquet(
                args.out / f"{split}_baseline_{column}_ranks.parquet")
        if split == "e180":
            ranks = query_ranks(queries[split], candidates, rows["joint_mean"].to_numpy())
            baseline[split] = ranks.group_by("cell").agg(pl.len().alias("n"),
                pl.col("rr25").mean().alias("mrr25"), pl.col("top1").mean(),
                pl.col("missing_truth").sum()).to_dicts()
        else:
            evaluated = queries[split].filter(pl.col("cell").is_in(CELLS))
            baseline[split] = ranking_metrics(evaluated, candidates, rows["joint_mean"].to_numpy())
    def count_map(frame):
        return {c: frame.filter(pl.col("cell") == c).height for c in CELLS}
    paths = [args.source_protocol, args.shortlist, args.scores, ROOT / "runs/inverse/v3_frag/config.json",
             ROOT / "runs/inverse/v3_frag/best.pt", ROOT / "runs/inverse/v3_frag/last.pt"]
    paths += sorted((ROOT / "src/casmi/inverse").glob("*.py"))
    paths += [ROOT / "src/casmi/chem.py", ROOT / "src/casmi/fragments.py", ROOT / "src/casmi/molgraph.py",
              ROOT / "src/casmi/transformer.py", ROOT / "src/casmi/forward/ranking.py", Path(__file__).resolve(),
              ROOT / "src/casmi/studies/inverse_architecture_audit.py"]
    if args.submission_manifest:
        paths.append(args.submission_manifest)
    manifest = {"version": 1, "status": "ready", "generalization_status": "historical_upstream_residual",
                "metric": source["metric"],
                "selection": "equal npC2/npC3/pubC2/pubC3 all-query MRR@25",
                "query_ids": {split: frame["qid"].to_list() for split, frame in queries.items()},
                "acquisition_audit": acquisitions, "fragment_audit": fragments, "baseline": baseline,
                "e180_identity_audit": stress,
                "negative_identity_audit": negatives,
                "precision": {split: paired_precision(count_map(queries[split])) for split in ("dev", "outer")},
                "identity_exclusions": source["audit"], "limitations": source["limitations"] + [
                    "Live source hashes bind audit execution, not the source that trained historical v3_frag.",
                    "Historical inverse best.pt selected by historical validation, not this frozen development objective.",
                    "FCP protocol was inherited; fitted dependencies are not newly nested or cleaned by this audit.",
                    "Fragment diagnostics sample competitors and cannot establish ranking effects or full-list capacity coverage."],
                "inputs": {str(path.resolve().relative_to(ROOT)): entry(path) for path in paths},
                "artifacts": {path.name: entry(path) for path in sorted(args.out.glob("*")) if path.is_file()},
                "store": [entry(path) for path in sorted(spectra.path.glob("*")) if path.is_file()],
                "corrected_key_cache": [entry(path) for path in sorted(KEY_CACHE.glob("*.parquet"))],
                "executing_source_hashes": source_hashes,
                "source_changed_during_audit": [str(path.relative_to(SOURCE_ROOT)) for path in source_paths
                                                if sha256(path) != source_hashes[str(path.relative_to(SOURCE_ROOT))]],
                "candidate_policy": "Real incoming W1 order; full-list and same-formula lists frozen; no inserted truths",
                "gates": {"development_delta": .01, "outer_delta": .008, "paired_interval": .90,
                          "cost_ratio_max": 1.5, "outer_pub_regression_max": .005}}
    for split in ("dev", "outer", "e180"):
        for kind in ("queries", "candidates", "candidates_all"):
            name = f"{split}_{kind}"
            manifest["inputs"][name] = entry(args.out / f"{name}.parquet")
    (args.out / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "acquisitions": acquisitions, "fragments": fragments,
                      "precision": manifest["precision"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
