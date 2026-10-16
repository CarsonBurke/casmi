"""Frozen population production, source binding and sparse mass-evidence features."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import ELEMENT_INDEX, formula_mass, parse_adduct
from casmi.forward.data import item_table, match_peaks
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def verify_spectrum_sources(packet: Path, spectra_path: Path) -> dict:
    sources = json.loads((packet / "manifest.json").read_text())["sources"]
    result = {}
    for name in ("meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy", "ce.npy", "adducts.txt"):
        expected = [digest for path, digest in sources.items()
                    if Path(path).parent.name == "spectra_store" and Path(path).name == name]
        if len(expected) != 1:
            raise ValueError(f"population must bind exactly one spectrum-store source for {name}")
        path = spectra_path / name
        actual = sha256(path)
        if actual != expected[0]:
            raise ValueError(f"spectrum source changed: {path}")
        result[str(path.resolve())] = actual
    return result


def produce(root: Path, out: Path, candidates: Path, splits: Path, negatives: int = 8,
            max_acquisitions: int = 4, train_identity_budget: int = 24000,
            source_attestation: Path | None = None, normalization_workers: int = 4) -> None:
    """All eligible corpus identities, all supplied evaluation rows, no eval truth insertion.

    Training uses at most `negatives` owner-specific same-formula hard negatives.
    Every allowed measured acquisition is retained in a query's metadata; training
    cycles deterministically through acquisition windows, rather than discarding tails.
    Evaluation always scores every acquisition. A fixed-exposure final checkpoint is
    used: none of these already-inspected evaluation queries selects checkpoints.
    """
    if out.exists():
        raise FileExistsError(out)
    if negatives < 1 or max_acquisitions < 1 or train_identity_budget < 1:
        raise ValueError("positive negatives and acquisition window required")
    started = time.monotonic()

    def progress(stage, **values):
        print(json.dumps({"stage": stage, "elapsed_seconds": time.monotonic() - started, **values}), flush=True)

    from casmi.action_evidence.normalization import load_corpus_keys, normalize_many

    corpus = root / "data/corpus"
    structures_path = corpus / "structures.parquet"
    hard_path = root / "data/decoys/hard.parquet"
    queries_path = splits / "queries.parquet"
    sources = [structures_path, hard_path, queries_path, candidates,
               splits / "train_excluded_mols.npy", splits / "train_excluded_spectra.npy",
               splits / "val_spectra.npy", corpus / "spectra_store/meta.parquet",
               corpus / "spectra_store/mz.npy", corpus / "spectra_store/intensity.npy",
               corpus / "spectra_store/peak_off.npy", corpus / "spectra_store/ce.npy",
               corpus / "spectra_store/adducts.txt"]
    if source_attestation is None:
        raise ValueError("audited measured-alignment preparation manifest required")
    attestation = json.loads(source_attestation.read_text())
    raw_path = root / "data/raw/competition/train.parquet"
    for path in (structures_path, raw_path, corpus / "spectra_store/meta.parquet"):
        if attestation.get("inputs", {}).get(str(path.resolve())) != sha256(path):
            raise ValueError(f"audited competition-lineage manifest does not bind {path}")
    sources.append(source_attestation)
    sources.extend([raw_path, root / "data/db/structures.parquet"])
    structures = pl.read_parquet(structures_path)
    audited_keys, identity_bindings = load_corpus_keys(root, structures)
    sources.extend(Path(path) for path in identity_bindings)
    normalization_cache = out.with_name(out.name + "_normalization")
    progress("audited_corpus_identities", exact_spellings=len(audited_keys))
    queries = read_queries(queries_path)
    spectra = pl.read_parquet(corpus / "spectra_store/meta.parquet").with_row_index("spectrum_position")
    from casmi.data.lineage import competition_lineage

    raw = pl.read_parquet(raw_path, columns=["ingest_lib", "inchikey14"])
    origin_allowed = competition_lineage(spectra, structures, raw)
    for row in queries.select("qid", "spectra").iter_rows(named=True):
        if any(not 0 <= spec < spectra.height or not origin_allowed[spec] for spec in row["spectra"]):
            raise ValueError(f"evaluation query {row['qid']} has prohibited or invalid spectrum positions")
    libraries = sorted(set(spectra.filter(pl.Series(origin_allowed))["lib"].to_list()))
    progress("competition_lineage", spectrum_positions=spectra.height, prohibited=int((~origin_allowed).sum()))
    eval_ids = set(queries["mol_id"].to_list())
    val_specs = np.load(splits / "val_spectra.npy")
    val_ids = set(spectra.filter(pl.col("spectrum_position").is_in(val_specs))["mol_id"].to_list())
    excluded_ids = eval_ids | val_ids | set(np.load(splits / "train_excluded_mols.npy").tolist())
    excluded_keys = set(structures.filter(pl.col("mol_id").is_in(excluded_ids))["key"].to_list())
    excluded_keys |= set(queries["key"].to_list())
    unknown_query_smiles = sorted(set(queries["smiles"].to_list()) - audited_keys.keys())
    query_keys = dict(audited_keys)
    if unknown_query_smiles:
        normalized_queries = normalize_many(unknown_query_smiles, normalization_cache, normalization_workers,
                                             audited_keys=audited_keys, source_bindings=identity_bindings)
        query_keys.update({s: record["metric_key"] for s, record in normalized_queries.items()})
    excluded_keys |= {query_keys[s] for s in queries["smiles"].to_list()}
    excluded_keys |= {audited_keys[s] for s in structures.filter(pl.col("mol_id").is_in(excluded_ids))["smiles"].to_list()}
    excluded_keys.discard(None)
    excluded_specs = np.load(splits / "train_excluded_spectra.npy")
    eligible = spectra.filter(pl.col("high_res") & pl.Series(origin_allowed)
                              & ~pl.col("mol_id").is_in(excluded_ids)
                              & ~pl.col("spectrum_position").is_in(excluded_specs)
                              & pl.col("adduct").is_in(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+",
                                                        "[M+K]+", "[M+Cl]-"]))
    groups = eligible.sort("spectrum_position").group_by("mol_id").agg(pl.col("spectrum_position").alias("spectra"))
    train = structures.join(groups, on="mol_id", how="inner").filter(
        ~pl.col("key").is_in(excluded_keys) & (pl.col("charge") == 0) & (pl.col("n_heavy") <= 128))
    train = train.with_columns(pl.col("smiles").replace_strict(audited_keys).alias("metric_identity"))
    train = (train.filter(pl.col("metric_identity").is_not_null() & ~pl.col("metric_identity").is_in(excluded_keys))
             .sort("mol_id").unique(subset=["metric_identity"], keep="first", maintain_order=True))
    eligible_count = train.height
    # Budget fixes the training population, not the number of optimizer steps or a
    # short-prefix proxy. Train the complete declared recipe on this frozen set.
    train = train.with_columns(pl.col("metric_identity").map_elements(
        lambda key: hashlib.sha256(key.encode()).hexdigest(), return_dtype=pl.String).alias("identity_order"))
    train = train.sort("identity_order").head(train_identity_budget)
    progress("training_population", eligible_metric_identities=eligible_count, selected_metric_identities=train.height)
    hard = (pl.scan_parquet(hard_path).join(train.lazy().select("mol_id", pl.col("formula").alias("truth_formula")),
                                          on="mol_id", how="inner")
            .filter(~pl.col("key").is_in(excluded_keys) & (pl.col("formula") == pl.col("truth_formula")))
            .sort(["mol_id", "tanimoto", "key"],
                                                                         descending=[False, True, False])
            .group_by("mol_id", maintain_order=True).head(negatives).collect())
    allowed_db = (pl.scan_parquet(root / "data/db/structures.parquet")
                  .filter(pl.col("in_pubchem") | pl.col("in_coconut") | pl.col("in_lotus"))
                  .join(hard.lazy().select("smiles").unique(), on="smiles", how="inner")
                  .select("smiles").unique().collect())
    hard = hard.join(allowed_db, on="smiles", how="inner")
    progress("allowed_hard_rivals", rows=hard.height)
    # Owner-specific hard retrieval is supervised construction and is used only in training.
    train_candidates = hard.select(pl.concat_str(pl.lit("train:"), pl.col("mol_id")).alias("query_id"),
                                   "smiles", pl.lit("hard_training_rival").alias("origin"))
    train_truth = train.select(pl.concat_str(pl.lit("train:"), pl.col("mol_id")).alias("query_id"),
                               "smiles", pl.lit("supervised_training_positive").alias("origin"))
    heldout = pl.read_parquet(candidates, columns=["qid", "smiles"]).join(queries.select("qid"), on="qid")
    heldout = heldout.select(pl.concat_str(pl.lit("eval:"), pl.col("qid")).alias("query_id"),
                             "smiles", pl.lit("retrieved_frozen_pool").alias("origin"))
    all_candidates = pl.concat([train_truth, train_candidates, heldout]).unique(
        subset=["query_id", "smiles"], maintain_order=True)
    smiles = sorted(set(all_candidates["smiles"].to_list()))
    progress("candidate_normalization", unique_original_spellings=len(smiles))
    normalized = normalize_many(smiles, normalization_cache, normalization_workers,
                                 audited_keys=audited_keys, source_bindings=identity_bindings)
    sources.extend([normalization_cache / "manifest.json", normalization_cache / "records.sqlite"])
    canonical = {s: record["canonical_smiles"] for s, record in normalized.items()}
    all_candidates = all_candidates.with_columns(pl.col("smiles").replace_strict(canonical))
    smiles = sorted(set(canonical.values()))
    # Identity normalization is performed once per SMILES, not per occurrence.
    keys = {record["canonical_smiles"]: record["metric_key"] for record in normalized.values()}
    all_candidates = all_candidates.with_columns(
        pl.col("smiles").replace_strict(keys).alias("metric_key"))
    actual_formulas = {record["canonical_smiles"]: record["formula"] for record in normalized.values()}
    training_formulas = {f"train:{row['mol_id']}": row["formula"] for row in train.iter_rows(named=True)}
    keep = [not row["query_id"].startswith("train:")
            or actual_formulas[row["smiles"]] == training_formulas[row["query_id"]]
            for row in all_candidates.iter_rows(named=True)]
    all_candidates = all_candidates.filter(pl.Series(keep))
    candidate_keys = set(all_candidates.filter(pl.col("query_id").str.starts_with("train:"))[
        "metric_key"].drop_nulls().to_list())
    # Do not let metric-equivalent aliases in negative pools bypass exclusions.
    all_candidates = all_candidates.filter(~(pl.col("query_id").str.starts_with("train:")
                                             & pl.col("metric_key").is_in(excluded_keys)))
    rows = []
    for row in train.sort("mol_id").iter_rows(named=True):
        truth_key = audited_keys[row["smiles"]]
        if truth_key in excluded_keys:
            continue
        rows.append({"query_id": f"train:{row['mol_id']}", "split": "train", "cell": "corpus",
                     "truth_key": truth_key, "spectra": row["spectra"], "formula": row["formula"]})
    for row in queries.sort("qid").iter_rows(named=True):
        rows.append({"query_id": f"eval:{row['qid']}", "split": "evaluation",
                     "cell": f"{row['pool']}/{row['cls']}", "truth_key": query_keys[row["smiles"]],
                     "spectra": row["spectra"], "formula": row["formula"]})
    out.mkdir(parents=True)
    query_table = pl.DataFrame(rows)
    all_candidates = all_candidates.filter(pl.col("query_id").is_in(query_table["query_id"].implode()))
    query_table.write_parquet(out / "queries.parquet")
    all_candidates.write_parquet(out / "candidates.parquet")
    pl.DataFrame({"smiles": sorted(set(all_candidates["smiles"].to_list()))}).write_parquet(out / "molecules.parquet")
    write_json(out / "manifest.json", {
        "schema": "action-evidence-population-v1", "sources": {str(p.resolve()): sha256(p) for p in sources},
        "train_queries": sum(r["split"] == "train" for r in rows), "evaluation_queries": queries.height,
        "eligible_training_identities": eligible_count, "training_identity_budget": train_identity_budget,
        "candidate_rows": all_candidates.height, "negative_count": negatives,
        "acquisition_window": max_acquisitions, "selection": "fixed-exposure-final-checkpoint",
        "evaluation_truth_inserted": False, "supervised_training_positive_inserted": True,
        "excluded_metric_keys": sorted(excluded_keys),
        "pre_normalization_training_candidate_keys": len(candidate_keys),
        "source_attestation_sha256": sha256(source_attestation), "spectrum_libraries": libraries,
        "selected_training_acquisitions": int(sum(len(r["spectra"]) for r in rows if r["split"] == "train")),
        "training_population": "metric-identity-deduplicated SHA256 order; complete fixed-budget adapter recipe",
        "normalization_manifest": str((normalization_cache / "manifest.json").resolve()),
        "normalization_manifest_sha256": sha256(normalization_cache / "manifest.json"),
        "normalization_workers": normalization_workers,
        "outputs": {name: sha256(out / name) for name in ("queries.parquet", "candidates.parquet", "molecules.parquet")},
        "claim_scope": "conditional fixed retrieved pool; audit frozen encoder/upstream nesting separately"})
    progress("complete", training_queries=sum(r["split"] == "train" for r in rows),
             evaluation_queries=queries.height, candidate_rows=all_candidates.height)


def sparse_evidence(formulas: np.ndarray, masses: np.ndarray, mz: np.ndarray, intensity: np.ndarray,
                    adduct_name: str, ce: np.ndarray, return_edges: bool = False):
    """Per atom-distinct fragment weak mass-match observations, never path labels.

    All existing 42 ion variants are used without dense fragment×peak materialization.
    Formula aliases retain separate fragment rows. Shared peak intensity is divided
    across matching fragments to avoid duplicating it through support multiplicity.
    Missing support is an observation feature, not a calibrated absence likelihood.
    """
    adduct = parse_adduct(adduct_name)
    if adduct is None or adduct.n_mol != 1 or abs(adduct.charge) != 1:
        raise ValueError(f"unsupported adduct {adduct_name}")
    from casmi.chem import adduct_carrier

    water, carrier = adduct_carrier(adduct_name)
    carrier_mass = np.nan if carrier is None else formula_mass(carrier)
    carrier_h = 0 if carrier is None else carrier.get("H", 0)
    item_mz, valid = item_table(masses, formulas[:, ELEMENT_INDEX["H"]],
                               formulas[:, ELEMENT_INDEX["O"]], adduct.charge, carrier_mass, carrier_h, water)
    peak, item, delta = match_peaks(item_mz, valid, masses, np.argsort(masses), mz, 30., 0.003)
    frag = item // item_mz.shape[1]
    ion = item % item_mz.shape[1]
    # Distinct fragment/peak matches: multiple ion assignments are not independent observations.
    if len(peak):
        order = np.lexsort((np.abs(delta), frag, peak))
        peak, frag, delta, ion = peak[order], frag[order], delta[order], ion[order]
        keep = np.r_[True, (peak[1:] != peak[:-1]) | (frag[1:] != frag[:-1])]
        peak, frag, delta, ion = peak[keep], frag[keep], delta[keep], ion[keep]
    weights = np.sqrt(np.maximum(intensity, 0))
    weights /= max(float(weights.sum()), 1e-12)
    f = len(masses)
    evidence = np.zeros((f, 8), np.float32)
    if len(peak):
        share = weights[peak] / np.bincount(peak, minlength=len(mz))[peak]
        np.add.at(evidence[:, 0], frag, share)
        np.maximum.at(evidence[:, 1], frag, weights[peak])
        np.add.at(evidence[:, 2], frag, 1 / max(len(mz), 1))
        np.add.at(evidence[:, 3], frag, share * np.abs(delta) / np.maximum(mz[peak] * 30e-6, .003))
    evidence[:, 4] = evidence[:, 2] == 0
    evidence[:, 5] = adduct.charge
    finite_ce = np.asarray(ce)[np.isfinite(ce)]
    evidence[:, 6] = np.mean(finite_ce) / 100 if len(finite_ce) else 0
    evidence[:, 7] = len(finite_ce) == 0
    if return_edges:
        error = delta / np.maximum(mz[peak] * 30e-6, .003)
        return evidence, {"peak": peak, "fragment": frag, "ion": ion, "error": error}
    return evidence


def load_groups(packet: Path) -> tuple[list[dict], dict[str, list[dict]]]:
    manifest = json.loads((packet / "manifest.json").read_text())
    for name, expected in manifest["outputs"].items():
        if sha256(packet / name) != expected:
            raise ValueError(f"packet output changed: {name}")
    queries = pl.read_parquet(packet / "queries.parquet").to_dicts()
    groups = {q["query_id"]: [] for q in queries}
    for row in pl.read_parquet(packet / "candidates.parquet").iter_rows(named=True):
        groups[row["query_id"]].append(row)
    return queries, groups


def query_observations(spectra: SpectrumStore, spec_ids: list[int], formulas, masses) -> np.ndarray:
    values = []
    for spec_id in spec_ids:
        mz, intensity = spectra.peaks(spec_id)
        name = spectra.meta["adduct"][spec_id]
        adduct = parse_adduct(name)
        if adduct is None or adduct.n_mol != 1 or abs(adduct.charge) != 1:
            values.append(np.zeros((len(masses), 8), np.float32))
            continue
        values.append(sparse_evidence(formulas, masses, mz, intensity, name, spectra.ce[spec_id]))
    return np.stack(values)
