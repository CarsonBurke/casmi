"""Replay TreeCross's positive eligibility against registered identities and copy witnesses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import require_reference_prefix, signed
from scripts.frontier_autopsy.sources import FORWARD_FIT, TC_PARENT, pinned, treecross_fit
from scripts.omni_np.reclose_v3 import registered_copy_components
from scripts.subspec.panels import _read

CORPUS = Path("corpus/structures.parquet")
RAW_META = Path("corpus/spectra_store/meta.parquet")
ATLAS = Path("tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
OMNI = Path("tmp/omni_np_v4_20261125/corpus")
V3_COPY = Path("tmp/omni_np_v3_20261125/fit")
WITNESS = Path("tmp/redteam_keyleak_20261124/mirror_detail.parquet")
ROWS_SHA = "0330c5d0dc4b96514642458077fbe3a22b05e6b2bebb663e2d30033ca8f2c029"
PART_SHA = "3da08e8134f2b3da120c0fac02763f6ad5c008d98a62beb63c909bf611e8cb48"
OMNI_SHA = "88ffe07beee568b216eac47de9f5f6808dfeaa95ed6bc9736d4c266e38e95a27"
WITNESS_SHA = "d7783df397c5b1fd281c6b9e0a2836a4197a287f5690d3c90cce39d63b881d04"
PANEL_SIZES = {"np500-table": 500, "h1-k128": 154, "w1-disjoint": 1713}


def fit_rows(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, dict, list[Path]]:
    """Recreate the candidate-independent positive universe from the native fit implementation."""
    blocked, paths = treecross_fit(data)
    control = data / TC_PARENT / "config.json"
    cfg = _read(control)
    training = cfg["train"]
    part = Path(training["spectra_part_dir"]).resolve()
    veto = Path(training["s1p_excl_path"]).resolve()
    proof = pinned(part / "manifest.json", PART_SHA)
    raw_scan_ids = pinned(part / "spec.npy", ROWS_SHA)
    audit = data / FORWARD_FIT
    bindings = _read(audit)["inputs"]
    atlas_path, corpus, raw_meta = [signed(data / rel, bindings[str(Path("data") / rel)])
                                    for rel in (ATLAS, CORPUS, RAW_META)]
    atlas = pl.read_parquet(atlas_path, columns=["mol_id", "key", "formula", "metric_key"]).sort("mol_id")
    owners = pl.read_parquet(corpus, columns=["mol_id", "key", "formula"])
    if (not atlas.select(owners.columns).equals(owners.sort("mol_id"))
            or not np.array_equal(atlas["mol_id"].to_numpy(), np.arange(len(atlas)))):
        raise ValueError("corrected key atlas no longer binds TreeCross's raw owner rows")
    meta = pl.read_parquet(raw_meta, columns=["spec_id", "mol_id"])
    scans = np.load(raw_scan_ids, mmap_mode="r", allow_pickle=False)
    if (len(scans) != _read(proof)["rows"] or scans.min() < 0 or scans.max() >= len(meta)
            or np.unique(scans).size != scans.size):
        raise ValueError("eligible SpectrumPart no longer addresses native physical rows")
    veto_owners = np.unique(np.load(veto, mmap_mode="r", allow_pickle=False))
    raw_owner = meta["mol_id"].to_numpy()[scans]
    if raw_owner.max() >= len(atlas):
        raise ValueError("a SpectrumPart owner is outside its corrected key atlas")
    allowed = (~atlas["key"].is_in(sorted(blocked)).to_numpy()
               & ~np.isin(atlas["mol_id"].to_numpy(), veto_owners))
    eligible = allowed[raw_owner]
    have_scans = np.bincount(raw_owner[eligible], minlength=len(atlas)) > 0
    multi = (atlas.filter(pl.Series(have_scans)).with_columns(group_size=pl.len().over("formula"))
             .filter(pl.col("group_size") >= 2).drop("group_size"))
    admitted = np.isin(raw_owner, multi["mol_id"].to_numpy())
    attestation = {
        "s1p_excluded_mols": len(veto_owners), "n_clean_owners": int(have_scans.sum()),
        "n_clean_spectra": int(eligible.sum()), "n_multi_owner_groups": multi["formula"].n_unique(),
        "n_multi_owner_mols": len(multi),
    }
    if any(value != cfg["corpus"][name] for name, value in attestation.items()):
        raise ValueError("TreeCross fit eligibility does not reproduce its configuration")
    attestation["positive_eligible_scans"] = int(admitted.sum())
    attestation["corrected_owner_key_differences"] = int(multi.filter(pl.col("key") != pl.col("metric_key")).height)
    return atlas, meta, scans[admitted], attestation, [*paths, proof, raw_scan_ids, veto, audit, atlas_path, raw_meta]


def panel_queries(data: Path, directory: Path) -> tuple[dict[str, pl.DataFrame], list[Path]]:
    queries, files = {}, []
    for name, size in PANEL_SIZES.items():
        proof = directory / f"{name}.json"
        qfile = signed(directory / f"{name}-queries.parquet", _read(proof)["inputs"]["outputs"][0])
        lane = {"np500-table": "np500-k128", "w1-disjoint": "w1"}.get(name, name)
        table = data / f"tmp/iso_unified_20261124/eval/{lane}/bags.parquet"
        source = pl.read_parquet(table)
        if "variant" in source.columns:
            source = source.filter(variant="primary")
        use = pl.read_parquet(qfile, columns=["qid"])
        q = source.select("qid", "truth_key").join(use, on="qid", validate="1:1").sort("qid")
        if len(q) != size or len(use) != size or q["truth_key"].null_count():
            raise ValueError(f"{name}: the native autopsy scope and physical held owners disagree")
        queries[name] = q
        files += [proof, qfile, table]
    return queries, files


def spectrum_pairs(sources: pl.DataFrame, queries: pl.DataFrame, roots: np.ndarray,
                   admitted: np.ndarray) -> pl.DataFrame:
    """Count unique physical fit scans sharing registered roots with each admitted W1 query."""
    src = sources.join(queries.select("qid"), on="qid", how="semi")
    owners = src.select("qid", copy_root=pl.Series(roots[src["spectrum"].to_numpy()])).unique()
    training = pl.DataFrame({"fit_scan": admitted, "copy_root": roots[admitted]})
    return owners.join(training, on="copy_root", how="inner").sort("qid", "fit_scan")


def hit_summary(pairs: pl.DataFrame) -> dict:
    return {"query_fit_scan_pairs": len(pairs), "queries": pairs["qid"].n_unique(),
            "distinct_fit_scans": pairs["fit_scan"].n_unique(), "qids": pairs["qid"].unique().sort().to_list()}


def audit(data: Path, directory: Path) -> tuple[dict, list[Path]]:
    atlas, meta, admitted, result, files = fit_rows(data)
    queries, panel_files = panel_queries(data, directory)
    v4 = pinned(data / OMNI / "manifest.json", OMNI_SHA)
    v4_stamp = _read(v4)
    broad = signed(v4.with_name("blocked-copy-scans.npy"), v4_stamp["outputs"]["blocked-copy-scans.npy"])
    broad_scans = np.load(broad, allow_pickle=False)
    v3 = data / V3_COPY / "manifest.json"
    copy = signed(v3.with_name("copy-closure.json"), _read(v3)["new_acquisition_components"])
    copy_stamp = _read(copy)
    library = signed(data / "library/spectra_store/meta.parquet",
                     copy_stamp["inputs"]["data/library/spectra_store/meta.parquet"])
    library_meta = pl.read_parquet(library, columns=["spec_id", "mol_id"])
    require_reference_prefix(meta, library_meta)
    roots, full, active, _, _, sources = registered_copy_components(data)
    graph_bindings = {Path(k).resolve(): stamp for k, stamp in copy_stamp["inputs"].items()}
    for path in sources:
        signed(path, graph_bindings[path.resolve()])
    graph_tape = signed(copy.with_name("copy-components.npz"), copy_stamp["components"])
    with np.load(graph_tape, allow_pickle=False) as expected:
        if not np.array_equal(roots[expected["scan"]], expected["root"]):
            raise ValueError("the connected copy graph differs from its signed V3 fit projection")
    if (len(roots) != len(library_meta) or len(broad_scans) != 477600
            or not np.isin(np.unique(full["spectrum"].to_numpy()), broad_scans).all()):
        raise ValueError("TreeCross copy audit does not reproduce Omni V4's registered raw scope")

    library_owners = library_meta["mol_id"].to_numpy()
    fit_owner = meta["mol_id"].to_numpy()[admitted]
    corrected = atlas["metric_key"].gather(fit_owner)
    fit = pl.DataFrame({"fit_scan": admitted, "fit_mol": fit_owner, "truth_key": corrected})
    broad_hit = np.isin(admitted, broad_scans)
    result["broad_omni_v4_veto"] = {"registered_scan_veto_count": len(broad_scans),
                                  "treecross_eligible_scans": int(broad_hit.sum()),
                                  "treecross_eligible_owners": len(np.unique(fit_owner[broad_hit]))}
    result["panels"] = {}
    for name, query in queries.items():
        keys = query["truth_key"].unique()
        direct = fit.join(query, on="truth_key", how="inner")
        held_owners = atlas.filter(pl.col("metric_key").is_in(keys.implode())).select(
            "mol_id", truth_key="metric_key")
        held_scan = np.flatnonzero(np.isin(library_owners, held_owners["mol_id"].to_numpy()))
        owned = (pl.DataFrame({"spectrum": held_scan, "mol_id": library_owners[held_scan]})
                 .join(held_owners, on="mol_id", validate="m:1")
                 .join(query, on="truth_key", validate="m:m").select("qid", "spectrum"))
        owner_copies = spectrum_pairs(owned, query, roots, admitted)
        span = np.isin(roots[admitted], np.unique(roots[held_scan]))
        if owner_copies["fit_scan"].n_unique() != int(span.sum()):
            raise ValueError(f"{name}: joined copy roots disagree with the panel-wide physical scan count")
        result["panels"][name] = {
            "corrected_exact_positive_eligibility": hit_summary(direct),
            "corrected_truth_owner_copy_eligibility": hit_summary(owner_copies),
            "corrected_corpus_truth_owners": len(held_owners), "registered_library_scans_of_exact_owners": len(held_scan),
            "positive_fit_scans_linking_to_these_owner_roots": int(span.sum()),
            "positive_fit_owners_linking_to_these_owner_roots": len(np.unique(fit_owner[span])),
        }
    w1 = queries["w1-disjoint"]
    wt = pinned(data / WITNESS, WITNESS_SHA)
    records = pl.read_parquet(wt, columns=["spec", "owner", "truth_scan", "truth", "tkey"])
    spec, truth = records["spec"].to_numpy(), records["truth_scan"].to_numpy()
    if (min(spec.min(), truth.min()) < 0 or max(spec.max(), truth.max()) >= len(library_owners)
            or not np.array_equal(library_owners[spec], records["owner"].to_numpy())
            or not np.array_equal(library_owners[truth], records["truth"].to_numpy())):
        raise ValueError("the earlier W1 copy witnesses address different raw owner/acquisition rows")
    witnesses = (records.filter(pl.col("spec").is_in(pl.Series(admitted).implode()))
                 .select(fit_scan="spec", truth_key="tkey").join(w1, on="truth_key", how="inner").unique())
    result["panels"]["w1-disjoint"] |= {
        "active_query_copy_eligibility": hit_summary(spectrum_pairs(active, w1, roots, admitted)),
        "full_source_copy_eligibility": hit_summary(spectrum_pairs(full, w1, roots, admitted)),
        "older_135_pair_witness_eligibility": hit_summary(witnesses),
    }
    for panel in result["panels"].values():
        panel["registered_exposure_veto_qids"] = sorted({qid for summary in panel.values() if isinstance(summary, dict)
                                                          for qid in summary["qids"]})
    result["scope"] = ("Eligible positive owners/scans from the archived sampler; actual training draws are unavailable. "
                       "W1 has physical active and full-source copy-root reads. H1 and NP500 read roots of exact corrected "
                       "owners present in the signed library; closure of external query-store scans and all negative "
                       "roles is unresolved.")
    return result, [*files, *panel_files, v4, broad, v3, copy, library, graph_tape, wt, *sources]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--read", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        report, files = audit(args.data.resolve(), args.read)
    report["usage"] = scope.report()
    receipt.write(args.out, receipt.receipt({"inputs": sorted(set(files))}, report))
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
