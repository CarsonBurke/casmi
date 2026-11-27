"""Certify the frozen C3 roster against native reader fit and copy embargoes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.c3_rerank import pool

OMNI = Path("runs/omni/omni-np/v4-joint/ema_15528.pt")
E2E = Path("runs/isoformer/e2e-v7-omni-v4-rdrop50-scalar-qstrip/ema_fixed.pt")
FWD = Path("runs/forward/v2/best.pt")
CHECKPOINTS = {
    "omni": "7660bfeccb70370476c9bdc0d5981cc9cd834995916d6bdedb14e337aa93f691",
    "e2e": "c535c1edda803170b5ed490d23c4499ec8903dd74dc046621b59f4e98b3506bc",
    "fwd_diagnostic": "e8a7d6f43cea866c33f735410274ab9a4eeb45ce1d763ea49ad31e02c0171a74",
}
V4 = Path("tmp/omni_np_v4_20261125")
GUARD = Path("tmp/simdata_20261124/guard-v2")
S3 = Path("tmp/iso_unified_20261124/lists-s3-strict")
RAG = Path("tmp/iso_rag_20261125")
FWD_PROOF = Path("tmp/toys_20261119/astra/challenge_native_sim/v2_exposure")
NP_RELEASE = Path("bench/np-series/input-v1")
NP_EXTRA = Path("bench/np-series/processed-guard-v2/extra-reference-scans.parquet")
FORMAT = "c3-reader-exposure-v1"


class Inputs:
    def __init__(self):
        self.digests = {}

    def bind(self, name, path, expected=None):
        found = receipt.file_digest(path)
        if expected is not None and expected not in (found, found["sha256"]):
            raise ValueError(f"{name}: signed input changed at {path}")
        self.digests[name] = found
        return path

    def read(self, name, path, expected=None):
        return json.loads(self.bind(name, path, expected).read_text())


def assert_zero(counts, role):
    if not counts or any(counts.values()):
        raise ValueError(f"{role} has an unsigned or nonzero overlap: {counts}")


def exact_queries(got, expected, panel):
    names = ["qid", "spectra"]
    if not got.select(names).sort("qid").equals(expected.select(names).cast(got.select(names).schema).sort("qid")):
        raise ValueError(f"{panel}: physical acquisition roster changed")


def roster(data, directory, files):
    manifest = files.read("pool", directory / "pool.json")
    if manifest["config"]["format"] != "frozen-c3-proposals-v1":
        raise ValueError("expected the frozen C3 pool")
    got = pl.read_parquet(files.bind("queries", directory / "queries.parquet", manifest["outputs"]["queries.parquet"]))
    rows = pl.read_parquet(files.bind("candidates", directory / "pool.parquet", manifest["outputs"]["pool.parquet"]),
                           columns=["panel", "qid", "key"])
    if got.select("panel", "qid").is_duplicated().any() or rows.select("panel", "qid", "key").is_duplicated().any():
        raise ValueError("frozen roster repeats a query or metric key")
    if (set(got["panel"]) != set(pool.PANELS) or got["spectra"].null_count()
            or rows.join(got.select("panel", "qid"), on=["panel", "qid"], how="anti").height):
        raise ValueError("frozen roster is incomplete")

    truth = {}
    for panel, count in zip(pool.PANELS, (500, 738, 549), strict=True):
        q = got.filter(pl.col("panel") == panel)
        if q.height != count:
            raise ValueError(f"{panel}: expected {count} requested queries")
        if panel == "w1":
            base = data / pool.W1
            feature = files.read("w1_features", base / "oof_features/features.json", manifest["inputs"]["w1_features"])
            placement = files.read("w1_placement", base / "oof_final/report.json", manifest["inputs"]["w1_placement"])
            requests = pl.read_parquet(files.bind("w1_requests", base / "oof_features/requests.parquet",
                                                   feature["outputs"]["requests.parquet"]), columns=["qid", "spectra"])
            plans = pl.read_parquet(files.bind("w1_strict_routes", base / "oof_final/writer-multi-guarded.parquet",
                                                placement["outputs"]["writer-multi-guarded.parquet"]), columns=["qid"])
            exact_queries(q, requests.join(plans, on="qid", how="semi"), panel)
            keys = pl.read_parquet(files.bind("w1_split", data / "splits/queries.parquet"),
                                   columns=["key", "mol_id"]).with_row_index("qid")
        else:
            meta = data / pool.PORTFOLIO / f"{panel}_meta.parquet"
            keys = pl.read_parquet(files.bind(f"{panel}_roster", meta, manifest["inputs"][f"{panel}_meta"]))
            if panel == "np500":
                external = data / pool.NP
                meta = data / pool.RAW[panel] / "meta.parquet"
                release = files.read("np500_series_release", data / NP_RELEASE / "manifest.json")
                external_rows = pl.read_parquet(files.bind("np500_raw_meta", meta,
                                                           release["outputs"]["input/spectra_store/meta.parquet"]),
                                                columns=["adduct_id", "mol_id"])
                adducts = external_rows["adduct_id"].to_numpy()
                owners = pl.read_parquet(files.bind("np500_external_owners", data / NP_RELEASE / "input/queries.parquet",
                                                     release["outputs"]["input/queries.parquet"]),
                                         columns=["mol_id", "molecule_id"])
                answers = pl.read_parquet(files.bind("np500_external_answers", data / NP_RELEASE / "answers.parquet",
                                                      release["outputs"]["answers.parquet"]),
                                          columns=["molecule_id", "key"])
                certified = owners.join(answers, on="molecule_id", validate="1:1")
                scans = q.select("qid", "spectra").explode("spectra", empty_as_null=False)
                owner_key = (scans.with_columns(pl.Series("mol_id", external_rows["mol_id"].to_numpy()[scans["spectra"]]))
                             .join(certified, on="mol_id", validate="m:1", how="left").select("qid", "key").unique())
                if owner_key.height != count or not owner_key.cast(keys.select("qid", "key").schema).sort("qid").equals(
                        keys.select("qid", "key").sort("qid")):
                    raise ValueError("NP500 external acquisitions have different signed owner keys")
                expected = pl.read_parquet(files.bind("np500_queries", external / "queries.parquet",
                                                      manifest["inputs"]["np500_queries"]), columns=["qid", "spectra"])
                expected = expected.with_columns(pl.Series("spectra", [
                    [s for s in scans[:pool.NSCANS] if adducts[s] >= 0] for scans in expected["spectra"]
                ], dtype=pl.List(pl.Int64)))
            else:
                for file, name in (("spectra.parquet", "writer_map"), ("molecules.parquet", "writer_molecules.parquet"),
                                   ("s_mol.npy", "writer_s_mol.npy"), ("s_domain.npy", "writer_s_domain.npy")):
                    files.bind(name, data / pool.WRITER / file, manifest["inputs"][name])
                files.bind("clean_z_holdout", data / pool.HOLDOUT, manifest["inputs"]["clean_z_holdout"])
                expected = pool.clean_z_scans(data)
            exact_queries(q, expected, panel)
        joined = q.join(keys.select("qid", "key").cast({"qid": pl.UInt32}), on="qid", how="left", validate="1:1")
        if joined["key"].null_count() or joined["key"].n_unique() != count:
            raise ValueError(f"{panel}: incomplete exact truth key join")
        truth[panel] = joined
    return truth, rows


def omni_evidence(data, files, omni_result):
    root = data / V4
    corpus_path = root / "corpus/manifest.json"
    audit = files.read("omni_joint_roles", root / "joint-plan-audit.json", omni_result["joint_plan_proof"])
    if omni_result["step"] != 15528 or omni_result["status"] != "done" or omni_result["archive"] != audit["archive"]:
        raise ValueError("expected terminal Omni V4 and its exact joint role proof")
    assert_zero(audit["overlap"], "Omni V4 joint fit")
    corpus = files.read("v4_corpus", corpus_path, audit["inputs"][(Path("data") / V4 / "corpus/manifest.json").as_posix()])
    assert_zero(corpus["report"]["overlap"], "Omni V4 positive fit")
    if corpus["scope"] != "omni-np-v4-corpus" or not corpus["report"]["final_owner_mirror_closure"]:
        raise ValueError("missing Omni V4 owner and copy closure")
    guard = files.read("v4_outer_guard", data / GUARD / "manifest.json", corpus["inputs"]["guard"])
    blocked = pl.read_parquet(files.bind("v4_blocked_keys", corpus_path.with_name("blocked-keys.parquet"),
                                         corpus["outputs"]["blocked-keys.parquet"]))["metric_key"]
    outer = pl.read_parquet(files.bind("outer_keys", data / GUARD / "outer-keys.parquet",
                                       guard["outputs"]["outer-keys.parquet"]))["metric_key"]
    veto = np.load(files.bind("v4_copy_veto", corpus_path.with_name("blocked-copy-scans.npy"),
                              corpus["outputs"]["blocked-copy-scans.npy"]), allow_pickle=False)
    corrected = Path("tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
    corpus_keys = pl.read_parquet(files.bind("corrected_corpus_keys", data / corrected,
                                             audit["inputs"][(Path("data") / corrected).as_posix()]),
                                   columns=["mol_id", "metric_key", "key"])
    active = pl.read_parquet(files.bind("v4_active_owners", corpus_path.with_name("members.parquet"),
                                        corpus["outputs"]["members.parquet"]), columns=["mol_id", "spectra"])
    active = active.filter(pl.col("spectra").list.len() > 0)
    measured = active.join(corpus_keys, on="mol_id", validate="1:1")
    if len(measured) != corpus["report"]["fit_owners"]:
        raise ValueError("one of the actual V4 positive owners has no metric key")
    positive = pl.concat([measured["key"], measured["metric_key"].rename("key")]).unique()
    rivals_path = Path("data") / V4 / "rivals/lists.parquet"
    rivals = pl.read_parquet(files.bind("v4_rival_keys", data / rivals_path.relative_to("data"),
                                        audit["inputs"][rivals_path.as_posix()]), columns=["key"])["key"].drop_nulls().unique()
    np_extra = pl.read_parquet(files.bind("np_series_known_processed_copy_rows", data / NP_EXTRA,
                                          corpus["inputs"][NP_EXTRA.as_posix()]), columns=["spectrum_row"])
    if np_extra.is_empty() or not np.isin(np_extra["spectrum_row"].to_numpy(), veto).all():
        raise ValueError("registered NP-series copy witnesses escaped the V4 veto")
    return blocked, outer, veto, positive, rivals, guard


def e2e_evidence(data, files, result, veto):
    if result != {"step": 3000, "selection": "fixed_steps", "checkpoint": "ema_fixed.pt"}:
        raise ValueError("expected E2E v7 fixed step 3000 endpoint")
    plan_dir = data / RAG / "v4-counted-donor-plan"
    layout = files.read("e2e_layout", plan_dir / "layout.json",
                        "038c366c9b9682616b0e0160c96f9aab26f07249ef9bf5f614d7dc953c27e45e")
    expected = {"backbone_checkpoint": "omni", "archive_roles": "omni_joint_roles", "copy_scans": "v4_copy_veto"}
    if any(layout["inputs"][key] != files.digests[name] for key, name in expected.items()):
        raise ValueError("E2E v7 original plan uses another backbone or guarded archive")
    cfg = layout["config"]
    for key in ("v4_blocked_scans_used", "fit_val_scan_overlap", "fit_internal_val_key_overlap"):
        if cfg[key] != 0:
            raise ValueError(f"E2E v7 original plan has an overlapping role: {key}")
    s3 = cfg["s3_inputs"]["table"]
    bags = pl.read_parquet(files.bind("e2e_native_bags", data / S3 / "bags.parquet", s3["bags.parquet"]),
                           columns=["bag_id", "spectra", "truth_key"])
    candidates = pl.read_parquet(files.bind("e2e_native_candidates", data / S3 / "lists_s3.parquet", s3["lists_s3.parquet"]),
                                 columns=["key"])
    internal = pl.read_parquet(files.bind("e2e_internal_val_keys", plan_dir / "internal-val-truth-keys.parquet",
                                          layout["inputs"]["internal_val_keys"]))["key"]
    fit = data / RAG / "e2e-topology-lanes/fit"
    sidecar = files.read("e2e_fit_sidecar", fit / "manifest.json", layout["inputs"]["fit_r25"])
    if sidecar["v4_guard"]["embargo"] != files.digests["v4_corpus"]:
        raise ValueError("E2E v7 library-fit view uses another embargo")
    exclusions = pl.read_parquet(files.bind("e2e_blocked_bags", data / RAG / "v4-flash-sidecars/blocked-fit-bags.parquet",
                                            layout["inputs"]["blocked_bags"]))["bag_id"]
    physical = pl.read_parquet(files.bind("e2e_donors", data / RAG / "wide-donors/fit-input/donors.parquet",
                                          sidecar["inputs"]["donors.parquet"]), columns=["bag_id", "lib_row", "key", "rank"])
    bags_order = np.load(files.bind("e2e_donor_bags", fit / "bag_ids.npy", sidecar["outputs"]["bag_ids.npy"]), allow_pickle=False)
    present = np.load(files.bind("e2e_donor_present", fit / "donor_present.npy", sidecar["outputs"]["donor_present.npy"]),
                      allow_pickle=False)
    pos = np.searchsorted(bags_order, physical["bag_id"].to_numpy())
    rank = physical["rank"].to_numpy()
    if (len(bags_order) != present.shape[0] or (pos >= len(bags_order)).any()
            or not np.array_equal(bags_order[pos], physical["bag_id"].to_numpy())
            or (rank >= present.shape[1]).any()):
        raise ValueError("E2E v7 donor mask does not index its signed fit donor ledger")
    donors = physical.filter(pl.Series(present[pos, rank]) & ~pl.col("bag_id").is_in(exclusions.implode()))
    if np.isin(donors["lib_row"].to_numpy(), veto).any():
        raise ValueError("E2E v7 fit donors intersect the corpus copy embargo")
    scans = bags["spectra"].explode(empty_as_null=False).drop_nulls().to_numpy()
    fit_keys = pl.concat([candidates["key"], bags["truth_key"].rename("key"), donors["key"]]).drop_nulls().unique()
    return fit_keys, internal, scans, donors.height


def fwd_diagnostic(data, files, truth, candidates):
    root = data / FWD_PROOF
    seal = files.read("fwd_replay", root / "receipt.json")
    train = files.read("fwd_optimizer_selection_replay", root / "training/receipt.json",
                       seal["source_hashes"][(FWD_PROOF / "training/receipt.json").as_posix()])
    if seal["checkpoint"] != train["hashes"][FWD.as_posix()] or seal["checkpoint"] != CHECKPOINTS["fwd_diagnostic"]:
        raise ValueError("legacy Fwd-v2 exposure replay belongs to another checkpoint")
    corpus = pl.read_parquet(files.bind("fwd_corpus_keys", data / "corpus/structures.parquet",
                                        seal["source_hashes"]["corpus/structures.parquet"]), columns=["mol_id", "key"])
    spectra = pl.read_parquet(files.bind("fwd_corpus_meta", data / "corpus/spectra_store/meta.parquet",
                                         train["hashes"]["data/corpus/spectra_store/meta.parquet"]), columns=["mol_id"])
    with np.load(files.bind("fwd_exposure_masks", root / "training/exposure.npz",
                            seal["source_hashes"][(FWD_PROOF / "training/exposure.npz").as_posix()]), allow_pickle=False) as z:
        trained = z["graph_used_by_step5180"] > 0
        selected = z["scan_read_at_selection"].astype(bool)
    if not np.array_equal(corpus["mol_id"].to_numpy(), np.arange(corpus.height)) or len(trained) != corpus.height:
        raise ValueError("legacy Fwd-v2 exposure no longer indexes the signed corpus")
    selected_owners = np.bincount(spectra["mol_id"].to_numpy()[selected], minlength=corpus.height) > 0
    exposed = corpus.filter(pl.Series(trained | selected_owners))["key"]
    views = {p: {"truth_keys_seen_fit_or_selection": int(q["key"].is_in(exposed.implode()).sum()),
                 "candidate_rows_seen_fit_or_selection": int(candidates.filter(pl.col("panel") == p)["key"].is_in(exposed.implode()).sum())}
             for p, q in truth.items()}
    q = pl.read_parquet(files.bind("fwd_w1_queries", root / "queries.parquet", seal["output_sha256"]["queries.parquet"]),
                        columns=["qid", "key", "query_exposure"]).cast({"qid": pl.UInt32})
    scans = pl.read_parquet(files.bind("fwd_w1_acquisitions", root / "acquisitions.parquet",
                                      seal["output_sha256"]["acquisitions.parquet"]), columns=["qid", "spectrum_row"])
    scans = scans.cast({"qid": pl.UInt32}).group_by("qid").agg(pl.col("spectrum_row").sort().alias("fwd_scans"))
    w1 = truth["w1"].join(q, on=["qid", "key"], how="left", validate="1:1").join(scans, on="qid", how="left", validate="1:1")
    categories = w1.with_columns(category=pl.when(pl.col("spectra").list.sort() == pl.col("fwd_scans"))
                                 .then(pl.col("query_exposure")).otherwise(pl.lit("unbound_physical_tape")))
    views["w1"]["physical_query_exposure"] = dict(categories.group_by("category").len().iter_rows())
    return views


def audit(data: Path, pool_dir: Path, out: Path):
    files = Inputs()
    with usage.Scope() as scope:
        truth, candidates = roster(data, pool_dir, files)
        for label, path in (("omni", OMNI), ("e2e", E2E), ("fwd_diagnostic", FWD)):
            files.bind(label, data.parent / path, CHECKPOINTS[label])
        omni_result = files.read("omni_result", (data.parent / OMNI).with_name("result.json"))
        e2e_result = files.read("e2e_result", (data.parent / E2E).with_name("result.json"))
        blocked, outer, veto, positive, rivals, guard = omni_evidence(data, files, omni_result)
        np500 = pl.read_parquet(files.bind("np500_truth_binding", data / pool.NP / "query_list.parquet",
                                           guard["inputs"][(pool.NP / "query_list.parquet").as_posix()]),
                               columns=["qid", "key", "spectra"])
        verified_np500 = pl.read_parquet(data / pool.NP / "queries.parquet", columns=["qid", "spectra"])
        exact_queries(np500, verified_np500, "NP500 signed reference")
        if not np500.select("qid", "key").sort("qid").equals(truth["np500"].select("qid", "key").sort("qid")):
            raise ValueError("NP500 writer truth keys differ from its signed reference")
        files.bind("w1_split", data / "splits/queries.parquet", guard["inputs"]["splits/queries.parquet"])
        e2e_fit, e2e_internal, e2e_scans, donor_rows = e2e_evidence(data, files, e2e_result, veto)
        excluded = {}
        panel_stats = {}
        for panel, q in truth.items():
            keys = q["key"]
            rows = q["spectra"].explode(empty_as_null=False).to_numpy()
            if (rows < 0).any() or (q["spectra"].list.len() == 0).any():
                raise ValueError(f"{panel}: unreadable physical query")
            if not keys.is_in(blocked.implode()).all() or not keys.is_in(outer.implode()).all():
                raise ValueError(f"{panel}: truth outside signed embargo")
            counts = {"v4_positive_truth_keys": int(keys.is_in(positive.implode()).sum()),
                      "v4_rival_truth_keys": int(keys.is_in(rivals.implode()).sum())}
            covered = None
            exposed_scan_qids = []
            if panel != "np500":
                covered = int(np.isin(rows, veto).sum())
                counts["missing_v4_copy_veto"] = len(rows) - covered
                exposed_scan_qids = (q.explode("spectra", empty_as_null=False)
                                     .filter(pl.Series(np.isin(rows, e2e_scans)))["qid"].to_list())
            assert_zero(counts, panel)
            fit_qids = q.filter(pl.col("key").is_in(e2e_fit.implode()))["qid"].to_list()
            val_qids = q.filter(pl.col("key").is_in(e2e_internal.implode()))["qid"].to_list()
            held = sorted(set(fit_qids + val_qids + exposed_scan_qids))
            if held:
                excluded[panel] = held
            if len(held) == len(q):
                raise ValueError(f"{panel}: no independent E2E v7 queries")
            panel_stats[panel] = {
                "queries": len(q), "acquisition_rows": len(rows), "omni_overlap": counts, "in_v4_copy_veto": covered,
                "e2e": {"qualified_queries": len(q) - len(held), "fit_truth_key_qids": fit_qids,
                        "internal_validation_truth_key_qids": val_qids, "direct_scan_qids": sorted(set(exposed_scan_qids))},
            }
        legacy = fwd_diagnostic(data, files, truth, candidates)
        report = {"config": {"format": FORMAT, "qualified": {"omni": list(pool.PANELS), "e2e": list(pool.PANELS)},
                             "excluded": {"e2e": excluded}, "panel": panel_stats, "e2e_unvetoed_fit_donor_rows": donor_rows,
                             "fwd_diagnostic": legacy,
                             "scope": "Fixed endpoint scoring under registered truth/series/copy guards, E2E v7 without retrieval. NP500 acquisitions use the signed external source and registered held-owner copy closure, not comparable numeric scan IDs. W1 placement and parent are retrospective archival OOF layers."},
                  "inputs": files.digests, "source": receipt.source_digests(), "versions": receipt.versions(),
                  "usage": scope.report()}
    receipt.write(out, report)
    print(json.dumps(report["config"], indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.data, args.pool, args.out)


if __name__ == "__main__":
    main()
