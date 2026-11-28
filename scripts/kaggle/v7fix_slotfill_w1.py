"""Prepare paired W1 writer inputs from archived v7-fix prewriter channels."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from scripts.kaggle.v7fix_clean_append import KEYS, METRIC, OVERLAY, _match_novel
from scripts.kaggle.v7fix_clean_slotfill_h1 import BUNDLE, BUNDLE_SHA

FORMAT = "casmi-v7fix-w1-slotfill-archive-v1"
PANEL = "w1"
POOL = "eval_v2g/pool.parquet"
TAIL = "eval_v2g/ranked_v3_frag_hn_nosid.parquet"
SHORT = "eval_v2g/shortlist_v3_frag_nosid_f.parquet"
SHORT_SHA = "c0aace107e00f20ca6ce423c9b4f9bef0277361b796fc128575a414a5f2b7bb7"
SCORE = "tmp/omnifull_20261120/ship/parity_nbl_mk_em1_dev.parquet"
SCORE_SHA = "d28ea13c9268eddb24ed2b2514812b5bec4565efa73f114b5425886da6cde512"
OVERLAY_SHA = "06b247a2ecec3edeaf6df5c0e22f19747a8de30b87fddf7add225470231b9d09"
RELEASE_MODEL = "models/ranker_s2o_nbl_mk_em1_r300"
NATIVE_TOP = 500
MISSING_QID = 910
CLASS_COUNTS = {"C1": 67, "C2": 907, "C3": 739}
COHORT_CLASSES = {"c3": ("C3",), "c12": ("C1", "C2"), "disjoint": tuple(CLASS_COUNTS)}
FLAGS = ("in_pubchem", "in_coconut", "in_lotus", "generated")
RANKING = (*KEYS, "smiles", "formula", "score", *FLAGS)


def bind_roster(data, inputs, cohort):
    from casmi import receipt
    from scripts.kaggle.stage_clean_v5 import CHECKPOINT_SHA256, DECODE_SHA256
    from scripts.specworld.evaluate_clean_writer import DECODE_FORMAT, ISSUE_FORMAT, ROLES
    from scripts.specworld.evaluate_clean_writer import SCORE_SHA as PHYSICAL_SHA
    from scripts.specworld.fit_clean_writer_incumbent import ISSUE, ISSUE_SHA
    from scripts.specworld.formula_picker_panels import W1_LEDGER, W1_SHA256, open_score_panel
    from scripts.specworld.read_union_incumbent import _artifact, _read
    from scripts.specworld.score_clean_writer_incumbent import issued_prefix

    score_dir = data / ROLES.relative_to("data") / "score"
    physical = _read(inputs, score_dir / "manifest.json", PHYSICAL_SHA)["panels"][PANEL]
    _, spectra = open_score_panel(score_dir, PANEL)
    if spectra.resolve() != (data / "corpus/spectra_store").resolve():
        raise ValueError("the signed W1 scans address another raw SpectrumStore")
    q_tape, s_tape = (_artifact(inputs, score_dir / PANEL, physical, name)
                       for name in ("queries.parquet", "scans.parquet"))
    queries = pl.read_parquet(q_tape).select("qid", "bag_id", "spectra").sort("qid")
    scans = pl.read_parquet(s_tape, columns=["qid", "bag_id", "spectrum_row"])
    if (queries.height != 1713 or scans.height != physical["counts"]["scans"]
            or not queries.select("qid", "bag_id", spectrum_row="spectra").explode("spectrum_row").equals(scans)):
        raise ValueError("the signed W1 scan order changed")

    issue_dir = data / ISSUE
    issue = _read(inputs, issue_dir / "issue.json", ISSUE_SHA)
    decode_dir = issue_dir.with_name("outer-decode")
    decode = _read(inputs, decode_dir / "decode.json", DECODE_SHA256)
    if (issue["format"] != ISSUE_FORMAT or decode["format"] != DECODE_FORMAT
            or issue["decode"] != receipt.file_digest(decode_dir / "decode.json")
            or issue["checkpoint"] != decode["checkpoint"] or issue["checkpoint"]["sha256"] != CHECKPOINT_SHA256
            or any(decode["inputs"][str(path)] != inputs.digests[str(path)] for path in (q_tape, s_tape))):
        raise ValueError("expected the clean checkpoint's signed blind W1 issue on these acquisitions")
    q_issue = pl.read_parquet(_artifact(inputs, issue_dir, issue, "w1/queries.parquet")).sort("qid")
    if not q_issue.select("qid", "bag_id").equals(queries.select("qid", "bag_id")):
        raise ValueError("clean K16 W1 issue covers different owners")
    offered = pl.read_parquet(_artifact(inputs, issue_dir, issue, "w1/offers.parquet"))
    offers = issued_prefix(offered, q_issue)
    if cohort != "disjoint":
        signed = pl.read_parquet(inputs.bind(data / W1_LEDGER, W1_SHA256),
                                columns=["qid", "bag_id", "cls", "guarded", "any_candidate_identity_donor"])
        classes = COHORT_CLASSES[cohort]
        held = signed.filter(pl.col("cls").is_in(classes) & pl.col("guarded") & ~pl.col("any_candidate_identity_donor"))
        addresses = held.select(pl.col("qid", "bag_id").cast(pl.Int64)).sort("qid")
        queries = queries.join(addresses, on=("qid", "bag_id"), how="semi", maintain_order="left")
        if (dict(held.group_by("cls").len().iter_rows()) != {c: CLASS_COUNTS[c] for c in classes}
                or not queries.select("qid", "bag_id").equals(addresses)):
            raise ValueError(f"the signed donor-disjoint {cohort} owners differ from the archived acquisitions")
    queries = queries.with_columns(molecule_id=pl.format("w1-{}", pl.col("qid"))).cast({"qid": pl.UInt32})
    return queries, offers.cast({"qid": pl.UInt32}).join(queries.select("qid"), on="qid", how="semi"), spectra, physical


def bind_parent(data, inputs):
    from scripts.specworld.read_union_incumbent import _read

    overlay = data / OVERLAY
    header = _read(inputs, overlay / "casmi-overlay.json", OVERLAY_SHA)["stage2_omni"]
    if header["features"] != 184 or not header["withheld_analogs"] or set(header["folds"]) != {f"fold{i}.txt" for i in range(5)}:
        raise ValueError("the overlay is not the .518 release with its 184-feature combiner")
    for name, sha in header["folds"].items():
        inputs.bind(overlay / "data/models/ranker_s2" / name, sha)
        inputs.bind(data / RELEASE_MODEL / name, sha)
    pool = inputs.bind(data / POOL)
    tail = inputs.bind(data / TAIL)
    short = inputs.bind(data / SHORT, SHORT_SHA)
    stage2 = inputs.bind(data / SCORE, SCORE_SHA)
    bundle = data / BUNDLE
    inputs.bind(bundle / "casmi-release.json", BUNDLE_SHA)
    return pool, tail, short, stage2, bundle


def full_ranking(pool, tail, short, stage2, qids, lift):
    archived = pl.col("qid").is_in(qids.implode())
    candidates = (pl.scan_parquet(pool).filter(archived).select(*KEYS, "smiles", "formula", *FLAGS)
                  .collect(engine="streaming").sort(KEYS))
    stage1 = (pl.scan_parquet(tail).filter(archived).select(*KEYS, "rank_score")
              .collect(engine="streaming").sort(KEYS))
    if (not candidates.select(KEYS).equals(stage1.select(KEYS)) or candidates.select(KEYS).is_duplicated().any()
            or not stage1["rank_score"].is_finite().all() or not candidates["qid"].unique().sort().equals(qids)):
        raise ValueError("archived guided pool and Stage-1 tail lost literal drawing alignment")
    chosen = pl.col("rank_score").rank("ordinal", descending=True).over("qid") <= NATIVE_TOP
    selected = candidates.filter(stage1.select(chosen).to_series()).select(*KEYS, "smiles", "formula")
    expected = pl.scan_parquet(short).filter(archived).select(*selected.columns).collect().sort(KEYS)
    served = pl.scan_parquet(stage2).filter(archived).select(*KEYS, "formula", "score_served").collect().sort(KEYS)
    if (not selected.equals(expected) or not selected.select(*KEYS, "formula").equals(served.select(*KEYS, "formula"))
            or not served["score_served"].is_finite().all()):
        raise ValueError("archived Stage-1 top 500 did not reconstruct the .518 booster’s exact drawing inputs")
    result = (candidates.with_columns(tail_score=stage1["rank_score"].cast(pl.Float64) - lift)
              .join(served.select(*KEYS, "score_served"), on=KEYS, how="left", maintain_order="left", validate="1:1")
              .select(*RANKING[:-5], score=pl.coalesce(pl.col("score_served") + lift, "tail_score"),
                      **{flag: pl.col(flag) for flag in FLAGS}))
    if result.height != candidates.height:
        raise ValueError("reconstructing historical Stage 2 changed the full native pool")
    return result, selected.select(KEYS)


def literal_offers(novel, ordering, workers):
    from casmi.cache import cached_values
    from casmi.chem import parse_formula
    from casmi.generate.pipeline import IDENTITY_CACHE, _identities

    smiles = novel["smiles"].unique().sort().to_list()
    identities = cached_values(IDENTITY_CACHE, smiles, _identities,
                               {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64}, workers, chunk=256)
    drawn = novel.join(identities.rename({"formula": "literal_formula"}), on="smiles", how="left", validate="m:1")
    forms = {f: parse_formula(f) for f in set(drawn["formula"]) | set(drawn["literal_formula"].drop_nulls())}
    if (drawn["ik14"].null_count() or not drawn["mono"].is_finite().all() or drawn.select(KEYS).is_duplicated().any()
            or any(forms[a] != forms.get(b) for a, b in drawn.select("formula", "literal_formula").iter_rows())):
        raise ValueError("clean K16 drawing changed its literal identity or formula")
    return (drawn.join(ordering.select(*METRIC, "source_rank"), on=METRIC, validate="1:1")
            .select(*KEYS, "metric_key", "smiles", "formula", "source_rank").sort("qid", "source_rank"))


def prepare(data: Path, out: Path, cohort: str, shard_queries: int, workers: int) -> dict:
    from casmi import receipt, usage
    from scripts.frag_physics.roster import Inputs

    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        queries, offers, spectra, physical = bind_roster(data, inputs, cohort)
        pool, tail, short, stage2, bundle = bind_parent(data, inputs)
        covered = pl.scan_parquet(stage2).select("qid").unique().collect().sort("qid")
        expected_qids = pl.Series("qid", [q for q in range(2750) if q != MISSING_QID], dtype=pl.UInt32)
        missing = queries.join(covered, on="qid", how="anti")["qid"].to_list()
        if not covered["qid"].equals(expected_qids) or missing != ([MISSING_QID] if cohort != "c3" else []):
            raise ValueError("the frozen archive must omit exactly W1 qid 910 on the held roster")
        for path in (pool, tail):
            if pl.scan_parquet(path).filter(pl.col("qid") == MISSING_QID).select(pl.len()).collect().item():
                raise ValueError("qid 910 has a native tail despite its missing Stage-2 drawing table")
        stage1_max = pl.scan_parquet(tail).select(pl.col("rank_score").abs().max()).collect().item()
        stage2_max = pl.scan_parquet(stage2).select(pl.col("score_served").abs().max()).collect().item()
        lift = 2 * max(stage1_max, stage2_max) + 1  # Exact frozen rank.above_shortlist arithmetic.
        queries.write_parquet(stage / "queries.parquet")
        shards = []
        covered = queries.filter(~pl.col("qid").is_in(missing))
        for i, owners in enumerate(covered.iter_slices(shard_queries)):
            part = stage / f"shard-{i:03d}"
            part.mkdir()
            native, selected = full_ranking(pool, tail, short, stage2, owners["qid"], lift)
            tape = part / "ranked.parquet"
            native.write_parquet(tape)
            ranked_rows = native.height
            del native
            issued = offers.join(owners.select("qid"), on="qid", how="semi", maintain_order="left")
            novel, in_short, in_tail = _match_novel(tape, selected, issued, workers)
            literal = literal_offers(novel, issued, workers)
            if (literal.height != novel.height or literal.select(KEYS).is_duplicated().any()
                    or pl.scan_parquet(tape).select(KEYS).join(literal.select(KEYS).lazy(), on=KEYS, how="semi")
                    .select(pl.len()).collect(engine="streaming").item()):
                raise ValueError("the full native pool shares a literal drawing with the supposedly novel K16 tape")
            owners.write_parquet(part / "queries.parquet")
            literal.write_parquet(part / "offers.parquet")
            shards.append({
                "dir": part.name, "queries": len(owners), "scans": int(owners["spectra"].list.len().sum()),
                "ranked_rows": ranked_rows, "stage2_rows": selected.height, "issued_k16": len(issued),
                "clean_offers": len(literal), "excluded_shortlist": in_short, "excluded_tail": in_tail,
                "outputs": {name: receipt.file_digest(part / name)
                            for name in ("ranked.parquet", "queries.parquet", "offers.parquet")},
            })
        plan = {
            "format": FORMAT, "scope": "Matched W1 archives using release-fit .518 boosters and historical input channels",
            "cohort": cohort, "queries": len(queries), "missing_native_qids": missing,
            "unservable_k16": offers.filter(pl.col("qid").is_in(missing)).height,
            "query_id": "molecule_id is the label-free W1 qid rendered as a string",
            "spectra": str(spectra.resolve()), "physical_spectra": physical["physical"],
            "bundle": str(bundle.resolve()), "stage2_lift": lift, "shards": shards,
            "outputs": {"queries.parquet": receipt.file_digest(stage / "queries.parquet")},
            "source": receipt.file_digest(Path(__file__)), "inputs": inputs.digests, "usage": scope.report(),
        }
        receipt.write(stage / "plan.json", plan)
        stage.rename(out)
    return plan


def issued_shard(prepared, scores, plan, part, plan_digest, inputs, slotfill):
    from scripts.kaggle.v7fix_clean_append import PINNED
    from scripts.kaggle.v7fix_slotfill_assay import ARMS
    from scripts.kaggle.v7fix_slotfill_assay import FORMAT as ASSAY_FORMAT
    from scripts.specworld.read_union_incumbent import _artifact, _read

    shard_dir = prepared / part["dir"]
    scored_dir = scores / part["dir"]
    if scored_dir == shard_dir:
        scored_dir /= "scores"
    predicted = _read(inputs, scored_dir / "scores.json")
    if (predicted["format"] != ASSAY_FORMAT or predicted["plan"] != plan_digest
            or predicted["slotfill_source"] != slotfill
            or predicted["overlay_submit"]["sha256"] != PINNED["tree/src/casmi/submit.py"]):
        raise ValueError(f"{part['dir']} was not issued by the frozen v7-fix overlay for this plan")
    report = _read(inputs, _artifact(inputs, scored_dir, predicted, "manifest.json"))
    bound, base = report["inputs"], report["base"]
    if (report["format"] != "casmi-v7fix-clean-slotfill-v1" or report["source"] != slotfill
            or report["queries"] != part["queries"] or report["ranked_rows"] != part["ranked_rows"]
            or report["clean_offers"] != part["clean_offers"] or bound["native_rows"] is not None
            or any(bound[name] != part["outputs"][f"{name}.parquet"] for name in ("ranked", "queries", "offers"))
            or bound["writer"]["release"]["sha256"] != BUNDLE_SHA or base["policy"] != "slot_fill"
            or min(base["read_share_of_queries"], base["written"]["decoded_queries"] / part["queries"]) < .5):
        raise ValueError(f"{part['dir']} slot-fill inputs or policy differ from the frozen plan")
    for name, expected in bound["spectra"].items():
        inputs.bind(Path(plan["spectra"]) / name, expected)
    roster = pl.read_parquet(_artifact(inputs, shard_dir, part, "queries.parquet")).sort("qid")
    guesses = {}
    drawings = (*KEYS, "smiles")
    slots = {}
    for arm in ARMS:
        guesses[arm] = pl.read_parquet(_artifact(inputs, scored_dir, predicted, f"{arm}-issued.parquet")).sort("qid")
        frame = guesses[arm]
        if (not frame["qid"].equals(roster["qid"]) or frame["smiles"].null_count()
                or not frame["smiles"].list.len().is_between(1, 25).all()):
            raise ValueError(f"{part['dir']} {arm} did not issue the full planned roster")
        slots[arm] = pl.read_parquet(_artifact(inputs, scored_dir, report, f"{arm}-slots.parquet"), columns=list(drawings))
    appended = slots["append"].join(slots["base"], on=drawings, how="anti")
    offers = pl.read_parquet(_artifact(inputs, shard_dir, part, "offers.parquet"))
    accepted = appended.join(offers.select(*drawings, "metric_key"), on=drawings, validate="1:1")
    if (accepted.height != appended.height or accepted.height != report["appended"]
            or slots["base"].join(slots["append"], on=drawings, how="anti").height):
        raise ValueError(f"{part['dir']} changed a native slot drawing or added an unsigned offer")
    return roster, guesses, accepted.select(METRIC)


def paired_read(data: Path, prepared: Path, scores: Path, workers: int) -> dict:
    from casmi import receipt, usage
    from casmi.chem import metric_keys
    from scripts.frag_physics.roster import Inputs
    from scripts.iso_unified.evaluate import paired
    from scripts.kaggle.v7fix_slotfill_assay import ARMS, ROOT
    from scripts.specworld.formula_picker_panels import W1_LEDGER, W1_SHA256
    from scripts.specworld.read_union_incumbent import _artifact, _read

    out = prepared / "paired"
    if out.exists():
        raise FileExistsError(out)
    inputs = Inputs()
    plan_path = inputs.bind(prepared / "plan.json")
    plan = _read(inputs, plan_path)
    expected = {
        cohort: (sum(CLASS_COUNTS[c] for c in classes), [MISSING_QID] if "C2" in classes else [])
        for cohort, classes in COHORT_CLASSES.items()
    }
    if (plan["format"] != FORMAT or
            (plan["queries"], plan["missing_native_qids"]) != expected.get(plan["cohort"])):
        raise ValueError("unexpected frozen W1 slot-fill plan")
    shard_names = [part["dir"] for part in plan["shards"]]
    if not shard_names or len(set(shard_names)) != len(shard_names):
        raise ValueError("W1 plan repeats a slot-fill shard")
    slotfill = receipt.file_digest(inputs.bind(ROOT / "kaggle/writer/v7fix_clean_slotfill.py"))
    with usage.Scope() as scope, TemporaryDirectory(dir=prepared, prefix=".w1-slotfill-read-") as tmp:
        roster = pl.read_parquet(_artifact(inputs, prepared, plan, "queries.parquet")).sort("qid")
        records = [issued_shard(prepared, scores, plan, part, inputs.digests[str(plan_path)], inputs, slotfill)
                   for part in plan["shards"]]
        live = pl.concat([queries for queries, _, _ in records]).sort("qid")
        missing = plan["missing_native_qids"]
        if not live.equals(roster.filter(~pl.col("qid").is_in(missing))):
            raise ValueError("the W1 assay has different owners or scans than the prepared plan")
        labels = pl.read_parquet(inputs.bind(data / W1_LEDGER, W1_SHA256),
                                 columns=["qid", "bag_id", "spectra", "cls", "family", "truth_key",
                                          "guarded", "any_candidate_identity_donor"])
        labels = labels.filter(pl.col("guarded") & ~pl.col("any_candidate_identity_donor"))
        classes = COHORT_CLASSES[plan["cohort"]]
        labels = labels.filter(pl.col("cls").is_in(classes))
        labels = labels.cast({name: roster.schema[name] for name in ("qid", "bag_id", "spectra")})
        owners = roster.join(labels, on=("qid", "bag_id", "spectra"), validate="1:1", maintain_order="left")
        if (owners.height != len(labels) or owners.height != plan["queries"]
                or owners.select("truth_key", "family").null_count().row(0) != (0, 0)):
            raise ValueError("the W1 assay differs from the signed families, truth keys or ordered acquisitions")
        accepted = pl.concat([keys for _, _, keys in records])
        if accepted.select(METRIC).is_duplicated().any():
            raise ValueError("an appended W1 proposal is duplicated in the slot-fill shards")
        predictions = {arm: pl.concat([guesses[arm] for _, guesses, _ in records]).sort("qid") for arm in ARMS}
        smiles = sorted({s for table in predictions.values() for row in table["smiles"] for s in row})
        keys = {s: k.decode("ascii") for s, k in zip(smiles, metric_keys(smiles, workers), strict=True)}
        for arm, frame in predictions.items():
            joined = owners.select("qid", "truth_key").join(frame, on="qid", how="left", validate="1:1",
                                                            maintain_order="left")
            ranks = []
            for truth_key, row in joined.select("truth_key", "smiles").iter_rows():
                distinct = list(dict.fromkeys(keys[s] for s in row or [] if keys[s]))
                ranks.append(distinct.index(truth_key) + 1 if truth_key in distinct else None)
            owners = owners.with_columns(pl.Series(f"{arm}_rank", ranks, dtype=pl.UInt8)).with_columns(
                (1. / pl.col(f"{arm}_rank")).fill_null(0.).alias(f"{arm}_rr"))
        owners = (owners.join(accepted.rename({"metric_key": "truth_key"}).with_columns(proposed=pl.lit(True)),
                             on=("qid", "truth_key"), how="left", validate="1:1", maintain_order="left")
                  .with_columns(pl.col("proposed").fill_null(False), delta=pl.col("append_rr") - pl.col("base_rr"))
                  .with_columns(proposal_delta=pl.when("proposed").then("append_rr").otherwise(0.))
                  .with_columns(ordering_delta=pl.col("delta") - pl.col("proposal_delta")))
        if owners.filter(pl.col("proposed") & pl.col("base_rank").is_not_null()).height:
            raise ValueError("a supposedly novel proposal was already issued by the frozen parent")
        overall = paired(owners["delta"].to_numpy(), owners["family"].to_numpy(), draws=5000)
        class_results = {}
        for name in classes:
            group = owners.filter(cls=name)
            if group.height != CLASS_COUNTS[name]:
                raise ValueError(f"expected the complete signed W1 {name} denominator")
            contrast = paired(group["delta"].to_numpy(), group["family"].to_numpy(), draws=5000)
            counts = group.select(
                base_hits=pl.col("base_rank").is_not_null().sum(), append_hits=pl.col("append_rank").is_not_null().sum(),
                base_top1=(pl.col("base_rank") == 1).sum(), append_top1=(pl.col("append_rank") == 1).sum(),
                new_truth_proposals=pl.col("proposed").sum(), new_truths_issued=(pl.col("proposal_delta") > 0).sum(),
                shared_improved=(pl.col("ordering_delta") > 0).sum(), shared_lost=(pl.col("ordering_delta") < 0).sum(),
            ).row(0, named=True)
            class_results[name] = {
                "queries": group.height, "base": group["base_rr"].mean(), "append": group["append_rr"].mean(), **contrast,
                "proposal_delta": group["proposal_delta"].mean(), "ordering_delta": group["ordering_delta"].mean(), **counts,
            }
        if "C3" in class_results:
            class_results["C3"]["positive_gate"] = class_results["C3"]["ci95"][0] > 0
        stage = Path(tmp) / "paired"
        stage.mkdir()
        tape = stage / "paired-rr.parquet"
        owners.select("qid", "bag_id", "family", "cls", "base_rank", "append_rank", "base_rr", "append_rr", "delta",
                      "proposed", "proposal_delta", "ordering_delta").write_parquet(tape)
        report = {
            "format": FORMAT, "scope": plan["scope"], "cohort": plan["cohort"], "queries": owners.height,
            "shards": len(shard_names), "single_stock_decode": len(shard_names) == 1, "missing_native_qids": missing,
            "base": owners["base_rr"].mean(), "append": owners["append_rr"].mean(), **overall,
            "classes": class_results,
            "inputs": inputs.digests, "outputs": {tape.name: receipt.file_digest(tape)}, "usage": scope.report(),
        }
        if "C3" in class_results:
            report["c3"] = class_results["C3"]
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)
    return report


def main() -> None:
    from casmi.specworld.data import check_unsealed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", choices=("prepare", "read"), default="prepare")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scores", type=Path, help="root containing the scored shard directories")
    parser.add_argument("--cohort", choices=tuple(COHORT_CLASSES), default="c3")
    parser.add_argument("--shard-queries", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.shard_queries < 1 or not 1 <= args.workers <= min(8, len(os.sched_getaffinity(0))):
        parser.error("positive shard size and admitted worker count required")
    data, out = map(check_unsealed, (args.data, args.out))
    if args.phase == "read":
        report = paired_read(data, out, check_unsealed(args.scores or out), args.workers)
        print(json.dumps({"queries": report["queries"], "classes": report["classes"]}, indent=2))
    else:
        plan = prepare(data, out, args.cohort, args.shard_queries, args.workers)
        print(f"prepared {plan['queries']} archived W1 owners over {len(plan['shards'])} rank shards at {args.out}")


if __name__ == "__main__":
    main()
