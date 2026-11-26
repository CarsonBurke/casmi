"""Compare DPO generation with matched shuffled rewards and the untouched writer."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import bound_path, read_json, require_digest, verify_writer_release
from casmi.bench.__main__ import paired_intervals
from casmi.compile_cache import grant
from scripts.editsearch import c3_feedback_eval as judge
from scripts.editsearch import c3_feedback_loop as loop
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_inputs import _verified_output

FORMAT = "c3-dpo-held-v1"
LANES = ("round1", "dpo", "dpo-shuffle")
POOL = ("z_np",)
DRAWS = 256
PARENTS = Path("tmp/c3_mixed_parent_20261125/held-catalogue-order-closed")


def compare_fits(real: dict, shuffled: dict) -> None:
    if (real.get("objective") != "dpo" or real.get("steps") != 400
            or real.get("reward") != "signed verifier"
            or shuffled != real | {"reward": "within-query permutation, PCG64 seed 0"}):
        raise ValueError("Held DPO checkpoints must differ only in their registered reward assignment")


def validate_tape(tape: dict, length: int) -> None:
    shape = (len(tape["qids"]), DRAWS)
    expected = {"ids": (shape + (length,), np.uint8), "score_cond": (shape, np.float32), "done": (shape, np.bool_)}
    if any(tape[k].shape != dims or tape[k].dtype != dtype for k, (dims, dtype) in expected.items()):
        raise ValueError("DPO draw tape changed its registered packed geometry")


def admit(data: Path, inputs: Path, context: Path, release: Path, preference: Path,
          baseline: Path, prior: Path, out: Path) -> None:
    queries, query_file, _ = judge._panels(inputs, POOL)
    writer = verify_writer_release(release)
    context_stamp = context / "context.json"
    context_meta = read_json(context_stamp)
    loop._check_context_closure(context_meta, writer, release)
    context_file = require_digest(context / "context.npz", context_meta["config"]["output"])
    official = inputs / "manifest.json"
    require_digest(official, receipt.file_digest(writer["c3"]))
    paper = preference / "pack/pack.json"
    pack = read_json(paper)
    cohort = read_json(bound_path(paper.parent, pack, "fit_cohort"))
    if cohort["inputs"]["v3_copy_closure"] != context_meta["config"]["v3_copy_closure"]:
        raise ValueError("Held evidence has another copy closure from the preference cohort")
    real, shuffled = (read_json(preference / lane / "fit.json") for lane in LANES[1:])
    compare_fits(real, shuffled)
    reference = require_digest(preference / "rwr/reference.npz", real["reference"])
    prior_meta = read_json(prior / "draws.json")
    original, tape = loop.open_tape(baseline, "round1")
    length = context_meta["config"]["config"]["max_len"]
    validate_tape(tape, length)
    with np.load(context_file, allow_pickle=False) as packed:
        context_rows = {k: packed[k] for k in ("qids", "spectra", "formula", "lib_rows")}
    with_scans = pl.read_parquet(query_file, columns=["qid", "pool", "formula", "spectra"]).filter(pool=POOL[0]).sort("qid")
    active = loop._spectrum_roster(context_rows, with_scans)
    if (not np.array_equal(tape["qids"], context_rows["qids"][active])
            or not np.array_equal(tape["n_measured"], (context_rows["lib_rows"][active] >= 0).sum(1))):
        raise ValueError("Baseline tape changed the signed readable scans or measured donors")
    stable = {"c3": official, "queries": query_file, "context": context_stamp, "writer_release": release}
    for role, path in stable.items():
        require_digest(path, original["inputs"][role])
    if (original["config"]["pool"] != POOL[0] or original["config"]["draws"] != DRAWS
            or original["config"]["queries"] != len(queries) or original["config"]["seed_policy"] != "per-qid-and-pass-v1"
            or tape["parent_present"].any() or prior_meta["config"]["round2_draws"]
            or prior_meta["inputs"]["round1"] != receipt.file_digest(baseline / "draws.json")):
        raise ValueError("The untouched writer tape must bind the original R1 held protocol")
    donor = require_digest(data / PARENTS / "meta.json", context_meta["inputs"]["parents"])
    slots = require_digest(donor.with_name("slots.parquet"), read_json(donor)["outputs"]["slots.parquet"])
    paths = stable | {"context_payload": context_file, "preference_pack": paper, "reference": reference,
                      "baseline": baseline / "draws.json", "prior": prior / "draws.json", "donor_slots": slots}
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        for lane in LANES[1:]:
            loop.seal_preference(Namespace(release=release, pack=paper.parent, fit=preference / lane,
                                           out=dest / f"{lane}.json"))
        receipt.write(dest / "admission.json", receipt.receipt(paths, {"format": FORMAT, "draws": DRAWS, "length": length}) |
                      {"paths": {k: str(p.resolve()) for k, p in paths.items()},
                       "outputs": {p.name: receipt.file_digest(p) for p in sorted(dest.iterdir())}})


def donor_audit(attempts: pl.DataFrame, context_file: Path, slots_file: Path, qids: np.ndarray) -> list[dict]:
    from casmi.chem import morgan_cache, pack_morgan

    with np.load(context_file, allow_pickle=False) as context:
        roster, rows = context["qids"], context["lib_rows"]
    pos = np.searchsorted(roster, qids)
    if (pos >= len(roster)).any() or not np.array_equal(roster[pos], qids):
        raise ValueError("Matched DPO query roster has no signed donor context")
    rows = rows[pos]
    selected = pl.DataFrame({"qid": np.repeat(qids, rows.shape[1]), "lib_row": rows.ravel()}).filter(pl.col("lib_row") >= 0)
    slots = (pl.read_parquet(slots_file).filter(archive="spectral")
             .select("qid", "lib_row", donor="smiles", donor_key="metric_key"))
    donors = selected.join(slots, on=["qid", "lib_row"], how="left", validate="m:1").drop("lib_row")
    if donors["donor_key"].null_count() or donors.select("qid", "donor_key").is_duplicated().any():
        raise ValueError("Measured donor slots do not map to unique exact reference keys")
    valid = attempts.drop_nulls("mkey")
    totals = attempts.group_by("lane").len(name="attempted")
    copied = (valid.join(donors.select("qid", mkey="donor_key"), on=["qid", "mkey"], how="semi")
              .group_by("lane").len(name="copied"))
    distinct = valid.sort("smiles").unique(["qid", "mkey", "lane"], maintain_order=True)
    pairs = distinct.select("qid", "mkey", "lane", "smiles").join(donors.select("qid", "donor"), on="qid")
    cache = morgan_cache()
    structures = pl.concat([pairs["smiles"], pairs["donor"]]).unique().sort()
    fps = cache.rows(structures, workers=grant())
    if (fps < 0).any():
        raise ValueError("Certified drawing failed the donor similarity audit")
    bits, _, offsets = cache.arrays()
    fp = pack_morgan(bits, offsets, fps)
    by_smiles = {s: i for i, s in enumerate(structures)}
    left, right = (fp[[by_smiles[s] for s in pairs[name]]] for name in ("smiles", "donor"))
    inter = np.bitwise_count(left & right).sum(axis=1)
    union = np.bitwise_count(left | right).sum(axis=1)
    similarity = (pairs.with_columns(nearest=pl.Series(inter / np.maximum(union, 1)))
                  .group_by("qid", "lane", "mkey").agg(pl.col("nearest").max()).group_by("lane")
                  .agg(mean_nearest_donor_tanimoto=pl.col("nearest").mean(), keys_with_donors=pl.len()))
    return (totals.join(valid.group_by("lane").len(name="valid"), on="lane", how="left")
            .join(distinct.group_by("lane").len(name="distinct_query_keys"), on="lane", how="left")
            .join(copied, on="lane", how="left").join(similarity, on="lane", how="left")
            .with_columns(pl.col("valid", "copied", "distinct_query_keys", "keys_with_donors").fill_null(0))
            .sort("lane").to_dicts())


def ledger(admission: Path, dpo: Path, shuffle: Path, out: Path) -> None:
    stamp = admission / "admission.json"
    seal = read_json(stamp)
    if seal["config"]["format"] != FORMAT or seal["config"]["draws"] != DRAWS:
        raise ValueError("Missing the matched DPO admission")
    p = {name: require_digest(Path(path), seal["inputs"][name]) for name, path in seal["paths"].items()}
    old, base = loop.open_tape(p["baseline"].parent, "round1")
    prior = read_json(p["prior"])
    old_attempts = pl.read_parquet(require_digest(p["prior"].with_name("attempts.parquet"),
                                                  prior["outputs"]["attempts.parquet"]))
    inactive = require_digest(p["prior"].with_name("inactive.parquet"), prior["outputs"]["inactive.parquet"])
    queries, _, _ = judge._panels(p["queries"].parent, POOL)
    tapes, bindings = {}, {"admission": stamp, "queries": p["queries"], "c3": p["c3"],
                            "round1": p["baseline"], "round1_ledger": p["prior"]}
    for lane, root in zip(LANES[1:], (dpo, shuffle), strict=True):
        release = require_digest(admission / f"{lane}.json", seal["outputs"][f"{lane}.json"])
        meta, tape = loop.open_tape(root, "round1")
        validate_tape(tape, seal["config"]["length"])
        if (any(meta["config"][k] != old["config"][k] for k in ("vocab", "pool", "draws", "queries", "seed_policy"))
                or any(meta["inputs"][k] != old["inputs"][k] for k in ("context", "queries", "c3"))
                or meta["inputs"]["writer_release"] != receipt.file_digest(release)
                or tape["parent_present"].any()
                or any(not np.array_equal(tape[k], base[k]) for k in ("qids", "n_measured"))):
            raise ValueError("DPO decode changed the registered baseline conditioning or attempt policy")
        bindings[lane] = root / "draws.json"
        tapes[lane] = tape
    formulas = dict(queries.select("qid", "formula").iter_rows())
    with usage.Scope() as scope:
        rows = loop.certify_tapes(tapes, formulas, tuple(old["config"]["vocab"]), old_attempts)
        valid, _ = judge.validate_attempts(queries, rows, dict.fromkeys(LANES, DRAWS), pl.read_parquet(inactive))
        copies = donor_audit(rows, p["context_payload"], p["donor_slots"], base["qids"])
        candidates = valid.select(loop.CANDIDATE).unique().sort(*loop.DRAWING)
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        rows.write_parquet(dest / "attempts.parquet")
        candidates.write_parquet(dest / "candidates.parquet")
        pl.read_parquet(inactive).write_parquet(dest / "inactive.parquet")
        info = receipt.receipt(bindings, {"format": FORMAT, "pools": POOL, "draws": DRAWS,
                                          "copy": copies, "candidate_count": len(candidates), "scope": scope.report()})
        receipt.write(dest / "draws.json", info | {"outputs": {x.name: receipt.file_digest(x) for x in dest.iterdir()}})
    print({"attempts": len(rows), "candidates": len(candidates), "copy": copies}, flush=True)


def read(inputs: Path, ledger: Path, scores: Path, out: Path) -> None:
    stamp, verifier = ledger / "draws.json", scores / "scores.json"
    draw_meta, verify_meta = read_json(stamp), read_json(verifier)
    if (draw_meta["config"]["format"] != FORMAT or draw_meta["config"]["draws"] != DRAWS
            or verify_meta["config"].get("independent") is not True
            or verify_meta["inputs"]["draws"] != receipt.file_digest(stamp)):
        raise ValueError("Held DPO rank read requires the exact common verifier")
    queries, query_file, panels = judge._panels(inputs, POOL)
    require_digest(query_file, draw_meta["inputs"]["queries"])
    require_digest(inputs / "manifest.json", draw_meta["inputs"]["c3"])
    old = draw_meta["outputs"]
    rows = judge._label_free(require_digest(ledger / "attempts.parquet", old["attempts.parquet"]),
                             [*judge.CANDIDATE, "lane", "draw"])
    inactive = judge._label_free(require_digest(ledger / "inactive.parquet", old["inactive.parquet"]), [*judge.BAG, "reason"])
    candidates = judge._label_free(require_digest(scores / "candidates.parquet", old["candidates.parquet"]), judge.CANDIDATE)
    values = judge._label_free(require_digest(scores / "scores.parquet", verify_meta["outputs"]["scores.parquet"]),
                               [*judge.DRAW, *judge.HEADS])
    with usage.Scope() as scope:
        valid, counts = judge.validate_attempts(queries, rows, dict.fromkeys(LANES, DRAWS), inactive)
        frozen = judge.frozen_scores(valid, candidates, values)
        members = valid.select(*judge.DRAW, "lane").unique().join(
            frozen.select(*judge.DRAW, "spectral", "score"), on=judge.DRAW, validate="m:1")
        truth_file = _verified_output(inputs.resolve(), panels, "truths.parquet")
        authority = [*judge.BAG, "pool", "formula"]
        truths = (pl.read_parquet(truth_file, columns=[*authority, "mkey"]).filter(pool=POOL[0])
                  .sort(judge.BAG).rename({"mkey": "truth_key"}))
        if (not queries.select(authority).equals(truths.select(authority))
                or not truths["truth_key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()):
            raise ValueError("Held truth file changed its signed physical query roster")
        queries = queries.join(truths.select(*judge.BAG, "truth_key"), on=judge.BAG, validate="1:1")
        ranks = pl.concat([judge.rank_arm(queries, members, lane, continuation=False) for lane in LANES])
        ranks = (ranks.join(counts.rename({"lane": "arm"}), on=[*judge.BAG, "arm"], validate="1:1")
                 .join(queries.select(*judge.BAG, "stratum"), on=judge.BAG, validate="m:1").sort("arm", *judge.BAG))
        outcomes = ("mrr25", "issued25", "raw_support")
        summaries = ranks.group_by("arm").agg(*(pl.col(k).mean().alias(k) for k in outcomes), queries=pl.len(),
                                            top25_hits=pl.col("issued25").sum(), exact_hits=pl.col("raw_support").sum())
        by_arm = {part["arm"][0]: part for part in ranks.partition_by("arm")}
        comparisons = {}
        for control in ("round1", "dpo-shuffle"):
            pair = by_arm["dpo"].join(by_arm[control].select(*judge.BAG, *outcomes), on=judge.BAG, validate="1:1")
            delta = pair.select((pl.col(k).cast(pl.Float64) - pl.col(f"{k}_right").cast(pl.Float64)).alias(k)
                                for k in outcomes).to_numpy()
            comparisons[control] = {"delta": dict(zip(outcomes, delta.mean(axis=0).tolist(), strict=True)),
                                    "ci95": dict(zip(outcomes, paired_intervals(delta, pair["stratum"].to_numpy(),
                                                                                2000).tolist(), strict=True)),
                                    "top25_gains": int((delta[:, 1] > 0).sum()), "top25_losses": int((delta[:, 1] < 0).sum())}
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        path = dest / "per-query.parquet"
        ranks.write_parquet(path)
        result = {"format": FORMAT, "summaries": summaries.sort("arm").to_dicts(), "comparisons": comparisons,
                  "copy": draw_meta["config"]["copy"], "scope": scope.report()}
        info = receipt.receipt({"draws": stamp, "scores": verifier, "truth": truth_file}, result)
        receipt.write(dest / "read.json", info | {"outputs": {path.name: receipt.file_digest(path)}})
    print(result, flush=True)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for handler, fields in ((admit, ("data", "inputs", "context", "release", "preference", "baseline", "prior")),
                            (ledger, ("admission", "dpo", "shuffle")), (read, ("inputs", "ledger", "scores"))):
        phase = sub.add_parser(handler.__name__)
        phase.set_defaults(handler=handler)
        for field in (*fields, "out"):
            phase.add_argument(f"--{field}", type=Path, required=True)
    args = vars(parser.parse_args())
    args.pop("action")
    args.pop("handler")(**args)


if __name__ == "__main__":
    main()
