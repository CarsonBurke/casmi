"""Seal one C3 nomination per signed W1 request and read exact full-slate issued RR."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.chem import keys_sharing, metric_keys
from casmi.compile_cache import grant
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.iso_unified.evaluate import apply_2q, expected_rr, paired, read_oof

N_REQUEST = 550
N_DRAWS = 80
SLOTS = (5, 25, 1)
ID = ["qid", "ik14"]
DRAW = ["qid", "formula_order", "draw_idx"]
KEY = ["qid", "key"]


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def signed(path: Path, digest: dict) -> Path:
    if receipt.file_digest(path) != digest:
        raise ValueError(f"archive binding differs: {path}")
    return path


def sources(data: Path) -> tuple[dict[str, Path], dict]:
    tmp = data / "tmp"
    archive = tmp / "kaggle_anchor_v7v4_20261126/full_writer_replay.json"
    previous = read(archive)["w1"]
    ranker = tmp / "ranker_20261121"
    arm = ranker / "arms/e-m1:mk"
    paths = {
        "baseline_report": archive,
        "rows": ranker / "rows_full.parquet",
        "fit": arm / "fit.json",
        "oof": arm / "oof.npy",
        "legacy": tmp / "omnifull_20261120/readout/cands_base.parquet",
        "physical": tmp / "iso_unified_20261124/w1-pair/shared/queries.parquet",
        "gate": tmp / "c3_w1_absent_replay_20261125/gate/gate.json",
        "gate_rows": tmp / "c3_w1_absent_replay_20261125/gate/queries.parquet",
    }
    for name in ("rows", "fit", "oof", "legacy"):
        signed(paths[name], previous["inputs"][str(paths[name].resolve())])
    gate = read(paths["gate"])
    if (gate["config"]["format"] != "c3-w1-baseline-absence-gate-v1"
            or gate["config"]["label_free"] is not True):
        raise ValueError("request gate is not the archived label-free pre-injection posterior")
    signed(paths["physical"], gate["inputs"]["physical_queries"])
    signed(paths["gate_rows"], gate["outputs"]["queries.parquet"])
    return paths, previous


def requests(paths: dict[str, Path]) -> pl.DataFrame:
    physical = pl.read_parquet(paths["physical"])
    p = pl.read_parquet(paths["gate_rows"])
    if len(physical) != 2750 or not p.select("qid").equals(physical.select("qid")):
        raise ValueError("gate does not have the complete W1 acquisition roster")
    return (p.filter(pl.col("p_absent").is_finite())
            .sort(["p_absent", "qid"], descending=[True, False]).head(N_REQUEST)
            .with_row_index("gate_rank", offset=1)
            .join(physical, on="qid", validate="1:1", maintain_order="left"))


def load_draws(path: Path, arm: str, request: pl.DataFrame) -> pl.DataFrame:
    if arm == "live_beam":
        draw = (pl.read_parquet(path)
                .select("qid", draw_idx=pl.col("rank").cast(pl.UInt32) - 1, key=pl.col("mkey"),
                        formula_order=pl.lit(1), q=-pl.col("rank").cast(pl.Float64)))
    else:
        draw = (pl.read_parquet(path, columns=[*DRAW, "smiles", "q"])
                .cast({"formula_order": pl.UInt32, "draw_idx": pl.UInt32, "q": pl.Float64}))
        worst = 15 if arm == "blind" else 79
        bins = 5 if arm == "blind" else 1
        if (draw["formula_order"].n_unique() > bins or draw["draw_idx"].max() > 79
                or draw.group_by("qid", "formula_order").len().filter(pl.col("len") > worst + 1).height
                or draw.group_by("qid").len().filter(pl.col("len") > N_DRAWS).height):
            raise ValueError("draw slots exceed the frozen per-formula or per-query budget")
        draw = draw.filter(pl.col("smiles").is_not_null() & pl.col("q").is_finite())
    draw = draw.cast({"qid": request.schema["qid"]})
    if draw.select(DRAW).is_duplicated().any() or draw.join(request.select("qid"), on="qid", how="anti").height:
        raise ValueError("duplicate draw coordinates or out-of-gate nominations")
    return draw


def nominate(draws: pl.DataFrame, shelf: pl.DataFrame, *, score: str | None = None) -> pl.DataFrame:
    # A single pick from the prompt interleave is its first nonempty formula's best novel drawing.
    cols = ["qid", "formula_order", "q", "draw_idx"]
    order = [False, False, True, False]
    if score is not None:
        cols.insert(1, score)
        order.insert(1, True)
    by = "smiles" if "smiles" in draws.columns else "key"
    ranked = draws.sort(cols, descending=order).unique(["qid", by], maintain_order=True)
    incumbent = shelf.select(KEY).unique()

    def winners(keyed: pl.DataFrame) -> pl.DataFrame:
        return (keyed.filter(pl.col("key").str.len_chars() == 14)
                .join(incumbent, on=KEY, how="anti", maintain_order="left")
                .group_by("qid", maintain_order=True).head(1))

    if by == "key":
        return winners(ranked)
    parts = []
    workers = grant()
    while not ranked.is_empty():
        batch = ranked.group_by("qid", maintain_order=True).head(2)
        key = metric_keys(batch["smiles"], workers=workers)
        picked = winners(batch.with_columns(key=pl.Series(key.astype(str))))
        parts.append(picked)
        ranked = (ranked.join(picked.select("qid"), on="qid", how="anti", maintain_order="left")
                  .join(batch.select(DRAW), on=DRAW, how="anti", maintain_order="left"))
    return pl.concat(parts) if parts else ranked.with_columns(key=pl.lit(None, dtype=pl.String))


def stage(data: Path, arm: str, proposals: Path, out: Path, producer_receipt: Path,
          formula: Path | None) -> None:
    paths, _ = sources(data)
    request = requests(paths)
    profile = read(producer_receipt)
    signed(proposals, profile["outputs"][proposals.name])
    if arm == "live_beam":
        costs = signed(proposals.with_name("cost.parquet"), profile["outputs"]["cost.parquet"])
        if not request.equals(pl.read_parquet(costs).select(request.columns).cast(request.schema)):
            raise ValueError("archived live-beam requests do not match the exact signed gate prefix")
        paths["beam_costs"] = costs
    if arm == "blind":
        if formula is None:
            raise ValueError("blind issuance needs the sealed formula-rank directory")
        paths["formula_receipt"] = formula / "prediction.json"
        proof = read(paths["formula_receipt"])
        paths["formula_ranks"] = signed(formula / "ranks.parquet", proof["outputs"]["ranks.parquet"])
        paths["blind_plan_receipt"] = formula.parent / "plans/blind.json"
        plan_proof = read(paths["blind_plan_receipt"])
        paths["blind_plan"] = signed(formula.parent / "plans/blind.parquet", plan_proof["outputs"]["blind.parquet"])
    paths |= {"proposals": proposals, "producer": producer_receipt}
    with usage.Scope() as scope:
        roster = (pl.scan_parquet(paths["rows"]).select("qid", key=pl.col("mkey").cast(pl.String))
                  .join(request.select("qid").lazy(), on="qid", how="semi").collect())
        draws = load_draws(proposals, arm, request)
        frames = {"requests": request, "issue": nominate(draws, roster), "draws": draws}
        if arm == "blind":
            posterior = (pl.read_parquet(paths["formula_ranks"], columns=["qid", "formula", "rank", "posterior"])
                         .filter(pl.col("rank") <= 5).rename({"rank": "formula_order"})
                         .cast({"qid": request.schema["qid"]})
                         .join(request.select("qid"), on="qid", how="semi"))
            plan = pl.read_parquet(paths["blind_plan"])
            keys = ["qid", "formula_order", "formula"]
            if (not plan.select(keys).sort(keys).equals(posterior.select(keys).sort(keys))
                    or not plan.select("qid", "spectra").unique().sort("qid").equals(
                        request.select("qid", "spectra").join(plan.select("qid"), on="qid", how="semi").sort("qid"))):
                raise ValueError("blind plan differs from signed top-five formulas or physical scans")
            joint = draws.join(posterior.drop("formula"), on=["qid", "formula_order"], how="left", validate="m:1")
            if not joint["posterior"].is_between(0., 1.).fill_null(False).all():
                raise ValueError("generated formula slots are not bound to the top-five posterior ranks")
            joint = joint.with_columns(joint_score=pl.col("q") + pl.col("posterior").log())
            frames["issue_joint"] = nominate(joint, roster, score="joint_score")
        with _sealed_directory(out) as dest:
            for name, frame in frames.items():
                frame.write_parquet(dest / f"{name}.parquet")
            seal = receipt.receipt(paths, {"arm": arm, "requests": N_REQUEST, "draw_cap": N_DRAWS,
                                           "slots": SLOTS, "generated_valid_draws": len(draws),
                                           "policy": "first viable prompt, then highest sequence logp",
                                           "diagnostic": "log formula posterior plus sequence logp",
                                           "usage": scope.report()})
            seal["outputs"] = {name: receipt.file_digest(dest / f"{name}.parquet") for name in frames}
            receipt.write(dest / "seal.json", seal)

def baseline(paths: dict[str, Path], bags: pl.DataFrame) -> pl.DataFrame:
    rows = pl.read_parquet(paths["rows"], columns=[*ID, "mkey", "formula"])
    if len(rows) != 1371319:
        raise ValueError("historical W1 full parent shelf changed")
    raw = read_oof(rows, paths["fit"].parent, "e-m1:mk", "base")
    legacy = pl.read_parquet(paths["legacy"], columns=[*ID, "c2_q"])
    if not rows.select(ID).equals(legacy.select(ID)):
        raise ValueError("legacy 2q source is outside the archived candidate order")
    rows = rows.with_columns(raw, legacy["c2_q"])
    return (rows.with_columns(apply_2q(rows, "base", "c2_q", "legacy_2q"))
            .select(*ID, pl.col("mkey").cast(pl.String).alias("key"), "legacy_2q")
            .join(bags.select("qid", "bag_id", "truth_key"), on="qid", validate="m:1", maintain_order="left")
            .with_columns(is_true=(pl.col("key") == pl.col("truth_key")).fill_null(False)).drop("truth_key"))


def issue_scores(incumbent: pl.DataFrame, picked: pl.DataFrame) -> pl.DataFrame:
    # Each score level starts at its best possible ordinal rank. Insertion takes the preceding gap.
    eligible = (incumbent.filter(pl.col("legacy_2q").is_finite())
                .sort("legacy_2q", descending=True)
                .with_columns(keyless_id=pl.when(pl.col("key").is_null()).then(pl.col("ik14")))
                .unique([*KEY, "keyless_id"], keep="first")
                .with_columns(level=pl.col("legacy_2q").rank("min", descending=True).over("bag_id").cast(pl.Int32)))
    gaps = eligible.group_by("bag_id").agg(
        pl.len().alias("n"),
        *(pl.col("level").filter(pl.col("level") >= s).min().alias(f"slot_{s}") for s in SLOTS),
    )
    slots = [f"slot_{s}" for s in SLOTS]
    extra = (picked.join(gaps, on="bag_id", how="left", validate="1:1")
             .with_columns(pl.col("n").fill_null(0).cast(pl.Int32))
             .with_columns(*((1 - 2 * pl.col(c).fill_null(pl.col("n") + 1)).alias(c) for c in slots),
                           ik14=pl.col("key")))
    cols = ["bag_id", "ik14", "key", "is_true", *slots]
    held = eligible.with_columns(*((-2 * pl.col("level")).alias(c) for c in slots))
    return pl.concat([held.select(cols), extra.select(cols)])


def summary(per: pl.DataFrame) -> dict:
    base = per["legacy_2q"].to_numpy()
    out = {"n": len(per), "requested": int(per["requested"].sum()), "issued": int(per["issued"].sum()),
           "parent_truth_misses": int((~per["parent_hit"]).sum()),
           "requested_parent_truth_misses": int((per["requested"] & ~per["parent_hit"]).sum()),
           "novel_truth_reached": int(per["reached"].sum()), "true_issued": int(per["true_issued"].sum()),
           "legacy_2q": float(base.mean()), "slots": {}}
    for s in SLOTS:
        after = per[f"slot_{s}"].to_numpy()
        delta = after - base
        out["slots"][s] = {"mrr": float(after.mean()), **paired(delta, per["family"].to_numpy()),
                           "wins": int((delta > 1e-15).sum()), "losses": int((delta < -1e-15).sum()),
                           "gross_rr_gain": float(delta.clip(min=0).sum()),
                           "gross_rr_loss": float(-delta.clip(max=0).sum()),
                           "top25_displacements": int(((base > 0) & (after == 0)).sum())}
    return out


def reached_truth(draws: pl.DataFrame, absent: pl.DataFrame) -> pl.DataFrame:
    eligible = draws.join(absent.select("qid"), on="qid", how="semi")
    if "key" not in eligible.columns:
        key = keys_sharing(eligible["smiles"], absent["truth_smiles"], workers=grant(),
                          groups=eligible["qid"].to_numpy(), target_groups=absent["qid"].to_numpy())
        eligible = eligible.with_columns(key=pl.Series(key.astype(str)))
    return (eligible.join(absent.select("qid", "truth_key"), on="qid", validate="m:1")
            .filter(pl.col("key") == pl.col("truth_key")).select("qid").unique()
            .with_columns(reached=pl.lit(True)))


def read_policy(base: pl.DataFrame, rows: pl.DataFrame, picked: pl.DataFrame,
                proposed: pl.DataFrame, witnesses: pl.DataFrame) -> pl.DataFrame:
    slot_names = tuple(f"slot_{slot}" for slot in SLOTS)
    picked = (picked.select(KEY).join(base.select("qid", "bag_id", "truth_key"), on="qid", validate="1:1")
              .with_columns(is_true=(pl.col("key") == pl.col("truth_key")).fill_null(False)))
    affected = rows.join(picked.select("qid"), on="qid", how="semi")
    issue = issue_scores(affected, picked)
    after = expected_rr(base.join(picked.select("qid"), on="qid", how="semi"), issue, slot_names)
    return (base.join(after.select("qid", *slot_names), on="qid", how="left", validate="1:1")
            .join(witnesses, on="qid", how="left", validate="1:1")
            .join(proposed.select("qid", "gate_rank", "p_absent"), on="qid", how="left", validate="1:1")
            .join(picked.select("qid", true_issued=pl.col("is_true"), issued_key=pl.col("key")),
                  on="qid", how="left", validate="1:1")
            .with_columns(*(pl.col(c).fill_null(pl.col("legacy_2q")) for c in slot_names),
                          pl.col("true_issued", "reached").fill_null(False),
                          issued=pl.col("issued_key").is_not_null(), requested=pl.col("gate_rank").is_not_null()))


def late(data: Path, arms: list[Path], out: Path) -> None:
    paths, previous = sources(data)
    label_path = data / "tmp/lead_ideas_20261126/frontier_w1_bags.parquet"
    bags = pl.read_parquet(label_path).filter("guarded")
    physical = pl.read_parquet(paths["physical"])
    strict_scans = physical.join(bags.select("qid"), on="qid", how="semi").sort("qid")
    if len(bags) != 2736 or not strict_scans.equals(bags.select("qid", "spectra").sort("qid")):
        raise ValueError("strict W1 denominator or physical acquisitions changed")
    with usage.Scope() as scope:
        rows = baseline(paths, bags)
        base = expected_rr(bags, rows, ("legacy_2q",))
        if abs(base["legacy_2q"].mean() - previous["scopes"]["strict"]["mrr"]["legacy_2q"]) > 1e-14:
            raise ValueError("full-slate MRR does not reproduce the signed +2q comparator")
        parent = rows.filter("is_true").select("qid").unique().with_columns(parent_hit=pl.lit(True))
        base = base.join(parent, on="qid", how="left", validate="1:1").with_columns(pl.col("parent_hit").fill_null(False))
        if int((~base["parent_hit"]).sum()) != 531:
            raise ValueError("strict W1 historical parent reach changed")
        request = requests(paths)
        measurements = {}
        for arm in arms:
            seal_path = arm / "seal.json"
            seal = read(seal_path)
            name = seal["config"]["arm"]
            path = {k: signed(arm / f"{k}.parquet", v) for k, v in seal["outputs"].items()}
            if not request.equals(pl.read_parquet(path["requests"])) or tuple(seal["config"]["slots"]) != SLOTS:
                raise ValueError("late arm changed the fixed request or issuance contract")
            draws = pl.read_parquet(path.get("draws", path.get("novel")))
            witnesses = reached_truth(draws, base.filter(~pl.col("parent_hit")))
            perfect = witnesses.join(base.select("qid", key=pl.col("truth_key")), on="qid", validate="1:1")
            policies = {name: pl.read_parquet(path["issue"]), f"{name}_perfect_select": perfect}
            if "issue_joint" in path:
                policies[f"{name}_joint"] = pl.read_parquet(path["issue_joint"])
            for policy, selected in policies.items():
                per = read_policy(base, rows, selected, request, witnesses)
                missing = per.filter(pl.col("requested") & ~pl.col("parent_hit"))
                scopes = {"strict": per, "disjoint_1713": per.filter(~pl.col("any_candidate_identity_donor")),
                          "np_nonmember": per.filter((pl.col("pool") == "np") & ~pl.col("member")),
                          "requested_parent_missing": missing,
                          "requested_c3_parent_missing": missing.filter(cls="C3"),
                          **{c: per.filter(cls=c) for c in ("C1", "C2", "C3")}}
                measurements[policy] = {"scopes": {c: summary(f) for c, f in scopes.items()},
                                        "draw_rows": len(draws)}
                per.drop("truth_key", "truth_smiles").write_parquet(out / f"{policy}-per-query.parquet")
            paths[f"seal_{name}"] = seal_path
    report = receipt.receipt(paths | {"labels": label_path}, {"slots": SLOTS, "usage": scope.report()})
    report["measurements"] = measurements
    report["historical_full_slate_rows"] = 1371319
    report["strict_w1_slate_rows"] = rows.height
    report["outputs"] = {f"{name}-per-query.parquet": receipt.file_digest(out / f"{name}-per-query.parquet")
                         for name in measurements}
    receipt.write(out / "issued.json", report)
    print(json.dumps({name: m["scopes"]["strict"] for name, m in measurements.items()}, indent=2))

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("stage")
    s.add_argument("arm", choices=("blind", "oracle", "live_beam"))
    s.add_argument("proposals", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("producer_receipt", type=Path)
    s.add_argument("--formula", type=Path)
    r = sub.add_parser("late")
    r.add_argument("out", type=Path)
    r.add_argument("arms", nargs="+", type=Path)
    a = p.parse_args()
    if a.action == "stage":
        stage(a.data.resolve(), a.arm, a.proposals, a.out, a.producer_receipt, a.formula)
    else:
        a.out.mkdir(exist_ok=True, parents=True)
        late(a.data.resolve(), a.arms, a.out)


if __name__ == "__main__":
    main()
