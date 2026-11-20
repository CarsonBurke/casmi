"""Reread actual temporal product ranks and the marginal value of a second supplied decomposition."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import polars as pl

from casmi.usage import Scope, process


def read(path, *cols):
    return pl.read_parquet(path, columns=list(cols) or None)


def direct(tmp, output):
    reach = tmp / "reach_20261111"
    ranks = read(reach / "m4_temporal.parquet").filter(pl.col("n_seeds") == 50)
    seeds = read(reach / "m4_seeds.parquet", "qid", "rollback", "high_res", "sim")
    gates = seeds.group_by("qid", "rollback").agg(pl.col("high_res").first(), pl.col("sim").max())
    targets = read(reach / "temporal_spectra_targets.parquet", "mol_id", "key", "ik14", "n_spectra").rename(
        {"mol_id": "qid"}
    )
    q = ranks.join(targets, on="qid", validate="m:1").join(gates, on=["qid", "rollback"], validate="1:1")
    q = q.with_columns(
        hit=(pl.col("place") <= 25).fill_null(False),
        rr=pl.when(pl.col("place") <= 25).then(1 / pl.col("place")).otherwise(0.0),
    )
    ref = read(tmp / "lead_20261109/temporal/y2017/reach.parquet", "ik14", "group", "strict_right").filter(
        pl.col("group") == "target"
    )
    k1 = read(tmp / "toys_20261119/astra/bond/all_formula_absence.parquet", "key", "rank").rename(
        {"rank": "k1_bond_rank"}
    )
    q = q.join(ref.select("ik14", "strict_right"), on="ik14", how="left", validate="m:1").join(
        k1, on="key", how="left", validate="m:1"
    )
    q.write_parquet(output / "write_temporal.parquet")
    out = []
    for rb in ("strict", "loose", "none"):
        d = q.filter(pl.col("rollback") == rb)
        assert len(d) == 185
        for name, rule in [
            ("all", pl.lit(True)),
            ("high_resolution", pl.col("high_res")),
            ("low_resolution", ~pl.col("high_res")),
            ("one_spectrum", pl.col("n_spectra") == 1),
            ("one_to_five_spectra", pl.col("n_spectra") <= 5),
            ("similarity_ge_70", pl.col("sim") >= 0.7),
            ("similarity_ge_85", pl.col("sim") >= 0.85),
            (
                "historical_hand_grammar_miss",
                pl.col("strict_right").is_not_null() & ~pl.col("strict_right").str.starts_with("1 step"),
            ),
        ]:
            x = d.filter(rule)
            out.append(
                dict(
                    rollback=rb,
                    group=name,
                    n=len(x),
                    top1=x.filter(pl.col("place") == 1).height,
                    hit=x["hit"].sum(),
                    rr=x["rr"].mean(),
                    rr_se=x["rr"].std() / math.sqrt(len(x)) if len(x) > 1 else None,
                    rr_abstain=x["rr"].sum() / len(d),
                )
            )
    loose = q.filter(pl.col("rollback") == "loose").select("qid", loose_rr="rr", loose_hit="hit")
    strict = q.filter(pl.col("rollback") == "strict").join(loose, on="qid", validate="1:1")
    delta = strict["rr"] - strict["loose_rr"]
    return dict(
        rows=out,
        **shared_w1(tmp, strict),
        paired_delta=delta.mean(),
        paired_se=delta.std() / math.sqrt(len(delta)),
        loose_only=strict.filter(pl.col("loose_hit") & ~pl.col("hit")).height,
        strict_only=strict.filter(pl.col("hit") & ~pl.col("loose_hit")).height,
        hand_overlap=strict["strict_right"].is_not_null().sum(),
        k1_overlap=strict.join(k1, on="key").height,
    )


def shared_w1(tmp, strict):
    # W1 is modern and uses its own spectrum bags. A matched molecule alone cannot supply its
    # counterfactual 2017 candidate list.
    w1 = read(tmp.parent / "splits/queries.parquet", "key", "spectra", "cls", "pool").with_row_index("w1_qid")
    shared = strict.join(w1, on="key")
    identical = []
    if len(shared):
        meta = (
            pl.scan_parquet(tmp.parent / "library/spectra_store/meta.parquet")
            .with_row_index("spectrum_row")
            .filter(pl.col("mol_id").is_in(shared["qid"].implode()))
            .select("mol_id", "spectrum_row", "high_res")
            .collect()
        )
        spectrum_sets = {}
        for (mid,), m in meta.partition_by("mol_id", as_dict=True).items():
            usable = m.filter(pl.col("high_res")) if m["high_res"].any() else m
            spectrum_sets[mid] = set(usable["spectrum_row"])
        shared = shared.with_columns(
            same_bag=pl.Series(
                [set(s) == spectrum_sets[mid] for mid, s in shared.select("qid", "spectra").iter_rows()]
            )
        )
        twin = tmp / "toys_20261119/unlisted/study"
        modern = read(twin / "truth.parquet", "qid", "fin_above", "fin_tied")
        scored = read(twin / "rows.parquet", "qid").unique().with_columns(w1_scored=pl.lit(True))
        identical = (
            shared.filter("same_bag")
            .join(modern.rename({"qid": "w1_qid"}), on="w1_qid", how="left", validate="1:1")
            .join(scored.rename({"qid": "w1_qid"}), on="w1_qid", how="left", validate="1:1")
            .select("qid", "w1_qid", "key", "pool", "cls", "place", "w1_scored", "fin_above", "fin_tied")
            .to_dicts()
        )
    return dict(
        w1_identity_overlap=shared.height, w1_identical_bags=len(identical), w1_same_bag_rows=identical
    )


def ties(n, truth):
    if not truth or n == 0:
        return 0.0, 0.0, 0.0
    return 1 / n, sum(1 / r for r in range(1, min(n, 25) + 1)) / n, min(n, 25) / n


def inspect_case(data, output):
    """Resolve registry membership and actual frozen-list labels for each newly written W1 miss."""
    matched = json.loads((output / "write_w1.json").read_text())["w1_same_bag_rows"]
    hits = [
        r for r in matched if r["place"] and r["place"] <= 25 and r["fin_above"] is None and r["w1_scored"]
    ]
    targets = read(
        data / "tmp/reach_20261111/temporal_spectra_targets.parquet",
        "mol_id",
        "min_year",
        "cid",
        "in_coconut",
        "in_lotus",
        "n_spectra",
        "ik14",
    )
    out = []
    for row in hits:
        provenance = targets.filter(pl.col("mol_id") == row["qid"]).to_dicts()[0]
        counts = (
            pl.scan_parquet(data / "eval_v2g/pool.parquet")
            .filter(pl.col("qid") == row["w1_qid"])
            .select(
                pl.len().alias("rows"),
                pl.col("is_true").sum().alias("labelled_truth"),
                pl.col("generated").sum().alias("generated"),
                (pl.col("ik14") == row["key"]).sum().alias("literal_metric_key_strings"),
                (pl.col("ik14") == provenance["ik14"]).sum().alias("literal_reporting_key_strings"),
            )
            .collect()
            .to_dicts()[0]
        )
        out.append(dict(matched=row, catalogue=provenance, pool=counts))
    scored = read(output / "write_temporal.parquet", "qid").unique()
    selection = targets.join(scored, left_on="mol_id", right_on="qid", how="inner").select(
        pl.len(),
        pl.any_horizontal("in_coconut", "in_lotus").sum().alias("in_either_np_catalogue"),
        pl.col("cid").is_not_null().sum().alias("has_cid"),
    )
    return {"witnesses": out, "scored_target_provenance": selection.to_dicts()[0]}


def assembly(tmp, output):
    root = tmp / "assembly_20261119/m4"
    mmp = tmp / "mmp_20261109"
    q = read(root / "truths.parquet", "t", "mol_id", "key", "exchanged").rename(
        {"mol_id": "id", "exchanged": "published_one"}
    )
    m = read(
        mmp / "sample.parquet",
        "id",
        "key",
        "group",
        "formula",
        "added",
        "removed",
        "exchanged",
        "moved",
        "grammar",
    )
    q = q.join(m.filter(pl.col("group") == "target"), on=["id", "key"], validate="1:1")
    q = q.with_columns(one=pl.any_horizontal("added", "removed", "exchanged"))
    q = q.with_columns(h1=pl.col("one") | pl.col("moved"))
    q = q.with_columns(untouched=~(pl.col("h1") | pl.col("grammar")))
    assert len(q) == 2986
    q = q.join(read(mmp / "two.parquet", "id", "two_form"), on="id", how="left", validate="1:1")
    cover = read(
        root / "cover.parquet", "t", "any_k2_tnone", "can_k2_tnone", "any3_k2_tnone", "any6_k2_tnone"
    )
    q = q.join(cover, on="t", validate="1:1")
    cuts = read(root / "cuts.parquet", "t", "b1", "pa", "pb", "small", "tie", "canonical", "k2_tnone")
    prior = read(root / "rr_by_cut.parquet", "t", "b1", "rr_prior", "rr_uniform")
    eligible = cuts.filter(pl.col("k2_tnone"))
    by_cut = eligible.join(prior, on=["t", "b1"], validate="1:1")
    q = q.join(
        by_cut.group_by("t").agg(
            canonical_rr=pl.col("rr_prior").filter(pl.col("canonical")).sum(),
            best_rr=pl.col("rr_prior").max(),
        ),
        on="t",
        how="left",
    ).with_columns(pl.col("canonical_rr", "best_rr").fill_null(0))
    pick = (
        eligible.filter(pl.col("small") >= 3)
        .sort(["t", "small", "tie", "b1"], descending=[False, True, False, False])
        .with_columns(a=pl.min_horizontal("pa", "pb"), b=pl.max_horizontal("pa", "pb"))
        .unique(["t", "a", "b"], maintain_order=True)
        .with_columns(which=pl.int_range(pl.len()).over("t"))
        .filter(pl.col("which") < 2)
    )
    products = (
        pl.scan_parquet(root / "joins.parquet")
        .select("t", "b1", "key", "truth_key")
        .join(pick.lazy().select("t", "b1", "which"), on=["t", "b1"])
        .filter(pl.col("key").is_not_null())
        .unique()
        .group_by("t", "which")
        .agg(pl.col("key"), pl.col("truth_key").unique().first())
        .collect()
    )
    bags = {}
    truth = {}
    for t, which, keys, tk in products.iter_rows():
        bags[t, which] = set(keys)
        truth[t] = tk
    peers = defaultdict(list)
    for t, formula, k in q.select("t", "formula", "key").iter_rows():
        if (t, 1) in bags:
            peers[formula].append((t, k))
    wrong = {}
    for group in peers.values():
        group.sort()
        for ix, (t, k) in enumerate(group):
            for offset in range(1, len(group)):
                nxt, other = group[(ix + offset) % len(group)]
                if k != other:
                    wrong[t] = nxt
                    break
    metrics = []
    for t in q["t"]:
        first = bags.get((t, 0), set())
        second = bags.get((t, 1), set())
        both = first & second
        imp = first & bags[wrong[t], 1] if t in wrong else set()
        tk = truth.get(t)
        metrics.append(
            dict(
                t=t,
                first_n=len(first),
                second_n=len(second),
                both_n=len(both),
                wrong_t=wrong.get(t),
                wrong_n=len(imp),
                one_rr=ties(len(first), tk in first)[1],
                double_top=ties(len(both), tk in both)[0],
                double_rr=ties(len(both), tk in both)[1],
                double25=ties(len(both), tk in both)[2],
                wrong_top=ties(len(imp), tk in imp)[0],
                wrong_rr=ties(len(imp), tk in imp)[1],
                wrong_truth=tk in imp,
            )
        )
    q = q.join(pl.DataFrame(metrics), on="t", validate="1:1")
    q.write_parquet(output / "write_assembly.parquet")
    groups = {
        "all": pl.lit(True),
        "published_beyond": ~pl.col("published_one"),
        "beyond_one": ~pl.col("one"),
        "beyond_H1": ~pl.col("h1"),
        "beyond_hand_plus_H1": pl.col("untouched"),
        "beyond_hand": ~pl.col("grammar"),
    }
    result = []
    for name, rule in groups.items():
        d = q.filter(rule)
        pair = d.filter(pl.col("second_n") > 0)
        ctrl = pair.filter(pl.col("wrong_t").is_not_null())
        searched = d.filter(pl.col("two_form").is_not_null())
        result.append(
            dict(
                group=name,
                n=len(d),
                metric_keys=d["key"].n_unique(),
                one=d["one"].sum(),
                h1=d["h1"].sum(),
                assembly_any=d["any_k2_tnone"].sum(),
                assembly_can=d["can_k2_tnone"].sum(),
                can_rr=d["canonical_rr"].mean(),
                best_single_rr=d["best_rr"].mean(),
                two_screened=len(searched),
                two=searched["two_form"].sum(),
                assembly_only_searched=searched.filter(pl.col("any_k2_tnone") & ~pl.col("two_form")).height,
                two_only_searched=searched.filter(~pl.col("any_k2_tnone") & pl.col("two_form")).height,
                both_searched=searched.filter(pl.col("any_k2_tnone") & pl.col("two_form")).height,
                neither_searched=searched.filter(~pl.col("any_k2_tnone") & ~pl.col("two_form")).height,
                pair_n=len(pair),
                single_rr_paired=pair["one_rr"].mean(),
                double_top=pair["double_top"].mean(),
                double_rr=pair["double_rr"].mean(),
                double_rr_all=d["double_rr"].mean(),
                double_rr_unique=d.group_by("key").agg(pl.col("double_rr").mean())["double_rr"].mean(),
                single_rivals_med=pair["first_n"].median(),
                intersect_med=pair["both_n"].median(),
                singleton=pair.filter(pl.col("both_n") == 1).height,
                ctrl_n=len(ctrl),
                ctrl_correct_rr=ctrl["double_rr"].mean(),
                ctrl_wrong_rr=ctrl["wrong_rr"].mean(),
                ctrl_nonempty=ctrl.filter(pl.col("wrong_n") > 0).height,
                ctrl_false_singletons=ctrl.filter((pl.col("wrong_n") == 1) & ~pl.col("wrong_truth")).height,
            )
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--w1-only", action="store_true", help="Read W1 ranks only, using previously saved temporal rows"
    )
    p.add_argument(
        "--check-witness",
        action="store_true",
        help="Resolve actual W1 candidate rows and target catalogue provenance for matched recoveries",
    )
    args = p.parse_args()
    with Scope(0.1, whole=True) as scope:
        if args.check_witness:
            result = inspect_case(args.data, args.out)
            name = "write_w1_case.json"
        elif args.w1_only:
            strict = read(args.out / "write_temporal.parquet").filter(pl.col("rollback") == "strict")
            result = shared_w1(args.data / "tmp", strict)
            matched = read(
                args.out / "write_assembly.parquet", "untouched", "second_n", "best_rr", "canonical_rr"
            )
            matched = matched.filter(pl.col("untouched") & (pl.col("second_n") > 0))
            result["single_cut_prior_same_107"] = matched.select(
                pl.len(), pl.mean("best_rr", "canonical_rr")
            ).to_dicts()[0]
            name = "write_w1.json"
        else:
            result = dict(
                real=direct(args.data / "tmp", args.out), assembly=assembly(args.data / "tmp", args.out)
            )
            name = "write_results.json"
    result.update(scope=scope.report(), process=process())
    (args.out / name).write_text(json.dumps(result, indent=2) + "\n")
