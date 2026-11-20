"""Summarize formula-only emission, same-formula swaps, controls and the precursor-only widening."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from peptide_grammar import composition_index
from question_data import mapped
from sklearn.metrics import roc_auc_score

from casmi.chem import PROTON, formula_mass, parse_formula
from casmi.usage import Scope, process


def stats(table):
    if not len(table):
        return {"n": 0}
    return dict(
        n=len(table),
        clusters=table["group"].n_unique(),
        options=float(table["n_options"].median()),
        **{c: table[c].mean() for c in ["top1", "rr", "reach25"]},
    )


def contrast(table, a, b):
    aa = table.filter(pl.col("arm") == a)
    bb = table.filter(pl.col("arm") == b)
    paired = aa.join(bb.select("mol_id", other="top1"), on="mol_id")
    if not len(paired):
        return {"n": 0}
    per_group = (
        paired.with_columns(d=pl.col("top1") - pl.col("other"))
        .group_by("group")
        .agg(pl.col("d").sum(), pl.len())
        .sort("group")
    )
    sums, counts = per_group["d"].to_numpy(), per_group["len"].to_numpy()
    pick = np.random.default_rng(20261119).integers(len(sums), size=(3000, len(sums)))
    delta = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return dict(
        n=len(paired),
        clusters=len(sums),
        delta=float(sums.sum() / counts.sum()),
        ci=np.quantile(delta, [0.025, 0.975]).tolist(),
    )


def run(data, out):
    bags = pl.read_parquet(out / "bags.parquet")
    test = bags.filter(pl.col("split") == "test")
    own = mapped(data / "e2s/isomers/anchors", "own")
    test = test.with_columns(
        length=pl.col("sequence").str.len_chars(), absent=pl.Series(own[test["mol_id"].to_numpy()] < 0)
    )
    seen_bonds = {
        seq[i : i + 2]
        for seq in bags.filter(pl.col("split") == "train")["sequence"]
        for i in range(len(seq) - 1)
    }
    test = test.with_columns(
        unseen_bond=pl.Series(
            [any(seq[i : i + 2] not in seen_bonds for i in range(len(seq) - 1)) for seq in test["sequence"]]
        )
    )
    ladders = pl.read_parquet(out / "ladders.parquet").filter(pl.col("split") == "test")
    test = test.join(ladders.select("mol_id", "n_complete", "sole_sequence"), on="mol_id", validate="1:1")
    ranks = pl.read_parquet(out / "ranks.parquet").join(test, on="mol_id", validate="m:1")
    primary = ranks.filter(pl.col("fraction") == 1.0)
    panels = dict(
        all=pl.lit(True),
        exact_ladder=(pl.col("n_complete") == 1) & (pl.col("n_options") >= 2),
        two=(pl.col("length") == 2) & (pl.col("n_options") == 2),
        di=pl.col("length") == 2,
        longer=pl.col("length") > 2,
        longer_20=(pl.col("length") > 2) & (pl.col("n_options") > 20),
        tetr=pl.col("length") == 4,
        absent=pl.col("absent"),
        unseen_bond=pl.col("unseen_bond"),
        IL=pl.col("sequence").str.contains("[IL]"),
        no_IL=~pl.col("sequence").str.contains("[IL]"),
        np_source=pl.col("lib") == "enveda-np-examples",
    )
    results = {}
    for name, cond in panels.items():
        panel = primary.filter(cond)
        results[name] = {
            arm: stats(panel.filter(pl.col("arm") == arm))
            for arm in ("ladder", "generic", "prior", "uniform")
        }
        results[name]["vs_prior"] = contrast(panel, "ladder", "prior")
        results[name]["vs_swapped"] = contrast(panel, "ladder", "swapped")
        results[name]["curve"] = [
            stats(ranks.filter(cond & (pl.col("fraction") == f) & (pl.col("arm") == "ladder")))
            for f in [0.125, 0.25, 0.5, 1.0]
        ]
    out_table = primary.filter(pl.col("arm") == "ladder")
    written = pl.read_parquet(out / "emitted.parquet").join(
        test.select("mol_id", truth_key="key"), on="mol_id"
    )
    labels = pl.read_parquet(out / "labels.parquet")
    emitted_keys = written.select("key").unique()
    corpus = pl.read_parquet(data / "corpus/structures.parquet", columns=["mol_id", "key"])
    missed = corpus.join(emitted_keys, on="key", how="semi").join(labels.select("key"), on="key", how="anti")
    neg_ids = pl.read_parquet(out / "controls.parquet", columns=["mol_id"]).with_columns(
        pl.col("mol_id").cast(pl.UInt32)
    )
    results["recognition_audit"] = dict(
        verified_emitted_keys=emitted_keys.height,
        unlabeled_corpus_keys=missed.height,
        labeled_negative_errors=missed.join(neg_ids, on="mol_id", how="semi").height,
    )
    hits = written.filter(pl.col("key") == pl.col("truth_key")).select("mol_id", "rank")
    out_table = out_table.join(hits, on="mol_id", how="left")
    supported = out_table.filter(panels["exact_ladder"])
    controls = ladders.filter(~pl.col("peptide") & (pl.col("n_options") >= 2))
    results["ladder_diagnostic"] = dict(
        n=supported.height,
        correct=supported.filter(pl.col("sole_sequence") == pl.col("sequence")).height,
        controls=controls.height,
        activated=controls.filter(pl.col("n_complete") == 1).height,
    )
    oracle = pl.read_parquet(out / "conditional.parquet").join(test.select("mol_id", "sequence"), on="mol_id")
    results["granted_fact"] = (
        oracle.with_columns(longer=pl.col("sequence").str.len_chars() > 2)
        .group_by("granted", "longer")
        .agg(
            pl.len(),
            pl.col("top1", "rr").mean(),
            n_contested=(pl.col("n_options") > 1).sum(),
            contested_top1=pl.col("top1").filter(pl.col("n_options") > 1).mean(),
        )
        .sort("granted", "longer")
        .to_dicts()
    )
    results["actual_lists"] = {
        k: dict(n=x.height, top1=x.filter(pl.col("rank") == 1).height, top25=x["rank"].count())
        for k, cond in panels.items()
        for x in [out_table.filter(cond)]
    }
    attempts = written.filter(pl.col("rank") == 1).select("mol_id", proposed="sequence")
    out_table = out_table.join(attempts, on="mol_id", validate="1:1")

    def failure(seq, proposed):
        if seq == proposed:
            return "exact"
        # A mass ladder cannot distinguish I/L just from their residue masses.
        if seq.replace("I", "L") == proposed.replace("I", "L"):
            return "I/L only"
        if sorted(seq.replace("I", "L")) == sorted(proposed.replace("I", "L")):
            return "order, possibly also I/L"
        if len(seq) != len(proposed):
            return "length differs"
        return "composition differs"

    errors = [
        failure(seq, proposed) for seq, proposed in out_table.select("sequence", "proposed").iter_rows()
    ]
    out_table = out_table.with_columns(error=pl.Series(errors))
    results["first_write"] = out_table.group_by("error").len().sort("error").to_dicts()
    # A molecule cannot be the same neutral peptide if its neutral formula differs.
    options = sorted((formula_mass(parse_formula(f)), f) for f in composition_index())
    mass, formula = np.array([r[0] for r in options]), np.array([r[1] for r in options])
    precursor = mapped(data / "aligned/wpack2", "s_pmz")
    widened = []
    for mid, pack, f in test.select("mol_id", "pack", "formula").iter_rows():
        observed = np.median(precursor[pack]) - PROTON
        allowed = abs(mass - observed) <= max(0.003, observed * 1e-5)
        nearest = str(formula[np.argmin(abs(mass - observed))]) if allowed.any() else None
        widened.append(
            dict(
                mol_id=mid,
                possible_formulas=int(allowed.sum()),
                chosen_formula=nearest,
                formula_correct=(nearest == f),
            )
        )
    out_table = out_table.join(pl.DataFrame(widened), on="mol_id", validate="1:1")
    out_table.write_parquet(out / "per_truth.parquet")
    correct = pl.col("formula_correct")
    results["precursor_only"] = out_table.select(
        n=pl.len(),
        admitted=(pl.col("possible_formulas") > 0).mean(),
        unique=(pl.col("possible_formulas") == 1).mean(),
        recovered=correct.mean(),
        top1=(pl.col("top1") * correct).mean(),
        rr=(pl.col("rr") * correct).mean(),
        reach25=(pl.col("reach25") * correct).mean(),
    ).row(0, named=True)
    gt = pl.read_parquet(out / "gate.parquet").filter(pl.col("split") == "test")
    pos, neg = gt.filter(pl.col("truth") == 1), gt.filter(pl.col("truth") == 0)
    results["applicability"] = dict(
        pos=pos.height,
        neg=neg.height,
        auc=roc_auc_score(gt["truth"], gt["prob"]),
        sensitivity=(pos["prob"] >= 0.5).mean(),
        specificity=(neg["prob"] < 0.5).mean(),
    )
    k1 = pl.read_parquet(data / "tmp/aligned_20261116/agents/objective/k1b_rows.parquet")
    hold = pl.read_parquet(data / "aligned/holdouts/novel_z.parquet").filter(
        (pl.col("kind") == "structure")
        & pl.col("absent")
        & ~pl.col("series_train")
        & (pl.col("db_skel") == 0)
    )
    label_ids = set(pl.read_parquet(out / "labels.parquet")["mol_id"])
    test_ids = set(test["mol_id"])
    results["footprint"] = {
        k: dict(n=len(mids), recognized=len(mids & label_ids), evaluated=len(mids & test_ids))
        for k, mids in [("primary", set(k1["qid"])), ("v3_clean_z_and_mates", set(hold["mol_id"]))]
    }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with Scope(whole=True) as scope:
        result = run(args.data, args.out)
    result.update(scope=scope.report(), process=process())
    (args.out / "analysis.json").write_text(json.dumps(result, indent=2))
