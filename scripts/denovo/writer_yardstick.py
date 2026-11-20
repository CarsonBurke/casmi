"""Frozen 512-draw writer benchmark with independent physical-score ranking."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.td_decode import digest
from scripts.denovo.writer_benchmark import ORDER, TRUTH

BASE = Path("tmp/denovo_writer_bench_20261120/baseline.parquet")
F = Path("eval_lists/v1/f0_step4737")
NATIVE = Path("eval_lists/v1/rows.parquet")
A1 = Path("tmp/macro_20261120/a1/probe.json")
W0 = Path("tmp/v10_redteam/probe_rr.parquet")
RELEASE = Path("kaggle/casmi-writer-c2-insert/casmi-writer.json")
F0_SHA = "ade3f2e6a8b3c2e3d7491496bea0b04353027cc58c554c66e313a7c55a7dfb35"
KEY = ["qid", "metric_key"]
BUDGET = 512


def fixed_panel(data):
    panel = pl.read_parquet(data / BASE)
    if panel.height != 2750 or panel["headline"].sum() != 524:
        raise ValueError("Unexpected frozen writer panel")
    return panel.with_columns(band=(
        pl.when(pl.col("nn_lib") < .7).then(pl.lit("below_0.7"))
        .when(pl.col("nn_lib") < .85).then(pl.lit("0.7_to_0.85"))
        .when(pl.col("nn_lib") >= .85).then(pl.lit("at_least_0.85"))
        .otherwise(pl.lit("unresolved"))
    ))


def remove_deleted_stock(stock, panel):
    """Evaluator-only exact-key deletion across every formula and stock source."""
    deleted = panel.filter(pl.col("cls") == "C3").select("qid", metric_key="key")
    return stock.join(deleted, on=KEY, how="anti")


def archive(data, panel, bags):
    f = pl.scan_parquet(data / F / "scores.parquet").select("qid", "drawing_id", "f0_sum", "n_views", "n_scored")
    native = pl.scan_parquet(data / NATIVE).select(
        *KEY, "drawing_id", "drawn_metric_key", "source", "w1_raw_rank", "w_rank",
    ).drop_nulls("metric_key")
    def representatives(source, order):
        return (
            native.filter(pl.col("source") == source).sort("qid", order, "drawing_id", nulls_last=True)
            .unique(KEY, keep="first", maintain_order=True).select(*KEY, "drawing_id", "drawn_metric_key")
            .join(f, on=["qid", "drawing_id"], how="left")
            .join(bags.lazy().select("qid", "expected_views"), on="qid", how="inner")
            .with_columns(
                f0=pl.when((pl.col("drawn_metric_key") == pl.col("metric_key"))
                           & (pl.col("n_scored") == pl.col("n_views"))
                           & (pl.col("n_views") == pl.col("expected_views"))
                           & (pl.col("n_views") > 0)
                           & pl.col("f0_sum").is_finite()).then(pl.col("f0_sum")),
                drawing=pl.col("drawing_id").cast(pl.String),
            ).select(*KEY, "drawing", "f0").collect(engine="streaming")
        )

    stock = representatives("listed", "w1_raw_rank")
    writes = representatives("written", "w_rank")
    return remove_deleted_stock(stock, panel), writes, stock.height


def truth_rows(candidates, panel):
    return candidates.join(panel.select("qid", metric_key="key"), on=KEY, how="semi").select(
        "qid", truth_f="f0", truth_key="metric_key",
    )


def rank_counts(candidates, truth):
    compared = candidates.select(*KEY, "f0").join(truth, on="qid", how="inner", validate="m:1")
    pred = (
        (pl.col("f0") > pl.col("truth_f"))
        | ((pl.col("f0") == pl.col("truth_f")) & (pl.col("metric_key") < pl.col("truth_key")))
    )
    return compared.group_by("qid").agg(ahead=pred.sum(), unread=pl.col("f0").null_count())


def ranks(parts, truth, name):
    """Bracket rank for a scored truth when some verifier scores are unread."""
    counts = pl.concat([rank_counts(candidates, truth) for candidates in parts]).group_by("qid").agg(
        pl.col("ahead", "unread").sum(),
    )
    result = truth.join(counts, on="qid", how="left", validate="1:1").with_columns(
        best=1 + pl.col("ahead"), scored=pl.col("truth_f").is_not_null(),
    ).with_columns(worst=pl.col("best") + pl.col("unread"))
    return result.select(
        "qid", pl.col("unread").alias(f"{name}_unread"),
        pl.col("scored").alias(f"{name}_scored"),
        pl.when("scored").then("best").alias(f"{name}_rank_best"),
        pl.when("scored").then("worst").alias(f"{name}_rank_worst"),
    )


def evaluate(panel, stock, writes):
    for roster in (stock, writes):
        if roster.select(KEY).n_unique() != len(roster):
            raise ValueError("Rank one physical representative per competition key")
    written_truth = truth_rows(writes, panel)
    stock_truth = truth_rows(stock, panel)
    new = writes.join(stock.select(KEY), on=KEY, how="anti")
    mixed_truth = pl.concat([stock_truth, truth_rows(new, panel)])
    hit = written_truth.select("qid").with_columns(reach512=pl.lit(True))
    result = panel.join(hit, on="qid", how="left", validate="1:1").with_columns(pl.col("reach512").fill_null(False))
    for name, parts, truth in (
        ("writer", (writes,), written_truth), ("stock", (stock,), stock_truth),
        ("mixed", (stock, new), mixed_truth),
    ):
        result = result.join(ranks(parts, truth, name), on="qid", how="left", validate="1:1")
        for bound in ("best", "worst"):
            rank = pl.col(f"{name}_rank_{bound}")
            result = result.with_columns(
                ((rank <= 25).fill_null(False)).alias(f"{name}_top25_{bound}"),
                pl.when(rank <= 25).then(1. / rank).otherwise(0.).alias(f"{name}_rr_{bound}"),
            )
    return result


def summarize(rows):
    records = []
    metrics = ["reach512", *[f"{n}_{m}_{b}" for n in ("writer", "stock", "mixed")
                             for m in ("top25", "rr") for b in ("best", "worst")]]
    for (cls, band), cell in rows.group_by("cls", "band"):
        sources = [("all", cell), *[(k[0], f) for k, f in cell.partition_by("pool", as_dict=True).items()]]
        for pool, group in sources:
            weight = group["judge_weight"]
            mass = weight.sum()
            records.append({
                "cls": cls, "band": band, "pool": pool, "queries": len(group),
                "native_mass": mass, "writer_hits": group["reach512"].sum(),
                "writer_hits_without_f": group.filter(pl.col("reach512") & ~pl.col("writer_scored").fill_null(False)).height,
                **{name: group[name].mean() for name in metrics},
                **{f"native_{name}": (group[name] * weight).sum() / mass if mass else None for name in metrics},
            })
    return pl.DataFrame(records).sort("cls", "band", "pool")


def weighted_mean(q, name):
    return q.select((pl.col(name) * pl.col("judge_weight")).sum() / pl.col("judge_weight").sum()).item()


def probe_calibration(data, panel):
    """Replay the board probes under stated, separately identifiable assumptions."""
    probe = json.loads((data / A1).read_text())
    base, known, novel = .484, .474, .074
    w0 = pl.read_parquet(data / W0, columns=["qid", "pnov"]).with_columns(pl.col("qid").cast(panel.schema["qid"]))
    q = panel.join(w0, on="qid", validate="1:1")
    if len(q) != len(panel):
        raise ValueError("Incomplete legacy W0 panel")
    present_w0 = weighted_mean(q.filter(pl.col("cls") != "C3"), "pnov")
    demotion = probe["identification"]["lists_484_standin"]
    u = demotion["uplift_present"]
    if abs(probe["board"]["net"] - (known - base)) > 1e-12:
        raise ValueError("Historical known-first anchor changed")
    fitted, shared = [], []
    for label, absent_w1, absent_q in (
        ("native_all_C3", demotion["rr_absent"], q.filter(pl.col("cls") == "C3")),
        ("native_C3_below_0.7", probe["identification"]["absent_ranked_like_c3_below_07"]["rr_absent"], q.filter("headline")),
    ):
        absent_w0 = weighted_mean(absent_q, "pnov")
        # Solve both board anchors assuming one architecture-independent factor.
        ratio = absent_w0 / absent_w1
        present = (novel + (known - base) * ratio) / (present_w0 + u * ratio)
        effective = (present * u - (known - base)) / absent_w1
        common_factor = effective / (1 - present) if present != 1 else None
        shared.append({
            "mix": label, "absent_share": 1 - present, "transfer": common_factor,
            "valid_under_attenuation": 0 <= present < 1 and 0 <= effective <= 1 - present,
        })
        for a in (.10, .20, .33, .40):
            present_net, present_novel = (1 - a) * u, (1 - a) * present_w0
            k1 = (present_net - (known - base)) / (a * absent_w1)
            k0 = (novel - present_novel) / (a * absent_w0)
            fitted.append({
                "mix": label, "assumed_hidden_absent_share": a,
                "present_w0_offline": present_w0, "absent_w0_offline": absent_w0,
                "absent_w1_loss_offline": absent_w1, "known_first_present_uplift": u,
                "w1_transfer": k1, "w0_transfer": k0,
                "w1_effective_weight": a * k1, "w0_effective_weight": a * k0,
                "known_first_replay": base + present_net - a * k1 * absent_w1,
                "w0_replay": present_novel + a * k0 * absent_w0,
                "w0_with_w1_factor": present_novel + a * k1 * absent_w0,
                "known_first_with_w0_factor": base + present_net - a * k0 * absent_w1,
                "transfer_valid_under_attenuation": 0 <= k0 <= 1 and 0 <= k1 <= 1,
            })
    return {
        "board": {"w1": base, "known_first": known, "w0": novel},
        "w0_previous_prediction": .135, "w0_board_to_previous_prediction": novel / .135,
        "known_first_noise": probe["board"]["noise"],
        "interpretation": "Conditional transport scenarios fitted to two different historical policies. "
                          "With a fixed mix, cross-probe predictions audit a shared factor. "
                          "This does not estimate prevalence or establish transfer for a new writer.",
        "scenarios": fitted, "shared_transfer_exact_fit": shared,
    }


def transport_deltas(rows, baseline, calibration):
    """Project paired writer credit under the fitted scenarios, before displacement."""
    measurements = rows.join(
        baseline.select("qid", old_best="mixed_rr_best", old_worst="mixed_rr_worst"), on="qid", validate="1:1",
    ).with_columns(
        lower=pl.col("mixed_rr_worst") - pl.col("old_best"),
        upper=pl.col("mixed_rr_best") - pl.col("old_worst"),
    ).filter(pl.col("cls") == "C3")
    report = {}
    for (band,), cell in measurements.group_by("band"):
        delta = {side: weighted_mean(cell, side) for side in ("lower", "upper")}
        report[band] = {
            "native_independent_mrr_delta": delta,
            "conditional_writer_credit": [
                {
                    "mix": row["mix"], "assumed_hidden_absent_share": row["assumed_hidden_absent_share"],
                    "under_known_first_transfer": {k: v * row["w1_effective_weight"] for k, v in delta.items()},
                    "under_W0_transfer": {k: v * row["w0_effective_weight"] for k, v in delta.items()},
                }
                for row in calibration["scenarios"] if row["transfer_valid_under_attenuation"]
            ],
        }
    return report


def read_external(panel, out, arm, judge_sha):
    """Read the standalone benchmark arm, before any existing issuer is applied."""
    binding = json.loads((arm / "binding.json").read_text())
    paths = {name: arm / name for name in ("draws.parquet", "writes.parquet", "f0.parquet")}
    if (binding["draw_budget"] != BUDGET
            or binding["judge_binding_sha256"] != judge_sha
            or binding["panel_sha256"] != digest(out / "panel.parquet")
            or binding["stock_sha256"] != digest(out / "stock.parquet")
            or binding["bags_sha256"] != digest(out / "bags.parquet")
            or binding["exact_key_mask_applied"] is not True
            or binding["judge_used_in_generation"] is not False
            or not binding["generator_checkpoint_sha256"]
            or any(digest(path) != binding["files"][name] for name, path in paths.items())):
        raise ValueError("The writer and independent-judge exports do not match this benchmark")
    attempts = pl.read_parquet(paths["draws.parquet"], columns=["qid", "draws"])
    if attempts["qid"].n_unique() != len(attempts) or len(attempts) != len(panel) or attempts.join(
        panel.select("qid"), on="qid", how="anti",
    ).height or not attempts["draws"].is_in([0, BUDGET]).fill_null(False).all():
        raise ValueError("Record either 512 attempted draws or zero for every frozen query")
    writes = pl.read_parquet(paths["writes.parquet"], columns=[*KEY, "drawing", "smiles", "formula", "proposal_rank"])
    if sum(writes.null_count().row(0)) or writes.join(
        attempts.filter(pl.col("draws") == BUDGET), on="qid", how="anti",
    ).height or not writes["proposal_rank"].is_between(1, BUDGET).all() or writes.select(
        "qid", "proposal_rank",
    ).n_unique() != len(writes):
        raise ValueError("Writer rows must bind actual attempted distinct drawing ranks")
    if writes.select("qid", "drawing").n_unique() != len(writes):
        raise ValueError("Repeated physical drawing in the writer export")
    for smiles, drawing in writes.select("smiles", "drawing").unique().iter_rows():
        if sha256(smiles.encode()).hexdigest() != drawing:
            raise ValueError("Writer drawing ID is not bound to its literal SMILES")
    writes = writes.sort("qid", "proposal_rank").unique(KEY, keep="first", maintain_order=True)
    evidence = pl.read_parquet(out / "bags.parquet", columns=["qid", "expected_views"])
    physical = pl.read_parquet(paths["f0.parquet"], columns=["qid", "drawing", "metric_key", "f0", "n_views", "n_scored"])
    physical = physical.join(evidence, on="qid", how="left", validate="m:1").with_columns(
        f0=pl.when((pl.col("n_views") == pl.col("expected_views")) & (pl.col("n_scored") == pl.col("n_views"))
                   & (pl.col("n_views") > 0) & pl.col("f0").is_finite()).then("f0"),
    ).select("qid", "drawing", "metric_key", "f0")
    if physical.select("qid", "drawing").n_unique() != len(physical) or physical.join(
        writes.select("qid", "drawing", "metric_key"), on=["qid", "drawing", "metric_key"], how="anti",
    ).height:
        raise ValueError("Independent scores must bind exact retained query drawing and competition key")
    writes = writes.join(physical, on=["qid", "drawing", "metric_key"], how="left", validate="1:1")
    return writes.with_columns(f0=pl.when(pl.col("f0").is_finite()).then("f0")).drop("proposal_rank", "smiles", "formula")


def build(data, out, arm):
    judge = data / F / "binding.json"
    frozen = json.loads(judge.read_text())
    if frozen["checkpoint_sha256"] != F0_SHA or frozen["files"]["scores.parquet"]["sha256"] != digest(
        data / F / "scores.parquet"
    ):
        raise ValueError("Wrong independent judge")
    judge_sha = digest(judge)
    if arm is None:
        release = json.loads((data / RELEASE).read_text())
        if int(release["arguments"]["draws"]) != BUDGET:
            raise ValueError("Wrong archive draw budget")
        panel = fixed_panel(data)
        bags = pl.read_parquet(data / TRUTH, columns=["qid", "spectra", "w1_formula"]).sort("qid").with_columns(
            expected_views=pl.col("spectra").list.len(),
        )
        if bags.height != len(panel) or not bags["qid"].equals(panel["qid"]):
            raise ValueError("The F acquisition manifest differs from the frozen writer panel")
        stock, writes, unmasked_size = archive(data, panel, bags)
        stock.sort(KEY).write_parquet(out / "stock.parquet")
        panel.write_parquet(out / "panel.parquet")
        bags.write_parquet(out / "bags.parquet")
        name = "release512"
        inputs = (BASE, NATIVE, F / "binding.json", RELEASE, TRUTH, ORDER, A1, W0)
        (out / "calibration.json").write_text(json.dumps(probe_calibration(data, panel), indent=2) + "\n")
    else:
        sealed = json.loads((out / "release512.json").read_text())
        if judge_sha != sealed["judge_binding_sha256"]:
            raise ValueError("Judge changed since benchmark freeze")
        for file in ("panel.parquet", "stock.parquet", "bags.parquet", "release512.parquet", "calibration.json"):
            if digest(out / file) != sealed["outputs"][file]:
                raise ValueError("Frozen benchmark changed")
        panel = pl.read_parquet(out / "panel.parquet")
        stock = pl.read_parquet(out / "stock.parquet")
        writes = read_external(panel, out, arm, judge_sha)
        unmasked_size, inputs, name = None, (), f"external512-{digest(arm / 'binding.json')[:16]}"
    results = evaluate(panel, stock, writes)
    results.write_parquet(out / f"{name}.parquet")
    summarize(results).write_csv(out / f"{name}.tsv", separator="\t")
    output_names = ["panel.parquet", "stock.parquet", "bags.parquet", "calibration.json", f"{name}.parquet", f"{name}.tsv"]
    report = {
        "queries": len(panel), "draw_budget": BUDGET, "writer_keys": len(writes),
        "writer_keys_scored": writes["f0"].count(),
        "stock_keys": len(stock), "stock_keys_scored": stock["f0"].count(),
        "stock_exact_truth_aliases_deleted": unmasked_size - len(stock) if unmasked_size is not None else None,
        "judge_binding_sha256": judge_sha,
        "bindings": {str(p): digest(data / p) for p in inputs},
        "outputs": {file: digest(out / file) for file in output_names},
    }
    if arm is not None:
        reference = pl.read_parquet(out / "release512.parquet")
        calibration = json.loads((out / "calibration.json").read_text())
        report.update(arm_binding_sha256=digest(arm / "binding.json"),
                      transport=transport_deltas(results, reference, calibration))
    return name, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with Scope(interval=.1) as usage:
        name, report = build(args.data, args.out, args.arm)
    report.update(scope=usage.report(), process=process(), gpu_s=0)
    (args.out / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
