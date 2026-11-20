"""Frozen 512-draw writer benchmark with independent physical-score ranking."""

import argparse
import json
from hashlib import sha256
from math import isclose
from pathlib import Path

import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.td_decode import digest
from scripts.denovo.writer_benchmark import ORDER, PANEL, TRUTH

BASE = Path("tmp/denovo_writer_bench_20261120/baseline.parquet")
F = Path("eval_lists/v1/f0_step4737")
NATIVE = Path("eval_lists/v1/rows.parquet")
A1 = Path("tmp/macro_20261120/a1/probe.json")
W0 = Path("tmp/v10_redteam/probe_rr.parquet")
ASTRA_RANKS = PANEL.with_name("ranks.tsv")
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


def decision_cell(q, columns):
    mass = q["judge_weight"].sum()
    return {
        "queries": len(q), "native_mass": mass,
        "native_ESS": mass**2 / (q["judge_weight"] ** 2).sum() if mass else None,
        "native_conditional": {name: weighted_mean(q, name) if mass else None for name in columns},
        "native_full_contribution": {name: (q[name] * q["judge_weight"]).sum() for name in columns},
        "uniform": {name: q[name].mean() for name in columns},
    }


def decision_readout(rows):
    columns = ("reach512", "mixed_top25_best", "mixed_top25_worst", "mixed_rr_best", "mixed_rr_worst")
    primary = rows.filter("headline")
    return {
        "primary_public_C3_below_0.7": decision_cell(primary.filter(pl.col("pool") == "pub"), columns),
        "all_C3_below_0.7": decision_cell(primary, columns),
        "C3_below_0.7_by_source": {
            pool: decision_cell(cell, columns) for (pool,), cell in primary.group_by("pool")
        },
        "secondary_C3_0.7_to_0.85": decision_cell(
            rows.filter((pl.col("cls") == "C3") & (pl.col("band") == "0.7_to_0.85")), columns,
        ),
    }


def served_reference(data, panel):
    """Verify .484 W1 and .510 against Astra's original 524-query replay."""
    incoming = pl.read_parquet(data / PANEL, columns=[
        "qid", "W1_supported_truth", "release510_supported_truth",
    ])
    far = panel.filter("headline").join(incoming, on="qid", validate="1:1").with_columns(
        newly_present=~pl.col("W1_supported_truth") & pl.col("release510_supported_truth"),
    ).with_columns(new_truth_rank_credit=pl.when("newly_present").then("baseline_rr").otherwise(0.))
    if far.height != 524 or not far["stock_present"].equals(far["release510_supported_truth"]):
        raise ValueError("Astra's released roster disagrees with the signed benchmark")
    references = pl.read_csv(data / ASTRA_RANKS, separator="\t").filter(
        (pl.col("scope") == "full_roster") & (pl.col("subset") == "low_C3")
        & (pl.col("exposure_kind") == "all") & (pl.col("exposure") == "all"),
    )
    cells = []
    for pool, cell in [("all", far), *[(k[0], v) for k, v in far.partition_by("pool", as_dict=True).items()]]:
        stats = decision_cell(cell, ("rr_w1", "baseline_rr", "new_truth_rank_credit"))
        archive = references.filter(pl.col("pool") == pool)
        if (len(archive) != (2 if stats["native_mass"] else 1)
                or archive["weighting"].n_unique() != len(archive)):
            raise ValueError("Missing exact Astra source baseline")
        for published in archive.iter_rows(named=True):
            method = "uniform" if published["weighting"] == "uniform" else "native_conditional"
            if (len(cell) != published["queries"] or not isclose(stats[method]["rr_w1"], published["W1"], abs_tol=1e-12)
                    or not isclose(stats[method]["baseline_rr"], published["release510"], abs_tol=1e-12)
                    or (method == "native_conditional" and not isclose(
                        stats["native_ESS"], published["ESS"], abs_tol=1e-9,
                    ))):
                raise ValueError("Recomputed W1 or .510 rank baseline differs from Astra")
        cells.append((pool, {**stats, "newly_present": cell["newly_present"].sum()}))
    return dict(cells)


def known_first_components(gross, displacement, board_w1_gain):
    """Positive net means keeping writes beats the known-first demotion."""
    net = gross - displacement
    return {
        "gross_C3_writing_credit": gross,
        "present_truth_displacement": displacement,
        "w1_minus_known_first": net,
        "known_first_minus_w1": -net,
        "residual_w1_minus_known_first": net - board_w1_gain,
    }


def probe_calibration(data, panel):
    """Replay the board probes under stated, separately identifiable assumptions."""
    probe = json.loads((data / A1).read_text())
    base, known, novel = .484, .474, .074
    board_w1_gain = base - known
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
            displacement, present_novel = (1 - a) * u, (1 - a) * present_w0
            k1 = (displacement + board_w1_gain) / (a * absent_w1)
            k0 = (novel - present_novel) / (a * absent_w0)
            fitted.append({
                "mix": label, "assumed_hidden_absent_share": a,
                "present_w0_offline": present_w0, "absent_w0_offline": absent_w0,
                "absent_w1_loss_offline": absent_w1, "known_first_present_uplift": u,
                "w1_transfer": k1, "w0_transfer": k0,
                "w1_effective_weight": a * k1, "w0_effective_weight": a * k0,
                "known_first_replay": base + displacement - a * k1 * absent_w1,
                "known_first_net_fit": known_first_components(a * k1 * absent_w1, displacement, board_w1_gain),
                "known_first_net_unattenuated": known_first_components(a * absent_w1, displacement, board_w1_gain),
                "known_first_net_with_w0_transfer": known_first_components(a * k0 * absent_w1, displacement, board_w1_gain),
                "known_first_required_gross_using_C2_displacement_endpoints": [
                    board_w1_gain + (1 - a) * d for d in (.017, .029)
                ],
                "w0_replay": present_novel + a * k0 * absent_w0,
                "w0_with_w1_factor": present_novel + a * k1 * absent_w0,
                "known_first_with_w0_factor": base + displacement - a * k0 * absent_w1,
                "transfer_valid_under_attenuation": 0 <= k0 <= 1 and 0 <= k1 <= 1,
            })
    return {
        "board": {"w1": base, "known_first": known, "w0": novel,
                  "w1_minus_known_first": board_w1_gain, "known_first_minus_w1": -board_w1_gain},
        "w0_previous_prediction": .135, "w0_board_to_previous_prediction": novel / .135,
        "known_first_noise": probe["board"]["noise"],
        "interpretation": "Conditional transport scenarios fitted to two different historical policies. "
                          "With a fixed mix, cross-probe predictions audit a shared factor. "
                          "This does not estimate prevalence or establish transfer for a new writer.",
        "scenarios": fitted, "shared_transfer_exact_fit": shared,
        "weight2_standin_at_0.33_sensitivity": known_first_components(
            board_w1_gain + .67 * probe["identification"]["lists_weight2_no_inserts"]["uplift_present"],
            .67 * probe["identification"]["lists_weight2_no_inserts"]["uplift_present"], board_w1_gain,
        ),
    }


def paired_components(rows, reference_cols):
    """Absent credit and present losses/gains, with paired unread-rival bounds."""
    old_best, old_worst = map(pl.col, reference_cols)
    lower = pl.col("mixed_rr_worst") - old_best
    upper = pl.col("mixed_rr_best") - old_worst
    return rows.with_columns(
        delta_lower=lower, delta_upper=upper,
        lost_lower=(-upper).clip(lower_bound=0), lost_upper=(-lower).clip(lower_bound=0),
        gained_lower=lower.clip(lower_bound=0), gained_upper=upper.clip(lower_bound=0),
    )


def bounds(rows, stem):
    return {side: weighted_mean(rows, f"{stem}_{side}") for side in ("lower", "upper")}


def present_components(rows):
    present = rows.filter(pl.col("cls") != "C3")
    return {
        "present_truth_displacement": bounds(present, "lost"),
        "present_truth_uplift": bounds(present, "gained"),
        "present_net_rr_delta": bounds(present, "delta"),
    }


def offline_components(rows):
    compared = paired_components(rows, ("stock_rr_best", "stock_rr_worst"))
    c3 = compared.filter(pl.col("cls") == "C3")
    return {
        "gross_C3_writing_credit_by_band": {band: bounds(cell, "delta") for (band,), cell in c3.group_by("band")},
        **present_components(compared),
    }


def transport_deltas(rows, baseline, calibration):
    """Project paired writer credit and present displacement under the same scenario."""
    joined = rows.join(
        baseline.select("qid", old_best="mixed_rr_best", old_worst="mixed_rr_worst"), on="qid", validate="1:1",
    )
    measured = paired_components(joined, ("old_best", "old_worst"))
    present = present_components(measured)
    c3 = measured.filter(pl.col("cls") == "C3")
    public_far = c3.filter((pl.col("pool") == "pub") & (pl.col("band") == "below_0.7"))
    cells = [("primary_public_C3_below_0.7", public_far), *[(k[0], v) for k, v in c3.group_by("band")]]
    report = {}
    for band, cell in cells:
        credit = bounds(cell, "delta")
        scenarios = []
        for row in calibration["scenarios"]:
            if not row["transfer_valid_under_attenuation"]:
                continue
            a = row["assumed_hidden_absent_share"]
            weighted = {
                term: {k: v * (1 - a) for k, v in component.items()}
                for term, component in present.items()
            }
            scenarios.append({
                "mix": row["mix"], "assumed_hidden_absent_share": a, **weighted,
                "under_known_first_transfer": project_net(credit, row["w1_effective_weight"], weighted),
                "under_W0_transfer": project_net(credit, row["w0_effective_weight"], weighted),
            })
        report[band] = {
            "native_C3_writer_rr_delta": credit,
            "uniform_C3_writer_rr_delta": {side: cell[f"delta_{side}"].mean() for side in ("lower", "upper")},
            **present, "conditional_transport": scenarios,
        }
    return report


def project_net(credit, effective_weight, present):
    gross = {k: v * effective_weight for k, v in credit.items()}
    return {
        "gross_C3_writer_credit_delta": gross,
        "net_rr_delta": {k: v + present["present_net_rr_delta"][k] for k, v in gross.items()},
    }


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
        inputs = (BASE, NATIVE, F / "binding.json", RELEASE, TRUTH, ORDER, A1, W0, PANEL, ASTRA_RANKS)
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
        "decision_readout": decision_readout(results),
        "offline_gross_displacement": offline_components(results),
        "bindings": {str(p): digest(data / p) for p in inputs},
        "outputs": {file: digest(out / file) for file in output_names},
    }
    if arm is None:
        report["exact_served_w1_to_510"] = served_reference(data, panel)
    else:
        report["exact_served_w1_to_510"] = sealed["exact_served_w1_to_510"]
        reference = pl.read_parquet(out / "release512.parquet")
        calibration = json.loads((out / "calibration.json").read_text())
        report.update(arm_binding_sha256=digest(arm / "binding.json"),
                      transport=transport_deltas(results, reference, calibration))
    return name, report


def refresh_net_calibration(data, out):
    """Update scalar probe accounting using the sealed archive ranks."""
    path = out / "release512.json"
    receipt = json.loads(path.read_text())
    for name in ("panel.parquet", "release512.parquet"):
        if digest(out / name) != receipt["outputs"][name]:
            raise ValueError("Frozen benchmark rows changed")
    for source in (A1, W0):
        if digest(data / source) != receipt["bindings"][str(source)]:
            raise ValueError("Historical calibration source changed")
    panel = pl.read_parquet(out / "panel.parquet")
    rows = pl.read_parquet(out / "release512.parquet")
    calibration = out / "calibration.json"
    calibration.write_text(json.dumps(probe_calibration(data, panel), indent=2) + "\n")
    receipt["outputs"]["calibration.json"] = digest(calibration)
    receipt["offline_gross_displacement"] = offline_components(rows)
    receipt["decision_readout"] = decision_readout(rows)
    receipt["exact_served_w1_to_510"] = served_reference(data, panel)
    for source in (PANEL, ASTRA_RANKS):
        key = str(source)
        current = digest(data / source)
        if key in receipt["bindings"] and receipt["bindings"][key] != current:
            raise ValueError("The Astra baseline binding changed")
        receipt["bindings"][key] = current
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--arm", type=Path)
    modes.add_argument("--recalibrate", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with Scope(interval=.1) as usage:
        if args.recalibrate:
            name, report = "release512", refresh_net_calibration(args.data, args.out)
        else:
            name, report = build(args.data, args.out, args.arm)
    resources = dict(scope=usage.report(), process=process(), gpu_s=0)
    if args.recalibrate:
        report["net_calibration_resources"] = resources
    else:
        report.update(resources)
    (args.out / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
