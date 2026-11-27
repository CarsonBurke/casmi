"""Read one guarded forward factorial on the archived native held slates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from scripts.forward_v3 import report as native
from scripts.forward_v3 import score as scorer
from scripts.fwd_gap.analyze import CHECKPOINT, LEGACY, V31, wins
from scripts.iso_unified.evaluate import paired
from scripts.path_ion_fit.report import exact_identity
from scripts.path_ion_full.report import H1_CELLS, H1_COUNTS

ROOT = Path("tmp/path_ion_fit_20261126")
GUARD = Path("tmp/path_ion_full_20261126/audit.json")
ADMISSION = Path("tmp/forward_v3_20261126/admission")
PEAKS = ADMISSION.parent / "held-peak-features"
REFERENCE_SCORES = V31 / "peak-mono-scores"
REFERENCE_REPORT = V31 / "peak-mono-report"
SCORE_RELEASE_SHA = "88c136dab0477dfa13826dc973cf27beb538436d93162aeee47a0a33d865f1b2"
REPORT_RELEASE_SHA = "08683f597211d04abe126b7eb978073d99de8dbdcbe86de4e650f63c2b0f6ae4"
LL, H1, NP500 = native.LL, native.H1, native.NP500
CELLS = (("native", "scan"), ("native", "owner"), ("original", "scan"), ("original", "owner"))
PANELS = ("w1", H1, NP500, native.RIGHT, native.PERM)
PAIR_METAS = ("family_component", "pool", "both_endpoint_clean", "truth_fit_scans", "rival_fit_scans", LEGACY)
QUERY_ID = ("panel", "bag_id", "qid")
QUERY_METAS = ("spectra", "family", "mass", "adducts", "bag_has_truth", "guarded", "any_candidate_identity_donor")
FORMAT = "forward-allocation-causal-report-v1"
SHARED_FIT = ("comparison", "frozen", "initializer", "shared", "model", "lr", "seed", "ce_missing",
              "epochs", "steps_per_epoch", "fit_scans", "fit_peak_features")


def registered_inputs(data, inputs):
    path = data / REFERENCE_SCORES
    release = native.read(inputs.bind(path / "scores.json", SCORE_RELEASE_SHA))
    binding = release["binding"]
    if binding["checkpoint"]["sha256"] != CHECKPOINT or binding["matching_law"] != "monoisotopic":
        raise ValueError("held registration requires the signed v3.1 native peak release")
    inputs.bind(data / GUARD, binding["guard"])
    inputs.bind(data / ADMISSION / "receipt.json", binding["endpoint_admission"])
    stages, peaks, markers = [], {}, {}
    for name in PANELS:
        marker = native.read(inputs.bind(path / f"{name}.json", release["panels"][name]))
        stage = data / ROOT / ("eval" if name == "w1" else "eval-bounded") / name
        expected = marker["binding"]
        inputs.bind(stage / "manifest.json", expected["stage"])
        sidecar = data / PEAKS / (native.RIGHT if name == NP500 else name)
        inputs.bind(sidecar / "manifest.json", expected["peaks"])
        stages.append(stage)
        peaks[name] = sidecar
        markers[name] = marker
    return release, tuple(stages), peaks, markers


def scan_scores(data, run, out, workers):
    from scripts.fwd_gap.fit import checked_endpoint

    _, stages, peaks, _ = registered_inputs(data, native.Inputs())
    scorer.score(run, data / GUARD, stages, peaks, out, workers,
                 endpoint_reader=checked_endpoint)


def held_bindings(data, scores, run, inputs):
    reference, stages, _, markers = registered_inputs(data, inputs)
    current = native.read(inputs.bind(scores / "scores.json"))
    binding = current["binding"]
    if (set(current["panels"]) != set(PANELS)
            or any(binding.get(k) != reference["binding"][k] for k in
                   ("matching_law", "guard", "endpoint_admission"))
            or binding["fit_result"] != receipt.file_digest(run / "result.json")):
        raise ValueError("factorial scores differ from the frozen five-lane measurement")
    for name, base in markers.items():
        arm = native.read(inputs.bind(scores / f"{name}.json", current["panels"][name]))
        for field in ("stage", "peaks"):
            if arm["binding"].get(field) != base["binding"][field]:
                raise ValueError(f"{name}: arm geometry or measured peak sidecar changed")
        for field in ("rows", "instances", "steps", "matching"):
            if arm[field] != base[field]:
                raise ValueError(f"{name}: arm coverage changed at {field}")
    return stages


def read_report(directory, inputs, expected_checkpoint=None):
    expected_report = REPORT_RELEASE_SHA if expected_checkpoint == CHECKPOINT else None
    report = native.read(inputs.bind(directory / "report.json", expected_report))
    if expected_checkpoint is not None and report["fit"]["checkpoint"]["sha256"] != expected_checkpoint:
        raise ValueError("factorial reference report changed checkpoint")
    pairs = pl.read_parquet(inputs.bind(directory / "pair_margins.parquet",
                                        report["outputs"]["pair_margins.parquet"]),
                            columns=[*native.PAIR_ID, *PAIR_METAS, LL])
    queries = pl.read_parquet(inputs.bind(directory / "query_rr.parquet", report["outputs"]["query_rr.parquet"]),
                              columns=[*QUERY_ID, *QUERY_METAS, LL])
    return report, pairs, queries


def append_axis(reference, arm, keys, metadata, label):
    exact_identity(reference, arm, keys, label)
    immutable = (*keys, *metadata)
    if not reference.select(immutable).sort(keys).equals(arm.select(immutable).sort(keys)):
        raise ValueError(f"{label}: immutable held metadata changed")
    if not arm[LL].is_finite().all():
        raise ValueError(f"{label}: missing held scores")
    return reference.join(arm.select(*keys, pl.col(LL).alias(label)), on=keys, validate="1:1")


def pair_scopes(pairs):
    clean = pairs.filter(pl.col("panel") == "w1", pl.col("both_endpoint_clean"))
    np_w1 = clean.filter(pl.col("pool") == "np")
    if (len(clean), len(np_w1)) != (1548, 143):
        raise ValueError("the registered W1 fixed-pair or NP denominator changed")
    return {"w1_clean_1548": clean, "w1_np_143": np_w1}


def query_scopes(rr):
    h1 = rr.filter(pl.col("panel") == H1)
    scopes = {f"h1_{name}": h1.filter(condition) for name, condition in H1_CELLS.items()}
    for name, (n, reach) in H1_COUNTS.items():
        subset = scopes[f"h1_{name}"]
        if (len(subset), int(subset["bag_has_truth"].sum())) != (n, reach):
            raise ValueError(f"H1 {name}: frozen queries or truth reach changed")
    w1 = rr.filter(pl.col("panel") == "w1", pl.col("guarded"),
                   ~pl.col("any_candidate_identity_donor"))
    np500 = rr.filter(pl.col("panel") == NP500)
    if (len(w1), len(np500)) != (1713, 500):
        raise ValueError("disjoint W1 or NP500 query denominator changed")
    return scopes | {"w1_disjoint_1713": w1, "np500_k128": np500}


def pair_improvement(query, label):
    parent, treatment, legacy = (wins(query[field].to_numpy()) for field in (LL, label, LEGACY))
    family = query["family_component"].to_numpy()
    gain = treatment - parent
    original_gap = float((legacy - parent).mean())
    if original_gap <= 0:
        raise ValueError("the registered legacy pair reference gap changed sign")
    return {"pairs": len(query), "wins": {"parent": float(parent.mean()), "arm": float(treatment.mean()),
            "legacy": float(legacy.mean())}, "arm_minus_parent": paired(gain, family),
            "arm_minus_legacy": paired(treatment - legacy, family),
            "gap_recovered_fraction": float(gain.mean()) / original_gap,
            "wins_gained": float(gain.sum())}


def arm_metrics(pairs, queries, result):
    pair_results = {name: pair_improvement(query, "arm") for name, query in pair_scopes(pairs).items()}
    query_results = {}
    for name, query in query_scopes(queries).items():
        x, y = query[LL].to_numpy(), query["arm"].to_numpy()
        query_results[name] = {"queries": len(query), "parent": float(x.mean()), "arm": float(y.mean()),
                               "arm_minus_parent": paired(y - x, query["family"].to_numpy())}
    transfer = {f"{name}_preserves_parent": row["arm"] >= row["parent"] - 1e-12
                for name, row in query_results.items() if name.startswith("h1_")}
    guards = {k: result["gates"][k] for k in (
        "np500_table_perm_mrr_le_0.100", "np500_right_vs_perm_median_spearman_le_0.25",
    )}
    improvements = {f"{name}_above_parent": row["wins"]["arm"] > row["wins"]["parent"]
                    for name, row in pair_results.items()}
    recovered = {f"{name}_matches_legacy": row["wins"]["arm"] >= row["wins"]["legacy"]
                 for name, row in pair_results.items()}
    admissible = all((transfer | guards).values())
    return {"pair_win_rates": pair_results, "query_mrr_at_25": query_results,
            "np500_shortcuts": {"right": result[native.RIGHT]["mrr_at_25"],
                                "perm": result[native.PERM]["mrr_at_25"],
                                "right_vs_perm": result["right_vs_perm"]},
            "transfer_mrr_at_25": {
                "w1_disjoint_1713": result["w1"]["disjoint_1713"]["mrr_at_25"],
                "np500_k128": result[NP500]["primary"]["mrr_at_25"],
            },
            "gates": transfer | guards | improvements | recovered,
            "retains_h1_and_passes_shortcut_veto": admissible,
            "improves_both_w1_scopes_safely": admissible and all(improvements.values()),
            "passes_full_recovery_target": admissible and all(recovered.values())}


def report_arm(data, run, scores, out):
    from scripts.fwd_gap.fit import checked_endpoint

    audit = data / GUARD
    saved, finish = checked_endpoint(run, audit)
    config = saved["config"]
    design = config["axis"]
    if (design["drawing"], design["weighting"]) not in CELLS:
        raise ValueError("unrecognized factorial continuation arm")
    inputs = native.Inputs()
    with usage.Scope() as scope:
        stages = held_bindings(data, scores, run, inputs)
        _, baseline_pairs, baseline_rr = read_report(data / REFERENCE_REPORT, inputs, CHECKPOINT)
        result = native.run(data, run, audit, data / ADMISSION, scores, stages, out, spearman_max=.25)
        result["format"] = FORMAT
        result["design"] = {name: config[name] for name in (*SHARED_FIT, "axis", "epoch_tape", "weights")}
        result["design"]["fit_result"] = receipt.file_digest(run / "result.json")
        result["design"]["schedule"] = finish["schedule"]
        pair_rows = pl.read_parquet(out / "pair_margins.parquet")
        query_rows = pl.read_parquet(out / "query_rr.parquet")
        pairs = append_axis(baseline_pairs, pair_rows, native.PAIR_ID, PAIR_METAS, "arm")
        rr = append_axis(baseline_rr, query_rows, QUERY_ID, QUERY_METAS, "arm")
        result["causal_fit"] = arm_metrics(pairs, rr, result)
    result["usage"] = scope.report()
    result["inputs"].update(inputs.digests)
    receipt.write(out / "report.json", result)
    print(json.dumps({"axis": design, **result["causal_fit"]}), flush=True)


def cell_label(cell):
    return "_".join(cell)


def effects(values, families):
    native_scan, native_owner, original_scan, original_owner = values
    drawing_at_scan = original_scan - native_scan
    drawing_at_owner = original_owner - native_owner
    weighting_at_native = native_owner - native_scan
    weighting_at_original = original_owner - original_scan
    return {name: paired(delta, families) for name, delta in {
        "drawing_at_scan": drawing_at_scan,
        "drawing_at_owner": drawing_at_owner,
        "weighting_at_native": weighting_at_native,
        "weighting_at_original": weighting_at_original,
        "drawing_main": .5 * (drawing_at_scan + drawing_at_owner),
        "weighting_main": .5 * (weighting_at_native + weighting_at_original),
        "interaction": weighting_at_original - weighting_at_native,
    }.items()}


def compare_arms(data, directories, out):
    inputs = native.Inputs()
    with usage.Scope() as scope:
        _, pairs, rr = read_report(data / REFERENCE_REPORT, inputs, CHECKPOINT)
        cells, design = {}, None
        for folder in directories:
            arm, pair_rows, query_rows = read_report(folder, inputs)
            if arm["format"] != FORMAT:
                raise ValueError("expected verified causal fit arm report")
            registered = arm["design"]
            cell = tuple(registered["axis"][name] for name in ("drawing", "weighting"))
            if cell not in CELLS or cell in cells:
                raise ValueError(f"invalid or repeated factorial cell: {cell}")
            common = {name: registered[name] for name in (*SHARED_FIT, "schedule")}
            common["fit"] = {k: arm["fit"][k] for k in ("guard", "step", "epoch_draws")}
            if design is None:
                design = common
            elif design != common:
                raise ValueError(f"{cell}: matched fit, optimizer budget, initializer or freeze changed")
            label = cell_label(cell)
            cells[cell] = arm
            pairs = append_axis(pairs, pair_rows, native.PAIR_ID, PAIR_METAS, label)
            rr = append_axis(rr, query_rows, QUERY_ID, QUERY_METAS, label)
        if set(cells) != set(CELLS):
            raise ValueError("all four matched factorial cells are required")
        for a, b in ((CELLS[0], CELLS[1]), (CELLS[2], CELLS[3])):
            if cells[a]["design"]["epoch_tape"] != cells[b]["design"]["epoch_tape"]:
                raise ValueError(f"drawing lane {a[0]}: objective changed the epoch tape")
        for a, b in zip(CELLS[:2], CELLS[2:], strict=True):
            if cells[a]["design"]["weights"] != cells[b]["design"]["weights"]:
                raise ValueError(f"objective lane {a[1]}: drawing changed the weights")
        if (cells[CELLS[0]]["design"]["epoch_tape"] == cells[CELLS[2]]["design"]["epoch_tape"]
                or cells[CELLS[0]]["design"]["weights"] == cells[CELLS[1]]["design"]["weights"]):
            raise ValueError("a factorial treatment collapsed to the matched control")
        labels = tuple(map(cell_label, CELLS))
        pair_results = {name: effects([wins(query[a].to_numpy()) for a in labels],
                                      query["family_component"].to_numpy())
                        for name, query in pair_scopes(pairs).items()}
        query_results = {name: effects([query[a].to_numpy() for a in labels], query["family"].to_numpy())
                         for name, query in query_scopes(rr).items()}
        out.mkdir(parents=True, exist_ok=False)
        pairs.write_parquet(out / "pair_margins.parquet")
        rr.write_parquet(out / "query_rr.parquet")
    result = {
        "format": "forward-allocation-causal-factorial-v1", "comparison": design,
        "pair_win_effects": pair_results, "query_mrr_at_25_effects": query_results,
        "arms": {cell_label(cell): arm["causal_fit"] for cell, arm in cells.items()},
        "inputs": inputs.digests, "usage": scope.report(),
        "outputs": {name: receipt.file_digest(out / name) for name in ("pair_margins.parquet", "query_rr.parquet")},
    }
    receipt.write(out / "report.json", result)
    print(json.dumps({"pair_win_effects": pair_results, "query_mrr_at_25_effects": query_results}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("preflight", "score", "report", "compare"):
        sub = subs.add_parser(command)
        sub.add_argument("--data", type=Path, default=Path("data"))
        if command in ("score", "report"):
            sub.add_argument("--run", required=True, type=Path)
        if command != "preflight":
            sub.add_argument("--out", required=True, type=Path)
        if command == "score":
            sub.add_argument("--workers", type=int, default=2)
        elif command == "report":
            sub.add_argument("--scores", required=True, type=Path)
        elif command == "compare":
            sub.add_argument("--reports", required=True, nargs=4, type=Path)
    args = parser.parse_args()
    if args.command == "preflight":
        inputs = native.Inputs()
        _, stages, peaks, markers = registered_inputs(args.data, inputs)
        print(json.dumps({"stages": list(map(str, stages)), "peaks": {k: str(v) for k, v in peaks.items()},
                          "prior_panels": {k: {n: v[n] for n in ("instances", "steps", "wall_s", "peak_gib")}
                                           for k, v in markers.items()}, "inputs": inputs.digests}))
    elif args.command == "score":
        scan_scores(args.data, args.run, args.out, args.workers)
    elif args.command == "report":
        report_arm(args.data, args.run, args.scores, args.out)
    else:
        compare_arms(args.data, args.reports, args.out)


if __name__ == "__main__":
    main()
