"""Seal and reduce physical v6 lattice likelihoods on the five registered held lanes."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from scripts.forward_v3.score import LL
from scripts.frag_physics.roster import Inputs, read
from scripts.fwd_gap.fit_eval import GUARD, REFERENCE_REPORT, REPORT_RELEASE_SHA
from scripts.iso_unified.evaluate import expected_rr, paired
from scripts.neuralms.evaluate import FUSION_WEIGHT, comparator
from scripts.path_ion_fit.report import PHYSICAL, SLOT, exact_identity, zscore
from scripts.specworld.evaluate_physics_v5 import PERM_TARGET, held_inputs
from scripts.specworld.physics_data import PANELS, REBIND, Panel, open_panel
from scripts.specworld.train_physics import swap_report, witness_summary

SCORE_FORMAT = "casmi-specworld-physics-v6-scores"
REPORT_FORMAT = "casmi-specworld-physics-v6-held"
E2E = "e2e_v10_2"
LATTICE_BLEND = "e2e_plus_lattice"
FORWARD_BLEND = "e2e_plus_forward_v4"
ARMS = ("physics", "forward_v4", E2E, LATTICE_BLEND, FORWARD_BLEND)
COUNT = {"w1": 2750, "np500-table": 500, "np500-table_perm": 500, "np500-k128": 500, "h1-k128": 154}
W1_ID = ("bag_id", "qid", "truth_key", "truth_formula", "pool", "spectra")


def fit_binding(run: Path, data: Path, inputs: Inputs) -> dict:
    """Bind held likelihoods to the published endpoint and the signed V4 guard."""
    result_path = inputs.bind(run / "result.json")
    result = read(result_path)
    guard = receipt.file_digest(inputs.bind(data / GUARD, result["guard"]))
    endpoint = inputs.bind(run / "ema_fixed.pt", result["checkpoint"])
    return {
        "checkpoint": inputs.digests[str(endpoint)],
        "fit_result": inputs.digests[str(result_path)],
        "guard": guard,
    }


def _lane_binding(binding: dict, reference: dict) -> dict:
    signed = reference["binding"]
    return binding | {field: signed[field] for field in ("panel", "stage", "peaks")}


def check_matching(panel: str, matching: dict) -> None:
    if (matching["edge_overflow"] != 0 or matching["hit_overflow"] != 0
            or matching["isotope_edges"] <= 0):
        raise ValueError(f"{panel}: invalid or incomplete exact lattice matching")


def score_release(run: Path, data: Path, out: Path, scorer, code: tuple[Path, ...]) -> None:
    """Bind a native scorer returning (drawing likelihoods, matching counts) per lane."""
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("SpecWorld CUDA work requires mlq and gpuscope")
    if not code:
        raise ValueError("the held scorer must bind its source files")
    inputs = Inputs()
    with usage.Scope() as scope:
        _, stages, peaks, reference = held_inputs(data, inputs)
        binding = fit_binding(run, data, inputs) | {
            "code": {str(path.resolve()): receipt.file_digest(inputs.bind(path)) for path in code},
        }
        out.mkdir(parents=True, exist_ok=False)
        outputs = {}
        for stage in stages:
            name = stage.name
            started = time.monotonic()
            rows, matching = scorer(name, stage, peaks[name])
            rows = rows.select("panel", *PHYSICAL, "scan_count", pl.col(LL).alias("physics"))
            check_matching(name, matching)
            expected = reference[name]
            if (len(rows) != expected["rows"] or rows["scan_count"].sum() != expected["instances"]
                    or rows["scan_count"].null_count() or rows["physics"].null_count()
                    or not rows["physics"].is_finite().all()
                    or not rows["panel"].eq(name).fill_null(False).all()):
                raise ValueError(f"{name}: incomplete or relabelled lattice replay")
            path = out / f"{name}.parquet"
            rows.write_parquet(path)
            marker = out / f"{name}.json"
            info = {"rows": len(rows), "instances": expected["instances"], "matching": matching,
                    "wall_s": time.monotonic() - started}
            receipt.write(marker, info | {
                "binding": _lane_binding(binding, expected),
                "output": receipt.file_digest(path),
            })
            outputs[name] = receipt.file_digest(marker)
            print(json.dumps({"panel": name, **info}), flush=True)
            del rows
    receipt.write(out / "scores.json", {
        "format": SCORE_FORMAT, "binding": binding, "panels": outputs, "usage": scope.report(),
    })


def verified_drawings(panel: Panel, scored: pl.DataFrame) -> pl.DataFrame:
    """Validate drawing identity and native acquisition multiplicities after replay."""
    rows = panel.rows
    scored = scored.select(
        pl.col("panel"), *[pl.col(c).cast(rows.schema[c], strict=True) for c in PHYSICAL],
        pl.col("scan_count").alias("replay_count"), pl.col("physics").cast(pl.Float64),
    )
    if (not scored["panel"].eq(panel.name).fill_null(False).all() or scored["physics"].null_count()
            or not scored["physics"].is_finite().all()):
        raise ValueError(f"{panel.name}: nonfinite or relabelled v6 values")
    exact_identity(rows, scored, PHYSICAL, f"{panel.name} v6 packed")
    joined = rows.join(scored.drop("panel"), on=PHYSICAL, validate="1:1", maintain_order="left")
    if not joined["scan_count"].equals(joined["replay_count"], check_dtypes=False):
        raise ValueError(f"{panel.name}: replay changed signed scan multiplicities")
    return joined.drop("replay_count")


def attach_w1_disjoint(bags: pl.DataFrame, data: Path, inputs: Inputs) -> pl.DataFrame:
    """Reuse the registered flags after checking query and acquisition identity."""
    archive = data / REFERENCE_REPORT
    source = read(inputs.bind(archive / "report.json", REPORT_RELEASE_SHA))
    flags = ("guarded", "any_candidate_identity_donor")
    rows = pl.read_parquet(inputs.bind(archive / "query_rr.parquet", source["outputs"]["query_rr.parquet"]),
                           columns=["panel", *W1_ID, *flags]).filter(panel="w1")
    keys = tuple(field for field in W1_ID if field != "spectra")
    exact_identity(bags, rows, W1_ID, "W1 registered copy and donor guards")
    out = bags.join(rows.select(*keys, *flags), on=keys, validate="1:1", maintain_order="left")
    if out.select(flags).null_count().row(0) != (0, 0):
        raise ValueError("null W1 copy or donor guard")
    out = out.with_columns(disjoint_1713=pl.col("guarded") & ~pl.col("any_candidate_identity_donor"))
    if (len(out), int(out["guarded"].sum()), int(out["disjoint_1713"].sum())) != (2750, 2736, 1713):
        raise ValueError("registered W1 disjoint query counts changed")
    return out


def measure(bags: pl.DataFrame, rows: pl.DataFrame, e2e: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Score every bag and the fixed E2E v10.2 blends on identical drawing support."""
    exact_identity(rows, e2e, SLOT, "v6 E2E fusion support")
    rows = (rows.join(e2e, on=SLOT, validate="1:1", maintain_order="left")
            .join(bags.select("bag_id", "qid", "truth_key"), on=["bag_id", "qid"], how="left",
                  validate="m:1", maintain_order="left"))
    if rows["truth_key"].null_count() or rows[E2E].null_count() or not rows[E2E].is_finite().all():
        raise ValueError("fusion requires finite E2E scores and the signed labelled slate")
    rows = rows.with_columns(
        is_true=pl.col("key") == pl.col("truth_key"),
        **{
            LATTICE_BLEND: zscore(E2E) + FUSION_WEIGHT * zscore("physics"),
            FORWARD_BLEND: zscore(E2E) + FUSION_WEIGHT * zscore("forward_v4"),
        },
    )
    reach = rows.group_by("bag_id").agg(reached_truth=pl.col("is_true").any())
    query = bags.join(reach, on="bag_id", validate="1:1", how="left").with_columns(
        pl.col("reached_truth").fill_null(False),
    )
    return rows, expected_rr(query, rows, ARMS)


def two_sided(query: pl.DataFrame) -> dict:
    """Report improvements and harm conditional on the incumbent's expected top-1."""
    incumbent = pl.col(E2E)
    scopes = {
        "all": query, "E2E_HIT": query.filter(incumbent == 1.),
        "E2E_MISS": query.filter(incumbent < 1.),
        "E2E_MISS_reachable": query.filter((incumbent < 1.) & pl.col("reached_truth")),
    }
    result = {}
    for name, scope in scopes.items():
        part = {"queries": len(scope), "e2e_mrr_at_25": scope[E2E].mean()}
        for arm in (LATTICE_BLEND, FORWARD_BLEND):
            change = scope[arm] - scope[E2E]
            part[arm] = {
                "mrr_at_25": scope[arm].mean(),
                "improved": int((change > 0.).sum()), "hurt": int((change < 0.).sum()),
                "delta_formula_ci95": paired(change.to_numpy(), scope["truth_formula"].to_numpy()) if len(scope) else None,
            }
        result[name] = part
    return result


def _report_scope(query: pl.DataFrame) -> dict:
    # The existing physics witness expects an exact-only arm. Lattice v6 has
    # one standalone likelihood and the two blends are external diagnostics.
    standalone = witness_summary(query.with_columns(exact_only=pl.col("physics")))
    for cell in standalone.values():
        cell["mrr_at_25"].pop("exact_only")
    return {"standalone": standalone, "two_sided_blend": two_sided(query)}


def report(run: Path, data: Path, scores: Path, out: Path) -> dict:
    os.environ.setdefault(receipt.IDENTITY_REBIND, str((data / REBIND.relative_to("data")).resolve()))
    inputs = Inputs()
    with usage.Scope() as scope:
        _, _, _, reference = held_inputs(data, inputs)
        fit = fit_binding(run, data, inputs)
        release = read(inputs.bind(scores / "scores.json"))
        binding = release["binding"]
        if (release["format"] != SCORE_FORMAT or set(release["panels"]) != set(PANELS)
                or not binding.get("code") or any(binding[k] != value for k, value in fit.items())):
            raise ValueError("v6 held release differs from the registered endpoint")
        for path, digest in binding["code"].items():
            inputs.bind(Path(path), digest)
        out.mkdir(parents=True, exist_ok=False)
        panels, swaps, swap_inputs, panel_usage, outputs = {}, {}, {}, {}, {}
        for name in PANELS:
            marker = read(inputs.bind(scores / f"{name}.json", release["panels"][name]))
            signed = reference[name]
            if marker["binding"] != _lane_binding(binding, signed) or any(
                marker[field] != signed[field] for field in ("rows", "instances")
            ):
                raise ValueError(f"{name}: v6 replay departed from the registered scope")
            check_matching(name, marker["matching"])
            panel_usage[name] = {field: marker[field] for field in ("rows", "instances", "matching", "wall_s")}
            panel = open_panel(name, inputs, data, max_cuts=3, load_native_features=False)
            scored = pl.read_parquet(inputs.bind(scores / f"{name}.parquet", marker["output"]))
            rows = verified_drawings(panel, scored)
            if len(rows) != marker["rows"] or len(panel.cell) != marker["instances"] or len(panel.bags) != COUNT[name]:
                raise ValueError(f"{name}: unexpected v6 replay coverage")
            bags = attach_w1_disjoint(panel.bags, data, inputs) if name == "w1" else panel.bags
            rows, query = measure(bags, rows, comparator(data, panel, inputs))
            panels[name] = _report_scope(query)
            if name == "w1":
                panels[name]["disjoint_1713"] = _report_scope(query.filter("disjoint_1713"))
            if name in ("np500-table", "np500-table_perm"):
                swaps[name] = rows.select("qid", "ik14", "physics", "forward_v4", exact_only=pl.col("physics"))
                mrr = panels[name]["standalone"]["all"]["mrr_at_25"]
                swap_inputs[name] = {"all": {"mrr_at_25": mrr | {"exact_only": mrr["physics"]}}}
            for filename, values in ((f"{name}.parquet", rows), (f"{name}-rr.parquet", query)):
                path = out / filename
                values.write_parquet(path)
                outputs[filename] = receipt.file_digest(path)
            del panel, rows, query
        swap = swap_report(swaps, swap_inputs, perm_threshold=PERM_TARGET)
        del swap["exact_only"]
        scopes = {"w1_disjoint_1713": panels["w1"]["disjoint_1713"]} | {
            name: panels[name] for name in ("np500-table", "np500-k128", "h1-k128")
        }
        gates = {}
        for name, value in scopes.items():
            mrr = value["standalone"]["all"]["mrr_at_25"]
            gates[name] = {**mrr, "pass": mrr["physics"] >= mrr["forward_v4"]}
        result = {
            "format": REPORT_FORMAT, "checkpoint": fit["checkpoint"], "fusion_weight": FUSION_WEIGHT,
            "panels": panels, "swap_guard": swap, "replacement_gates": gates,
            "pass": swap["physics"]["pass"] and all(gate["pass"] for gate in gates.values()),
            "score_usage": release["usage"], "report_usage": scope.report(), "panel_usage": panel_usage,
            "inputs": inputs.digests, "outputs": outputs, "source": receipt.source_digests(),
        }
        receipt.write(out / "report.json", result)
    print(json.dumps({key: result[key] for key in ("replacement_gates", "swap_guard", "pass")}), flush=True)
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--scores", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    report(args.run, args.data, args.scores, args.out)


if __name__ == "__main__":
    main()
