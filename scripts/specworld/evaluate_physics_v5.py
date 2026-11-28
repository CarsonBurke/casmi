"""Score and evaluate the signed, packed HybridFragPhysics v5 endpoint."""

from __future__ import annotations

import argparse
import json
import os
from inspect import getfile
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from scripts.forward_v3 import score as native
from scripts.frag_physics.roster import Inputs, read
from scripts.fwd_gap.fit_eval import GUARD, registered_inputs
from scripts.path_ion_fit.report import PHYSICAL, exact_identity
from scripts.specworld.physics_data import PANELS, REBIND, open_panel
from scripts.specworld.train_physics import eval_report, swap_report

REPORT_FORMAT = "casmi-specworld-physics-v5-held"
TARGETS = {"w1": .310, "np500-table": .597, "np500-k128": .597, "h1-k128": .216}
PERM_TARGET = .090


def held_inputs(data, inputs):
    os.environ.setdefault(receipt.IDENTITY_REBIND, str((data / REBIND.relative_to("data")).resolve()))
    return registered_inputs(data, inputs)


def matching_law(config):
    law = config["matching_law"]
    if law not in ("monoisotopic", "isotope"):
        raise ValueError("signed v5 checkpoint has an unsupported matching law")
    return law


def score(run, data, out, workers):
    from casmi.specworld.packed_physics import PackedHybridFragPhysics
    from scripts.specworld.train_physics_v5 import checked_v5_endpoint

    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("SpecWorld CUDA work requires mlq and gpuscope")
    audit = data / GUARD
    _, stages, peaks, _ = held_inputs(data, Inputs())
    saved, finish = checked_v5_endpoint(run, audit)

    # Accept only the endpoint's sealed matching law. Loading it once also
    # avoids repeating the signed corpus and checkpoint checks.
    def endpoint_reader(run_path, audit_path):
        if (run_path, audit_path) != (run, audit):
            raise ValueError("packed scorer requested a different signed endpoint")
        return saved, finish

    native.score(
        run, audit, stages, peaks, out, min(workers, grant()),
        matching=matching_law(saved["config"]),
        endpoint_reader=endpoint_reader,
        model_factory=PackedHybridFragPhysics,
    )


def verified_drawings(panel, values):
    """Attach finite predictions to exactly the registered physical drawing rows."""
    if (set(values["panel"].unique()) != {panel.name}
            or values[native.LL].null_count() or not values[native.LL].is_finite().all()
            or values["scan_count"].null_count()):
        raise ValueError(f"{panel.name}: incomplete or relabelled packed scores")
    rows = panel.rows
    values = values.select(
        *[pl.col(key).cast(rows.schema[key], strict=True) for key in PHYSICAL],
        pl.col(native.LL).cast(pl.Float64).alias("physics"),
        pl.col("scan_count").alias("native_scans"),
    )
    exact_identity(rows, values, PHYSICAL, f"{panel.name} v5 packed")
    joined = rows.join(values, on=PHYSICAL, validate="1:1", maintain_order="left")
    if not joined["native_scans"].equals(joined["scan_count"], check_dtypes=False):
        raise ValueError(f"{panel.name}: packed scoring changed scan multiplicities")
    return joined.drop("native_scans").with_columns(pl.col("physics").alias("exact_only"))


def gate_summary(summaries, swap):
    gates = {}
    for panel, threshold in TARGETS.items():
        mrr = summaries[panel]["all"]["mrr_at_25"]["physics"]
        gates[panel] = {"mrr_at_25": mrr, "threshold": threshold, "pass": mrr is not None and mrr >= threshold}
    return gates, all(gate["pass"] for gate in gates.values()) and swap["physics"]["pass"]


def report(run, data, scores, out):
    from casmi.specworld.packed_physics import PackedHybridFragPhysics
    from scripts.specworld.train_physics_v5 import checked_v5_endpoint

    inputs = Inputs()
    with usage.Scope() as scope:
        _, _, _, registered = held_inputs(data, inputs)
        saved, finish = checked_v5_endpoint(run, data / GUARD)
        config = saved["config"]
        law = matching_law(config)
        edge_field = "isotope_edges" if law == "isotope" else "monoisotopic_edges"
        release = read(inputs.bind(scores / "scores.json"))
        binding = release["binding"]
        expected = {
            "checkpoint": finish["checkpoint"],
            "fit_result": receipt.file_digest(run / "result.json"),
            "matching_law": law,
            "guard": finish["guard"],
            "endpoint_admission": config["endpoint_admission"],
        }
        if (release["format"] != native.FORMAT or set(release["panels"]) != set(PANELS)
                or any(binding.get(k) != value for k, value in expected.items())
                or binding["code"].get("packed_model") != receipt.file_digest(Path(getfile(PackedHybridFragPhysics)))):
            raise ValueError("native score release differs from the completed signed v5 fit")

        out.mkdir(parents=True, exist_ok=False)
        summaries, swaps, panel_usage, outputs = {}, {}, {}, {}
        for name in PANELS:
            marker = read(inputs.bind(scores / f"{name}.json", release["panels"][name]))
            reference = registered[name]
            match = marker["matching"]
            expected_marker = binding | {
                "panel": name, "stage": reference["binding"]["stage"], "peaks": reference["binding"]["peaks"],
            }
            if (marker["format"] != native.FORMAT or marker["binding"] != expected_marker
                    or any(marker[k] != reference[k] for k in ("rows", "instances", "steps"))
                    or match["archived_packing_edges"] != reference["matching"]["archived_packing_edges"]
                    or match.get(edge_field, 0) <= 0 or match["edge_overflow"] or match["hit_overflow"]):
                raise ValueError(f"{name}: packed replay changed scope or exceeded matching capacity")
            panel = open_panel(name, inputs, data, max_cuts=3)
            values = pl.read_parquet(inputs.bind(scores / f"{name}.parquet", marker["output"]))
            rows = verified_drawings(panel, values)
            if len(rows) != marker["rows"] or len(panel.cell) != marker["instances"]:
                raise ValueError(f"{name}: sealed native counts differ from the Forward-v4.0 ledger")
            summaries[name], query = eval_report(panel, rows)
            if name in ("np500-table", "np500-table_perm"):
                swaps[name] = rows.select("qid", "ik14", "physics", "forward_v4", "exact_only")
            for suffix, table in (("", rows), ("-rr", query)):
                path = out / f"{name}{suffix}.parquet"
                table.write_parquet(path)
                outputs[path.name] = receipt.file_digest(path)
            panel_usage[name] = {k: marker[k] for k in ("rows", "instances", "steps", "matching", "wall_s", "peak_gib")}
            del panel, rows, query, values

        swap = swap_report(swaps, summaries, perm_threshold=PERM_TARGET)
        gates, passed = gate_summary(summaries, swap)
        result = {
            "format": REPORT_FORMAT, "checkpoint": finish["checkpoint"], "matching_law": law,
            "peak_scope": "signed native retained peaks and square-root intensity weights",
            "panels": summaries, "swap_guard": swap, "chemistry_gates": gates, "pass": passed,
            "score_usage": release["usage"], "panel_usage": panel_usage, "report_usage": scope.report(),
            "inputs": inputs.digests, "outputs": outputs, "source": receipt.source_digests(),
        }
        receipt.write(out / "report.json", result)
    print(json.dumps({"chemistry_gates": gates, "swap_guard": swap, "pass": passed}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for verb in ("score", "report"):
        command = commands.add_parser(verb)
        command.add_argument("--data", type=Path, default=Path("data"))
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        if verb == "score":
            command.add_argument("--workers", type=int, default=2)
        else:
            command.add_argument("--scores", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score":
        if args.workers < 1:
            parser.error("--workers must be positive")
        score(args.run, args.data, args.out, args.workers)
    else:
        report(args.run, args.data, args.scores, args.out)


if __name__ == "__main__":
    main()
