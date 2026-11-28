"""Read cyclic scaffold reach on the frozen 768-owner gen-v3 comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.cache import CACHE, cached_values
from casmi.compile_cache import grant
from casmi.forward.refit import signed
from casmi.specworld.data import check_unsealed
from scripts.bench import refit_rank_data
from scripts.specworld.discrete_data import DEFAULT_KEKULE, DiscreteData
from scripts.specworld.evaluate_generator import packed_fit_scaffolds, signed_packed_drawings
from scripts.specworld.evaluate_latent_flow import PANEL_SIZE, _bind_roles, _gate_panel, _panel_digest
from scripts.specworld.train_discrete import ARMS, DRAWS, FORMAT, STEPS, TAPE_FORMAT

SCHEMA = {"parsed_scaffold": pl.String, "parsed_hill": pl.String}
DRAW_COLUMNS = ("owner", "arm", "draw", "raw_smiles", "raw_key", "projected_smiles", "projected_key")


def _read_locked(args, data):
    tape, development, gate = map(check_unsealed, (args.tape, args.development, args.gate))
    decode_path = check_unsealed(tape / "decode.json")
    report_path = check_unsealed(development / "development.json")
    decode = json.loads(decode_path.read_text())
    report = json.loads(report_path.read_text())
    panel, gate_hashes = _gate_panel(gate, data.graph_data)
    recipe = decode["recipe"]
    if (panel.height != PANEL_SIZE or decode["format"] != TAPE_FORMAT or decode["draws"] != DRAWS
            or decode["steps"] != STEPS or decode["graph_binding"] != data.graph_data.binding
            or decode["panel_digest"] != _panel_digest(panel) or recipe["snapshot"] != data.binding
            or recipe["kekule_labels"] != data.kekule_binding
            or any(decode["inputs"].get(key) != value for key, value in gate_hashes.items())
            or report["format"] != FORMAT + "-locked-report" or report["panel_digest"] != decode["panel_digest"]
            or report["draws"] != DRAWS or report["steps"] != STEPS
            or report["inputs"] != decode["inputs"] | {"decode_receipt": receipt.file_digest(decode_path)}):
        raise ValueError("the two gen-v3 receipts must bind the same locked dose and signed graph roles")

    roles_path = signed(check_unsealed(tape / "roles.parquet"), decode["outputs"]["roles"])
    draws_path = signed(check_unsealed(development / "draws.parquet"), report["outputs"]["draws"])
    roles = pl.read_parquet(roles_path).sort("owner")
    if not roles.select(panel.columns).cast(panel.schema).equals(panel):
        raise ValueError("gen-v3 roles differ from the registered locked panel")
    draws = pl.read_parquet(draws_path, columns=list(DRAW_COLUMNS))
    _validate_draws(draws, panel["owner"])
    inputs = {
        "decode_receipt": decode_path, "development_receipt": report_path, "roles": roles_path,
        "draws": draws_path, "gate": gate, "gate_held_ledger": check_unsealed(gate.with_name("held.parquet")),
        "kekule_receipt": check_unsealed(args.kekule / "manifest.json"),
        "discrete_input_roles": Path(__file__).with_name("discrete_data.py"),
        "signed_flow_roles": Path(__file__).with_name("flow_data.py"),
        "packed_scaffold_reader": Path(__file__).with_name("evaluate_generator.py"),
        "scaffold_function": Path(refit_rank_data.__file__),
    }
    return roles, draws, inputs, decode["panel_digest"]


def _validate_draws(draws, owners):
    groups = draws.group_by("owner", "arm").agg(
        count=pl.len(), unique_draws=pl.col("draw").n_unique(),
        first=pl.col("draw").min(), last=pl.col("draw").max(),
    )
    actual_owners = groups["owner"].unique().sort()
    if (any(draws.null_count().row(0)) or not draws.schema["draw"].is_integer()
            or groups.height != len(owners) * len(ARMS) or not actual_owners.equals(owners.sort())
            or set(groups["arm"]) != set(ARMS)
            or groups.filter(
                (pl.col("count") != DRAWS) | (pl.col("unique_draws") != DRAWS)
                | (pl.col("first") != 0) | (pl.col("last") != DRAWS - 1)
            ).height):
        raise ValueError("gen-v3 needs every locked owner, arm and draw ordinal exactly once")
    for lane in ("raw", "projected"):
        key, smiles = pl.col(f"{lane}_key"), pl.col(f"{lane}_smiles")
        if draws.filter((key.eq("") != smiles.eq("")) | (key.ne("") & (key.str.len_bytes() != 14))).height:
            raise ValueError(f"{lane}: draw identity and physical spelling disagree")


def _donor_rows(data, roles):
    indices = _bind_roles(roles, data.graph_data)
    scans = np.asarray(roles["donor_scans"].to_list(), dtype=np.int64)
    if not np.array_equal(scans, data.flow._donors(indices)):
        raise ValueError("gen-v3 donor scans differ from the signed copy-clean, adduct-matched nominations")
    donors = np.where(scans >= 0, data.flow.scan_member[np.maximum(scans, 0)], -1)
    keep = (donors >= 0) & data.kekule.member_supported[np.maximum(donors, 0)]
    if not np.array_equal(keep.sum(1), roles["donors"].to_numpy()):
        raise ValueError("gen-v3 donor counts differ from the admitted packed molecular graphs")
    return {
        int(owner): data.graph_data.rows[members[active]].tolist()
        for owner, members, active in zip(roles["owner"], donors, keep, strict=True)
    }


def _scaffold_counts(draws, truth, donors, cores, fit):
    """Report cyclic reach for everyone and donor-relative reach only for donor-covered owners."""
    result = {}
    covered = {owner: scaffolds for owner, scaffolds in donors.items() if scaffolds}
    for arm in ARMS:
        table = draws.filter(pl.col("arm") == arm)
        result[arm] = {}
        for lane in ("raw", "projected"):
            valid = table.select("owner", f"{lane}_key", f"{lane}_smiles").filter(pl.col(f"{lane}_key") != "")
            cyclic = [(owner, key, core) for owner, key, smiles in valid.iter_rows() if (core := cores[smiles])]
            covered_cyclic = [row for row in cyclic if row[0] in covered]
            novel_donor = [row for row in covered_cyclic if row[2] not in covered[row[0]]]
            result[arm][lane] = {
                "owners": len(truth), "valid_draws": valid.height,
                "draws_without_scaffold_classification": sum(cores[s] is None for s in valid[f"{lane}_smiles"]),
                "cyclic": _reach(cyclic, truth),
                "donor_covered": {
                    "owners": len(covered), "cyclic": _reach(covered_cyclic, truth),
                    "different_from_all_donor_scaffolds": _reach(novel_donor, truth),
                },
            }
            if fit is not None:
                result[arm][lane]["absent_from_copy_clean_fit_scaffolds"] = _reach(
                    [row for row in cyclic if row[2] not in fit], truth,
                )
    return result


def _reach(rows, truth):
    return {
        "draws": len(rows),
        "distinct_owner_keys": len({(owner, key) for owner, key, _ in rows}),
        "distinct_scaffolds": len({core for _, _, core in rows}),
        "owners": len({owner for owner, _, _ in rows}),
        "exact_hit_owners": len({owner for owner, key, _ in rows if key == truth[owner]}),
    }


def evaluate(args, scope):
    data = DiscreteData(check_unsealed(args.kekule))
    roles, draws, inputs, panel_digest = _read_locked(args, data)
    donors = _donor_rows(data, roles)
    rows = sorted({row for group in donors.values() for row in group})
    packed, packed_inputs, _ = signed_packed_drawings(data.graph_data.source)
    physical = dict(pl.scan_parquet(packed).select("row", "smiles")
                    .filter(pl.col("row").is_in(rows)).collect().iter_rows())
    if set(physical) != set(rows) or any(not s for s in physical.values()):
        raise ValueError("admitted donor graphs need exact signed packed spellings")

    spellings = sorted((set(draws["raw_smiles"]) | set(draws["projected_smiles"]) | set(physical.values())) - {""})
    cache = cached_values(CACHE / "murcko_stereo_free_v1", spellings, refit_rank_data.structure_chunk, SCHEMA, grant())
    core_frame = cache.select("smiles", "parsed_scaffold").sort("smiles").rechunk()
    cores = dict(core_frame.iter_rows())
    if any(cores[s] is None for s in physical.values()):
        raise ValueError("a signed donor graph has no Murcko classification")
    donor_cores = {owner: {cores[physical[row]] for row in group} for owner, group in donors.items()}
    truth = dict(roles.select("owner", "key").iter_rows())
    fit, fit_coverage = None, None
    if args.fit_scaffolds:
        fit, fit_coverage, extra = packed_fit_scaffolds(
            data.graph_data.source, data.fit, data.binding["flow_gradient_owners"],
            Path(__file__).with_name("flow_data.py"),
        )
        packed_inputs.update(extra)
    results = _scaffold_counts(draws, truth, donor_cores, cores, fit)
    record = receipt.receipt(inputs | packed_inputs, {
        "scope": "only the locked V4 768-owner comparison",
        "draws_per_owner_arm": DRAWS,
        "scaffold": "stereo-free canonical nonempty Murcko SMILES of each as-drawn candidate",
        "donor": "graph-support-filtered nominated signed scans, matched to exact packed drawings",
        "fit": "optional full copy-clean eligible generator gradient roster; only reported with full coverage",
        "panel_digest": panel_digest, "flow_binding": data.binding,
    }) | {
        "scaffold_frame_sha256": hashlib.sha256(core_frame.write_ipc(None).getbuffer()).hexdigest(),
        "donor_covered_owners": sum(bool(group) for group in donors.values()),
        "admitted_donor_graph_rows": len(rows), "fit_scaffold_coverage": fit_coverage,
        "results": results, "usage": scope.report(),
    }
    receipt.write(check_unsealed(args.out), record)
    print(json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tape", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--kekule", type=Path, default=DEFAULT_KEKULE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fit-scaffolds", action="store_true")
    args = parser.parse_args()
    check_unsealed(args.out)
    with usage.Scope() as scope:
        evaluate(args, scope)


if __name__ == "__main__":
    main()
