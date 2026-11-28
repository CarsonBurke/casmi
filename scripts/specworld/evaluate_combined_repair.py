"""Paired raw K1 copy and observed-switch gate for the signed combined repair fit."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass, fields, replace
from itertools import batched
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import rdBase

from casmi import receipt, usage
from casmi.aligned.specrefine.eval import paired_difference
from casmi.compile_cache import grant
from casmi.forward.refit import signed
from casmi.specworld.data import check_unsealed
from scripts.specworld import evaluate_seeded_bridge as prior

FORMAT = "casmi-specworld-combined-repair-locked-v1"
PARENT = Path("data/tmp/specworld_gen_v4_c3_seeded_20261128")
ONE_PASS = Path("data/tmp/specworld_gen_v4_fixed_point_20261128")
PARENT_SHA = "760a434f9522cf6509d1e0e8d31619ecbfda630c0364aeef981c90e19fda25f7"
ONE_PASS_SHA = "0971fa2d8881482b9868ff2e7ddb8105d4fb4fc1d9342d1935b801f9169e0b16"
COHORTS = {0: 768, 4: 377}
BASELINE_HITS = {"parent": {0: 312, 4: 73}, "one_pass": {0: 757, 4: 12}}
MODES = ("seed", "parent", "one_pass", "repair", "gated")
SEED = 2623
PARENT_ROLES = ("generator_checkpoint", "posterior_checkpoint", "posterior_receipt")
_PARENTS = {}
_FIELDS = ("seed_charge", "seed_bond", "target_charge", "target_bond", "observed_charge", "observed_bond")


@dataclass(frozen=True)
class Archive:
    panel: str
    rows: dict
    inputs: dict
    parent_scores: dict


def _manifest(path, sha256=None, digest=None):
    path = check_unsealed(path)
    actual = receipt.file_digest(path)
    if (sha256 is not None and actual["sha256"] != sha256) or (digest is not None and actual != digest):
        raise ValueError(f"changed archived gate receipt: {path}")
    return json.loads(path.read_text()), actual


def _archive(args):
    """Bind both controls and the original draw and corruption tapes."""
    parent, parent_digest = _manifest(args.parent / "locked-read/report.json", sha256=PARENT_SHA)
    one, one_digest = _manifest(args.one_pass / "locked-read/gate.json", sha256=ONE_PASS_SHA)
    dec, dec_digest = _manifest(args.parent / "locked-scores/decode.json", digest=parent["inputs"]["decode"])
    labels, labels_digest = _manifest(args.one_pass / "locked-labels/decode.json",
                                      digest=one["inputs"]["decode_receipt"])
    panel = parent["panel_digest"]
    if not all(info["panel_digest"] == panel for info in (one, dec, labels)):
        raise ValueError("controls do not bind the same locked panel")
    if (one["inputs"]["previous_locked_report"] != parent_digest
            or labels["outputs"]["locked_labels"] != one["inputs"]["locked_labels"]
            or labels["inputs"]["seed_recipe"] != parent["inputs"]["seed_corruption_recipe"]):
        raise ValueError("controls differ in parent or corruption ancestry")

    def path(base, name, digest):
        return signed(check_unsealed(base / name), digest)

    parent_roles = path(args.parent / "locked-scores", "roles.parquet", dec["outputs"]["roles"])
    parent_rows = path(args.parent / "locked-read", "owners.parquet", parent["outputs"]["owners"])
    one_rows = path(args.one_pass / "locked-read", "locked-owners.parquet", one["outputs"]["locked_owners"])
    label_rows = path(args.one_pass / "locked-labels", "locked-labels.parquet", labels["outputs"]["locked_labels"])
    score_paths = {dose: path(args.parent / "locked-scores", f"corrupt_{dose}.npy", dec["outputs"][f"corrupt_{dose}"])
                   for dose in COHORTS}
    control = pl.scan_parquet(label_rows).filter(
        (pl.col("dose") == 0) | ((pl.col("dose") == 4) & (pl.col("case") == "switched"))
    ).select("owner", "dose", "case", "truth_key", "atoms", "formula", *_FIELDS,
             "prediction_charge", "prediction_bond").collect()
    base = pl.scan_parquet(parent_rows).filter(pl.col("dose").is_in(list(COHORTS))).select(
        "owner", "dose", "key", "offset", "draws", "witness_upper", "seed_case", "observed_pairs",
        pl.col("raw_exact").alias("parent_exact"),
    ).collect()
    ref = pl.scan_parquet(parent_roles).filter(pl.col("dose").is_in(list(COHORTS))).select(
        "owner", "dose", "key", "offset", "witness_upper", "seed_case", "observed_pairs",
    ).collect()
    identifiers = ["owner", "dose"]
    if not base.select(ref.columns).sort(identifiers).equals(ref.sort(identifiers)):
        raise ValueError("archived parent owner rows do not address their score tape")
    fixed = pl.scan_parquet(one_rows).filter(pl.col("dose").is_in(list(COHORTS))).select(
        "owner", "dose", "seed_exact", pl.col("raw_exact").alias("one_pass_exact"),
    ).collect()
    joined = control.join(base, on=identifiers, validate="1:1").join(fixed, on=identifiers, validate="1:1")
    if joined.height != sum(COHORTS.values()) or control.height != joined.height:
        raise ValueError("archived controls omit a locked comparison owner")
    rows = {}
    for dose, count in COHORTS.items():
        lane = joined.filter(pl.col("dose") == dose).sort("owner")
        if (lane.height != count or not (lane["key"] == lane["truth_key"]).all()
                or not (lane["draws"] == 1).all() or not (lane["witness_upper"] == dose).all()
                or not (lane["seed_case"] == (2 if dose else 0)).all()
                or any(lane[f"{mode}_exact"].sum() != hits[dose] for mode, hits in BASELINE_HITS.items())):
            raise ValueError(f"archived dose {dose} has changed identity, geometry, or control results")
        for row in lane.iter_rows(named=True):
            _validate_switch(row)
            rows[row["owner"], dose] = row
    if any((owner, 0) not in rows for owner, dose in rows if dose == 4):
        raise ValueError("switched owners must belong to the complete identity cohort")
    inputs = {"parent_report": parent_digest, "parent_decode": dec_digest, "one_pass_report": one_digest,
              "one_pass_decode": labels_digest, "parent_roles": dec["outputs"]["roles"],
              "parent_owners": parent["outputs"]["owners"], "one_pass_owners": one["outputs"]["locked_owners"],
              "one_pass_labels": labels["outputs"]["locked_labels"],
              "parent_fit": {name: parent["inputs"][name] for name in PARENT_ROLES},
              "parent_scores": {str(dose): dec["outputs"][f"corrupt_{dose}"] for dose in COHORTS}}
    return Archive(panel, rows, inputs, score_paths)


def _array(row, name):
    n = len(row["atoms"])
    shape = (n, n) if name.endswith("bond") else (n,)
    return np.frombuffer(row[name], dtype=np.uint8).reshape(shape)


def _validate_switch(row):
    bond, target, pair = (_array(row, name) for name in ("seed_bond", "target_bond", "observed_bond"))
    charge, target_charge, atom = (_array(row, name) for name in ("seed_charge", "target_charge", "observed_charge"))
    n = len(charge)
    if (not np.array_equal(pair, ~np.eye(n, dtype=bool)) or not (atom == 1).all()
            or not np.array_equal(charge, target_charge) or not np.array_equal(bond, bond.T)
            or not np.array_equal(target, target.T) or row["observed_pairs"] != n * (n - 1) // 2):
        raise ValueError("gate requires symmetric and fully observed seed labels")
    added, removed = (np.count_nonzero(np.triu(mask, 1)) for mask in (
        (bond > 0) & (target == 0), (target > 0) & (bond == 0),
    ))
    if (added != row["dose"] // 2 or removed != added
            or np.count_nonzero(np.triu(bond != target, 1)) != row["dose"]
            or not np.array_equal(bond.sum(-1), target.sum(-1))):
        raise ValueError("gate requires exact identity or a valence-preserving four-label switch")


def _seed(item, indices, rows, dose):
    """Replay signed seed bytes, with unchanged per-slot H counts in both lanes."""
    from scripts.specworld.seeded_bridge_data import CorruptedSeed

    elements = item.elements[indices]
    b, a = elements.shape
    seed = CorruptedSeed(
        elements, np.zeros((b, a, a), np.uint8), np.zeros((b, a), np.uint8),
        item.hydrogens[indices], np.zeros((b, a, a), bool), np.zeros((b, a), bool),
        np.full(b, dose, np.int64), np.full(b, 2 if dose else 0, np.int64),
    )
    for j, (i, row) in enumerate(zip(indices, rows, strict=True)):
        n = len(row["atoms"])
        if (not np.array_equal(_array(row, "target_charge"), item.charges[i, :n])
                or not np.array_equal(_array(row, "target_bond"), item.bonds[i, :n, :n])):
            raise ValueError("archived synthetic control target differs from signed packed labels")
        seed.bonds[j, :n, :n] = _array(row, "seed_bond")
        seed.charges[j, :n] = _array(row, "seed_charge")
        seed.observed_pairs[j, :n, :n] = _array(row, "observed_bond")
        seed.observed_atoms[j, :n] = _array(row, "observed_charge")
    return seed


def _subset_state(spec, indices):
    return replace(spec, **{field.name: values[indices] for field in fields(spec)
                            if (values := getattr(spec, field.name)) is not None})


def _gpu_labels(prediction):
    import torch

    charge = torch.stack((prediction.charges[:, 0], prediction.repair_charges[:, 0]), dim=1)
    bonds = torch.stack((prediction.bonds[:, 0], prediction.repair_bonds[:, 0]), dim=1)
    torch._assert_async(charge.isfinite().all() & bonds.isfinite().all(), "nonfinite combined repair readout")
    batch, _, n, _ = charge.shape
    if prediction.keep.shape != (batch,):
        raise ValueError("combined change decision must return one flag per graph")
    chosen = charge.argmax(-1)
    tied_with_neutral = charge.gather(-1, chosen[..., None]).squeeze(-1) == charge[..., 2]
    node = chosen.masked_fill(tied_with_neutral, 2).flatten(1).to(torch.uint8)
    edge = bonds.argmax(-1).flatten(1).to(torch.uint8)
    packed = torch.cat((node, edge, prediction.keep[:, None].to(torch.uint8)), dim=1).cpu().numpy()
    return (packed[:, :2 * n].reshape(batch, 2, n),
            packed[:, 2 * n:-1].reshape(batch, 2, n, n), packed[:, -1])


def decode(args, scope):
    import torch

    from casmi.specworld.training import training_device
    from scripts.specworld.evaluate_discrete_scaffolds import _read_locked
    from scripts.specworld.evaluate_latent_flow import _bind_roles
    from scripts.specworld.seeded_bridge_data import adduct_masses
    from scripts.specworld.train_combined_repair import open_evaluation
    from scripts.specworld.train_discrete import _compile_blocks, _timed_collation
    from scripts.specworld.train_seeded_bridge import _upload

    started = time.perf_counter()
    data, model, posterior, calibration, binding = open_evaluation(args)
    device = training_device()
    dtype = torch.bfloat16
    archive = _archive(args)
    if {name: binding["parent"][name] for name in PARENT_ROLES} != archive.inputs["parent_fit"]:
        raise ValueError("combined repair did not start from the archived comparison parent and posterior")
    roles, _, paths, panel = _read_locked(args, data)
    if archive.panel != panel or roles.height != COHORTS[0]:
        raise ValueError("live roster differs from the archived locked panel")
    expected = {int(row["owner"]): row for row in roles.iter_rows(named=True)}
    for (owner, _), row in archive.rows.items():
        role = expected[owner]
        if any(row[k] != role[k] for k in ("atoms", "formula")) or row["truth_key"] != role["key"]:
            raise ValueError("archived seed changed locked formula or owner identity")
    adduct = adduct_masses(data.vocab)
    _compile_blocks(model.field)
    output, warm = [], set()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    stream = data.batches(args.batch_size, split="locked", owner_indices=_bind_roles(roles, data.graph_data))
    with closing(stream), torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        for batch, (item, collate_ms) in enumerate(_timed_collation(stream)):
            owner = data.owners[item.indices].tolist()
            prior._bound_batch(item, owner, expected)
            now = time.perf_counter()
            device_inputs = _upload({"elements": item.elements, "formulas": item.formulas}, device)
            formulas, elements = device_inputs["formulas"], device_inputs["elements"].long()
            spec, bits = posterior(item.spec_batch(device), formulas, with_analog=True)
            torch.cuda.synchronize()
            shared_ms = (collate_ms + 1000 * (time.perf_counter() - now)) / len(owner)
            for dose in COHORTS:
                ids = np.flatnonzero([(value, dose) in archive.rows for value in owner])
                if not len(ids):
                    continue
                control = [archive.rows[owner[i], dose] for i in ids]
                start = time.perf_counter()
                seed = _seed(item, ids, control, dose)
                index = torch.as_tensor(ids, device=device)
                spectra = replace(item, spectra=tuple(a[ids] for a in item.spectra))
                tensors, residual = prior._conditioning(seed, spectra, adduct, device, {})
                atoms = elements[index]
                begin.record()
                condition = model.condition(atoms, formulas[index],
                                            spec=_subset_state(spec, index), posterior=bits[index], **tensors)
                geometry = tuple(atoms.shape)
                warm_call = geometry in warm
                warm.add(geometry)
                predicted = model.sample(condition, draws=1, steps=3,
                                         generator=torch.Generator(device=device).manual_seed(SEED + batch),
                                         thresholds=calibration["threshold"], return_details=True)
                end.record()
                charges, bonds, kept = _gpu_labels(predicted)
                neural_ms = 1000 * (time.perf_counter() - start) / len(ids) + shared_ms
                field_ms = begin.elapsed_time(end) / len(ids)
                for j, row in enumerate(control):
                    n = len(row["atoms"])
                    record = {"owner": row["owner"], "dose": dose, "kept": bool(kept[j]),
                              "residual_valid": bool(residual[j]), "warm": warm_call, "neural_ms": neural_ms,
                              "field_device_ms": field_ms}
                    for k, name in enumerate(("gated", "repair")):
                        record[f"{name}_charge"] = np.ascontiguousarray(charges[j, k, :n]).tobytes()
                        record[f"{name}_bond"] = np.ascontiguousarray(bonds[j, k, :n, :n]).tobytes()
                    output.append(record)
    if len(output) != len(archive.rows) or {(r["owner"], r["dose"]) for r in output} != set(archive.rows):
        raise ValueError("combined decode missed or repeated a locked comparison")
    tape = args.out / "locked-labels.parquet"
    pl.DataFrame(output).sort("dose", "owner").write_parquet(tape)
    result = {"format": FORMAT + "-decode", "panel_digest": panel, "draws": 1, "steps": 3,
              "batch_size": args.batch_size, "calibration": calibration, "cohorts": COHORTS,
              "fit": binding, "archive": archive.inputs,
              "inputs": {name: receipt.file_digest(path) for name, path in paths.items()},
              "outputs": {"labels": receipt.file_digest(tape)}, "wall_s": time.perf_counter() - started,
              "torch_reserved_bytes": torch.cuda.max_memory_reserved(), "scope": scope.report(),
              "gate_source": receipt.file_digest(Path(__file__)), "source": receipt.source_digests()}
    receipt.write(args.out / "decode.json", result)
    print(json.dumps({name: result[name] for name in ("cohorts", "wall_s", "torch_reserved_bytes")}), flush=True)


def _worker_init(paths):
    _PARENTS.update({dose: np.load(path, mmap_mode="r", allow_pickle=False) for dose, path in paths.items()})


def _parent_labels(row):
    n, at = len(row["atoms"]), row["offset"]
    tape = _PARENTS[row["dose"]]
    charge = tape[at:at + 5 * n].reshape(n, 5)
    bonds = tape[at + 5 * n:at + 5 * n + 4 * n * n].reshape(n, n, 4)
    chosen = charge.argmax(-1)
    chosen[charge[np.arange(n), chosen] == charge[:, 2]] = 2
    return chosen.astype(np.uint8), bonds.argmax(-1).astype(np.uint8)


def _read_row(row):
    from scripts.specworld.train_fixed_point_bridge import (
        _CATEGORY_BOND,
        _CATEGORY_CHARGE,
        _edit_counts,
        _raw,
    )

    seed, one, target = [(_array(row, f"{prefix}_charge"), _array(row, f"{prefix}_bond"))
                         for prefix in ("seed", "prediction", "target")]
    observed = tuple(_array(row, f"observed_{name}").astype(bool) for name in ("charge", "bond"))
    repair = tuple(_array(row, f"repair_{name}") for name in ("charge", "bond"))
    gated = tuple(_array(row, f"gated_{name}") for name in ("charge", "bond"))
    chosen = seed if row["kept"] else repair
    if any(not np.array_equal(a, b) for a, b in zip(gated, chosen, strict=True)):
        raise ValueError("gated output must be the complete seed or the same-trajectory repair")
    i, j = np.triu_indices(len(row["atoms"]), 1)
    readings = {}
    dedupe = {}
    for mode, (q, b) in zip(MODES, (seed, _parent_labels(row), one, repair, gated), strict=True):
        identity = q.tobytes(), b.tobytes()
        graph = dedupe.get(identity)
        if graph is None:
            graph = _raw(row["atoms"], row["formula"], _CATEGORY_CHARGE[q], _CATEGORY_BOND[b])
            dedupe[identity] = graph
        charge = _edit_counts(q, target[0], seed[0], observed[0], missing_positive=False)
        bond = _edit_counts(b[i, j], target[1][i, j], seed[1][i, j], observed[1][i, j], missing_positive=True)
        key = graph.raw[2]
        readings[mode] = {
            "owner": row["owner"], "dose": row["dose"], "mode": mode, "raw_key": key,
            "raw_exact": key == row["truth_key"], "raw_status": graph.raw_status, "raw_ms": graph.raw_ms,
            "neural_ms": row["neural_ms"] if mode in ("repair", "gated") else None,
            "field_device_ms": row["field_device_ms"] if mode in ("repair", "gated") else None,
            "warm": row["warm"] if mode in ("repair", "gated") else None,
            "kept": row["kept"] if mode == "gated" else None,
            "residual_valid": row["residual_valid"], "label_exact": np.array_equal(q, target[0]) and
            np.array_equal(b[i, j], target[1][i, j]),
            "full_observed_repair": (bond["observed_wrong"] == bond["observed_repaired"]
                                     and charge["observed_wrong"] == charge["observed_repaired"]),
            **{f"{kind}_{name}": value for kind, values in (("charge", charge), ("bond", bond))
               for name, value in values.items()},
        }
    for mode in ("seed", "parent", "one_pass"):
        if readings[mode]["raw_exact"] != row[f"{mode}_exact"]:
            raise ValueError(f"archived {mode} read does not reproduce from its raw labels")
    return list(readings.values())


def _read_batch(batch):
    with rdBase.BlockLogs():
        rows = [read for row in batch for read in _read_row(row)]
    return rows, usage.process()


def _pair(control, treatment, rng):
    a, b = (arm["raw_exact"].to_numpy() for arm in (control, treatment))
    if not control["owner"].equals(treatment["owner"]):
        raise ValueError("comparison must pair identical locked owners")
    return paired_difference(a, b, rng) | {
        "gains": int(np.count_nonzero(b & ~a)), "losses": int(np.count_nonzero(a & ~b)),
        "mean_count_per_owner": {
            name: paired_difference(control[name].to_numpy(), treatment[name].to_numpy(), rng)
            for name in ("bond_observed_repaired", "bond_observed_collateral_changes",
                         "charge_observed_collateral_changes")
        },
    }


def _summary(rows):
    rng = np.random.default_rng(SEED)
    result = {}
    for dose, count in COHORTS.items():
        cohort = rows.filter(pl.col("dose") == dose)
        lanes = {mode: cohort.filter(pl.col("mode") == mode).sort("owner") for mode in MODES}
        if any(len(lane) != count for lane in lanes.values()):
            raise ValueError("raw read lost a registered cohort")
        metrics = {}
        for mode, lane in lanes.items():
            exact = lane["raw_exact"].sum()
            warm = lane.filter(pl.col("warm").fill_null(False))
            full_ms = lane["neural_ms"] + lane["raw_ms"]
            metrics[mode] = {
                "raw_exact": exact, "raw_exact_wilson95": prior._wilson(exact, count),
                "raw_status": dict(Counter(lane["raw_status"])), "label_exact": lane["label_exact"].sum(),
                "full_observed_repair": lane["full_observed_repair"].sum() if dose else None,
                "kept": lane["kept"].sum() if mode == "gated" else None,
                "raw_chemistry_mean_ms": lane["raw_ms"].mean(), "neural_mean_ms": lane["neural_ms"].mean(),
                "warm_field_device_mean_ms": warm["field_device_ms"].mean(),
                "neural_plus_chemistry_mean_ms": full_ms.mean(),
                "warm_neural_plus_chemistry_mean_ms": (warm["neural_ms"] + warm["raw_ms"]).mean(),
                **lane.select(pl.col("^(bond|charge)_.*$").sum()).row(0, named=True),
            }
        pairs = ((control, treatment) for treatment in ("repair", "gated")
                 for control in MODES[:MODES.index(treatment)])
        result[dose] = {"owners": count, "metrics": metrics, "paired": {
            f"{treatment}_vs_{control}": _pair(lanes[control], lanes[treatment], rng)
            for control, treatment in pairs
        }}
    return result


def read(args, scope):
    started = time.perf_counter()
    archive = _archive(args)
    manifest_path = check_unsealed(args.labels / "decode.json")
    manifest = json.loads(manifest_path.read_text())
    if (manifest["format"] != FORMAT + "-decode" or manifest["panel_digest"] != archive.panel
            or manifest["archive"] != archive.inputs or manifest["draws"] != 1 or manifest["steps"] != 3
            or manifest["cohorts"] != {str(dose): count for dose, count in COHORTS.items()}
            or manifest["gate_source"] != receipt.file_digest(Path(__file__))):
        raise ValueError("combined decode receipt does not bind the registered locked panel and evaluation")
    for name, source in (("generator_checkpoint", args.checkpoint),
                         ("generator_train_receipt", args.checkpoint.with_name("train.json")),
                         ("calibration", args.checkpoint.with_name("calibration.json"))):
        signed(check_unsealed(source), manifest["fit"][name])
    if manifest["calibration"] != json.loads(args.checkpoint.with_name("calibration.json").read_text()):
        raise ValueError("combined decode threshold differs from the calibrated fit")
    path = signed(check_unsealed(args.labels / "locked-labels.parquet"), manifest["outputs"]["labels"])
    tape = pl.read_parquet(path)
    if tape.height != len(archive.rows) or set(tape.select("owner", "dose").iter_rows()) != set(archive.rows):
        raise ValueError("combined label tape omitted or repeated a registered owner")
    work = (archive.rows[row["owner"], row["dose"]] | row for row in tape.iter_rows(named=True))
    readouts, workers = [], usage.Workers()
    with ProcessPoolExecutor(max_workers=min(args.workers, grant()), mp_context=mp.get_context("forkserver"),
                             initializer=_worker_init, initargs=(archive.parent_scores,)) as pool:
        for chunk, measured in pool.map(_read_batch, batched(work, 16)):
            readouts.extend(chunk)
            workers.add(measured)
    rows = pl.DataFrame(readouts).sort("dose", "mode", "owner")
    output = args.out / "owners.parquet"
    rows.write_parquet(output)
    summary = _summary(rows)
    identity = summary[0]["metrics"]["gated"]["raw_exact"]
    repair = summary[4]["metrics"]["gated"]["raw_exact"]
    gate = {"identity_pass": identity / COHORTS[0] >= .95,
            "switch_exceeds_both_controls": repair > max(control[4] for control in BASELINE_HITS.values())}
    result = {"format": FORMAT, "panel_digest": archive.panel, "fit": manifest["fit"],
              "calibration": manifest["calibration"], "inputs": archive.inputs | {
                  "decode": receipt.file_digest(manifest_path), "labels": manifest["outputs"]["labels"],
              }, "outputs": {"owners": receipt.file_digest(output)},
              "summary": {str(dose): values for dose, values in summary.items()} | {"gate": gate},
              "timing": "repair and gated share the same three-call trajectory including gate compute",
              "wall_s": time.perf_counter() - started, "workers": workers.report(), "scope": scope.report(),
              "source": receipt.source_digests()}
    receipt.write(args.out / "report.json", result)
    print(json.dumps({str(dose): {mode: summary[dose]["metrics"][mode]["raw_exact"] for mode in MODES}
                      for dose in COHORTS} | {"gate": gate}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    gpu, cpu = (modes.add_parser(mode) for mode in ("decode", "read"))
    for sub in (gpu, cpu):
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--parent", type=Path, default=PARENT)
        sub.add_argument("--one-pass", type=Path, default=ONE_PASS)
    for name in ("data-plan", "checkpoint", "posterior", "corruption-profile"):
        gpu.add_argument(f"--{name}", type=Path, required=True)
    gpu.add_argument("--parent-checkpoint", type=Path, default=PARENT / "fit-30400/bridge.pt")
    gpu.add_argument("--parent-plan", type=Path, default=PARENT / "plan.json")
    for name, default in (("gate", prior.GATE), ("tape", prior.LOCKED / "locked-sample"),
                          ("development", prior.LOCKED / "locked-read"), ("kekule", prior.KEKULE)):
        gpu.add_argument(f"--{name}", type=Path, default=default)
    gpu.add_argument("--batch-size", type=int, default=8)
    cpu.add_argument("--labels", type=Path, required=True)
    cpu.add_argument("--checkpoint", type=Path, required=True)
    cpu.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if not os.getenv("MLQ_JOB_ID") or (args.mode == "decode" and args.batch_size < 1) \
            or (args.mode == "read" and args.workers < 1):
        parser.error("run the registered locked decode or chemistry read through its admitted job")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, check_unsealed(value))
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope(whole=True) as scope:
        (decode if args.mode == "decode" else read)(args, scope)


if __name__ == "__main__":
    main()
