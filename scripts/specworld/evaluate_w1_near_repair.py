"""Replay the historical W1 near-repair oracle after independent checkpoint selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from itertools import batched
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import formula_vector, parse_formula
from casmi.forward.refit import signed
from casmi.specworld.data import check_unsealed
from scripts.specworld.w1_near_repair_gate import FORMAT, NEAR_OWNERS, open_w1_near_repair_gate

ROOT = Path("data/tmp/specworld_gen_v4_c3_seeded_20261128")
PARENT_DIGEST = {"bytes": 7769291, "sha256": "3cc89f54a9d630aac34a3eecabb452ca16684f062ccec9c63142419dff828716"}
PARENT_RECEIPT = {
    "bytes": 94240, "sha256": "9f90c6d203380a675172c5cbd780b7d4b3996c9e900f34ed49833d4ebe118a27",
}
DRAWS, STEPS, BATCH, SEED = 16, 3, 8, 29387
ARMS = ("parent", "combined")


def _scan_positions(meta, roles):
    """Validate writer pack physical ordinals by owner, independent of raw spec_id."""
    identity = ["scan_row", "query_owner"]
    wanted = (roles.select(pl.col("query_owner").cast(pl.Int64), scan_row="scan_rows")
              .explode("scan_row", empty_as_null=False).select(identity).unique())
    rows = (pl.scan_parquet(meta, row_index_name="row").select(scan_row=pl.col("row").cast(pl.Int64),
                                                               query_owner=pl.col("mol_id").cast(pl.Int64))
            .join(wanted.lazy(), on=identity, how="semi").collect())
    return set(rows.select(identity).iter_rows())


def _native_seed(columns, row):
    from casmi.e2s.graphs import MolTensors
    from casmi.structure.graph import CHARGE, HS, clipped
    from scripts.specworld.discrete_data import kekule_orders
    from scripts.specworld.train_generator import HYDROGEN, MAX_ATOMS

    atom = columns["atom"][slice(*columns["atom_off"][row:row + 2])]
    edges = columns["bond"][slice(*columns["bond_off"][row:row + 2])]
    orders = columns["bond_feat"][slice(*columns["bond_off"][row:row + 2]), 0]
    if (not 0 < len(atom) <= MAX_ATOMS or (atom[:, 0] == HYDROGEN).any()
            or (atom[:, HS] > 4).any() or (abs(atom[:, CHARGE]) > 2).any()):
        return None
    integral = kekule_orders(clipped(atom), edges, orders) if (orders == 4).any() else orders
    if integral is None or not np.isin(integral, (1, 2, 3)).all():
        return None
    bonds = np.zeros((len(atom), len(atom)), np.uint8)
    a, b = edges.T
    bonds[a, b] = bonds[b, a] = integral
    return MolTensors(atom[:, 0], atom[:, CHARGE], atom[:, HS], bonds)


def _geometry(gate, data):
    from casmi.structure.graph import graph_cache
    from scripts.specworld.train_generator import ATOM_WIDTH_MULTIPLE, HYDROGEN, MAX_ATOMS

    store = graph_cache()
    cached = store.found(gate.roles["seed_smiles"])
    found = dict(cached.iter_rows())
    if len(found) != gate.roles["seed_smiles"].n_unique():
        raise ValueError("certified W1 seed drawings are absent from the shared graph store")
    if any(found[s] != r for s, r in gate.roles.select("seed_smiles", "seed_graph").iter_rows()):
        raise ValueError("certified W1 seed drawing ordinals changed")
    columns = store.columns()
    raw_meta = check_unsealed(data.raw.path / "meta.parquet")
    positions = _scan_positions(raw_meta, gate.roles)
    widths = defaultdict(list)
    absent = []
    for role in gate.roles.iter_rows(named=True):
        seed = _native_seed(columns, role["seed_graph"])
        try:
            counts = formula_vector(parse_formula(role["truth_formula"]))
            heavy = int(counts.sum() - counts[HYDROGEN])
        except (KeyError, ValueError):
            heavy = 0
        scans = tuple(role["scan_rows"][:data.flow.max_scans])
        missing_scans = any((s, role["query_owner"]) not in positions for s in scans)
        if seed is None or not 0 < heavy <= MAX_ATOMS or missing_scans:
            reason = "seed_labels" if seed is None else "formula_support" if not 0 < heavy <= MAX_ATOMS else "query_scan"
            absent.append({"qid": role["qid"], "unavailable": reason, "offset": None, "atoms": None,
                           "formula": None, "neural_ms": None,
                           "warm": False, "kept_seed": None, "residual_valid": None})
            continue
        inventory = np.bincount(seed.element, minlength=len(counts))
        inventory[HYDROGEN] += seed.hs.sum()
        if np.array_equal(inventory, counts) != role["same_seed_formula"]:
            raise ValueError("as-drawn seed formula disagrees with the certified distance witness")
        width = ATOM_WIDTH_MULTIPLE * ((heavy + ATOM_WIDTH_MULTIPLE - 1) // ATOM_WIDTH_MULTIPLE)
        widths[width].append((role, counts, scans, seed, heavy))
    return widths, absent, {"scan_metadata": receipt.file_digest(raw_meta), "graph_generation": store.generation()}


def _seed_batch(elements, donors):
    from scripts.specworld.seeded_bridge_data import ENGINE, CorruptedSeed, align_seed_slots

    ids, *fields = zip(*(align_seed_slots(slots, seed) for slots, seed in zip(elements, donors, strict=True)),
                       strict=True)
    n = len(elements)
    seed = CorruptedSeed(*(np.stack(values) for values in fields), np.zeros(n, np.int64), np.full(n, ENGINE))
    return seed, dict(enumerate(zip(donors, ids, strict=True)))


def _load(args, arm):
    if arm == "parent":
        from scripts.specworld.train_seeded_bridge import open_evaluation

        signed(args.parent_checkpoint, PARENT_DIGEST)
        signed(args.parent_checkpoint.with_name("train.json"), PARENT_RECEIPT)
        parent_args = SimpleNamespace(checkpoint=args.parent_checkpoint, data_plan=args.parent_plan,
                                      posterior=args.posterior, kekule=args.kekule)
        data, model, posterior, bindings = open_evaluation(parent_args)
        return data, model, posterior, None, bindings
    from scripts.specworld.train_combined_repair import open_evaluation

    return open_evaluation(args)


def _final_fit(checkpoint):
    """Require completion of the combined fit before opening either W1 arm."""
    path = check_unsealed(checkpoint.with_name("train.json"))
    fit = json.loads(path.read_text())
    outputs = fit.get("outputs", {})
    if (fit.get("format") != "casmi-specworld-combined-repair-v1" or fit.get("plateau_reached") is not True
            or not outputs.get("generator_checkpoint") or not outputs.get("calibration")):
        raise ValueError("historical W1 gate requires the completed combined plateau and calibration")
    signed(checkpoint, outputs["generator_checkpoint"])
    signed(check_unsealed(checkpoint.with_name("calibration.json")), outputs["calibration"])
    return {name: outputs[name] for name in ("generator_checkpoint", "calibration")} | {
        "generator_train_receipt": receipt.file_digest(path),
    }


def _decode(args, scope):
    import torch

    from casmi.specworld import discrete_projection
    from casmi.specworld.contracts import SpecAnalogBatch
    from scripts.specworld.discrete_data import _formula_slots
    from scripts.specworld.evaluate_seeded_bridge import _conditioning
    from scripts.specworld.seeded_bridge_data import adduct_masses
    from scripts.specworld.train_discrete import _compile_blocks, _tape_len
    from scripts.specworld.train_stage1 import spectrum_arrays, to_cuda

    started = perf_counter()
    comparison = _final_fit(args.checkpoint)
    data, model, posterior, calibration, bindings = _load(args, args.mode)
    gate = open_w1_near_repair_gate()
    widths, notes, common = _geometry(gate, data)
    upstream = bindings if args.mode == "parent" else bindings["parent"]
    if upstream["generator_checkpoint"] != PARENT_DIGEST:
        raise ValueError("W1 repair comparison must use the frozen seeded parent")
    common |= {"gate": gate.inputs, "max_scans": data.flow.max_scans, "max_peaks": data.flow.max_peaks,
               "posterior_checkpoint": upstream["posterior_checkpoint"],
               "posterior_receipt": upstream["posterior_receipt"],
               "comparison_checkpoint": comparison,
               "decode_source": receipt.file_digest(Path(__file__)),
               "projection_source": receipt.file_digest(Path(discrete_projection.__file__))}
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    common["dtype"] = str(dtype)
    allowance = adduct_masses(data.vocab)
    device = next(model.parameters()).device
    _compile_blocks(model.field if args.mode == "combined" else model)
    tape_path = args.out / "scores.npy"
    extent = sum(DRAWS * _tape_len(row[-1]) for bucket in widths.values() for row in bucket)
    tape = np.lib.format.open_memmap(tape_path, mode="w+", dtype=np.float32, shape=(extent,))
    warm, geometry, hashed = set(), [], hashlib.sha256()
    offset, batch_id = 0, 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        for width, bucket in sorted(widths.items()):
            for batch in batched(bucket, BATCH):
                begin = perf_counter()
                roles, counts, scans, donors, heavy = zip(*batch, strict=True)
                formulas = np.stack(counts)
                elements = _formula_slots(formulas, width)
                seed, native = _seed_batch(elements, donors)
                spectra = spectrum_arrays(data.raw, scans, data.vocab, max_scans=data.flow.max_scans,
                                          max_peaks=data.flow.max_peaks)
                donor_arrays = (array for donor in donors for array in (donor.element, donor.charge, donor.hs, donor.bonds))
                for array in (*spectra, formulas, elements, *vars(seed).values(), *donor_arrays):
                    hashed.update(str((array.dtype.str, array.shape)).encode())
                    hashed.update(np.ascontiguousarray(array).tobytes())
                element_tensor, formula_tensor = to_cuda((elements, formulas))
                spec, bits = posterior(SpecAnalogBatch(*to_cuda(spectra)), formula_tensor, with_analog=False)
                tensors, qualified = _conditioning(seed, SimpleNamespace(spectra=spectra), allowance, device, native)
                condition = model.condition(element_tensor, formula_tensor, spec=spec, posterior=bits, **tensors)
                rng = torch.Generator(device=device).manual_seed(SEED + batch_id)
                if calibration is None:
                    logits = model.sample(condition, draws=DRAWS, steps=STEPS, generator=rng)
                    keep = [False] * len(batch)
                else:
                    same = torch.tensor([r["same_seed_formula"] for r in roles], dtype=torch.bool, device=device)
                    condition = condition._replace(complete=condition.complete & same)
                    sampled = model.sample(condition, draws=DRAWS, steps=STEPS, generator=rng,
                                           thresholds=calibration["threshold"], return_details=True)
                    logits = (sampled.charges, sampled.bonds)
                    keep = sampled.keep.cpu().tolist()
                charge, bond = [x.float().cpu().numpy() for x in logits]
                elapsed = (perf_counter() - begin) * 1000
                shape = (len(batch), width, spec.h_peak.shape[1])
                timed_warm = shape in warm
                warm.add(shape)
                geometry.append({"batch": batch_id, "shape": list(shape), "qids": [r["qid"] for r in roles]})
                batch_id += 1
                for q, (role, n) in enumerate(zip(roles, heavy, strict=True)):
                    notes.append({"qid": role["qid"], "unavailable": None, "offset": offset, "atoms": elements[q, :n].tolist(),
                                  "formula": formulas[q].tolist(), "neural_ms": elapsed / len(batch),
                                  "warm": timed_warm, "kept_seed": keep[q], "residual_valid": bool(qualified[q])})
                    values = np.concatenate((charge[q, :, :n].reshape(DRAWS, -1),
                                             bond[q, :, :n, :n].reshape(DRAWS, -1)), axis=1).ravel()
                    tape[offset:offset + len(values)] = values
                    offset += len(values)
    if offset != extent:
        raise ValueError("W1 score tape lost a registered query or draw")
    tape.flush()
    role_path = args.out / "roles.parquet"
    (gate.roles.join(pl.DataFrame(notes, infer_schema_length=None), on="qid", validate="1:1")
     .sort("qid").write_parquet(role_path))
    common |= {"tensor_sha256": hashed.hexdigest(), "geometry": geometry}
    receipt.write(args.out / "decode.json", {
        "format": FORMAT, "arm": args.mode, "draws": DRAWS, "steps": STEPS, "batch": BATCH, "seed": SEED,
        "common": common, "checkpoint_bindings": bindings, "calibration": calibration,
        "outputs": {"roles": receipt.file_digest(role_path), "scores": receipt.file_digest(tape_path)},
        "scope": scope.report(), "source": receipt.source_digests(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "wall_s": perf_counter() - started,
    })


def _chemistry(roles, tape):
    from casmi.specworld.discrete_projection import discrete_graph_readout

    end = 0
    for role in sorted(roles.iter_rows(named=True), key=lambda row: (row["offset"] is None, row["offset"])):
        raw, projected = [], []
        raw_ms = projected_ms = 0.
        if role["unavailable"] is None:
            if role["offset"] != end:
                raise ValueError("W1 chemistry score offsets do not address the signed draw tape")
            atoms, formula = tuple(role["atoms"]), tuple(role["formula"])
            n = len(atoms)
            size = 5 * n + 4 * n * n
            for draw in tape[end:end + DRAWS * size].reshape(DRAWS, size):
                result = discrete_graph_readout(atoms, formula, draw[:5 * n].reshape(n, 5), draw[5 * n:].reshape(n, n, 4))
                raw.append(result.raw[2] or None)
                projected.append(result.projected[2] or None)
                raw_ms += result.raw_ms
                projected_ms += result.raw_ms + result.projection_ms
            end += DRAWS * size
        role |= {"raw_keys": raw, "projected_keys": projected, "raw_exact": role["truth_key"] in raw,
                 "projected_exact": role["truth_key"] in projected,
                 "raw_valid": sum(key is not None for key in raw), "projected_valid": sum(key is not None for key in projected),
                 "raw_ms": role["neural_ms"] + raw_ms if raw else None,
                 "projected_ms": role["neural_ms"] + projected_ms if raw else None}
        yield role
    if tape.shape != (end,) or tape.dtype != np.float32:
        raise ValueError("W1 signed draw tape has an unexpected extent or dtype")


def _paired(parent, combined):
    from scripts.specworld.evaluate_seeded_bridge import _wilson

    fields = ["qid", "truth_key", "seed_key", "same_seed_formula", "unavailable"]
    if not parent.select(fields).sort("qid").equals(combined.select(fields).sort("qid")):
        raise ValueError("W1 arms changed availability or archived seed identity")
    result = {}
    for label, full in (("all", True), ("same_seed_formula", False)):
        base, new = [arm.sort("qid") if full else arm.filter("same_seed_formula").sort("qid")
                     for arm in (parent, combined)]
        denominator = base.height
        outcome = {"owners": denominator, "unavailable": base["unavailable"].drop_nulls().len(),
                   "historical_copy_exposed": int(base["c3_copy_exposed"].sum())}
        draws = np.random.default_rng(SEED).integers(0, denominator, size=(4096, denominator))
        for field in ("raw", "projected"):
            a, b = [arm[f"{field}_exact"].to_numpy().astype(np.int8) for arm in (base, new)]
            d = b - a
            summary = {}
            for arm, counts, rows in zip(ARMS, (a, b), (base, new), strict=True):
                valid = int(rows[f"{field}_valid"].sum())
                times = {name: subset[f"{field}_ms"].drop_nulls().median() for name, subset in
                         (("all", rows), ("warm", rows.filter("warm")))}
                summary[arm] = {"exact": int(counts.sum()), "wilson95": _wilson(int(counts.sum()), denominator),
                                "valid": valid, "attempted": DRAWS * (denominator - outcome["unavailable"]),
                                "per_query_latency_median_ms": times}
            outcome[field] = summary | {
                "gains": int((d > 0).sum()), "losses": int((d < 0).sum()), "delta": float(d.mean()),
                "paired_ci95": np.quantile(d[draws].mean(1), (.025, .975)).tolist(),
            }
        outcome["combined_kept_seed"] = int(new["kept_seed"].sum())
        result[label] = outcome
    return result


def _read(args, scope):
    from casmi.specworld import discrete_projection

    decoded, digests = {}, {}
    for arm, directory in zip(ARMS, (args.parent_decode, args.combined_decode), strict=True):
        proof = check_unsealed(directory / "decode.json")
        decoded[arm] = json.loads(proof.read_text())
        digests[arm] = receipt.file_digest(proof)
        meta = decoded[arm]
        if (meta["format"], meta["arm"], meta["draws"], meta["steps"], meta["batch"], meta["seed"]) != (
                FORMAT, arm, DRAWS, STEPS, BATCH, SEED):
            raise ValueError("W1 decode changed the registered arm or draw recipe")
        upstream = meta["checkpoint_bindings"]
        if arm == "combined":
            if any(upstream[name] != digest for name, digest in meta["common"]["comparison_checkpoint"].items()):
                raise ValueError("W1 comparison does not score the signed combined checkpoint and calibration")
            upstream = upstream["parent"]
        if upstream["generator_checkpoint"] != PARENT_DIGEST:
            raise ValueError("W1 comparison changed the archived parent checkpoint")
    if decoded["parent"]["common"] != decoded["combined"]["common"]:
        raise ValueError("W1 arms did not use identical spectra, graphs and draw geometry")
    common = decoded["parent"]["common"]
    if (common["decode_source"] != receipt.file_digest(Path(__file__))
            or common["projection_source"] != receipt.file_digest(Path(discrete_projection.__file__))):
        raise ValueError("W1 chemistry must use the same registered evaluator and projector source")
    gate = open_w1_near_repair_gate()
    if gate.inputs != common["gate"]:
        raise ValueError("W1 comparison changed the underlying archived cohort")
    outcomes, paths = [], {}
    for arm, directory in zip(ARMS, (args.parent_decode, args.combined_decode), strict=True):
        meta = decoded[arm]
        roles = pl.read_parquet(signed(check_unsealed(directory / "roles.parquet"), meta["outputs"]["roles"]))
        if roles.height != NEAR_OWNERS or not roles.select(gate.roles.columns).sort("qid").equals(gate.roles):
            raise ValueError("W1 decode changed the 55 frozen query/seed roles")
        tape = np.load(signed(check_unsealed(directory / "scores.npy"), meta["outputs"]["scores"]),
                       mmap_mode="r", allow_pickle=False)
        rows = pl.DataFrame(_chemistry(roles, tape), infer_schema_length=None).sort("qid")
        outcomes.append(rows)
        path = args.out / f"{arm}.parquet"
        rows.write_parquet(path)
        paths[arm] = receipt.file_digest(path)
    summary = _paired(*outcomes)
    raw, projected = (summary["all"][state]["delta"] for state in ("raw", "projected"))
    receipt.write(args.out / "report.json", {
        "format": FORMAT, "qualification": "historical diagnostic only",
        "oracle": "truth-formula input; subset and seed retrospectively selected by witnessed aromatic edit distance",
        "conditioning": "same raw W1 spectrum, frozen query-only posterior and seed-only residual; no spectral analogs",
        "entropy": "same batches, draw count, random priorities and Gumbel noise via the same RNG seeds and call order",
        "criteria": {"raw_gain": raw > 0, "projected_no_drop": projected >= 0, "passed": raw > 0 and projected >= 0},
        "inputs": digests, "outputs": paths, "summary": summary, "scope": scope.report(),
        "source": receipt.source_digests(),
    })
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*ARMS, "read"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent-checkpoint", type=Path, default=ROOT / "fit-30400/bridge.pt")
    parser.add_argument("--parent-plan", type=Path, default=ROOT / "plan.json")
    parser.add_argument("--posterior", type=Path, default=Path("data/tmp/specworld_gen_v3_20261127/posterior-fit"))
    parser.add_argument("--kekule", type=Path, default=Path("data/cache/specworld_v4_bond_order_v1"))
    for name in ("checkpoint", "data-plan", "corruption-profile", "parent-decode", "combined-decode"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    required = {"parent": ("checkpoint",), "combined": ("checkpoint", "data_plan", "corruption_profile"),
                "read": ("parent_decode", "combined_decode")}[args.mode]
    if not os.getenv("MLQ_JOB_ID") or any(getattr(args, name) is None for name in required):
        parser.error("run the registered W1 diagnostic through its admitted job with the required artifacts")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, check_unsealed(value))
    args.out.mkdir(parents=True)
    with usage.Scope(whole=True) as scope:
        (_read if args.mode == "read" else _decode)(args, scope)


if __name__ == "__main__":
    main()
