"""Compare frozen Gen-v4 fields at a fixed seed with its archived trajectory."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.forward.refit import signed
from scripts.specworld.evaluate_seeded_bridge import DISTANCE, DOSES, GATE, KEKULE, LOCKED

ROOT = Path("data/tmp/specworld_gen_v4_c3_seeded_20261128")
POSTERIOR = Path("data/tmp/specworld_gen_v3_20261127/posterior-fit")
FORMAT = "casmi-specworld-gen-v4-timestep-v1"
READ = {"sha256": "760a434f9522cf6509d1e0e8d31619ecbfda630c0364aeef981c90e19fda25f7", "bytes": 47164}
DECODE = {"sha256": "d95d792355c05982e60447ff2e114e5e8a11aa8cb8fa23a035e6632c6eb0e844", "bytes": 23643}
TIMESTEPS = {"field_t0": 0., "field_t2_3": 2 / 3}
_WORKER = {}


def _static_fields(model, condition, time_value):
    import torch

    batch = len(condition.valid)
    phase = torch.full((batch,), time_value, dtype=torch.float32, device=condition.valid.device)
    charge, bond = model(condition.bonds, condition.charges, phase, condition)
    maximum = charge.argmax(-1)
    charge = torch.where(charge[..., 2].eq(charge.gather(-1, maximum[..., None]).squeeze(-1)), 2, maximum)
    return charge.to(torch.uint8), bond.argmax(-1).to(torch.uint8)


def _flags(charge, bonds, expected_charge, expected_bonds, observed, seed_bonds):
    changed = bonds != expected_bonds
    preserved = observed & (seed_bonds == expected_bonds)
    altered = observed & ~preserved
    return {
        "label_exact": not (changed.any() or (charge != expected_charge).any()),
        "observed_correct_errors": int((changed & preserved).sum()),
        "observed_altered_errors": int((changed & altered).sum()),
        "masked_errors": int((changed & ~observed).sum()),
        "added_bonds": int((changed & (expected_bonds == 0)).sum()),
        "dropped_bonds": int((changed & (bonds == 0)).sum()),
        "wrong_orders": int((changed & (bonds != 0) & (expected_bonds != 0)).sum()),
        "charge_errors": int((charge != expected_charge).sum()),
    }


def _archive(args):
    from casmi.specworld.data import check_unsealed

    paths = {
        "scheduled_decode": signed(check_unsealed(args.scheduled_scores / "decode.json"), DECODE),
        "scheduled_read": signed(check_unsealed(args.scheduled_read / "report.json"), READ),
    }
    decode = json.loads(paths["scheduled_decode"].read_text())
    read = json.loads(paths["scheduled_read"].read_text())
    if (decode["panel_digest"] != read["panel_digest"]
            or read["inputs"] != decode["inputs"] | {"decode": DECODE}):
        raise ValueError("scheduled scores and reads have different locked recipes")
    for name, directory, proof in (("roles", args.scheduled_scores, decode),
                                    ("owners", args.scheduled_read, read)):
        paths[f"scheduled_{name}"] = signed(check_unsealed(directory / f"{name}.parquet"), proof["outputs"][name])
    roles = pl.read_parquet(paths["scheduled_roles"]).filter(pl.col("dose").is_not_null()).sort("owner", "dose")
    owners = pl.read_parquet(paths["scheduled_owners"]).filter(pl.col("dose").is_not_null()).sort("owner", "dose")
    if (roles.height != 768 * len(DOSES) or set(roles["dose"]) != set(DOSES)
            or roles.select("owner", "dose").n_unique() != roles.height
            or not roles.select("owner", "dose", "key").equals(owners.select("owner", "dose", "key"))):
        raise ValueError("scheduled ladder lacks a complete locked witness")
    return decode, roles, owners, {name: receipt.file_digest(path) for name, path in paths.items()}


def _role_geometry(roles):
    lengths = [len(atoms) * (len(atoms) + 1) // 2 for atoms in roles["atoms"]]
    offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    geometry = {(row["owner"], row["dose"]): (row, int(offset))
                for row, offset in zip(roles.iter_rows(named=True), offsets[:-1], strict=True)}
    return geometry, int(offsets[-1])


def _decode(args, scope):
    import torch

    from scripts.specworld.evaluate_latent_flow import _bind_roles
    from scripts.specworld.evaluate_seeded_bridge import _bound_batch, _conditioning, _locked, _synthetic
    from scripts.specworld.seeded_bridge_data import adduct_masses
    from scripts.specworld.train_discrete import _compile_blocks
    from scripts.specworld.train_seeded_bridge import open_evaluation

    data, model, posterior, bindings = open_evaluation(args)
    scheduled, archived, _, archive_bindings = _archive(args)
    locked = _locked(args, data)
    if (locked.panel_digest != scheduled["panel_digest"]
            or any(scheduled["inputs"].get(k) != v for k, v in (locked.inputs | bindings).items())):
        raise ValueError("static fields must use the exact scheduled weights, posterior and locked roles")
    if scheduled["inputs"]["seed_corruption_recipe"] != receipt.file_digest(
        Path(__file__).with_name("seeded_bridge_data.py")
    ):
        raise ValueError("changed reference corruption or seed residual")
    roles, extent = _role_geometry(archived)
    paths = {name: args.out / f"{name}.npy" for name in TIMESTEPS}
    tapes = {name: np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(extent,))
             for name, path in paths.items()}
    expected = {row["owner"]: row for row in locked.roles.iter_rows(named=True)}
    positions = _bind_roles(locked.roles, data.graph_data)
    adduct, device = adduct_masses(data.vocab), next(model.parameters()).device
    dtype = getattr(torch, scheduled["dtype"])
    _compile_blocks(model.eval())
    records, visited = [], set()
    started = time.perf_counter()
    stream = data.batches(scheduled["batch_size"], split="locked", owner_indices=positions)
    with closing(stream), torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        for item in stream:
            ids = data.owners[item.indices]
            _bound_batch(item, ids, expected)
            elements, formulas = (torch.from_numpy(values).pin_memory().to(device, non_blocking=True)
                                  for values in (item.elements, item.formulas))
            spec, bits = posterior(item.spec_batch(), formulas, with_analog=True)
            sizes = np.count_nonzero(item.elements, axis=1)
            uppers = [np.triu_indices(n, 1) for n in sizes]
            for dose in DOSES:
                seed = _synthetic(item, ids, dose)
                tensors, residual_valid = _conditioning(seed, item, adduct, device, {})
                condition = model.condition(elements, formulas, spec=spec, posterior=bits, **tensors)
                for name, time_value in TIMESTEPS.items():
                    started_field = time.perf_counter()
                    charges, bonds = (t.cpu().numpy() for t in _static_fields(model, condition, time_value))
                    elapsed = 1000 * (time.perf_counter() - started_field) / len(ids)
                    for q, (owner, n, upper) in enumerate(zip(ids, sizes, uppers, strict=True)):
                        owner, n = int(owner), int(n)
                        archived_row, offset = roles[owner, dose]
                        pairs = seed.observed_pairs[q][upper]
                        if (seed.distance[q] != archived_row["witness_upper"]
                                or seed.case[q] != archived_row["seed_case"]
                                or pairs.sum() != archived_row["observed_pairs"]
                                or bool(residual_valid[q]) != archived_row["residual_valid"]):
                            raise ValueError("fixed field changed a scheduled seed or residual support")
                        found = charges[q, :n], bonds[q][upper]
                        tapes[name][offset:offset + n] = found[0]
                        tapes[name][offset + n:offset + n + len(upper[0])] = found[1]
                        if (name, owner, dose) in visited:
                            raise ValueError("duplicate field intervention")
                        visited.add((name, owner, dose))
                        records.append({"owner": owner, "dose": dose, "arm": name, "field_wall_ms": elapsed}
                                       | _flags(*found, item.charges[q, :n], item.bonds[q][upper],
                                                pairs, seed.bonds[q][upper]))
    if len(visited) != len(TIMESTEPS) * len(roles):
        raise ValueError("incomplete fixed-field intervention")
    for tape in tapes.values():
        tape.flush()
    stats = args.out / "label-stats.parquet"
    pl.DataFrame(records).write_parquet(stats)
    receipt.write(args.out / "decode.json", {
        "format": FORMAT, "timesteps": TIMESTEPS, "panel_digest": locked.panel_digest,
        "inputs": scheduled["inputs"] | archive_bindings, "dtype": scheduled["dtype"],
        "outputs": {name: receipt.file_digest(path) for name, path in paths.items()}
        | {"label_stats": receipt.file_digest(stats)},
        "wall_s": time.perf_counter() - started, "scope": scope.report(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "source": receipt.source_digests(),
    })


def _worker_init(paths):
    from rdkit import rdBase

    _WORKER.update(tapes={name: np.load(path, mmap_mode="r", allow_pickle=False) for name, path in paths.items()},
                   quiet=rdBase.BlockLogs(), charge=np.eye(5, dtype=np.float32), bond=np.eye(4, dtype=np.float32))


def _read_owner(item):
    from casmi.specworld.discrete_projection import discrete_graph_readout

    role, offset = item
    atoms, formula, key = tuple(role["atoms"]), tuple(role["formula"]), role["key"]
    n = len(atoms)
    upper = np.triu_indices(n, 1)
    edges = np.zeros((n, n), np.uint8)
    rows = []
    for name, tape in _WORKER["tapes"].items():
        edges[upper] = tape[offset + n:offset + n + len(upper[0])]
        edges[(upper[1], upper[0])] = edges[upper]
        readable = discrete_graph_readout(atoms, formula, _WORKER["charge"][tape[offset:offset + n]],
                                          _WORKER["bond"][edges], project=False)
        rows.append({"owner": role["owner"], "dose": role["dose"], "arm": name,
                     "raw_valid": bool(readable.raw[2]), "raw_exact": readable.raw[2] == key,
                     "raw_disconnected": readable.raw_status == "disconnected", "raw_ms": readable.raw_ms})
    return rows, usage.process()


def _compare(owners, scheduled):
    from casmi.aligned.specrefine.eval import paired_difference

    common = scheduled.select("owner", "dose", scheduled_exact=pl.col("raw_exact"),
                              scheduled_valid=pl.col("raw_valid"))
    joined = owners.join(common, on=["owner", "dose"], how="inner", validate="m:1")
    if joined.height != owners.height:
        raise ValueError("fixed-field results omitted an archived intervention")
    rng = np.random.default_rng(2623)
    out = []
    for (dose, arm), lane in joined.sort("dose", "arm").group_by("dose", "arm", maintain_order=True):
        lane = lane.sort("owner")
        new, old = (lane[k].to_numpy() for k in ("raw_exact", "scheduled_exact"))
        out.append({
            "dose": dose, "arm": arm, "owners": lane.height, "raw_exact": int(new.sum()),
            "scheduled_raw_exact": int(old.sum()), "raw_valid": int(lane["raw_valid"].sum()),
            "scheduled_raw_valid": int(lane["scheduled_valid"].sum()),
            "raw_disconnected": int(lane["raw_disconnected"].sum()),
            "gained": int((new & ~old).sum()), "lost": int((old & ~new).sum()),
            "raw_exact_paired": paired_difference(old, new, rng),
            "field_plus_raw_chemistry_mean_ms": float((lane["field_wall_ms"] + lane["raw_ms"]).mean()),
            **{key: int(lane[key].sum()) for key in (
                "label_exact", "observed_correct_errors", "observed_altered_errors", "masked_errors",
                "added_bonds", "dropped_bonds", "wrong_orders", "charge_errors",
            )},
        })
    return out


def _read(args, scope):
    from casmi.specworld import discrete_projection
    from casmi.specworld.data import check_unsealed

    archived, roles, scheduled, inputs = _archive(args)
    path = check_unsealed(args.static_scores / "decode.json")
    meta = json.loads(path.read_text())
    if (meta["format"] != FORMAT or meta["timesteps"] != TIMESTEPS or meta["panel_digest"] != archived["panel_digest"]
            or meta["inputs"] != archived["inputs"] | inputs):
        raise ValueError("static scores do not bind the registered trajectory")
    signed(Path(discrete_projection.__file__), meta["inputs"]["projection"])
    paths = {name: signed(check_unsealed(args.static_scores / f"{name}.npy"), meta["outputs"][name])
             for name in TIMESTEPS}
    stats = pl.read_parquet(signed(check_unsealed(args.static_scores / "label-stats.parquet"),
                                  meta["outputs"]["label_stats"]))
    geometry, extent = _role_geometry(roles)
    for tape in paths.values():
        labels = np.load(tape, mmap_mode="r", allow_pickle=False)
        if labels.dtype != np.uint8 or labels.shape != (extent,):
            raise ValueError("wrong static label tape extent or type")
    records, workers = [], usage.Workers()
    with ProcessPoolExecutor(max_workers=min(args.workers, grant()), mp_context=mp.get_context("forkserver"),
                             initializer=_worker_init, initargs=(paths,)) as pool:
        for rows, process in pool.map(_read_owner, geometry.values(), chunksize=4):
            records.extend(rows)
            workers.add(process)
    owners = pl.DataFrame(records).join(stats, on=["owner", "dose", "arm"], validate="1:1")
    if owners.height != len(TIMESTEPS) * roles.height:
        raise ValueError("static chemistry read changed the intervention population")
    by_owner = args.out / "owners.parquet"
    owners.write_parquet(by_owner)
    summary = _compare(owners, scheduled)
    receipt.write(args.out / "report.json", {
        "format": FORMAT, "timesteps": TIMESTEPS, "panel_digest": meta["panel_digest"],
        "inputs": meta["inputs"] | {"static_decode": receipt.file_digest(path)},
        "outputs": {"owners": receipt.file_digest(by_owner)}, "summary": summary,
        "timing": "one fixed field and raw chemistry per draw, before the amortized shared condition",
        "workers": workers.report(), "scope": scope.report(), "source": receipt.source_digests(),
    })
    print(json.dumps(summary), flush=True)


def main():
    from casmi.specworld.data import check_unsealed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("decode", "read"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--static-scores", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    defaults = {
        "scheduled_scores": ROOT / "locked-scores", "scheduled_read": ROOT / "locked-read",
        "gate": GATE, "tape": LOCKED / "locked-sample", "development": LOCKED / "locked-read",
        "distance": DISTANCE, "kekule": KEKULE, "posterior": POSTERIOR, "data_plan": ROOT / "plan.json",
        "checkpoint": ROOT / "fit-30400" / "bridge.pt",
    }
    for key, value in defaults.items():
        parser.add_argument("--" + key.replace("_", "-"), type=Path, default=value)
    args = parser.parse_args()
    if not os.getenv("MLQ_JOB_ID") or (args.mode == "read" and args.static_scores is None) or args.workers < 1:
        parser.error("use an admitted GPU decode or CPU read with registered artifacts")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, check_unsealed(value))
    args.out.mkdir(parents=True)
    with usage.Scope(whole=True) as scope:
        (_decode if args.mode == "decode" else _read)(args, scope)


if __name__ == "__main__":
    main()
