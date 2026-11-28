"""Oracle copy assay for the frozen Gen-v3 bridge on its locked development panel."""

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
import torch

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from casmi.specworld.discrete_editor import align_bridge
from casmi.specworld.discrete_generator import MASK_BOND
from scripts.specworld.evaluate_latent_flow import _bind_roles, _gate_panel, _panel_digest
from scripts.specworld.train_discrete import (
    DRAWS,
    SEED,
    STEPS,
    _compile_blocks,
    _load_checkpoint,
    _open_inputs,
    _tape_len,
    _worker_init,
)

MASK_COUNTS = (0, 1, 2, 3, 4)
LANES = {"direct_truth": 1} | {
    f"{stage}_mask{k}": 1 if stage == "initial" else DRAWS
    for k in MASK_COUNTS for stage in ("initial", "sample")
}
FORMAT = "casmi-specworld-discrete-oracle-copy-v1"


def _masked_truth(bonds, owner, k):
    masked = bonds.copy()
    a, b = np.nonzero(np.triu(bonds, 1))
    chosen = np.random.default_rng([SEED, int(owner)]).permutation(len(a))[:k]
    left, right = a[chosen], b[chosen]
    masked[left, right] = masked[right, left] = 0
    return masked, len(chosen)


def _write(tape, offset, charges, bonds, atom_counts, draws):
    for q, n in enumerate(atom_counts):
        for draw in range(draws):
            for part in (charges[q, draw, :n], bonds[q, draw, :n, :n]):
                size = part.size
                tape[offset:offset + size] = part.reshape(-1)
                offset += size


def _load_panel(args, graph):
    panel, bindings = _gate_panel(args.gate, graph)
    locked = args.locked / "decode.json"
    old = json.loads(locked.read_text())
    if _panel_digest(panel) != old["panel_digest"]:
        raise ValueError("oracle diagnostic differs from the frozen gen-v3 panel")
    path = args.locked / "roles.parquet"
    if receipt.file_digest(path) != old["outputs"]["roles"]:
        raise ValueError("changed gen-v3 role tape")
    roles = pl.read_parquet(path)
    if not roles.select(panel.columns).cast(panel.schema).sort("owner").equals(panel):
        raise ValueError("oracle roster differs from the frozen gen-v3 panel")
    expected = {row["owner"]: row for row in roles.iter_rows(named=True)}
    return panel, expected, bindings | {
        "locked_decode": receipt.file_digest(locked), "locked_roles": receipt.file_digest(path),
    }


@torch.inference_mode()
def decode(args, scope):
    data, model, posterior, header = _open_inputs(args)
    inputs = _load_checkpoint(args.checkpoint, model, header)
    panel, expected, bindings = _load_panel(args, data.graph_data)
    old = json.loads((args.locked / "decode.json").read_text())
    if old["recipe"] != header or any(old["inputs"][key] != v for key, v in inputs.items()):
        raise ValueError("oracle must run on the frozen gen-v3 checkpoint and conditioner")
    _compile_blocks(model.eval())
    owners = data.owners
    positions = _bind_roles(panel, data.graph_data)
    extent = sum(map(_tape_len, panel["heavy_atoms"]))
    tapes = {name: np.lib.format.open_memmap(args.out / f"{name}.npy", mode="w+", dtype=np.float32,
                                            shape=(extent * draws,))
             for name, draws in LANES.items()}
    rows, cursor = [], 0
    start = time.perf_counter()
    stream = data.batches(8, split="locked", owner_indices=positions)
    with closing(stream), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch, item in enumerate(stream):
            ids = owners[item.indices]
            counts = np.count_nonzero(item.elements, axis=1)
            elements, formula, charge, hydrogens = (torch.as_tensor(x, device="cuda", dtype=torch.long)
                                                   for x in (item.elements, item.formulas,
                                                             item.charges, item.hydrogens))
            spec, bits = posterior(item.spec_batch(), formula, with_analog=True)
            perfect_bonds = np.eye(4, dtype=np.float32)[item.bonds][:, None]
            perfect_charge = np.eye(5, dtype=np.float32)[item.charges][:, None]
            _write(tapes["direct_truth"], cursor, perfect_charge, perfect_bonds, counts, 1)
            removed = []
            for k in MASK_COUNTS:
                masked = [_masked_truth(b, owner, k) for b, owner in zip(item.bonds, ids, strict=True)]
                orders = np.stack([b for b, _ in masked])
                removed.append([n for _, n in masked])
                mapping, anchors, observed_charges = align_bridge(
                    item.elements, item.elements[:, None], item.charges[:, None], orders[:, None],
                )
                expected_mapping = np.where(item.elements[:, None] > 0, np.arange(item.elements.shape[1]), -1)
                if (not np.array_equal(mapping, expected_mapping)
                        or not np.array_equal(observed_charges, item.charges)
                        or not np.array_equal(np.where(anchors == MASK_BOND, 0, anchors), orders)):
                    raise ValueError("oracle graph did not map to its original formula slots")
                bond, alignment, anchor = (torch.as_tensor(x, device="cuda", dtype=torch.long)
                                           for x in (orders, mapping, anchors))
                condition = model.condition(elements, formula, spec=spec, posterior=bits,
                                            donor_elements=elements[:, None], donor_bonds=bond[:, None],
                                            donor_charges=charge[:, None], donor_hydrogens=hydrogens[:, None],
                                            donor_to_query=alignment, bridge_bonds=anchor, bridge_charges=charge)
                initial = model(condition.bonds, condition.charges, torch.zeros(len(ids), device="cuda"), condition)
                sample = model.sample(condition, draws=DRAWS, steps=STEPS,
                                      generator=torch.Generator(device="cuda").manual_seed(SEED + batch))
                for stage, values, draws in (("initial", [x[:, None] for x in initial], 1),
                                              ("sample", sample, DRAWS)):
                    name = f"{stage}_mask{k}"
                    c, b = (x.float().cpu().numpy() for x in values)
                    _write(tapes[name], cursor * draws, c, b, counts, draws)
            for q, owner in enumerate(ids):
                bound = expected.pop(int(owner))
                n = int(counts[q])
                if (bound["batch"] != batch or bound["offset"] != cursor or not item.valid[q]
                        or bound["query_scans"] != item.query_scans[q].tolist()
                        or bound["donor_scans"] != item.donor_scans[q].tolist()
                        or bound["atoms"] != item.elements[q, :n].tolist()
                        or bound["formula"] != item.formulas[q].tolist()):
                    raise ValueError("oracle batch differs from the signed gen-v3 input order")
                rows.append(bound | {"removed": [x[q] for x in removed]})
                cursor += _tape_len(n)
    if expected or cursor != extent:
        raise ValueError("incomplete oracle dose")
    for tape in tapes.values():
        tape.flush()
    role_path = args.out / "roles.parquet"
    pl.DataFrame(rows).write_parquet(role_path)
    receipt.write(args.out / "decode.json", {
        "format": FORMAT, "panel_digest": _panel_digest(panel), "inputs": inputs | bindings,
        "lanes": LANES, "outputs": {name: receipt.file_digest(args.out / f"{name}.npy") for name in LANES}
        | {"roles": receipt.file_digest(role_path)}, "wall_s": time.perf_counter() - start,
        "scope": scope.report(), "source": receipt.source_digests(),
    })


def _owner(row):
    from casmi.specworld.discrete_projection import discrete_graph_readout
    from scripts.specworld.train_discrete import _WORKER

    atoms, formula, key = tuple(row["atoms"]), row["formula"], row["key"]
    n = len(atoms)
    width, left = _tape_len(n), 5 * n
    result = []
    for name, draws in LANES.items():
        offset = row["offset"] * draws
        logits = _WORKER["tapes"][name][offset:offset + width * draws].reshape(draws, width)
        raw, projected = set(), set()
        valid = np.zeros(2, dtype=int)
        time_ms = np.zeros(2)
        for one in logits:
            out = discrete_graph_readout(atoms, formula, one[:left].reshape(n, 5),
                                         one[left:].reshape(n, n, 4))
            r, p = out.raw[2], out.projected[2]
            raw.add(r)
            projected.add(p)
            valid += (bool(r), bool(p))
            time_ms += (out.raw_ms, out.projection_ms)
        result.append({"owner": row["owner"], "lane": name, "draws": draws, "raw_exact": key in raw,
                       "projected_exact": key in projected, "raw_valid": int(valid[0]),
                       "projected_valid": int(valid[1]), "raw_ms": time_ms[0], "projection_ms": time_ms[1]})
    return result, usage.process()


def evaluate(args, scope):
    from casmi.specworld import discrete_projection
    from scripts.specworld.train_graph_autoencoder import OracleGraphData

    panel, expected, bindings = _load_panel(args, OracleGraphData())
    path = args.tape / "decode.json"
    meta = json.loads(path.read_text())
    if (meta["format"] != FORMAT or meta["panel_digest"] != _panel_digest(panel) or meta["lanes"] != LANES
            or any(meta["inputs"].get(key) != v for key, v in bindings.items())):
        raise ValueError("oracle score tapes do not bind the frozen gen-v3 panel")
    files = {name: args.tape / f"{name}.npy" for name in LANES}
    role_path = args.tape / "roles.parquet"
    for name, file in (files | {"roles": role_path}).items():
        if receipt.file_digest(file) != meta["outputs"][name]:
            raise ValueError(f"changed oracle artifact: {name}")
    roles = pl.read_parquet(role_path).drop("removed")
    if roles.height != len(expected) or any(row != expected[row["owner"]] for row in roles.iter_rows(named=True)):
        raise ValueError("oracle chemistry has a changed roster")
    rows = []
    workers = usage.Workers()
    with ProcessPoolExecutor(max_workers=min(4, grant()), mp_context=mp.get_context("forkserver"),
                             initializer=_worker_init, initargs=(files,)) as pool:
        for result, process in pool.map(_owner, roles.iter_rows(named=True)):
            rows.extend(result)
            workers.add(process)
    by_owner = pl.DataFrame(rows)
    out = args.out / "owners.parquet"
    by_owner.write_parquet(out)
    summary = by_owner.group_by("lane").agg(
        owners=pl.len(), attempted=pl.col("draws").sum(), raw_exact=pl.col("raw_exact").sum(),
        projected_exact=pl.col("projected_exact").sum(), raw_valid=pl.col("raw_valid").sum(),
        projected_valid=pl.col("projected_valid").sum(), raw_ms=pl.col("raw_ms").mean(),
        projection_ms=pl.col("projection_ms").mean(),
    ).sort("lane").to_dicts()
    receipt.write(args.out / "report.json", {
        "format": FORMAT, "inputs": meta["inputs"] | {"oracle_decode": receipt.file_digest(path)},
        "outputs": {"owners": receipt.file_digest(out)}, "summary": summary,
        "scope": scope.report(), "workers": workers.report(), "source": receipt.source_digests(),
        "projection": receipt.file_digest(Path(discrete_projection.__file__)),
    })
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("decode", "evaluate"))
    for name in ("gate", "locked", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("kekule", "posterior", "checkpoint", "tape"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    needed = ("kekule", "posterior", "checkpoint") if args.mode == "decode" else ("tape",)
    if not os.getenv("MLQ_JOB_ID") or any(getattr(args, name) is None for name in needed):
        parser.error("use an admitted job with the required source artifacts")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, check_unsealed(value))
    args.out.mkdir(parents=True)
    with usage.Scope(whole=True) as scope:
        (decode if args.mode == "decode" else evaluate)(args, scope)


if __name__ == "__main__":
    main()
