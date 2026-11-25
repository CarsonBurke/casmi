"""Audit exact kinetic coverage and batch shape for the clean Stage 3 donor comparison."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.ktrain import keys_of
from casmi.forward.refit import signed
from casmi.isoformer.data import load_kmine2_splits
from casmi.isoformer.stage3 import stage3_binding
from casmi.isoformer.stage3_data import load_stage3_splits, save_stage3_plan
from casmi.isoformer.train import TrainConfig, _load_or_pack_plan
from casmi.isoformer.train_s3 import _s3_geometry
from casmi.omni.data import unit_keys

CLEAN = Path("tmp/omni_np_v2_20261124/clean-coverage")
RIVALS = Path("tmp/omni_np_20261124/rivals-v1/lists.parquet")
S3 = Path("tmp/iso_unified_20261124/lists-s3-strict")
VETO = Path("tmp/iso_rag_20261124/fit-input")
EDGE_BASES = (CLEAN / "edges.npz", Path("tmp/omni_np_20261124/input-v1/edges.npz"),
              Path("tmp/omni_np_v2_20261124/coverage/edges.npz"), Path("e2s/kmine2/edges_m2.npz"))


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _missing(required: np.ndarray, existing: np.ndarray) -> np.ndarray:
    if not len(existing):
        return required
    at = np.searchsorted(existing, required)
    return required[existing[np.minimum(at, len(existing) - 1)] != required]


def _geometry(pack, steps: int) -> dict:
    stream, shapes, bucket = pack
    count = min(steps, len(bucket))
    return {"units": len(stream), "batches": len(bucket), "shapes": [
        {"batches": int((bucket[:count] == idx).sum()), **asdict(shape)}
        for idx, shape in enumerate(shapes)
    ]}


def _edge_identity(path: Path, packed: Path) -> dict:
    from casmi.omni.train import rows_id

    metadata = _read(path.with_suffix(".json"))
    if Path(metadata["store"]).resolve() != packed.resolve() or metadata["rows_id"] != rows_id(packed):
        raise ValueError(f"{path}: edge counts address a different packed row layout")
    payload = receipt.file_digest(path)
    if metadata.get("output") != payload and ("output" in metadata or metadata.get("emission") != "kinetics"):
        raise ValueError(f"{path}: edge archive lacks its expected kinetic count witness")
    return payload


def plan(data: Path, out: Path, steps: int, s3_units: int, edges: Path | None = None) -> None:
    clean = data / CLEAN
    manifest = clean / "manifest.json"
    reviewed = _read(manifest)
    if not reviewed["zero_exposure"]:
        raise ValueError("expected the signed copy-closed donor roster")
    groups = clean / "groups"
    lists = signed(data / RIVALS, reviewed["training"]["mined"])
    sel = signed(data / "e2s/ksel/s2.parquet", reviewed["training"]["s2"])
    members = signed(groups / "members.parquet", reviewed["training"]["members"])
    candidates = signed(groups / "cands.parquet", reviewed["training"]["cands"])
    offsets = signed(groups / "spectra/off.npy", reviewed["training"]["spectra_offsets"])
    counts = edges or clean / "edges.npz"
    _edge_identity(counts, groups / "packed")
    veto = signed(data / VETO / "blocked-fit-bags.parquet",
                  _read(data / VETO / "input.json")["outputs"]["blocked-fit-bags.parquet"])
    s3 = data / S3
    strict_inputs = stage3_binding(s3, s3 / "edges.npz")
    previous = _read(out / "layout.json") if (out / "layout.json").exists() else None
    if previous is not None and ("s3_plan" in previous["inputs"] or previous["inputs"]["edges"] != receipt.file_digest(counts)
                                 or previous["config"]["steps"] != steps or previous["config"]["s3_units"] != s3_units):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    native = out / "donor-plan.pt"
    cfg = TrainConfig(groups=str(groups), sel=str(sel.parent), lists_path=str(lists), edges_path=str(counts),
                      plan_cache=str(native), epochs=1, hits=32)
    with usage.Scope() as scope:
        inputs = load_kmine2_splits(groups, sel.parent, lists_path=lists, edges_path=counts)
        val, (train,) = _load_or_pack_plan(inputs, cfg)
        cycle = _read(counts.with_suffix(".json")).get("donor_cycle_sha256")
        if cycle is not None and train[0].digest() != cycle:
            raise ValueError("exact capacity fitting changed the prescribed donor cycle")
        # The native S2 loader cycles within one S3 epoch. The distinct work is bounded
        # by the donor cycle, including when the fixed run consumes it more than once.
        prefix = min(steps, len(train[0].ends))
        used = train[0].slice(0, int(train[0].ends[prefix - 1]))
        keys = unit_keys(used, inputs.lists_train)
        missing = _missing(keys, inputs.ct.keys)
        tr3, va3, *_ = load_stage3_splits(s3, inputs.val_groups, max_units=s3_units, require_inherited_val=True,
                                          blocked_bags=pl.read_parquet(veto, columns=["bag_id"])["bag_id"])
        if steps > len(tr3.rs.ends):
            raise ValueError("step budget spans more than one Stage 3 stream; plan all used epochs")
        with np.load(s3 / "edges.npz", allow_pickle=False) as edge3:
            missing3 = _missing(np.unique(keys_of(tr3.rs.i_mol, tr3.rs.i_spec)), edge3["keys"])
            widest3 = int(edge3["widest"])
        if len(missing3):
            raise ValueError(f"strict Stage 3 pack lacks {len(missing3)} required edge counts")
        with np.load(counts, allow_pickle=False) as stored:
            widest2 = int(stored["widest"])
        blocked_scans = np.load(clean / "blocked-copy-scans.npy", allow_pickle=False)
        if np.isin(used.spec, blocked_scans).any() or np.isin(tr3.rs.i_spec, blocked_scans).any():
            raise ValueError("a copy-closed fit schedules an embargoed acquisition")
        np.save(out / "donor-missing.npy", missing, allow_pickle=False)
        config = {"steps": steps, "s3_units": s3_units, "donor_keys": len(keys), "donor_missing": len(missing),
                  "donor_widest": widest2, "s3_widest": widest3, "s3_inputs": strict_inputs,
                  "s2_fit": _geometry(train, steps), "s2_val": _geometry(val, len(val[2])),
                  "s3_fit": _s3_geometry(tr3), "s3_val": _s3_geometry(va3),
            "s3_bags": [tr3.n_present, tr3.n_absent], "s3_batches": len(tr3.rs.ends),
            "donor_cycle_sha256": train[0].digest()}
        if previous is not None and (config["s3_fit"] != previous["config"]["s3_fit"]
                                     or config["s3_val"] != previous["config"]["s3_val"]):
            raise ValueError("cached Stage 3 packing differs from its previously signed geometry")
        s3_plan = out / "s3-plan.pt"
        if not len(missing):
            save_stage3_plan(s3_plan, tr3, va3)
    bound = receipt.receipt({
        "donor_manifest": manifest, "members": members, "candidates": candidates, "selection": sel, "lists": lists,
        "spectra_offsets": offsets, "edges": counts, "blocked_bags": veto, "plan": native, "missing": out / "donor-missing.npy",
    } | ({"s3_plan": s3_plan} if s3_plan.exists() else {}), config | {"usage": scope.report()})
    receipt.write(out / "layout.json", bound)
    print(json.dumps({k: config[k] for k in ("steps", "donor_keys", "donor_missing", "donor_widest",
                                              "s3_widest", "s3_bags", "s3_batches")}), flush=True)


def stage(data: Path, geometry: Path, out: Path) -> None:
    """Reuse exact native counts and stage only the missing pair suffix for GPU counting."""
    import torch

    from casmi.omni.startup import file_identity
    from scripts.omni_np.assemble import recipe
    from scripts.omni_np.edges import stage_missing

    bound = geometry / "layout.json"
    check = _read(bound)
    clean = data / CLEAN
    groups = clean / "groups"
    inputs = check["inputs"]
    for role, path in (("members", groups / "members.parquet"), ("candidates", groups / "cands.parquet"),
                       ("spectra_offsets", groups / "spectra/off.npy"), ("selection", data / "e2s/ksel/s2.parquet"),
                       ("lists", data / RIVALS), ("edges", clean / "edges.npz")):
        signed(path, inputs[role])
    out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        source = load_kmine2_splits(groups, data / "e2s/ksel", lists_path=data / RIVALS, edges_path=clean / "edges.npz")
        train = torch.load(signed(geometry / "donor-plan.pt", inputs["plan"]), map_location="cpu",
                           weights_only=False)["train_epochs"][0][0]
        cycle = check["config"].get("donor_cycle_sha256")
        if cycle is not None and train.digest() != cycle:
            raise ValueError("the saved donor cycle differs from the audited stream")
        end = int(train.ends[min(check["config"]["steps"], len(train.ends)) - 1])
        required = unit_keys(train.slice(0, end), source.lists_train)
        if len(required) != check["config"]["donor_keys"]:
            raise ValueError("the exact donor pair count changed after layout")
        counts = np.empty(len(required), dtype=np.int64)
        todo = np.arange(len(required), dtype=np.int64)
        witnesses, reused = {}, {}
        hits, widest = 32, 0
        for rel in EDGE_BASES:
            if not len(todo):
                break
            path = data / rel
            witnesses[str(rel)] = _edge_identity(path, groups / "packed")
            with np.load(path, allow_pickle=False) as old:
                if int(old["hits"]) != hits:
                    raise ValueError(f"{path}: different isotope window budget")
                known = old["keys"]
                idx = np.minimum(np.searchsorted(known, required[todo]), len(known) - 1)
                reused_here = known[idx] == required[todo]
                counts[todo[reused_here]] = old["edges"][idx[reused_here]]
                todo = todo[~reused_here]
                reused[str(rel)] = int(reused_here.sum())
                if reused_here.any():
                    widest = max(widest, int(old["widest"]))
        missing = required[todo]
        keep = np.ones(len(required), dtype=bool)
        keep[todo] = False
        np.savez(out / "donor-known.npz", keys=required[keep], edges=counts[keep], hits=hits, widest=widest)
        np.save(out / "missing.npy", missing, allow_pickle=False)
        cfg = recipe(clean / "recipe.json")
        staged = stage_missing(out, missing, source.store, source.spectra, cfg)
        staged_files = ["count-ends.npy", "count-batches.npy"] if staged["batches"] else []
        files = ["donor-known.npz", "missing.npy", *staged_files]
        meta = {"geometry": receipt.file_digest(bound), "bases": witnesses, "reused": reused,
                "donor_cycle_sha256": train.digest(),
                "keys": len(required), "missing_keys": len(missing), "hits": hits, "count": staged,
                "outputs": {name: receipt.file_digest(out / name) for name in files},
                "file_identity": {name: file_identity(out / name) for name in staged_files}}
        receipt.write(out / "manifest.json", meta | {"usage": scope.report()})
    print(json.dumps({"reused": reused, "missing": len(missing), "count": staged}), flush=True)


def count(root: Path) -> None:
    import torch

    from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
    from casmi.e2s.kpack import CountShape, RaggedShape
    from casmi.e2s.ktrain import count_pass
    from casmi.omni.train import isotope_counter
    from scripts.omni_np.edges import CountInputs

    manifest = root / "manifest.json"
    meta = _read(manifest)
    keys = np.load(signed(root / "missing.npy", meta["outputs"]["missing.npy"]), allow_pickle=False)
    if not len(keys) or len(keys) != meta["missing_keys"]:
        raise ValueError("expected a signed nonempty donor count")
    use_expandable_segments()
    use_blocking_sync()
    shape = CountShape(RaggedShape(**meta["count"]["shape"]))
    batches = CountInputs(root, meta, workers=1)
    if len(keys) != int(batches.ends[-1]) or batches.buffers.shape != (len(batches), shape.layout()[1]):
        raise ValueError("count buffers differ from the registered geometry")
    isotope = isotope_counter(torch.device("cuda"))
    values, widest = count_pass(shape, batches, len(keys), print, "donor-fit", lambda _: isotope)
    if widest > meta["hits"]:
        raise ValueError("new donor geometry exceeds the signed isotope windows")
    output = root / "counted.npz"
    np.savez(output, keys=keys, edges=values, widest=widest)
    receipt.write(output.with_suffix(".json"), {"plan": receipt.file_digest(manifest), "output": receipt.file_digest(output)})


def seal(data: Path, root: Path) -> None:
    from casmi.omni.train import rows_id

    manifest = root / "manifest.json"
    meta = _read(manifest)
    with np.load(signed(root / "donor-known.npz", meta["outputs"]["donor-known.npz"]), allow_pickle=False) as old:
        keys, values, hits, widest = old["keys"], old["edges"], int(old["hits"]), int(old["widest"])
    if meta["missing_keys"]:
        blob = root / "counted.npz"
        measured = _read(blob.with_suffix(".json"))
        if measured["plan"] != receipt.file_digest(manifest):
            raise ValueError("donor count uses a different geometry manifest")
        missing = np.load(signed(root / "missing.npy", meta["outputs"]["missing.npy"]), allow_pickle=False)
        with np.load(signed(blob, measured["output"]), allow_pickle=False) as found:
            if not np.array_equal(missing, found["keys"]) or len(found["edges"]) != len(missing):
                raise ValueError("new donor count does not cover the signed pair suffix")
            keys, values = np.r_[keys, found["keys"]], np.r_[values, found["edges"]]
            widest = max(widest, int(found["widest"]))
    order = np.argsort(keys)
    if len(keys) != meta["keys"] or (np.diff(keys[order]) <= 0).any():
        raise ValueError("exact donor counts lost or duplicated a physical pair")
    output = root / "edges.npz"
    np.savez(output, keys=keys[order], edges=values[order], hits=hits, widest=widest)
    packed = (data / CLEAN / "groups/packed").resolve()
    receipt.write(output.with_suffix(".json"), {"store": str(packed), "rows_id": rows_id(packed),
                  "plan": receipt.file_digest(manifest), "output": receipt.file_digest(output),
                  "donor_cycle_sha256": meta.get("donor_cycle_sha256")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "stage", "count", "seal"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--edges", type=Path)
    parser.add_argument("--steps", type=int, default=3423)
    parser.add_argument("--s3-units", type=int, default=2)
    args = parser.parse_args()
    if min(args.steps, args.s3_units) < 1:
        parser.error("steps and s3-units must be positive")
    if args.command == "stage":
        if args.geometry is None:
            parser.error("stage requires --geometry")
        stage(args.data.resolve(), args.geometry, args.out)
    elif args.command == "count":
        count(args.out)
    elif args.command == "seal":
        seal(args.data.resolve(), args.out)
    else:
        plan(args.data.resolve(), args.out, args.steps, args.s3_units, args.edges)


if __name__ == "__main__":
    main()
