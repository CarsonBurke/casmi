"""Stage only missing kinetic pair counts for the sealed six-epoch Omni plan."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.batchring import BatchRing
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.e2s import ktrain
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.e2s.kpack import CountCollator, CountShape, Costs, INST_COSTS, PackedSpectra, PackedStore, RaggedShape, pack_instances
from casmi.forward.refit import signed
from casmi.omni import data as odata
from casmi.omni import train
from casmi.omni.startup import file_identity
from scripts.omni_np.assemble import recipe


def within_unit(unit, lists, np_rows: np.ndarray, measured: np.ndarray) -> dict:
    scan_per_unit = unit.spec_off[unit.m_off[1:]] - unit.spec_off[unit.m_off[:-1]]
    ncols = np.diff(unit.c_off)
    weight = np.repeat(scan_per_unit, ncols)
    rivals = lists.kind[unit.col] != odata.TRUTH
    idx = unit.col[rivals]
    copies = weight[rivals]
    return {"rival_instances": int(copies.sum()),
            "np_rival_instances": int(copies[np_rows[idx]].sum()),
            "measured_rival_instances": int(copies[measured[idx]].sum()),
            "other_truth_instances": int(weight[~rivals].sum() - scan_per_unit.sum())}


def rival_flags(cfg, lists) -> tuple[np.ndarray, np.ndarray]:
    f = pl.read_parquet(cfg.mined, columns=["group", "row", "np_member", "measured"])
    groups = np.repeat(np.arange(len(lists.g_off) - 1), np.diff(lists.g_off))
    rows = pl.DataFrame({"group": groups, "row": lists.row})
    joined = rows.join(f, on=["group", "row"], how="left", validate="m:1", maintain_order="left")
    if joined.filter(pl.Series(lists.kind != odata.TRUTH) & pl.col("np_member").is_null()).height:
        raise ValueError("a planned rival has no exposure flags")
    return tuple(joined[c].fill_null(False).to_numpy() for c in ("np_member", "measured"))


def epoch_pairs(data: Path, cfg, store, spectra) -> tuple[np.ndarray, list[dict]]:
    members, lists = train.training_lists(cfg)
    costs = ktrain.CostTables(store, spectra, None)
    ucfg = odata.unit_config(cfg)
    if ucfg.spectra_counts != (4., 1.) or not cfg.unit_epochs.is_integer() or cfg.unit_epochs <= 0:
        raise ValueError("the audited fit uses whole epochs and the registered sparse scan mixture")
    np_neg, measured = rival_flags(cfg, lists)
    isomer = data / "e2s/isomers"
    anchors = np.load(isomer / "anchors/own.npy", mmap_mode="r")
    flags = np.load(isomer / "flags.npy", mmap_mode="r")
    in_np = (anchors >= 0) & ((flags[np.maximum(anchors, 0)] & (COCONUT | LOTUS)) != 0)
    scan = pl.read_parquet(data / "corpus/spectra_store/meta.parquet", columns=["mol_id", "lib"])
    owner = scan["mol_id"].to_numpy()
    e180 = (scan["lib"] == "enveda-180").to_numpy()
    mass = pl.read_parquet(data / "corpus/structures.parquet", columns=["mol_id", "mass"]).sort("mol_id")["mass"].to_numpy()
    allowed = np.zeros(len(scan), bool)
    allowed[members.spec] = True
    # The native schedule fits its own two short NLL streams to set warmup and the EMA horizon.
    # Those draws use database forms and may not occur in the mixed training epochs.
    schedule = odata.nll_epoch_parts(cfg, members)
    union = np.unique(np.concatenate([ktrain.keys_of(row, scan) for row, scan, _, _ in schedule]))
    audit = []
    for epoch in range(int(cfg.unit_epochs)):
        items = odata.epoch_items(members, lists, costs, ucfg, epoch, cfg.likelihood)
        units = items["units"]
        _, solo_off, solo = items["solo"]
        draws = np.r_[units.spec, solo]
        if not allowed[draws].all():
            raise ValueError("an epoch used an acquisition outside the sealed positive fit")
        synth = int(e180[draws].sum())
        if synth / len(draws) > .25:
            raise ValueError(f"epoch {epoch} exceeds the 25% Enveda-180 draw ceiling")
        sources = owner[draws]
        scans_per_bag = np.r_[np.diff(units.spec_off), np.diff(solo_off)]
        if scans_per_bag.max() > 2 or scans_per_bag.min() < 1:
            raise ValueError(f"epoch {epoch} violates the one-to-two scan distribution")
        audit.append({"epoch": epoch + 1, "truth_acquisitions": len(draws),
                      "distinct_owners": len(np.unique(sources)), "synth_truth_acquisitions": synth,
                      "public_np_acquisitions": int((in_np[sources] & ~e180[draws]).sum()),
                      "heavy_public_np_acquisitions": int((in_np[sources] & ~e180[draws] & (mass[sources] >= 650)).sum()),
                      "singleton_bags": int((scans_per_bag == 1).sum()), "two_scan_bags": int((scans_per_bag == 2).sum()),
                      **within_unit(units, lists, np_neg, measured)})
        union = np.union1d(union, odata.epoch_keys(items, lists))
    return union, audit


def stage_missing(path: Path, missing: np.ndarray, store, spectra, cfg) -> dict:
    if not len(missing):
        return {"batches": 0, "fragment_peak_plan_pairs": 0}
    mol = (missing >> 32).astype(np.int64)
    spec = (missing & 0xFFFFFFFF).astype(np.int64)
    costs = Costs.of(store, spectra, mol, spec)
    ragged = RaggedShape.fit(costs, cfg.count_pairs, 1.0, cfg.row_len, cfg.chunk_len)
    ends = pack_instances(costs, ragged)
    pairs = int(costs.inst[:, INST_COSTS.index("pairs")].sum())
    del costs
    cols = CountCollator(store, spectra, CountShape(ragged))
    stage = np.lib.format.open_memmap(path / "count-batches.npy", mode="w+", dtype=np.uint8,
                                      shape=(len(ends), cols.nbytes))
    for i, (a, b) in enumerate(zip(np.r_[0, ends[:-1]], ends, strict=True)):
        stage[i].fill(0)
        cols(mol[a:b], spec[a:b], stage[i])
    stage.flush()
    np.save(path / "count-ends.npy", ends, allow_pickle=False)
    return {"batches": len(ends), "fragment_peak_plan_pairs": pairs,
            "shape": {name: int(value) if isinstance(value, np.integer) else value for name, value in asdict(ragged).items()},
            "buffer_bytes": int(stage.nbytes)}


def plan(data: Path, spec: Path, out: Path) -> None:
    cfg = recipe(spec)
    bound = train.fit_binding(cfg)
    base = Path(cfg.edges_base)
    base_meta = json.loads(base.with_suffix(".json").read_text())
    inherited = Path(base_meta["base"]).with_suffix(".json")
    parent = json.loads(inherited.read_text())
    packed = Path(cfg.groups) / "packed"
    if Path(parent["store"]).resolve() != packed.resolve() or parent["rows_id"] != train.rows_id(packed):
        raise ValueError("adjacent base counts refer to a different packed row layout")
    store, spectra = PackedStore(Path(cfg.groups) / "packed"), PackedSpectra.load(Path(cfg.groups) / "spectra")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".edge-plan-") as temp, usage.Scope() as scope:
        stage = Path(temp) / out.name
        stage.mkdir()
        keys, epochs = epoch_pairs(data, cfg, store, spectra)
        with np.load(base) as existing:
            have = existing["keys"]
            index = np.minimum(np.searchsorted(have, keys), len(have) - 1)
            found = have[index] == keys
            del have
            edges = existing["edges"][index[found]]
            hits, widest = int(existing["hits"]), int(existing["widest"])
        known, missing = stage / "known.npz", stage / "missing.npy"
        np.savez(known, keys=keys[found], edges=edges, hits=hits, widest=widest)
        missing_keys = keys[~found]
        np.save(missing, missing_keys, allow_pickle=False)
        stages = stage_missing(stage, missing_keys, store, spectra, cfg)
        names = ["known.npz", "missing.npy"]
        if stages["batches"]:
            names += ["count-ends.npy", "count-batches.npy"]
        summary = {"fit": bound, "recipe": receipt.file_digest(spec), "base": receipt.file_digest(base),
                   "base_receipts": [receipt.file_digest(p) for p in (base.with_suffix(".json"), inherited)],
                   "keys": len(keys), "cached_keys": int(found.sum()), "missing_keys": int((~found).sum()),
                   "hits": hits, "epochs": epochs, "count": stages,
                   "outputs": {name: receipt.file_digest(stage / name) for name in names},
                   "file_identity": {name: file_identity(stage / name) for name in names}}
        receipt.write(stage / "manifest.json", summary | {"usage": scope.report()})
        stage.rename(out)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("outputs", "epochs")}), flush=True)


class CountInputs:
    def __init__(self, roots: Path, manifest: dict, workers: int):
        for name in ("count-ends.npy", "count-batches.npy"):
            path = roots / name
            if file_identity(path) != manifest["file_identity"][name]:
                raise ValueError(f"{path}: staged count buffer changed")
        self.ends = np.load(roots / "count-ends.npy", allow_pickle=False)
        self.buffers = np.load(roots / "count-batches.npy", mmap_mode="r", allow_pickle=False)
        self.ring = BatchRing(np.full(len(self.ends), self.buffers.shape[1], np.int64),
                              self.fill, workers, torch.device("cuda"))

    def fill(self, i, out):
        np.copyto(out, self.buffers[i])

    def __len__(self):
        return len(self.ends)

    def __iter__(self):
        starts = np.r_[0, self.ends[:-1]]
        for i, buf in self.ring:
            yield int(starts[i]), int(self.ends[i]), buf


def count(spec: Path, root: Path) -> None:
    meta = json.loads((root / "manifest.json").read_text())
    if receipt.file_digest(spec) != meta["recipe"] or not meta["missing_keys"]:
        raise ValueError("this count requires a matching recipe and a nonempty staged pass")
    use_expandable_segments()
    use_blocking_sync()
    cfg = recipe(spec)
    if train.fit_binding(cfg) != meta["fit"]:
        raise ValueError("count targets a different audited fit")
    keys = np.load(signed(root / "missing.npy", meta["outputs"]["missing.npy"]), allow_pickle=False)
    shape = CountShape(RaggedShape(**meta["count"]["shape"]))
    loader = CountInputs(root, meta, workers=1)
    if (len(keys) != int(loader.ends[-1]) or np.any(np.diff(np.r_[0, loader.ends]) <= 0)
            or loader.buffers.shape != (len(loader.ends), shape.layout()[1])):
        raise ValueError("staged geometry dimensions differ from the plan")
    isotope = train.isotope_counter(torch.device("cuda"))
    edges, widest = ktrain.count_pass(shape, loader, len(keys), print, "fit", lambda v: isotope)
    if widest > meta["hits"]:
        raise ValueError(f"the new geometry widens the registered matching window to {widest}")
    output = root / "counted.npz"
    np.savez(output, keys=keys, edges=edges, widest=widest)
    receipt.write(root / "counted.json", {"plan": receipt.file_digest(root / "manifest.json"),
                                        "output": receipt.file_digest(output)})


def merge(spec: Path, root: Path) -> None:
    cfg = recipe(spec)
    plan_file = root / "manifest.json"
    meta = json.loads(plan_file.read_text())
    if meta["recipe"] != receipt.file_digest(spec) or meta["fit"] != train.fit_binding(cfg):
        raise ValueError("geometry bases do not match the audited fit recipe")
    with np.load(signed(root / "known.npz", meta["outputs"]["known.npz"])) as z:
        keys, edges, hits, widest = z["keys"], z["edges"], int(z["hits"]), int(z["widest"])
    if meta["missing_keys"]:
        seal = json.loads((root / "counted.json").read_text())
        if seal["plan"] != receipt.file_digest(plan_file):
            raise ValueError("geometry was counted on a different staged plan")
        missing = np.load(signed(root / "missing.npy", meta["outputs"]["missing.npy"]), allow_pickle=False)
        with np.load(signed(root / "counted.npz", seal["output"])) as z:
            if not np.array_equal(z["keys"], missing) or len(z["edges"]) != len(missing):
                raise ValueError("counted pair identities differ from the staged geometry")
            keys, edges = np.r_[keys, missing], np.r_[edges, z["edges"]]
            widest = max(widest, int(z["widest"]))
    order = np.argsort(keys)
    path = cfg.edges_path()
    np.savez(path, keys=keys[order], edges=edges[order], hits=hits, widest=widest)
    receipt.write(path.with_suffix(".json"), {"plan": receipt.file_digest(plan_file),
                  "store": str((Path(cfg.groups) / "packed").resolve()), "rows_id": train.rows_id(Path(cfg.groups) / "packed"),
                  "output": receipt.file_digest(path)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("plan", "count", "merge"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.stage == "plan":
        plan(args.data, args.recipe, args.out)
    elif args.stage == "count":
        count(args.recipe, args.out)
    else:
        merge(args.recipe, args.out)


if __name__ == "__main__":
    main()
