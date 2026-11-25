"""Stage and bind only missing IsoUnified kinetic edge counts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import receipt, usage
from casmi.e2s.kpack import CountShape, PackedSpectra, PackedStore, RaggedShape
from casmi.e2s.ktrain import KConfig, count_pass
from casmi.omni.startup import file_identity
from scripts.analog_ctx.coverage import checked
from scripts.omni_np.edges import CountInputs, stage_missing


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def project_counts(missing: np.ndarray, known: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(known) != len(values) or len(known) == 0:
        raise ValueError("invalid archive count shape")
    at = np.searchsorted(known, missing).clip(max=len(known) - 1)
    found = known[at] == missing
    return found, values[at[found]]


def verify_vectors(keys: np.ndarray, values: np.ndarray) -> None:
    if (keys.ndim != 1 or keys.shape != values.shape or keys.dtype.kind not in "iu"
            or values.dtype.kind not in "iu" or (keys[1:] <= keys[:-1]).any() or (values < 0).any()):
        raise ValueError("invalid edge count vectors")


def plan(pack: Path, stage2: Path, out: Path) -> dict:
    from casmi.e2s.kpack import rows_id

    mp = pack / "manifest.json"
    roster = read(mp)
    outputs = roster["outputs"]
    missing = np.load(checked(pack / "missing_edges.npy", outputs["missing_edges.npy"]), allow_pickle=False)
    with np.load(checked(pack / "known_edges.npz", outputs["known_edges.npz"]), allow_pickle=False) as old:
        known, counts = old["keys"], old["edges"]
    verify_vectors(known, counts)
    identity = roster["stores"]["packed_meta"]["rows_id"]
    packed = Path(roster["stores"]["packed"])
    if rows_id(packed) != identity:
        raise ValueError("the stage3 packed store changed after signing")
    checked(packed / "packed.json", roster["inputs"]["packed_graph"])
    provenance = read(stage2.with_suffix(".json"))
    # The signed Stage 2 reference has a historical snapshot path. Validate its physical row generation
    # against the retained base edge-count receipt before borrowing any of its values.
    base = Path(provenance["base"])
    parent = Path(roster["stores"].get("parent_packed", packed))
    prefix = read(parent / "packed.json")["molecules"]
    if binding := roster["inputs"].get("edit_extension"):
        extension = read(checked(packed.parent / "manifest.json", binding))
        if ({f.name: file_identity(f) for f in packed.iterdir() if f.is_file()} != extension["packed_files"]
                or {f.name: file_identity(f) for f in parent.iterdir() if f.is_file()} != extension["physical_prefix"]):
            raise ValueError("the inherited or extended graph files changed")
    base_info = read(parent.parent / base.with_suffix(".json").name)
    if base_info["rows_id"] != identity or base.name != "edges_m2.npz":
        raise ValueError("Stage 2 geometry belongs to a different packed store generation")
    with np.load(stage2, allow_pickle=False) as old:
        archived = old["keys"]
        values = old["edges"]
        verify_vectors(archived, values)
        if len(archived) != provenance["total_counted"]:
            raise ValueError("Stage 2 geometry row count differs from the registered artifact")
        end = np.searchsorted(archived, np.int64(prefix) << 32)
        mask, borrowed = project_counts(missing, archived[:end], values[:end])
        # Measure a common subset for exact same-model edge count semantics.
        probe = known[::97]
        overlap, same = project_counts(probe, archived[:end], values[:end])
        if overlap.any() and not np.array_equal(same, counts[::97][overlap]):
            raise ValueError("the two caches disagree on overlapping kinetic edge counts")
        hits, widest = int(old["hits"]), int(old["widest"])
    del archived, values
    order = np.argsort(np.r_[known, missing[mask]])
    np.savez(out / "known.npz", keys=np.r_[known, missing[mask]][order],
             edges=np.r_[counts, borrowed][order], widest=widest, hits=hits)
    np.save(out / "missing.npy", missing[~mask], allow_pickle=False)
    store, spectra = PackedStore(packed), PackedSpectra.load(Path(roster["stores"]["spectra"]))
    staged = stage_missing(out, missing[~mask], store, spectra, KConfig(count_pairs=1_500_000))
    names = [p for p in out.iterdir()]
    return {"format": "iso-unified-edge-plan-v1", "roster": receipt.file_digest(mp), "rows_id": identity,
            "stage2": receipt.file_digest(stage2), "missing_keys": int((~mask).sum()), "inherited": len(known),
            "borrowed": int(mask.sum()), "hits": hits, "count": staged,
            "outputs": {p.name: receipt.file_digest(p) for p in names},
            "file_identity": {p.name: file_identity(p) for p in names},
            "sources": receipt.source_digests()}


def count(root: Path) -> dict:
    import torch

    from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
    from casmi.omni.train import isotope_counter

    meta = read(root / "manifest.json")
    keys = np.load(checked(root / "missing.npy", meta["outputs"]["missing.npy"]), allow_pickle=False)
    if not len(keys):
        raise ValueError("no new edge counts required")
    use_expandable_segments()
    use_blocking_sync()
    shape = CountShape(RaggedShape(**meta["count"]["shape"]))
    loader = CountInputs(root, meta, workers=1)
    if int(loader.ends[-1]) != len(keys) or loader.buffers.shape != (len(loader.ends), shape.layout()[1]):
        raise ValueError("staged geometry dimensions differ from the physical keys")
    isotope = isotope_counter(torch.device("cuda"))
    edges, widest = count_pass(shape, loader, len(keys), print, "stage3", lambda _: isotope)
    if widest > meta["hits"]:
        raise ValueError(f"the new geometry needs a wider match window ({widest})")
    out = root / "counted.npz"
    np.savez(out, keys=keys, edges=edges, widest=widest)
    return {"plan": receipt.file_digest(root / "manifest.json"), "output": receipt.file_digest(out),
            "cuda_allocated_peak": torch.cuda.max_memory_allocated()}


def merge(root: Path, pack: Path) -> dict:
    manifest = root / "manifest.json"
    meta = read(manifest)
    if receipt.file_digest(pack / "manifest.json") != meta["roster"]:
        raise ValueError("geometry cannot be merged into another roster")
    with np.load(checked(root / "known.npz", meta["outputs"]["known.npz"]), allow_pickle=False) as old:
        keys, edges, widest = old["keys"], old["edges"], int(old["widest"])
    verify_vectors(keys, edges)
    if meta["missing_keys"]:
        counted = read(root / "counted.json")
        if counted["plan"] != receipt.file_digest(manifest):
            raise ValueError("computed edges address another Stage 3 plan")
        with np.load(checked(root / "counted.npz", counted["output"]), allow_pickle=False) as data:
            missing = np.load(checked(root / "missing.npy", meta["outputs"]["missing.npy"]), allow_pickle=False)
            if not np.array_equal(missing, data["keys"]):
                raise ValueError("missing pair identity changed at count time")
            verify_vectors(data["keys"], data["edges"])
            keys, edges = np.r_[keys, missing], np.r_[edges, data["edges"]]
            widest = max(widest, int(data["widest"]))
    order = np.argsort(keys)
    if (np.diff(keys[order]) <= 0).any() or len(keys) != read(pack / "manifest.json")["stats"]["edge_plan"]["pairs"]:
        raise ValueError("edge counts fail the signed physical pair count or uniqueness")
    out = pack / "edges.npz"
    tmp = out.with_name(".edges.npz")
    np.savez(tmp, keys=keys[order], edges=edges[order], hits=meta["hits"], widest=widest)
    tmp.replace(out)
    return {"roster": meta["roster"], "plan": receipt.file_digest(manifest), "rows_id": meta["rows_id"],
            "output": receipt.file_digest(out), "keys": len(keys), "widest": widest}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("plan", "count", "merge"))
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--stage2", type=Path, default=Path("data/tmp/gemini_20261124/stage2/edges_s2.npz"))
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    root = args.root
    if args.phase == "plan":
        root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root.parent, prefix=".s3-edges-") as temp:
            work = Path(temp) / "plan"
            work.mkdir()
            with usage.Scope() as scope:
                result = plan(args.pack, args.stage2, work)
            result["usage"] = scope.report()
            receipt.write(work / "manifest.json", result)
            work.rename(root)
    else:
        with usage.Scope() as scope:
            result = count(root) if args.phase == "count" else merge(root, args.pack)
        result["usage"] = scope.report()
        target = root / "counted.json" if args.phase == "count" else args.pack / "edges.json"
        receipt.write(target, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("outputs", "file_identity", "sources")}), flush=True)


if __name__ == "__main__":
    main()
