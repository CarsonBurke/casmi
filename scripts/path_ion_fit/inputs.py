"""Read the counted W1, H1 and NP500 candidate slates in bounded physical tiles.

A tile is an execution unit only. Scores and peak context bind to the signed
bag, candidate row and physical spectrum rather than the tile position.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import polars as pl
from torch import Tensor

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra, PackedStore, rows_id
from casmi.e2s.ktrain import CostTables
from casmi.forward.resident_data import sealed_stamp
from casmi.isoformer.eval import _pack_read_batches
from casmi.omni import data as odata
from casmi.omni.contracts import OmniShape
from casmi.omni.startup import STEP_CODEC, Steps, step_codec

WIDE = Path("tmp/iso_rag_20261125/wide-donors")
UNIFIED = Path("tmp/iso_unified_20261124")
VERIFIER = Path("tmp/verifier_20261122/np500")
V9 = Path("tmp/gemini_20261125/e2e_v9")
BAG_PANELS = ("w1", "np500-k128", "h1-k128")
TABLE_PANELS = ("np500-table", "np500-table_perm")
PANELS = (*BAG_PANELS, *TABLE_PANELS)
KEY = ("bag_id", "qid", "ik14")
CANDIDATE = (*KEY, "row", "formula", "key", "rank")


class EvalBatch(NamedTuple):
    shape: OmniShape
    buf: Tensor
    i_spec: np.ndarray
    cell_index: np.ndarray
    i_mol: np.ndarray


@dataclass
class EvalInput:
    panel: str
    rows: pl.DataFrame
    bags: pl.DataFrame
    read: odata.QueryReadSet
    shapes: tuple[OmniShape, ...]
    bucket: np.ndarray
    colls: tuple[odata.QueryReadCollator, ...]
    edges: np.ndarray
    adducts: tuple[str, ...]
    hits: int
    bindings: dict

    @property
    def store(self) -> PackedStore:
        return self.read.store

    @property
    def spectra(self) -> PackedSpectra:
        return self.read.spectra

    def __len__(self) -> int:
        return len(self.bucket)

    def expected_edges(self, i: int) -> np.ndarray:
        lo, hi = self.read.instances(i)
        return self.edges[lo:hi]

    def batch(self, i: int, out: np.ndarray | None = None) -> EvalBatch:
        """Return CPU buffer and the exact compact global ordinals for valid instances.

        For valid instance j, cell_index[j] indexes rows' cell_index and
        i_spec[j] gives its immutable packed spectrum row. The packed
        spectrum off array recovers the kept peak ordinals, including peaks
        without an ion match. Padded instances never appear in these arrays.
        """
        bi = int(self.bucket[i])
        lo, hi = self.read.instances(i)
        buf = self.colls[bi](self.read, i, out=out)["buf"]
        return EvalBatch(self.shapes[bi], buf, self.read.i_spec[lo:hi],
                         self.read.i_cell[lo:hi], self.read.i_mol[lo:hi])


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _bind(path: Path, bindings: dict, expected: dict | str | None = None) -> Path:
    path = path.resolve()
    name = str(path)
    if name not in bindings:
        bindings[name] = receipt.file_digest(path)
    digest = bindings[name]
    if expected is not None and expected != (digest["sha256"] if isinstance(expected, str) else digest):
        raise ValueError(f"frozen input changed: {path}")
    return path


def _bag_inputs(data: Path, panel: str, bindings: dict):
    wide = data / WIDE / f"{panel}-input"
    native = data / UNIFIED / "scorer-input-v2" / panel
    slate = data / UNIFIED / "eval" / panel
    seal = _read(_bind(wide / "input.json", bindings))
    if seal["format"] != "iso-rag-input-v1":
        raise ValueError("unknown signed evaluation input")
    evidence = _read(_bind(native / "evidence.json", bindings, seal["native_evidence"]))
    config = _read(_bind(slate / "eval.json", bindings, evidence["slate"]))
    registered = pl.read_parquet(
        _bind(slate / "bags.parquet", bindings, config["outputs"]["bags.parquet"]),
        columns=["bag_id", "qid", "spectra", "variant"],
    )

    def signed(role, columns):
        ref = seal["tables"][role]
        return pl.read_parquet(_bind(wide / ref["path"], bindings, ref["digest"]), columns=columns)

    bags = signed("bags", ["bag_id", "spectra"])
    if not bags.sort("bag_id").equals(registered.select("bag_id", "spectra").sort("bag_id")):
        raise ValueError(f"{panel} changed the signed physical acquisitions")
    bags = registered.filter(pl.col("variant") == "primary").drop("variant")
    rows = signed("candidates", [*CANDIDATE, "ok"]).filter("ok")
    rows = rows.join(bags.select("bag_id", "qid"), on=["bag_id", "qid"], how="semi")

    # Verify both the original counted files and their optional read-view
    # projection. Existing stamps avoid hashing gigabytes of read-only arrays.
    source = Path(evidence["table"])
    for name, stamp in evidence["table_files"].items():
        if sealed_stamp(source / name) != stamp:
            raise ValueError(f"signed packed evaluation evidence changed: {source / name}")
    physical = wide / seal["native_table"]
    graph = seal["stores"]["graph"]
    _bind(wide / graph["path"] / "packed.json", bindings, graph["files"]["packed.json"])
    phys_arrays = [n for n in evidence["table_files"] if n.startswith(("packed/", "spectra/"))
                   and n != "packed/packed.json"]
    for name in (*phys_arrays, "table.parquet", "queries.parquet", "edges.npz"):
        if (source / name).resolve() != (physical / name).resolve():
            raise ValueError(f"evaluation read view changed its physical records: {physical / name}")
    built = _read(_bind(physical / "build.json", bindings))
    if built.get("rows_id") != rows_id(physical / "packed"):
        raise ValueError(f"{panel} changed the drawing-row generation")
    cp = _read(_bind(physical / "edges.npz", bindings, evidence["edges"]).parent / "count.json")
    _bind(source / "build.json", bindings, cp["basis"]["build"])
    _bind(source / "count.json", bindings)
    return physical, bags, rows, built, cp


def _topk_inputs(data: Path, panel: str, bindings: dict):
    table_name = panel.removeprefix("np500-")
    folder = data / VERIFIER / table_name
    built = _read(_bind(folder / "build.json", bindings))
    count = _read(_bind(folder / "count.json", bindings))
    _bind(folder / "build.json", bindings, count["basis"]["build"])
    _bind(folder / "edges.npz", bindings, count.get("output"))
    _bind(folder / "packed" / "packed.json", bindings)
    if built.get("rows_id") != rows_id(folder / "packed"):
        raise ValueError(f"{panel} changed the drawing-row generation")
    proposal_proof = _read(_bind(folder / "scores" / "kin2.json", bindings))
    if proposal_proof["tables_read_together"] != [str(folder.resolve())]:
        raise ValueError(f"{panel} nomination belongs to another acquisition table")
    raw = pl.scan_parquet(_bind(folder / "table.parquet", bindings)).select("qid", "ik14", "formula", "row", "ok", "pool")
    prop = pl.scan_parquet(_bind(folder / "scores" / "kin2.parquet", bindings)).select("qid", "ik14", "score")
    # Match score_table's proposal ordering exactly, including null/tie policy.
    chosen = (raw.filter(pl.col("pool") == "db")
              .join(prop, on=["qid", "ik14"], how="left", maintain_order="left", validate="1:1")
              .with_columns(rank=pl.col("score").fill_nan(-1e9).fill_null(-1e9).rank(
                  method="ordinal", descending=True).over("qid"))
              .filter(pl.col("rank").le(64) & pl.col("ok"))
              .select("qid", "ik14", "formula", "row", "rank").collect())
    frozen = (pl.scan_parquet(_bind(data / V9 / f"np500-{table_name}-k64.parquet", bindings))
              .filter(pl.col("scored_by_iso")).select("qid", "ik14").collect())
    if chosen.height != frozen.height or chosen.join(frozen, on=["qid", "ik14"], how="anti").height:
        raise ValueError(f"{panel} candidate selection differs from the frozen K64 permutation gate")
    bags = pl.read_parquet(_bind(folder / "queries.parquet", bindings), columns=["qid", "spectra"])
    bags = bags.with_columns(bag_id=pl.col("qid")).select("bag_id", "qid", "spectra")
    mols = data / "tmp/simdata_20261124/np500-native/panel.parquet"
    keys = pl.scan_parquet(_bind(mols, bindings)).select("qid", "ik14", key="mkey").join(
        chosen.select("qid", "ik14").lazy(), on=["qid", "ik14"], how="semi").unique().collect()
    rows = chosen.join(keys, on=["qid", "ik14"], how="left", validate="1:1", maintain_order="left")
    rows = rows.with_columns(bag_id=pl.col("qid"))
    return folder, bags, rows, built, count


def _cells(rows, bags, kept, path_counts, cands, eval_pairs, max_inst) -> odata.QueryCells:
    """Partition only oversize tiles and retain the full physical cartesian product."""
    if bags["bag_id"].n_unique() != bags.height or rows.select(KEY).n_unique() != rows.height:
        raise ValueError("evaluation bag or candidate repeats a signed key")
    if rows["key"].null_count() or rows["row"].lt(0).any():
        raise ValueError("unbound metric key or physical row in evaluation")
    owners = rows.group_by("bag_id", maintain_order=True).agg("cell_index")
    used = (owners.join(bags, on="bag_id", how="left", validate="1:1")
            .with_columns(scans=pl.col("spectra").list.len(), cands=pl.col("cell_index").list.len())
            .sort("scans", "cands", "bag_id"))
    cell, query, spectrum, offsets = [], [], [], [0]
    row = rows["row"].to_numpy()

    def append(cs, sp):
        cell.append(cs)
        query.append(np.full(len(cs), len(spectrum), np.int64))
        spectrum.append(sp)
        offsets.append(offsets[-1] + len(sp))

    for ix, sp in used.select("cell_index", "spectra").iter_rows():
        if not sp or min(sp) < 0 or max(sp) >= len(kept) or len(set(sp)) != len(sp):
            raise ValueError("an admitted evaluation bag has invalid physical scans")
        spec = np.sort(np.asarray(sp, dtype=np.int64))
        cells = np.asarray(ix, dtype=np.int64)
        counts = path_counts[row[cells]]
        tile_mass = np.add.reduceat(counts, np.arange(0, len(cells), cands))
        if tile_mass.max() * len(spec) <= eval_pairs and min(cands, len(cells)) * len(spec) <= max_inst:
            append(cells, spec)
            continue
        # QueryReadSet's packer treats a unit as indivisible. Physical rows
        # can be split by scans because the comparative reader sees the
        # reconstructed complete bag after scoring, using cell and scan IDs.
        start = 0
        while start < len(cells):
            stop = min(len(cells), start + cands, start + max_inst)
            mass = np.cumsum(counts[start:stop])
            width = int(np.searchsorted(mass, eval_pairs, side="right"))
            if not width:
                raise ValueError("one candidate on one scan exceeds the evaluation path cap")
            size = min(max_inst // width, eval_pairs // max(1, int(mass[width - 1])))
            for i in range(0, len(spec), size):
                append(cells[start:start + width], spec[i:i + size])
            start += width
    flat_spec = np.concatenate(spectrum)
    if not kept[flat_spec].all():
        raise ValueError("an evaluation bag uses a scan outside the packed retained set")
    cell_id = np.concatenate(cell)
    return odata.QueryCells(cell_id, np.concatenate(query), row[cell_id], np.array(offsets), flat_spec)


def open_eval(
    panel: str, *, data: Path = Path("data"), cands: int = 8, max_units: int = 8,
    eval_pairs: int = 240_000, max_inst: int = 512,
) -> EvalInput:
    """Prepare immutable count-backed inference batches. Does not use CUDA."""
    if panel not in PANELS:
        raise ValueError(f"unknown evaluation panel: {panel}")
    bindings: dict[str, dict] = {}
    load = _bag_inputs if panel in BAG_PANELS else _topk_inputs
    if min(cands, max_units, eval_pairs, max_inst) <= 0:
        raise ValueError("evaluation tiling capacities must be positive")
    folder, bags, rows, built, count = load(data, panel, bindings)
    rows = (rows.select(*CANDIDATE).sort("bag_id", "rank", "ik14")
            .with_row_index("cell_index").with_columns(panel=pl.lit(panel)))
    store = PackedStore(folder / "packed")
    spectra = PackedSpectra.load(folder / "spectra")
    raw_path = folder / "raw_peaks.npy"
    raw = np.load(raw_path, mmap_mode="r") if raw_path.exists() else odata.store_peak_counts(spectra, Path(built["store"]))
    if not len(rows) or rows["row"].max() >= len(store.atom_off) - 1:
        raise ValueError(f"{panel} has no valid evaluation drawings or has an out-of-bounds row")
    costs = CostTables(store, spectra, folder / "edges.npz")
    cells = _cells(rows, bags, spectra.kept, costs.frags, cands, eval_pairs, max_inst)
    read = odata.QueryReadSet(panel, store, spectra, cells, cands=cands)
    exact = costs.instance_edges(read.i_mol, read.i_spec)
    if exact is None:
        raise ValueError(f"{panel} lacks a native edge count for an evaluation instance")
    shapes, bucket = _pack_read_batches(read, costs, cands=cands, max_units=max_units,
                                      eval_pairs=eval_pairs, max_inst=max_inst, edge_counts=exact)
    colls = tuple(odata.QueryReadCollator(store, spectra, shape, raw_peaks=raw) for shape in shapes)
    if not 0 < count["widest"] <= 32:
        raise ValueError(f"{panel} has an unsupported native hit width")
    return EvalInput(panel, rows, bags, read, shapes, bucket, colls, exact, tuple(count["basis"]["adducts"]),
                     int(count["widest"]), bindings)


@dataclass
class StagedEval:
    """Prepacked buffers with the same physical instance ABI as EvalInput."""

    panel: str
    rows: pl.DataFrame
    bags: pl.DataFrame
    spectra: PackedSpectra
    shapes: tuple[OmniShape, ...]
    bucket: np.ndarray
    steps: Steps
    inst_off: np.ndarray
    i_spec: np.ndarray
    cell_index: np.ndarray
    i_mol: np.ndarray
    edges: np.ndarray
    adducts: tuple[str, ...]
    hits: int
    bindings: dict

    def __len__(self) -> int:
        return len(self.bucket)

    def expected_edges(self, i: int) -> np.ndarray:
        return self.edges[self.inst_off[i]:self.inst_off[i + 1]]

    def batch(self, i: int) -> EvalBatch:
        bi = int(self.bucket[i])
        s = slice(self.inst_off[i], self.inst_off[i + 1])
        return EvalBatch(self.shapes[bi], self.steps.load(i, int(self.steps.nbytes[i])),
                         self.i_spec[s], self.cell_index[s], self.i_mol[s])


def open_staged(path: Path) -> StagedEval:
    """Open a completed CPU stage. Validates its seal without reading every compressed byte."""
    manifest = _read(path / "manifest.json")
    if manifest["format"] != "path-ion-eval-input-v1" or manifest["codec"] != list(STEP_CODEC):
        raise ValueError(f"{path} is not a compatible PathIon evaluation stage")
    mapping_names = ("i_spec", "cell_index", "i_mol", "edges")
    required = {"steps.bin", "index.npz", "rows.parquet", "bags.parquet", *(f"{n}.npy" for n in mapping_names)}
    if set(manifest["outputs"]) != required:
        raise ValueError("evaluation stage seal does not bind its complete inventory")
    for name, stamp in manifest["outputs"].items():
        if sealed_stamp(path / name) != stamp:
            raise ValueError(f"staged evaluation file changed: {path / name}")
    spectrum_path = Path(manifest["spectra"])
    for name, stamp in manifest["spectra_stamps"].items():
        if sealed_stamp(spectrum_path / name) != stamp:
            raise ValueError(f"staged evaluation spectrum changed: {spectrum_path / name}")
    shapes = tuple(OmniShape(**sh) for sh in manifest["shapes"])
    with np.load(path / "index.npz", allow_pickle=False) as index:
        offsets, bucket, sizes, inst_off = (index[k] for k in ("offsets", "bucket", "sizes", "inst_off"))
    if (len(bucket) == 0 or bucket.min() < 0 or bucket.max() >= len(shapes)
            or len(offsets) != len(bucket) + 1 or offsets[0] != 0 or (np.diff(offsets) <= 0).any()
            or offsets[-1] != (path / "steps.bin").stat().st_size):
        raise ValueError("evaluation stage byte index is invalid")
    steps = Steps(path, 0, len(bucket), offsets, bucket, sizes)
    shape_bytes = np.array([shape.layout()[1] for shape in shapes])
    if not np.array_equal(sizes, shape_bytes[bucket]):
        raise ValueError("evaluation stage index does not match its static shapes")
    maps = tuple(np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                 for name in mapping_names)
    if (len(inst_off) != len(bucket) + 1 or inst_off[0] != 0 or (np.diff(inst_off) <= 0).any()
            or any(len(x) != inst_off[-1] for x in maps)):
        raise ValueError("evaluation stage index does not match its physical instance mapping")
    return StagedEval(manifest["panel"], pl.read_parquet(path / "rows.parquet"),
                      pl.read_parquet(path / "bags.parquet"), PackedSpectra.load(spectrum_path), shapes,
                      bucket, steps, inst_off, *maps, tuple(manifest["adducts"]), manifest["hits"],
                      manifest["bindings"] | {str(path / "manifest.json"): receipt.file_digest(path / "manifest.json")})


def _stage_panel(out: Path, src: EvalInput, config: dict):
    workers = max(1, grant() - 1)
    t0 = time.monotonic()
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temp, usage.Scope() as scope:
        path = Path(temp)
        n = len(src)
        offsets = np.empty(n + 1, dtype=np.int64)
        offsets[0] = 0
        sizes = np.empty(n, dtype=np.int64)
        inst_off = src.read.item_off[np.r_[0, src.read.ends]]

        def compress(i):
            buf = src.batch(i).buf.numpy()
            return buf.nbytes, step_codec().compress(buf, asbytes=True)

        with (path / "steps.bin").open("wb") as f, ThreadPoolExecutor(max_workers=workers) as pool:
            # A slow physical tile may delay the next write. Limit queued
            # buffers and keep them in instance order without a full cache.
            width = 2 * workers
            for start in range(0, n, width):
                for i, (nbytes, blob) in enumerate(pool.map(compress, range(start, min(start + width, n))), start):
                    sizes[i] = nbytes
                    f.write(blob)
                    offsets[i + 1] = offsets[i] + len(blob)
        for name, x in (("i_spec", src.read.i_spec), ("cell_index", src.read.i_cell),
                        ("i_mol", src.read.i_mol), ("edges", src.edges)):
            np.save(path / f"{name}.npy", x, allow_pickle=False)
        np.savez(path / "index.npz", offsets=offsets, bucket=src.bucket, sizes=sizes, inst_off=inst_off)
        src.rows.write_parquet(path / "rows.parquet")
        src.bags.write_parquet(path / "bags.parquet")
        spectrum_path = (src.store.path.parent / "spectra").resolve()
        manifest = {
            "format": "path-ion-eval-input-v1",
            "panel": src.panel,
            "codec": list(STEP_CODEC),
            "tiling": config,
            "shapes": [asdict(shape) for shape in src.shapes],
            "adducts": src.adducts,
            "hits": src.hits,
            "bindings": src.bindings,
            "spectra": str(spectrum_path),
            "spectra_stamps": {file.name: sealed_stamp(file) for file in spectrum_path.glob("*.npy")},
            "outputs": {file.name: sealed_stamp(file) for file in path.iterdir()},
            "counts": {"bags": src.bags.height, "candidates": src.rows.height,
                       "instances": len(src.read.i_spec), "batches": n, "edges": int(src.edges.sum())},
            "storage": {"uncompressed": int(sizes.sum()), "compressed": int(offsets[-1])},
            "seconds": time.monotonic() - t0,
            "usage": scope.report(),
        }
        receipt.write(path / "manifest.json", manifest)
        path.rename(out)
    print(json.dumps({src.panel: {k: manifest[k] for k in ("counts", "storage", "seconds", "usage")}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--panel", choices=PANELS, action="append", required=True)
    parser.add_argument("--cands", type=int, default=8)
    parser.add_argument("--max-units", type=int, default=8)
    parser.add_argument("--eval-pairs", type=int, default=450_000)
    parser.add_argument("--max-inst", type=int, default=512)
    args = parser.parse_args()
    config = {k: getattr(args, k) for k in ("cands", "max_units", "eval_pairs", "max_inst")}
    args.out.mkdir(parents=True, exist_ok=True)
    for panel in args.panel:
        path = args.out / panel
        if path.exists():
            if _read(path / "manifest.json")["tiling"] != config:
                raise ValueError(f"{path} already holds a different evaluation profile")
            open_staged(path)
            continue
        src = open_eval(panel, data=args.data, **config)
        print(json.dumps({panel: {"bags": src.bags.height, "candidates": src.rows.height, "batches": len(src),
                                  "max_paths": max(sh.pairs for sh in src.shapes),
                                  "max_host_mib": max(sh.layout()[1] / 2**20 for sh in src.shapes)}}), flush=True)
        _stage_panel(path, src, config)


if __name__ == "__main__":
    main()
