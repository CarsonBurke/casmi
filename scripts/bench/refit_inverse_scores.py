"""Stage and read clean W1 inverse scores on signed physical donor rows."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.spectra import SpectrumStore
from scripts.bench.incumbent_blocks import WORKER_ARRAYS, save_block
from scripts.bench.refit_reference import checked

IDENTITY = ("qid", "ik14", "smiles")
LAYOUT = ("cross_peaks", "fragment_cuts", "fragment_alternatives")
_packed = None
_block_item = None


def partition(queries: Path, roster: Path, maximum: int) -> list[dict]:
    """Split the physical stream by actual candidate–spectrum pair counts."""
    scans = pl.scan_parquet(queries).select("qid", pl.col("spectra").list.len().alias("scans"))
    counts = (pl.scan_parquet(roster).group_by("qid", maintain_order=True).len()
              .join(scans, on="qid", how="left", maintain_order="left", validate="m:1").collect())
    if counts.is_empty():
        return []
    if not counts["qid"].is_sorted() or counts["scans"].null_count() or not counts["scans"].min():
        raise ValueError("the physical roster must be sorted and every query must have an acquisition")
    chunks = []
    pos = start = pairs = 0
    for rows, scans in counts.select("len", "scans").iter_rows():
        while rows:
            capacity = (maximum - pairs) // scans
            if not capacity:
                chunks.append({"start": start, "stop": pos, "pairs": pairs})
                start, pairs = pos, 0
                capacity = maximum // scans
                if not capacity:
                    raise ValueError("one candidate bag exceeds the pair limit")
            take = min(rows, capacity)
            pos += take
            rows -= take
            pairs += scans * take
    if start < pos:
        chunks.append({"start": start, "stop": pos, "pairs": pairs})
    return chunks


def worker_init(out: Path, layout: dict, bounds: list, cache_generation: dict, random_cache_reads: bool = False,
                compact_cache_reads: bool = False) -> None:
    from casmi.cache import random_access
    from casmi.inverse import score

    global _packed, _block_item
    _packed = out
    dataset = score.JointBlocks.__new__(score.JointBlocks)
    for name in WORKER_ARRAYS:
        setattr(dataset, name, np.load(out / f"{name}.npy", mmap_mode="c"))
    fp, graph = score.fp_cache(), score.graph_cache()
    if (fp.generation(), graph.generation()) != (cache_generation["fp"], cache_generation["graph"]):
        raise ValueError("the inverse cache generation changed before collation")
    dataset.fps, dataset.graphs = score.FingerprintStore.cached(fp), score.GraphStore.cached(graph)
    if random_cache_reads:
        for records in (dataset.fps.idx, dataset.fps.val, dataset.graphs.data):
            random_access(records)
    dataset.shape = score.InverseShape(**layout["shape"])
    dataset.blocks = bounds
    for key in (*LAYOUT, "n_formulas"):
        setattr(dataset, key, layout[key])
    dataset.match_windows = score.fragment_windows(dataset.query_mz, dataset.query_n, dataset.spec_deltas)
    _block_item = partial(compact_block, dataset) if compact_cache_reads else dataset.__getitem__


def compact_block(dataset, block: int) -> dict:
    """Read each selected record once in its own cache order, then run native collation."""
    lo, hi = dataset.blocks[block]
    candidates = dataset.order[lo:hi]
    fp_ids, local_fp = np.unique(dataset.fp_row[candidates], return_inverse=True)
    graph_ids, local_graph = np.unique(dataset.graph_row[candidates], return_inverse=True)
    fingerprints = dataset.fps.gather(fp_ids)
    fp_offsets = np.r_[0, np.cumsum(dataset.fps.lengths(fp_ids))]
    local = copy(dataset)
    local.fps = type(dataset.fps)(fingerprints.idx, fingerprints.val, fp_offsets)
    local.graphs = type(dataset.graphs)(*dataset.graphs.gather(graph_ids))
    local.fp_row, local.graph_row = local_fp, local_graph
    local.spec_lo, local.spec_hi = dataset.spec_lo[candidates], dataset.spec_hi[candidates]
    local.formula_id = dataset.formula_id[candidates]
    local.order = np.arange(len(candidates))
    local.blocks = [(0, len(candidates))]
    item = local[0]
    item["index"] = block
    item["cand"] = item["cand"].new_tensor(candidates)
    return item


def pack_block(block: int) -> dict:
    start = perf_counter()
    item = _block_item(block)
    item["chunks"] = [(data, int(n)) for data, n in item["chunks"]]
    path = _packed / "blocks" / f"{block:06d}.pt"
    collated = perf_counter()
    output = save_block(item, path)
    written = perf_counter()
    counters = {}
    if Path("/proc/self/io").is_file():
        for key, value in (line.split(":", 1) for line in Path("/proc/self/io").read_text().splitlines()):
            if key in {"read_bytes", "write_bytes"}:
                counters[key] = int(value)
    return {"block": block, "pairs": len(item["pair_cand"]), **output, "worker": usage.process() | counters,
            "collate_s": collated - start, "write_s": written - collated}


def prepare(queries: Path, roster: Path | None, spectra: SpectrumStore, config: dict, part: dict, out: Path, workers: int,
            fixture: bool = False, *, candidates: pl.DataFrame | None = None,
            maximum_block_pairs: int | None = None, random_cache_reads: bool = False,
            compact_cache_reads: bool = False) -> dict:
    from casmi.cache import KeyIndex
    from casmi.inverse import score
    from scripts.bench.incumbent_replay import ordered_lookup

    KeyIndex.lookup = ordered_lookup
    if fixture:
        score.MOL_CHUNK, score.GRAPH_ROWS, score.MOL_ENTRIES, score.BLOCK_CANDS = 8, 8, 4096, 64
    cands = candidates
    if cands is None:
        if roster is None:
            raise ValueError("the inverse pack requires roster rows")
        cands = (pl.scan_parquet(roster).select(*IDENTITY, "formula")
                 .slice(part["start"], part["stop"] - part["start"]).collect())
    if len(cands) != part["stop"] - part["start"]:
        raise ValueError("the inverse candidates differ from the physical part size")
    donor = pl.read_parquet(queries).join(cands.select("qid").unique(), on="qid", how="semi").sort("qid")
    q = donor.select("qid", "spectra").explode("spectra", empty_as_null=False).with_row_index("row")
    spec_ids = q["spectra"].to_numpy()
    span = q.group_by("qid").agg(pl.col("row").min().alias("lo"), (pl.col("row").max() + 1).alias("hi"))
    spans = cands.select("qid").join(span, on="qid", how="left", maintain_order="left")
    pairs = spans.select((pl.col("hi") - pl.col("lo")).sum()).item()
    if spans["lo"].null_count() or not cands["qid"].is_sorted() or pairs != part["pairs"]:
        raise ValueError("the inverse plan no longer matches the physical roster")
    cfg = score.InverseConfig(**config["model"])
    if cfg.mol_tower != "graph" or not cfg.cross_peaks or not cfg.fragment_cuts:
        raise ValueError("a W1 inverse plan requires the graph, cross and fragment heads")
    adduct = spectra.adduct_id[spec_ids]
    if (adduct < 0).any():
        raise ValueError("an inverse donor scan has an unsupported adduct")
    deltas = np.stack([score.ion_deltas(int(spectra.adducts.charge[a]), float(spectra.adducts.carrier_mass[a])) for a in adduct])
    mzs = []
    for sid in spec_ids:
        mz, inten = score.spectrum_peaks(spectra, int(sid), config["max_peaks"])
        mzs.append(mz[score.cross_top(inten, cfg.cross_peaks)])
    fp, graph = score.fp_cache(), score.graph_cache()
    rows = score.featurise.ensure(cands["smiles"], {"fp": fp, "molgraph": graph}, workers=workers)
    fp_rows, graph_rows = rows["fp"], rows["molgraph"]
    generations = {"fp": fp.generation(), "graph": graph.generation()}
    mapped = fp_rows, graph_rows, score.FingerprintStore.cached(fp), score.GraphStore.cached(graph)
    ds = score.JointBlocks(cands, spans["lo"].to_numpy(), spans["hi"].to_numpy(), mzs, deltas,
                           spectra.precursor_mz[spec_ids], *(getattr(cfg, k) for k in LAYOUT),
                           mapped=mapped, prepare_windows=False)
    if maximum_block_pairs is not None:
        ds.blocks = block_bounds((ds.spec_hi - ds.spec_lo)[ds.order], score.BLOCK_CANDS, maximum_block_pairs)
    for name in (*WORKER_ARRAYS, "ann"):
        np.save(out / f"{name}.npy", getattr(ds, name), allow_pickle=False)
    np.save(out / "spec-ids.npy", spec_ids, allow_pickle=False)
    identity = (*IDENTITY, "isomer_row") if "isomer_row" in cands.columns else IDENTITY
    cands.select(identity).write_parquet(out / "candidates.parquet")
    (out / "blocks").mkdir()
    layout = {k: getattr(ds, k) for k in (*LAYOUT, "n_formulas")} | {"shape": asdict(ds.shape)}
    costs = usage.Workers()
    initargs = (out, layout, ds.blocks, generations, random_cache_reads, compact_cache_reads)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("forkserver"), initializer=worker_init,
                             initargs=initargs) as ex:
        records = []
        for result in ex.map(pack_block, range(len(ds)), chunksize=1):
            costs.add(result.pop("worker"))
            records.append(result)
    if sum(r["pairs"] for r in records) != part["pairs"]:
        raise ValueError("the packed scan pairs differ from the plan")
    io = {key: sum(row[key] for row in costs.last.values()) for key in ("read_bytes", "write_bytes")
          if costs.last and all(key in row for row in costs.last.values())}
    return {"part": part, "rows": len(cands), "scans": len(spec_ids), "blocks": records, "layout": layout, "fixture": fixture,
            "checkpoint_shape": {"max_peaks": config["max_peaks"], "model": asdict(cfg)},
            "worker_usage": costs.report() | io, "random_cache_reads": random_cache_reads,
            "compact_cache_reads": compact_cache_reads}


def block_bounds(scans: np.ndarray, max_candidates: int, max_pairs: int) -> list[tuple[int, int]]:
    """Bound pair features within a block while preserving complete scan lists for each candidate."""
    offsets = np.r_[0, np.cumsum(scans, dtype=np.int64)]
    blocks = []
    start = 0
    while start < len(scans):
        pair_stop = int(np.searchsorted(offsets, offsets[start] + max_pairs, side="right")) - 1
        stop = min(start + max_candidates, pair_stop)
        if start == stop:
            raise ValueError("one candidate's scans exceed the inverse block pair limit")
        blocks.append((start, stop))
        start = stop
    return blocks


def pin_block(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.pin_memory()
    if isinstance(value, dict):
        return {name: pin_block(item) for name, item in value.items()}
    if isinstance(value, list):
        return [pin_block(item) for item in value]
    if isinstance(value, tuple):
        return tuple(pin_block(item) for item in value)
    return value


class PackedBlocks:
    on_load = None
    stats = None

    def __init__(self, path: Path, saved: dict, prefetch: ThreadPoolExecutor | None = None):
        from casmi.inverse.score import InverseShape

        self.root = path / "blocks"
        self.prefetch = prefetch
        self.next = None
        self.records = saved["blocks"]
        self.shape = InverseShape(**saved["layout"]["shape"])
        self.ann = np.load(path / "ann.npy", mmap_mode="c")

    def __len__(self):
        return len(self.records)

    def _load(self, i):
        import torch

        meta = self.records[i]
        path = self.root / f"{i:06d}.pt"
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (meta["bytes"], meta["mtime_ns"]):
            raise ValueError(f"the staged inverse batch changed: {path}")
        item = torch.load(path, weights_only=True, mmap=True)
        return pin_block(item) if self.prefetch is not None else item

    def __getitem__(self, i):
        if self.on_load is not None and i:
            self.on_load.step()
        started = perf_counter() if self.stats is not None else None
        if self.prefetch is None:
            item = self._load(i)
        else:
            if self.next is None:
                self.next = i, self.prefetch.submit(self._load, i)
            index, pending = self.next
            if index != i:
                raise ValueError("pinned staged blocks must be read in order")
            item = pending.result()
            self.next = ((i + 1, self.prefetch.submit(self._load, i + 1)) if i + 1 < len(self) else None)
        if started is not None:
            pairs = len(item["pair_cand"])
            chunks = [int(count) for _, count in item["chunks"]]
            self.stats.append({"index": i, "pairs": pairs, "candidates": len(item["cand"]),
                               "pair_slots": ((pairs + self.pair_chunk - 1) // self.pair_chunk) * self.pair_chunk,
                               "molecules": sum(chunks), "molecule_chunks": chunks,
                               "molecule_slots": len(chunks) * (self.shape.mols - 1),
                               "serialized_bytes": self.records[i]["bytes"], "input_wait_s": perf_counter() - started})
        return item


def load_reader(checkpoint: Path, device_name: str):
    import torch

    from casmi.cuda_graph import use_expandable_segments
    from casmi.inverse import score

    device = torch.device(device_name)
    if device.type == "cuda":
        use_expandable_segments()
    else:
        torch.set_num_threads(1)
        score.PAIR_CHUNK = 8
    model, cfg = score.load_inverse(checkpoint, device)
    return model, cfg, device


def read(pack: Path, spectra: SpectrumStore, checkpoint: dict, out: Path, reader, saved: dict,
         *, trace: bool = False, pin_inputs: bool = False, capture: bool | None = None) -> dict:
    import torch

    from casmi.inverse import score

    files = {name: checked(pack / name, saved["outputs"][name])
             for name in ("candidates.parquet", "ann.npy", "spec-ids.npy")}
    cands = pl.read_parquet(files["candidates.parquet"])
    spec_ids = np.load(files["spec-ids.npy"], mmap_mode="r")
    model, cfg, device = reader
    if {"max_peaks": cfg["max_peaks"], "model": asdict(model.cfg)} != saved["checkpoint_shape"]:
        raise ValueError("the clean checkpoint does not use the staged inverse recipe")
    capture = device.type == "cuda" if capture is None else capture
    timing = {"pinned_inputs": pin_inputs, "cuda_graphs": capture}
    with ThreadPoolExecutor(max_workers=1) if pin_inputs else nullcontext() as prefetch:
        blocks = PackedBlocks(pack, saved, prefetch)
        blocks.stats = []
        blocks.pair_chunk = score.PAIR_CHUNK
        prepared = SimpleNamespace(blocks=blocks, spec_ids=spec_ids, items=score.block_parts(blocks, device))
        eager = torch.compiler.set_stance("force_eager") if device.type == "cpu" else nullcontext()
        trace_file = out / "inverse.trace.json.gz"
        if trace:
            if device.type != "cuda" or len(blocks) < 6:
                raise ValueError("inverse tracing requires a CUDA part with at least six native blocks")
            blocks.on_load = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                schedule=torch.profiler.schedule(wait=2, warmup=1, active=3, repeat=1),
                on_trace_ready=lambda prof: prof.export_chrome_trace(str(trace_file)),
            )
        start = perf_counter()
        with eager, blocks.on_load if trace else nullcontext():
            result = score.score_joint(model, cfg, cands, None, spectra, device, 0,
                                       capture=capture, prepared=prepared)
    timing["score_s"] = perf_counter() - start
    if not result.select("qid", "ik14").equals(cands.select("qid", "ik14")):
        raise ValueError("the inverse scorer changed physical candidate order")
    if [row["pairs"] for row in blocks.stats] != [row["pairs"] for row in saved["blocks"]]:
        raise ValueError("the inverse reader changed the staged block composition")
    start = perf_counter()
    cands.hstack(result.drop("qid", "ik14")).write_parquet(out / "inverse.parquet")
    timing["parquet_s"] = perf_counter() - start
    if trace:
        if not trace_file.is_file():
            raise RuntimeError("the requested inverse trace was not published")
        timing["blocks"] = blocks.stats
        timing["sampled_block_indices"] = [3, 4, 5]
    evidence = {"pack": receipt.file_digest(pack / "manifest.json"), "checkpoint": checkpoint,
                "roster": saved["roster"], "donors": saved["donors"], "part": saved["part"],
                "scorer": receipt.file_digest(Path(score.__file__)), "timing": timing, "batch_composition": blocks.stats}
    if "plan" in saved:
        evidence |= {key: saved[key] for key in ("plan", "corpus_meta")}
    if device.type == "cuda":
        evidence["gpu_peak_bytes"] = {"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()}
    return evidence


def publish_read(a) -> None:
    parts = [(a.pack, a.out), *a.next_part]
    if a.admission is not None:
        pack, reference, output = a.admission
        parts.insert(0, (pack, output))
    destinations = [out.resolve() for _, out in parts]
    if len(set(destinations)) != len(parts):
        raise ValueError("inverse read parts must have distinct output directories")
    spec_path = a.spectra or a.data / "corpus/spectra_store"
    started = perf_counter()
    spectra = SpectrumStore(spec_path)
    meta = receipt.file_digest(spec_path / "meta.parquet")
    checkpoint = receipt.file_digest(a.checkpoint)
    print(f"bound spectra and checkpoint in {perf_counter() - started:.2f}s", flush=True)
    runtime = None
    if a.prepared_fit is not None:
        import casmi

        source = a.prepared_fit.resolve() / "runtime/src"
        if Path(casmi.__file__).resolve().parent != source / "casmi":
            raise ValueError("inverse scorer must import from the sealed training source")
        manifest = a.prepared_fit / "manifest.json"
        fit = json.loads(manifest.read_text())
        sealed = {name.removeprefix("runtime/src/"): expected for name, expected in fit["files"].items()
                  if name.startswith("runtime/src/")}
        for path in source.rglob("*.py"):
            if path.relative_to(source).as_posix() not in sealed:
                raise ValueError(f"unsealed Python source in the inverse runtime: {path}")
        for relative, expected in sealed.items():
            if receipt.file_digest(source / relative) != expected:
                raise ValueError(f"scorer source differs from its sealed training runtime: {relative}")
        runtime = receipt.file_digest(manifest)
        print(f"verified sealed inverse runtime in {perf_counter() - started:.2f}s total", flush=True)

    reader = None
    admission = None
    for index, (pack, out) in enumerate(parts):
        admitting = a.admission is not None and index == 0
        if out.exists() and (admitting or not a.next_part):
            raise FileExistsError(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
            stage = Path(tmp)
            with usage.Scope(whole=index == 0) as scope:
                saved = json.loads((pack / "manifest.json").read_text())
                if saved["corpus_meta"] != meta:
                    raise ValueError("the packed scan rows address a different corpus")
                if out.exists():
                    prior = json.loads((out / "manifest.json").read_text())
                    expected = {"runtime": runtime, "checkpoint": checkpoint, "part": saved["part"],
                                "pack": receipt.file_digest(pack / "manifest.json")}
                    if any(prior.get(name) != value for name, value in expected.items()):
                        raise ValueError(f"inverse output belongs to another read: {out}")
                    if bool(prior.get("timing", {}).get("pinned_inputs")) != a.pin_inputs:
                        raise ValueError(f"inverse output used a different input transfer mode: {out}")
                    checked(out / "inverse.parquet", prior["outputs"]["inverse.parquet"])
                    continue
                if a.device == "cuda" and saved.get("fixture"):
                    raise ValueError("a reduced CPU fixture cannot produce leased ranker evidence")
                restore_s = 0.0
                if reader is None:
                    start = perf_counter()
                    reader = load_reader(a.checkpoint, a.device)
                    restore_s = perf_counter() - start
                    print(f"restored inverse on {a.device} in {restore_s:.2f}s", flush=True)
                print(f"scoring part {saved['part']} from {len(saved['blocks'])} native blocks", flush=True)
                result = read(pack, spectra, checkpoint, stage, reader, saved,
                              trace=a.trace_first_part and index == 0, pin_inputs=a.pin_inputs)
                result["timing"]["restore_s"] = restore_s
                if runtime is not None:
                    result["runtime"] = runtime
                if admitting:
                    from scripts.bench.refit_catalogue_inverse import admission_check

                    result["qualification"] = admission_check(stage / "inverse.parquet", reference, result)
                elif admission is not None:
                    result["admission"] = admission
                if scope.path is not None and (scope.path / "io.stat").is_file():
                    result["scope_io_cumulative"] = (scope.path / "io.stat").read_text().splitlines()
            receipt.write(stage / "manifest.json", {"format": 1, **result, "scope": scope.report(),
                                                   "outputs": {path.name: receipt.file_digest(path) for path in stage.iterdir()}})
            stage.rename(out)
        if admitting:
            admission = {"path": str(out / "manifest.json"), "manifest": receipt.file_digest(out / "manifest.json"),
                         "passed": result["qualification"]["passed"]}
            print(json.dumps({"admission": admission}), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "pack", "read"))
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    for name in ("roster", "donors", "recipe", "plan", "pack", "checkpoint"):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--part", type=int)
    p.add_argument("--max-pairs", type=int, default=4_000_000)
    p.add_argument("--workers", type=int, default=2, choices=range(1, 9))
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--spectra", type=Path, help="the physically bound spectrum store for the signed query bags")
    p.add_argument("--prepared-fit", type=Path, help="verify inverse source against the sealed training runtime")
    p.add_argument("--fixture", action="store_true", help="pack a reduced native shape for the real CPU write fixture")
    p.add_argument("--compact-cache-reads", action="store_true",
                   help="pack only selected cache records, in physical order")
    p.add_argument("--next-part", action="append", default=[], nargs=2, type=Path, metavar=("PACK", "OUT"),
                   help="score another packed part in the same process with the same checkpoint")
    p.add_argument("--admission", nargs=3, type=Path, metavar=("PACK", "REFERENCE", "OUT"),
                   help="qualify a full pageable canary in the same process before scoring the queued parts")
    p.add_argument("--trace-first-part", action="store_true",
                   help="profile three steady native blocks in the first CUDA part")
    p.add_argument("--pin-inputs", action="store_true",
                   help="stage the next packed block in pinned host memory on one reader thread")
    a = p.parse_args()
    required = {"plan": ("roster", "donors"), "pack": ("roster", "donors", "recipe", "plan", "part"),
                "read": ("pack", "checkpoint")}
    if any(getattr(a, name) is None for name in required[a.stage]) or a.max_pairs < 1:
        p.error(f"{a.stage} requires {', '.join(required[a.stage])} and a positive pair limit")
    if (a.trace_first_part or a.pin_inputs) and (a.stage != "read" or a.device != "cuda"):
        p.error("--trace-first-part and --pin-inputs require a CUDA read")
    if a.admission is not None and (a.stage != "read" or a.device != "cuda" or a.pin_inputs or a.trace_first_part):
        p.error("--admission requires the unprofiled pageable CUDA reader")
    if a.stage == "read":
        publish_read(a)
        return
    if a.next_part:
        p.error("--next-part requires the read stage")
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{a.out.name}-", dir=a.out.parent) as tmp:
        stage = Path(tmp)
        with usage.Scope(whole=True) as scope:
            if a.stage == "plan":
                result = {"roster": receipt.file_digest(a.roster), "donors": receipt.file_digest(a.donors),
                          "parts": partition(a.donors, a.roster, a.max_pairs)}
            else:
                spec_path = a.spectra or a.data / "corpus/spectra_store"
                spectra = SpectrumStore(spec_path)
                meta = receipt.file_digest(spec_path / "meta.parquet")
                plan = json.loads((a.plan / "manifest.json").read_text())
                result = prepare(checked(a.donors, plan["donors"]), checked(a.roster, plan["roster"]),
                                 spectra, json.loads(a.recipe.read_text()), plan["parts"][a.part], stage, a.workers,
                                 a.fixture, random_cache_reads=a.compact_cache_reads,
                                 compact_cache_reads=a.compact_cache_reads)
                result |= {key: plan[key] for key in ("roster", "donors")} | {"corpus_meta": meta}
        receipt.write(stage / "manifest.json", {"format": 1, **result, "scope": scope.report(),
                                               "outputs": {x.name: receipt.file_digest(x) for x in stage.iterdir() if x.is_file()}})
        stage.rename(a.out)


if __name__ == "__main__":
    main()
