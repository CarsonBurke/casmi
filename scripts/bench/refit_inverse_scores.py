"""Stage and read clean W1 inverse scores on signed physical donor rows."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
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
_blocks = None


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


def worker_init(out: Path, layout: dict, bounds: list, cache_generation: dict) -> None:
    from casmi.inverse import score

    global _packed, _blocks
    _packed = out
    dataset = score.JointBlocks.__new__(score.JointBlocks)
    for name in WORKER_ARRAYS:
        setattr(dataset, name, np.load(out / f"{name}.npy", mmap_mode="c"))
    fp, graph = score.fp_cache(), score.graph_cache()
    if (fp.generation(), graph.generation()) != (cache_generation["fp"], cache_generation["graph"]):
        raise ValueError("the inverse cache generation changed before collation")
    dataset.fps, dataset.graphs = score.FingerprintStore.cached(fp), score.GraphStore.cached(graph)
    dataset.shape = score.InverseShape(**layout["shape"])
    dataset.blocks = bounds
    for key in (*LAYOUT, "n_formulas"):
        setattr(dataset, key, layout[key])
    dataset.match_windows = score.fragment_windows(dataset.query_mz, dataset.query_n, dataset.spec_deltas)
    _blocks = dataset


def pack_block(block: int) -> dict:
    item = _blocks[block]
    item["chunks"] = [(data, int(n)) for data, n in item["chunks"]]
    path = _packed / "blocks" / f"{block:06d}.pt"
    return {"block": block, "pairs": len(item["pair_cand"]), **save_block(item, path), "worker": usage.process()}


def prepare(queries: Path, roster: Path, spectra: SpectrumStore, config: dict, part: dict, out: Path, workers: int,
            fixture: bool = False) -> dict:
    from casmi.cache import KeyIndex
    from casmi.inverse import score
    from scripts.bench.incumbent_replay import ordered_lookup

    KeyIndex.lookup = ordered_lookup
    if fixture:
        score.MOL_CHUNK, score.GRAPH_ROWS, score.MOL_ENTRIES, score.BLOCK_CANDS = 8, 8, 4096, 64
    cands = pl.scan_parquet(roster).select(*IDENTITY, "formula").slice(part["start"], part["stop"] - part["start"]).collect()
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
    fp_rows, graph_rows = (cache.rows(cands["smiles"], workers=workers) for cache in (fp, graph))
    generations = {"fp": fp.generation(), "graph": graph.generation()}
    mapped = fp_rows, graph_rows, score.FingerprintStore.cached(fp), score.GraphStore.cached(graph)
    ds = score.JointBlocks(cands, spans["lo"].to_numpy(), spans["hi"].to_numpy(), mzs, deltas,
                           spectra.precursor_mz[spec_ids], *(getattr(cfg, k) for k in LAYOUT),
                           mapped=mapped, prepare_windows=False)
    for name in (*WORKER_ARRAYS, "ann"):
        np.save(out / f"{name}.npy", getattr(ds, name), allow_pickle=False)
    np.save(out / "spec-ids.npy", spec_ids, allow_pickle=False)
    cands.select(IDENTITY).write_parquet(out / "candidates.parquet")
    (out / "blocks").mkdir()
    layout = {k: getattr(ds, k) for k in (*LAYOUT, "n_formulas")} | {"shape": asdict(ds.shape)}
    costs = usage.Workers()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("forkserver"), initializer=worker_init,
                             initargs=(out, layout, ds.blocks, generations)) as ex:
        records = []
        for result in ex.map(pack_block, range(len(ds)), chunksize=1):
            costs.add(result.pop("worker"))
            records.append(result)
    if sum(r["pairs"] for r in records) != part["pairs"]:
        raise ValueError("the packed scan pairs differ from the plan")
    return {"part": part, "rows": len(cands), "scans": len(spec_ids), "blocks": records, "layout": layout, "fixture": fixture,
            "checkpoint_shape": {"max_peaks": config["max_peaks"], "model": asdict(cfg)}, "worker_usage": costs.report()}


class PackedBlocks:
    def __init__(self, path: Path, saved: dict):
        from casmi.inverse.score import InverseShape

        self.root = path / "blocks"
        self.records = saved["blocks"]
        self.shape = InverseShape(**saved["layout"]["shape"])
        self.ann = np.load(path / "ann.npy", mmap_mode="c")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        import torch

        meta = self.records[i]
        path = self.root / f"{i:06d}.pt"
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (meta["bytes"], meta["mtime_ns"]):
            raise ValueError(f"the staged inverse batch changed: {path}")
        return torch.load(path, weights_only=True, mmap=True)


def read(pack: Path, spectra: SpectrumStore, checkpoint: Path, out: Path, device_name: str) -> dict:
    import torch

    from casmi.cuda_graph import use_expandable_segments
    from casmi.inverse import score

    saved = json.loads((pack / "manifest.json").read_text())
    files = {name: checked(pack / name, saved["outputs"][name])
             for name in ("candidates.parquet", "ann.npy", "spec-ids.npy")}
    cands = pl.read_parquet(files["candidates.parquet"])
    spec_ids = np.load(files["spec-ids.npy"], mmap_mode="r")
    blocks = PackedBlocks(pack, saved)
    device = torch.device(device_name)
    if device.type == "cuda":
        if saved.get("fixture"):
            raise ValueError("a reduced CPU fixture cannot produce leased ranker evidence")
        use_expandable_segments()
    else:
        torch.set_num_threads(1)
        score.PAIR_CHUNK = 8
    model, cfg = score.load_inverse(checkpoint, device)
    if {"max_peaks": cfg["max_peaks"], "model": asdict(model.cfg)} != saved["checkpoint_shape"]:
        raise ValueError("the clean checkpoint does not use the staged inverse recipe")
    prepared = SimpleNamespace(blocks=blocks, spec_ids=spec_ids, items=[])
    eager = torch.compiler.set_stance("force_eager") if device.type == "cpu" else nullcontext()
    with eager:
        result = score.score_joint(model, cfg, cands, None, spectra, device, 0,
                                   capture=device.type == "cuda", prepared=prepared)
    if not result.select("qid", "ik14").equals(cands.select("qid", "ik14")):
        raise ValueError("the inverse scorer changed physical candidate order")
    cands.hstack(result.drop("qid", "ik14")).write_parquet(out / "inverse.parquet")
    evidence = {"pack": receipt.file_digest(pack / "manifest.json"), "checkpoint": receipt.file_digest(checkpoint),
                "roster": saved["roster"], "donors": saved["donors"], "part": saved["part"],
                "scorer": receipt.file_digest(Path(score.__file__))}
    if device.type == "cuda":
        evidence["gpu_peak_bytes"] = {"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()}
    return evidence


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
    p.add_argument("--fixture", action="store_true", help="pack a reduced native shape for the real CPU write fixture")
    a = p.parse_args()
    required = {"plan": ("roster", "donors"), "pack": ("roster", "donors", "recipe", "plan", "part"),
                "read": ("pack", "checkpoint")}
    if any(getattr(a, name) is None for name in required[a.stage]) or a.max_pairs < 1:
        p.error(f"{a.stage} requires {', '.join(required[a.stage])} and a positive pair limit")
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
                if a.stage == "pack":
                    plan = json.loads((a.plan / "manifest.json").read_text())
                    result = prepare(checked(a.donors, plan["donors"]), checked(a.roster, plan["roster"]),
                                     spectra, json.loads(a.recipe.read_text()), plan["parts"][a.part], stage, a.workers,
                                     a.fixture)
                    result |= {key: plan[key] for key in ("roster", "donors")} | {"corpus_meta": meta}
                else:
                    pack = json.loads((a.pack / "manifest.json").read_text())
                    if pack["corpus_meta"] != meta:
                        raise ValueError("the packed scan rows address a different corpus")
                    result = read(a.pack, spectra, a.checkpoint, stage, a.device)
        receipt.write(stage / "manifest.json", {"format": 1, **result, "scope": scope.report(),
                                               "outputs": {x.name: receipt.file_digest(x) for x in stage.iterdir() if x.is_file()}})
        stage.rename(a.out)


if __name__ == "__main__":
    main()
