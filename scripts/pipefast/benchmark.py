"""Profile the frozen .510 entry points with a separate, reproducible placeholder sample.

Prepare under a CPU scope, then run under the GPU queue. Each JSON line describes a
stage. Nested stage totals overlap. CUPTI reports sums of kernel and copy durations
separately, so concurrent activity can overlap and the sums need not add to wall time.
Scope anonymous memory is sampled per stage. Process RSS, cgroup memory.peak and
process GPU allocation are cumulative high-water marks.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
REPO = WORKTREE.parents[1]
ASSETS = REPO / "data/kaggle/assets"
OVERLAY = REPO / "data/kaggle/casmi-overlay-v10-guided"
WRITER = REPO / "data/kaggle/casmi-writer-c2-insert"
RAW = REPO / "data/raw/competition"
WORKERS = 6
COUNTERS = ("kernel_ns", "copy_ns", "kernels", "copies", "copy_bytes", "dropped")


def prepare(out: Path) -> None:
    """Keep every scan of each selected query and stratify on scan count and precursor."""
    out.mkdir(parents=True, exist_ok=False)
    tree = out / "tree"
    for release, path in ((OVERLAY, tree), (WRITER, tree / "writer")):
        shutil.copytree(release / "src", path / "src", ignore=shutil.ignore_patterns("__pycache__"))
        # The frozen cache reader materializes the entire cache index and OOMs
        # on today's shared store. Reuse the same records through bounded lookup.
        for module in ("cache.py", "usage.py"):
            shutil.copyfile(WORKTREE / "src/casmi" / module, path / "src/casmi" / module)
    (tree / "data").mkdir()
    for name, source in (
        ("corpus", ASSETS / "data/corpus"), ("db", ASSETS / "data/db"),
        ("models", OVERLAY / "data/models"), ("cache", REPO / "data/cache"),
    ):
        (tree / "data" / name).symlink_to(source, target_is_directory=True)
    (tree / "writer/data").mkdir()
    (tree / "writer/data/cache").symlink_to(REPO / "data/cache", target_is_directory=True)

    raw = pl.read_parquet(RAW / "test.parquet")
    population = (
        raw.group_by("molecule_id").agg(scans=pl.len(), precursor=pl.col("precursor_mz").median())
        .sort("scans", "precursor", "molecule_id").with_row_index("row")
    )
    if population.height != 400:
        raise ValueError("the recorded sample rule applies to the 400-molecule placeholder")
    selected = population.filter(pl.col("row") % 10 == 5)
    test = raw.join(selected.select("molecule_id"), on="molecule_id", how="semi", maintain_order="left")
    test.write_parquet(out / "test.parquet")
    sample = pl.read_csv(RAW / "sample_submission.csv", infer_schema=False)
    sample.join(selected.select("molecule_id"), on="molecule_id", how="semi", maintain_order="left").write_csv(out / "sample.csv")
    selected.write_parquet(out / "sample_ids.parquet")

    start = time.monotonic()
    from casmi.usage import Scope

    with Scope() as scope:
        subprocess.run(
            [sys.executable, "-m", "casmi.data.test_set", "--src", out / "test.parquet"],
            env={**os.environ, "PYTHONPATH": str(tree / "src")}, cwd=tree, check=True,
        )
    emit(out, {"stage": "convert", "rows": test.height, "queries": selected.height,
               "wall_s": time.monotonic() - start, "scope": scope.report()})


def census(out: Path) -> None:
    """Count native windows from the mass-sorted catalogue's metadata and mass column."""
    import pyarrow.parquet as pq

    from casmi.eval.candidates import query_masses
    from casmi.generate.guided import EDITS, GUIDED_EDITS
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore
    from casmi.usage import Scope

    test = out / "tree/data/test"
    started = time.monotonic()
    with Scope() as scope:
        queries = read_queries(test / "queries.parquet")
        store = SpectrumStore(test / "spectra_store")
        masses = query_masses(queries, store.meta.select("adduct", "precursor_mz")).sort("qid")
        scans = queries.sort("qid")["spectra"].list.len().to_numpy()
        neutral = masses["query_mass"].to_numpy()
        deltas = sorted({round(float(EDITS[i].mass), 6) for i in GUIDED_EDITS})
        centers = np.r_[neutral, (neutral[:, None] - np.asarray(deltas)).ravel()]
        lo, hi = centers * (1 - 10e-6), centers * (1 + 10e-6)
        catalogue = pq.ParquetFile(ASSETS / "data/db/structures.parquet")
        col = catalogue.schema.names.index("mono")
        count = np.zeros(len(centers), np.int64)
        bytes_read = groups_hit = 0
        for i in range(catalogue.num_row_groups):
            info = catalogue.metadata.row_group(i).column(col)
            stats = info.statistics
            active = (hi >= stats.min) & (lo <= stats.max)
            if active.any():
                groups_hit += 1
                bytes_read += info.total_compressed_size
                values = catalogue.read_row_group(i, columns=["mono"], use_threads=False)["mono"].combine_chunks().to_numpy()
                count[active] += np.searchsorted(values, hi[active], "right") - np.searchsorted(values, lo[active], "left")
        base = count[:len(masses)]
        guided = int(count[len(masses):].sum())
    emit(out, {"stage": "census", "catalogue_rows": int(base.sum()), "catalogue_scan_pairs": int(base @ scans),
               "guided_window_pairs": guided, "guided_max_reference_pairs": 5 * guided, "mass_bytes": bytes_read,
               "mass_row_groups": groups_hit, "stage2_max_pair_slots": int(500 * scans.sum()),
               "wall_s": time.monotonic() - started, "scope": scope.report()})


def emit(out: Path, record: dict) -> None:
    line = json.dumps(record, default=str)
    with (out / "stages.jsonl").open("a") as sink:
        sink.write(line + "\n")
    print(line, flush=True)


class Activity:
    def __init__(self, library: str | None):
        self.library = ctypes.CDLL(library) if library else None
        self.active = False

    def snapshot(self, *, start=False):
        import torch

        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        if self.library is None:
            return None
        if not self.active:
            if not start:
                return None
            if error := self.library.start_profile():
                raise RuntimeError(f"CUPTI initialization failed ({error})")
            self.active = True
        data = (ctypes.c_uint64 * len(COUNTERS))()
        if error := self.library.read_profile(data):
            raise RuntimeError(f"CUPTI flush failed ({error})")
        return dict(zip(COUNTERS, data, strict=True))


class Profile:
    def __init__(self, out: Path):
        self.out = out
        self.activity = Activity(os.environ.get("CASMI_PROFILE_ACTIVITY"))

    def wrap(self, module, name: str, stage: str | None = None, *, cuda=False, counts=None, capture=False):
        from casmi.usage import Scope, process

        original = getattr(module, name)
        calls = 0

        @wraps(original)
        def measured(*args, **kwargs):
            nonlocal calls
            calls += 1
            details = {} if counts is None else counts(*args, **kwargs)
            before = self.activity.snapshot(start=True) if cuda else None
            started = time.monotonic()
            with Scope(interval=0.2) as scope:
                result = original(*args, **kwargs)
                after = self.activity.snapshot() if cuda else None
            duration = time.monotonic() - started
            if cuda:
                import torch

                if torch.cuda.is_initialized():
                    details["process_peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
            gpu = {key: after[key] - before[key] for key in COUNTERS} if before is not None else None
            if isinstance(result, pl.DataFrame):
                details["rows_out"] = result.height
            emit(self.out, {"stage": stage or name, "wall_s": duration, "scope": scope.report(),
                            "process": process(), "activity": gpu, **details})
            if capture:
                result.write_parquet(self.out / f"{stage or name}-{calls}.parquet")
            return result

        setattr(module, name, measured)


def inverse_counts(model, cfg, candidates, queries, spectra, *args, **kwargs):

    views = queries.select("qid", scans=pl.col("spectra").list.len())
    rows = candidates.group_by("qid").len().join(views, on="qid")
    view_rows = queries.select("qid", "spectra").explode("spectra").join(rows.select("qid", "len"), on="qid")
    scan_ids = view_rows["spectra"].to_numpy()
    lengths = 1 + np.minimum(np.diff(spectra.peak_off)[scan_ids], model.cfg.cross_peaks)
    counts = view_rows["len"].to_numpy().astype(np.int64)
    linear_macs = model.cfg.graph_d**2 * (20 * lengths + 10)
    projected_flops = 2 * (counts * linear_macs).sum()
    return {
        "candidates": candidates.height,
        "structures": candidates["smiles"].n_unique(),
        "pairs": rows.select((pl.col("len").cast(pl.UInt64) * pl.col("scans")).sum()).item(),
        "scans": views["scans"].sum(),
        "pair_query_tokens": int((counts * lengths).sum()),
        "pair_cross_projection_flops": int(projected_flops),
    }


def forward_counts(ckpt, candidates, spectra, *args, **kwargs):
    views = pl.DataFrame({"qid": list(spectra), "scans": [len(rows) for rows in spectra.values()]})
    rows = candidates.group_by("qid").len().join(views.cast({"qid": candidates.schema["qid"]}), on="qid")
    return {"candidates": candidates.height, "structures": candidates["smiles"].n_unique(),
            "pairs": rows.select((pl.col("len").cast(pl.UInt64) * pl.col("scans")).sum()).item()}


def cap_cache_workers(cache) -> None:
    original = cache.CSRCache.rows

    def bounded(self, smiles, workers=WORKERS, *args, **kwargs):
        return original(self, smiles, min(workers, WORKERS), *args, **kwargs)

    cache.CSRCache.rows = bounded


def profile_inverse_cpu(out: Path) -> None:
    """Exact initial pool and JointBlocks setup, then 16 spaced blocks of host work."""
    import torch

    from casmi import cache, submit
    from casmi.inverse import score
    from casmi.inverse.model import InverseConfig
    from casmi.usage import Scope

    cap_cache_workers(cache)
    test = out / "tree/data/test"
    out = out / "cpu"
    out.mkdir()
    profile = Profile(out)
    for name in ("library_structures", "build_candidates", "generate", "merge_generated"):
        profile.wrap(submit, name)
    profile.wrap(cache.CSRCache, "rows", "structure_cache",
                 counts=lambda store, smiles, *args, **kwargs: {"cache": store.root.name, "rows": len(smiles)})
    profile.wrap(score.JointBlocks, "__init__", "inverse_blocks")
    for name in ("tower_batches", "molecule_fragments", "match_fragments"):
        profile.wrap(score, name)
    profile.wrap(score.JointBlocks, "__getitem__", "inverse_cpu_block",
                 counts=lambda blocks, i: {"block": int(i), "blocks": len(blocks)})

    with Scope() as scope:
        queries = submit.read_queries(test / "queries.parquet")
        spectra = submit.SpectrumStore(test / "spectra_store")
        masses = submit.query_masses(queries, spectra.meta.select("adduct", "precursor_mz"))
        candidates = submit.build_candidates(masses, submit.library_structures(), 10, WORKERS)
        gen = submit.generate(masses, 10, WORKERS)
        pool = submit.merge_generated(candidates.with_columns(is_true=pl.lit(False)), gen, None, WORKERS)
        cands = pool.select("qid", "ik14", "smiles", "formula")
        del pool, candidates, gen

        cfg = torch.load(OVERLAY / "data/models/inverse.pt", map_location="cpu", mmap=True, weights_only=False)["config"]
        cfg_model = InverseConfig(**cfg["model"])
        q = queries.select("qid", "spectra").explode("spectra").with_row_index("row")
        ids = q["spectra"].to_numpy()
        mzs = []
        for i in ids:
            mz, intensity = score.spectrum_peaks(spectra, i, cfg["max_peaks"])
            mzs.append(mz[score.cross_top(intensity, cfg_model.cross_peaks)])
        span = q.group_by("qid").agg(lo=pl.col("row").min(), hi=pl.col("row").max() + 1)
        spans = cands.select("qid").join(span, on="qid", how="left", maintain_order="left")
        adducts = spectra.adducts
        deltas = np.stack([
            score.ion_deltas(int(adducts.charge[a]), float(adducts.carrier_mass[a]))
            for a in spectra.adduct_id[ids]
        ])
        size = score.MOL_CACHE_BYTES // score.mol_cache_bytes(cfg_model, torch.bfloat16)
        blocks = score.JointBlocks(cands, spans["lo"].to_numpy(), spans["hi"].to_numpy(), mzs, deltas,
                                   spectra.precursor_mz[ids], cfg_model.cross_peaks, cfg_model.fragment_cuts, size)
        # Strata in the actual processing order, including both ends of the cache span.
        chosen = np.unique(np.linspace(0, len(blocks) - 1, 16, dtype=int))
        work = []
        for index in chosen:
            item = blocks[index]
            work.append({"block": int(index), "structures": int(sum(n for _, n in item["chunks"])),
                         "candidates": len(item["cand"]), "pairs": len(item["pair_spec"])})
            del item
    emit(out, {"stage": "inverse_cpu_sample", "blocks": len(blocks), "work": work, "scope": scope.report()})


def profile_w1(out: Path, *, work: Path | None = None) -> None:
    from casmi import cache, submit
    from casmi.eval import library
    from casmi.forward import readout
    from casmi.forward import score as forward
    from casmi.generate import guided
    from casmi.inverse import score as inverse

    profile = Profile(out)
    cap_cache_workers(cache)
    original_candidates = submit.build_candidates

    def bounded_candidates(masses, library, ppm, threads=WORKERS):
        return original_candidates(masses, library, ppm, min(threads, WORKERS))

    submit.build_candidates = bounded_candidates
    for name in ("query_masses", "library_structures", "build_candidates", "generate", "merge_generated",
                 "library_features", "build_index", "search_analogs", "analog_features", "predict",
                 "merge_guided", "top_answers", "write_submission"):
        profile.wrap(submit, name)
    profile.wrap(library, "_pair_sims", "library_pair_sims",
                 counts=lambda query_rows, *args: {"pairs": len(query_rows)})
    if hasattr(guided, "seed_similarities"):
        profile.wrap(guided, "seed_similarities", "guided_similarity",
                     counts=lambda seeds, *args: {"window_rows": len(seeds)})
    else:
        profile.wrap(guided, "morgan_fingerprints", "guided_fingerprints",
                     counts=lambda smiles, *args: {"structures": len(smiles)})
    profile.wrap(submit, "reference_smiles", capture=True)
    profile.wrap(guided, "window_seeds")
    profile.wrap(guided, "select_seeds", capture=True)
    profile.wrap(inverse, "encode_query_spectra", cuda=True)
    profile.wrap(inverse.JointBlocks, "__init__", "inverse_blocks")
    profile.wrap(inverse, "load_inverse", cuda=True)
    profile.wrap(inverse, "score_joint", cuda=True, counts=inverse_counts, capture=True)
    profile.wrap(forward, "candidate_store", "forward_store")
    profile.wrap(forward, "forward_scores", cuda=True, counts=forward_counts, capture=True)
    profile.wrap(readout, "readout_scores", cuda=True)

    entrypoint = importlib.util.spec_from_file_location("w1_entrypoint", WRITER / "w1.py")
    release = importlib.util.module_from_spec(entrypoint)
    entrypoint.loader.exec_module(release)

    def writer_subprocess(command, **kwargs):
        if command[1:3] != ["-m", "casmi.aligned.serve"]:
            raise ValueError(f"unexpected subprocess: {command}")
        return subprocess.run([command[0], __file__, "writer", str(out), "--", *command[3:]], **kwargs)

    release.subprocess = SimpleNamespace(run=writer_subprocess)
    profile.wrap(release, "staged", "writer_seam")
    sys.argv = [
        str(WRITER / "w1.py"), "--release", str(WRITER), "--source", str(out / "tree/writer/src"),
        "--test", str(out / "tree/data/test"), "--work", str(out / "writer"),
        "--workers", str(WORKERS), "--", "--mode", "ranker", "--workers", str(WORKERS),
        "--sample", str(out / "sample.csv"), "--out", str(out / "submission.csv"),
    ]
    if work is not None:
        sys.argv.extend(("--work", str(work)))
    release.main()


def replay_gpu_stages(out: Path) -> None:
    """Measure GPU activities on the unchanged candidate populations saved by W1."""
    import torch

    from casmi import cache, submit
    from casmi.cuda_graph import use_expandable_segments
    from casmi.forward import score as forward
    from casmi.inverse import score as inverse

    use_expandable_segments()
    cap_cache_workers(cache)
    stages = out / "gpu-activity"
    stages.mkdir()
    profile = Profile(stages)
    profile.wrap(inverse, "score_joint", cuda=True, counts=inverse_counts)
    profile.wrap(forward, "forward_scores", cuda=True, counts=forward_counts)
    test = out / "tree/data/test"
    queries = submit.read_queries(test / "queries.parquet")
    spectra = submit.SpectrumStore(test / "spectra_store")
    drawings = pl.read_parquet(out / "writer/ranked.parquet", columns=["qid", "ik14", "smiles", "formula"])
    keys = ["qid", "ik14"]
    bindings = submit.inverse_models(None)
    device = torch.device("cuda")
    for frozen in sorted(out.glob("score_joint-*.parquet")):
        model, cfg = inverse.load_inverse(bindings[None], device, submit.unseen_lib_default())
        expected = pl.read_parquet(frozen)
        cands = expected.select(keys).join(drawings, on=keys, how="left", maintain_order="left", validate="1:1")
        if cands["smiles"].null_count():
            raise ValueError(f"missing frozen inverse inputs from {frozen.name}")
        actual = inverse.score_candidates(model, cfg, cands, queries, spectra, device, workers=WORKERS)
        emit(stages, {"stage": "inverse_replay_parity", "reference": frozen.name, "exact": actual.equals(expected)})
        del model
        torch.cuda.empty_cache()

    expected = pl.read_parquet(out / "forward_scores-1.parquet")
    cands = expected.select(keys).join(drawings.drop("formula"), on=keys, how="left", maintain_order="left", validate="1:1")
    if cands["smiles"].null_count():
        raise ValueError("missing frozen forward inputs")
    source = out / "tree/data/models/forward.pt"
    views = dict(queries.select("qid", "spectra").iter_rows())
    actual = forward.forward_scores(source, cands, views, spectra, WORKERS, lib_as={}, peaks=stages / "peaks")
    emit(stages, {"stage": "forward_replay_parity", "exact": actual.equals(expected)})


def compare_replays(out: Path) -> None:
    """Gate the two runs on ordered issued SMILES and account for score changes."""
    before, after = (out / name for name in ("baseline", "optimized"))
    reference, actual = (pl.read_csv(path / "submission.csv", infer_schema=False) for path in (before, after))
    if not reference.select("molecule_id").equals(actual.select("molecule_id")):
        raise ValueError("submission query IDs or order changed")
    changed = reference["smiles"] != actual["smiles"]
    scores = {}
    keys = ["qid", "ik14"]
    for file in ["score_joint-1.parquet", "score_joint-2.parquet", "forward_scores-1.parquet", "writer/ranked.parquet"]:
        left, right = (pl.read_parquet(path / file) for path in (before, after))
        comparable = [name for name in left.columns if name not in keys and left.schema[name].is_numeric()]
        matched = left.select(*keys, *comparable).join(
            right.select(*keys, *comparable), on=keys, suffix="_new", how="inner", validate="1:1",
        )
        diffs = {}
        for col in comparable:
            a, b = matched[col], matched[f"{col}_new"]
            difference = (a - b).abs()
            diffs[col] = {"max_abs": difference.max(),
                          "changed": int((difference != 0).sum()),
                          "null_changes": int((a.is_null() != b.is_null()).sum())}
        scores[file] = {"matched": matched.height, "reference_only": left.height - matched.height,
                        "optimized_only": right.height - matched.height, "columns": diffs}
    record = {"queries": reference.height, "changed_queries": int(changed.sum()), "scores": scores}
    (out / "parity.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)
    if changed.any():
        raise SystemExit(f"issued SMILES changed for {changed.sum()} queries")


def profile_writer(out: Path, argv: list[str]) -> None:
    from casmi.aligned import serve

    profile = Profile(out)
    profile.wrap(serve.Served, "load", "writer_load", cuda=True)
    profile.wrap(serve, "likelihoods", "writer_read", cuda=True)
    profile.wrap(serve, "written", "writer_written", cuda=True)
    profile.wrap(serve, "fuse", "writer_fuse")
    profile.wrap(serve, "served_answers", "writer_stage", cuda=True)
    sys.argv = [serve.__file__, *argv]
    serve.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "census", "inverse-cpu", "w1", "replay-gpu", "compare", "writer"))
    parser.add_argument("out", type=Path)
    parser.add_argument("writer_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.out.resolve())
    elif args.mode == "census":
        census(args.out.resolve())
    elif args.mode == "inverse-cpu":
        profile_inverse_cpu(args.out.resolve())
    elif args.mode == "w1":
        profile_w1(args.out.resolve())
    elif args.mode == "replay-gpu":
        replay_gpu_stages(args.out.resolve())
    elif args.mode == "compare":
        compare_replays(args.out.resolve())
    else:
        profile_writer(args.out.resolve(), args.writer_args)
