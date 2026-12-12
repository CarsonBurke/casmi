"""Run one blinded, reference-masked tranche through the frozen W1 and c2 stages.

Run under the archived W1 runtime's PYTHONPATH, or the c2 release for writer.
The caller runs CPU work in its own scope and leases CUDA phases separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

KEYS = ("qid", "ik14")
PHASES = (
    "prepare", "bind-base", "pack-base", "base-cpu", "inverse-base", "guide", "bind-guided", "pack-guided", "inverse-guided",
    "shortlist", "pack-forward", "stage2", "readout-pack", "readout", "rank-stage2",
    "writer-pack", "writer-read", "writer-read-post", "writer-decode", "writer-written-pack", "writer-written-read",
    "writer-written-post", "writer", "issue", "compare", "catalogue-q",
)
GPU_PHASES = frozenset(("inverse-base", "inverse-guided", "stage2", "readout",
                        "writer-read", "writer-decode", "writer-written-read"))


def digest(path: Path) -> dict:
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def require_file(path: Path, expected: dict) -> None:
    if digest(path) != expected:
        raise ValueError(f"the signed replay input changed: {path}")


def bound_queries(test: Path) -> dict:
    manifest = test.parent / "manifest.json"
    inputs = json.loads(manifest.read_text())["outputs"]
    for name, expected in inputs.items():
        if name.startswith("input/"):
            require_file(test.parent / name, expected)
    return digest(manifest)


def queries(args):
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    q = read_queries(args.test / "queries.parquet").sort("qid").slice(args.start, args.stop - args.start)
    if q["qid"].to_list() != list(range(args.start, args.stop)):
        raise ValueError("the tranche must match the original blinded query ordinals")
    selected = getattr(args, "query_ids", None)
    if selected is not None:
        q = q.filter(pl.col("qid").is_in(selected.implode()))
        if q.is_empty():
            raise ValueError("the native range contains no selected development queries")
    return q, SpectrumStore(args.test / "spectra_store")


def fold_mean(model_dir: Path, rows: pl.DataFrame, workers: int) -> np.ndarray:
    import lightgbm as lgb

    from casmi.rank import feature_blocks

    folds = [lgb.Booster(model_file=str(path)) for path in sorted(model_dir.glob("fold*.txt"))]
    if not folds:
        raise ValueError(f"no frozen fold models under {model_dir}")
    scores = np.empty(len(rows), dtype=np.float64)
    for positions, _, features in feature_blocks(rows, folds[0].feature_name()):
        scores[positions] = np.mean([fold.predict(features, num_threads=workers) for fold in folds], axis=0)
    return scores


def prepare(args, out: Path) -> dict:
    from incumbent_reference import load_mask

    from casmi import submit

    q, spectra = queries(args)
    _, excluded = load_mask(args.reference)
    masses = submit.query_masses(q, spectra.meta.select("adduct", "precursor_mz"))
    library = submit.library_structures(exclude_mols=excluded)
    catalogue = submit.build_candidates(masses, library, 10.0, threads=args.workers)
    products = submit.generate(masses, 10.0, args.workers)
    pool = submit.merge_generated(catalogue.with_columns(is_true=pl.lit(False)), products, None, args.workers)
    pool = pool.sort(*KEYS)
    if pool.is_empty():
        raise ValueError("the native generation path found no candidates")
    pool.write_parquet(out / "pool.parquet")
    masses.write_parquet(out / "masses.parquet")
    scan_counts = {qid: len(scans) for qid, scans in q.select("qid", "spectra").iter_rows()}
    return {"rows": len(pool), "candidate_scan_pairs": sum(scan_counts[qid] * n for qid, n in
            pool.group_by("qid").len().iter_rows()), "distinct_drawings": pool["smiles"].n_unique()}


def ordered_lookup(self, arrays, keys):
    """Search the mapped hashes in ascending query order for sequential gathers."""
    from casmi.cache import key_hashes

    q = key_hashes(keys)
    order = np.argsort(q[:, 0], kind="stable")
    q = q[order]
    h = arrays["hash"]
    lo = np.searchsorted(h, q[:, 0], side="left")
    hi = np.searchsorted(h, q[:, 0], side="right")
    one = np.flatnonzero(hi - lo == 1)
    keep = one[arrays["check"][lo[one]] == q[one, 1]]
    positions, rows = [order[keep]], [np.asarray(arrays["row"][lo[keep]])]
    for i in np.flatnonzero(hi - lo > 1):
        hit = np.flatnonzero(arrays["check"][lo[i]:hi[i]] == q[i, 1])
        if len(hit):
            positions.append(order[i:i + 1])
            rows.append(arrays["row"][lo[i] + hit[:1]])
    return np.concatenate(positions), np.concatenate(rows).astype(np.int64)


def bind(args, out: Path) -> dict:
    from casmi.cache import KeyIndex
    from casmi.inverse.data import fp_cache
    from casmi.molgraph import graph_cache

    KeyIndex.lookup = ordered_lookup
    base = args.phase == "bind-base"
    table = pl.read_parquet(args.work / ("prepare/pool.parquet" if base else "guide/new.parquet"), columns=["smiles"])
    literal = table["smiles"].unique().sort()
    generations = {}
    for name, cache in (("fp", fp_cache()), ("graph", graph_cache())):
        paths = cache.rows(literal, workers=args.workers)
        saved = table.join(pl.DataFrame({"smiles": literal, "cache_row": paths}), on="smiles", how="left",
                           maintain_order="left", validate="m:1")["cache_row"]
        if saved.null_count():
            raise ValueError(f"unresolved {name} row before a GPU lease")
        np.save(out / f"{name}-rows.npy", saved.to_numpy())
        generations[name] = cache.generation()
    return {"physical_rows": len(table), "distinct_drawings": len(literal), "generations": generations}


class BoundRows:
    def __init__(self, cache, rows: np.ndarray):
        self.cache = cache
        self.ordinals = rows

    def rows(self, smiles: pl.Series) -> np.ndarray:
        if len(smiles) != len(self.ordinals):
            raise ValueError("the inverse store requested a different physical row set")
        return self.ordinals

    def arrays(self):
        return self.cache.arrays()


def candidate_rows(args):
    kind = args.phase.rsplit("-", 1)[-1]
    stem = "prepare/pool.parquet" if kind == "base" else "guide/new.parquet"
    return kind, pl.read_parquet(args.work / stem, columns=[*KEYS, "smiles", "formula"])


def pack(args, out: Path) -> dict:
    import torch
    from incumbent_blocks import native_blocks, write_blocks

    from casmi.inverse import score

    kind, candidates = candidate_rows(args)
    if candidates.is_empty():
        return {"rows": 0, "candidate_scan_pairs": 0, "blocks": 0, "bytes": 0}
    root = args.work / f"bind-{kind}"
    expected = json.loads((root / "complete.json").read_text())["metrics"]["generations"]
    caches = {"fp": score.fp_cache(), "graph": score.graph_cache()}
    if any(cache.generation() != expected[name] for name, cache in caches.items()):
        raise ValueError("a bound inverse cache was replaced")
    score.fp_cache = lambda: BoundRows(caches["fp"], np.load(root / "fp-rows.npy", mmap_mode="r"))
    score.graph_cache = lambda: BoundRows(caches["graph"], np.load(root / "graph-rows.npy", mmap_mode="r"))
    state = torch.load(args.w1 / "data/models/inverse.pt", map_location="cpu", weights_only=False, mmap=True)
    cfg = state["config"]["inverse"] if score.is_joint(state["config"]) else state["config"]
    config = score.InverseConfig(**cfg["model"])
    if config.cross_peaks != 64 or config.fragment_cuts != 2:
        raise ValueError("unexpected released inverse layout")
    q, spectra = queries(args)
    blocks, limit = native_blocks(score, candidates, q, spectra, config, cfg["max_peaks"])
    return write_blocks(out, blocks, limit, args.workers, expected)


def inverse(args, out: Path) -> dict:
    import torch
    from incumbent_blocks import packed_reader

    from casmi import submit
    from casmi.cuda_graph import use_expandable_segments
    from casmi.inverse import score

    kind, candidates = candidate_rows(args)
    q, spectra = queries(args)
    timings = []
    if candidates.is_empty():
        scored = candidates.select(KEYS)
    else:
        score.JointBlocks = packed_reader(args.work / f"pack-{kind}", score.tower_shape)
        use_expandable_segments()
        device = torch.device("cuda")
        started = time.monotonic()
        model, cfg = score.load_inverse(args.w1 / "data/models/inverse.pt", device, submit.unseen_lib_default())
        print(f"inverse model restored after {time.monotonic() - started:.3f}s", flush=True)
        progress = score.tqdm

        def traced(iterable, *values, **opts):
            if opts.get("desc") != "joint scores":
                yield from progress(iterable, *values, **opts)
                return
            loop_start = time.monotonic()
            mark = loop_start
            for i, item in enumerate(progress(iterable, *values, **opts)):
                received = time.monotonic()
                if i == 0:
                    print(f"first inverse block received after {received - loop_start:.3f}s of loading", flush=True)
                yield item
                torch.cuda.synchronize()
                finished = time.monotonic()
                row = {"block": i, "rows": len(item["cand"]), "pairs": len(item["pair_cand"]),
                       "producer_wait_s": received - mark, "elapsed_block_s": finished - mark}
                timings.append(row)
                if i == 0 or (i + 1) % 10 == 0:
                    print(json.dumps(row), flush=True)
                mark = finished

        score.tqdm = traced
        scored = score.score_candidates(model, cfg, candidates, q, spectra, device, workers=0)
    if not candidates.select(KEYS).equals(scored.select(KEYS)):
        raise ValueError("the inverse scorer returned different physical candidates")
    scored.write_parquet(out / "inverse.parquet")
    (out / "blocks.json").write_text(json.dumps(timings, indent=2) + "\n")
    scans = {qid: len(group) for qid, group in q.select("qid", "spectra").iter_rows()}
    return {"rows": len(scored), "candidate_scan_pairs": sum(scans[qid] * n for qid, n in
            candidates.group_by("qid").len().iter_rows()), "blocks": len(timings)}


def base_cpu(args, out: Path) -> dict:
    from incumbent_reference import cpu_evidence, load_hits

    from casmi.cache import KeyIndex

    KeyIndex.lookup = ordered_lookup
    pool = pl.read_parquet(args.work / "prepare/pool.parquet")
    q, spectra = queries(args)
    hits = load_hits(args.hits, args.reference, args.test, getattr(args, "development_binding", None))
    evidence = cpu_evidence(pool, q, spectra, args.reference, hits, workers=args.workers)
    evidence.write_parquet(out / "cpu.parquet")
    return {"rows": len(evidence)}


def guide(args, out: Path) -> dict:
    from incumbent_guide import indexed_guided
    from incumbent_reference import cpu_evidence, load_hits

    from casmi import submit
    from casmi.cache import KeyIndex

    KeyIndex.lookup = ordered_lookup
    pool = pl.read_parquet(args.work / "prepare/pool.parquet")
    q, spectra = queries(args)
    hits = load_hits(args.hits, args.reference, args.test, getattr(args, "development_binding", None))
    start = time.monotonic()
    prior = args.work / "base-cpu/cpu.parquet"
    if prior.with_name("complete.json").is_file():
        cpu = pl.read_parquet(prior)
    else:
        cpu = cpu_evidence(pool, q, spectra, args.reference, hits, workers=args.workers)
    base_features_s = time.monotonic() - start
    inverse = pl.read_parquet(args.work / "inverse-base/inverse.parquet")
    if not inverse.select(KEYS).equals(pool.select(KEYS)):
        raise ValueError("base evidence belongs to a different candidate order")
    evidence = submit.aligned(inverse, cpu)
    ranked = submit.aligned(pool, evidence)
    start = time.monotonic()
    ranked = ranked.with_columns(score=pl.Series(fold_mean(args.w1 / "data/models/ranker", ranked, args.workers)))
    ranker_s = time.monotonic() - start
    references = submit.reference_smiles(ranked.lazy(), ranked.lazy(), 5, "score")
    masses = pl.read_parquet(args.work / "prepare/masses.parquet")
    start = time.monotonic()
    if args.guide_isomers is None:
        added = submit.guided(masses, references, 20, 10.0, args.workers)
    else:
        added = indexed_guided(masses, references, args.guide_isomers, args.workers, out)
    grown = submit.merge_guided(pool, added, None, args.workers).sort(*KEYS)
    generation_s = time.monotonic() - start
    new = grown.join(pool.select(KEYS), on=KEYS, how="anti").sort(*KEYS)
    grown.write_parquet(out / "pool.parquet")
    new.write_parquet(out / "new.parquet")
    evidence.write_parquet(out / "base-evidence.parquet")
    if new.height:
        cpu_evidence(new, q, spectra, args.reference, hits, workers=args.workers).write_parquet(out / "new-cpu.parquet")
    scan_counts = {qid: len(group) for qid, group in q.select("qid", "spectra").iter_rows()}
    return {"rows": len(grown), "guided_new": len(new), "base_features_s": base_features_s, "ranker_s": ranker_s,
            "generation_s": generation_s,
            "new_candidate_scan_pairs": sum(scan_counts[qid] * n for qid, n in new.group_by("qid").len().iter_rows())}


def shortlist(args, out: Path, *, warm_forward: bool = True) -> dict:
    from casmi import submit

    grown = pl.read_parquet(args.work / "guide/pool.parquet")
    base = pl.read_parquet(args.work / "guide/base-evidence.parquet")
    new = pl.read_parquet(args.work / "inverse-guided/inverse.parquet")
    sources = [base]
    if new.height:
        sources.append(new.join(pl.read_parquet(args.work / "guide/new-cpu.parquet"), on=KEYS, validate="1:1"))
    table = submit.aligned(grown, submit.extend(grown.select(KEYS), sources))
    models = args.w1 / "data/models"
    start = time.monotonic()
    table = table.with_columns(score=pl.Series(fold_mean(models / "ranker_g", table, args.workers)))
    ranker_s = time.monotonic() - start
    positions = table.select(submit.shortlist(500, "score"))["score"]
    pool = table.select(*KEYS, "smiles", "formula", "score").with_columns(shortlist=positions)
    pool.write_parquet(out / "stage1.parquet")
    chosen = table.filter(positions)
    chosen.write_parquet(out / "shortlist.parquet")
    start = time.monotonic()
    if warm_forward:
        from casmi.forward.score import candidate_store

        candidate_store(chosen["smiles"].unique().sort().to_list(), args.workers)
    return {"stage1_rows": len(pool), "shortlist_rows": len(chosen), "ranker_s": ranker_s,
            "warm_forward_s": time.monotonic() - start}


def pack_forward(args, out: Path) -> dict:
    from incumbent_forward import stage

    from casmi.cache import KeyIndex

    KeyIndex.lookup = ordered_lookup
    chosen = pl.read_parquet(args.work / "shortlist/shortlist.parquet", columns=[*KEYS, "smiles"])
    q, spectra = queries(args)
    return stage(out, args.w1 / "data/models/forward.pt", chosen, spectra,
                 dict(q.select("qid", "spectra").iter_rows()), args.workers)


def stage2(args, out: Path) -> dict:
    from incumbent_forward import bind as bind_forward

    from casmi.cuda_graph import use_expandable_segments
    from casmi.forward.score import forward_scores

    use_expandable_segments()
    models = args.w1 / "data/models"
    chosen = pl.read_parquet(args.work / "shortlist/shortlist.parquet", columns=[*KEYS, "smiles"])
    q, spectra = queries(args)
    peaks = out / "features"
    staged = bind_forward(args.work / "pack-forward")
    start = time.monotonic()
    forward = forward_scores(
        models / "forward.pt", chosen.select(*KEYS, "smiles"), dict(q.select("qid", "spectra").iter_rows()),
        spectra, args.workers, lib_as={}, peaks=peaks,
    )
    forward_s = time.monotonic() - start
    forward.write_parquet(out / "forward.parquet")
    scan_count = dict(q.select("qid", pl.col("spectra").list.len()).iter_rows())
    return {"rows": len(forward), "forward_s": forward_s, "staged": staged,
            "forward_candidate_scan_pairs": sum(scan_count[qid] * n for qid, n in chosen.group_by("qid").len().iter_rows())}


def readout_phase(args, out: Path) -> dict:
    from incumbent_forward import prepare_readout, readout

    if args.phase == "readout-pack":
        return prepare_readout(out, args.work / "stage2", args.work / "pack-forward")
    from casmi.cuda_graph import use_expandable_segments

    use_expandable_segments()
    return readout(out, args.work / "stage2", args.work / "readout-pack", args.w1 / "data/models/readout.pt")


def rank_stage2(args, out: Path, *, with_forward: bool = True) -> dict:
    from casmi.rank import above_shortlist

    stage1 = pl.read_parquet(args.work / "shortlist/stage1.parquet")
    chosen = pl.read_parquet(args.work / "shortlist/shortlist.parquet")
    if not chosen.select(KEYS).equals(stage1.filter("shortlist").select(KEYS)):
        raise ValueError("stage-two shortlist has different physical rows")
    table = chosen
    if with_forward:
        forward = pl.read_parquet(args.work / "stage2/forward.parquet")
        readout = pl.read_parquet(args.work / "readout/forward-readout.parquet")
        f = forward.join(readout, on=KEYS, how="left", validate="1:1")
        table = chosen.join(f, on=KEYS, how="left", maintain_order="left", validate="1:1")
    start = time.monotonic()
    raw = fold_mean(args.w1 / "data/models/ranker_s2", table, args.workers)
    ranker_s = time.monotonic() - start
    chosen.select(KEYS).with_columns(stage2=pl.Series(raw)).write_parquet(out / "raw-stage2.parquet")
    lifted = above_shortlist(stage1["score"].to_numpy(), stage1["shortlist"].to_numpy(), raw)
    ranked = stage1.drop("shortlist").with_columns(score=pl.Series(lifted))
    ranked.write_parquet(out / "stage2.parquet")
    return {"stage1_rows": len(stage1), "stage2_rows": len(table), "ranker_s": ranker_s}


def writer(args, out: Path) -> dict:
    import incumbent_writer

    incumbent_writer.environment()
    if args.phase == "writer-read":
        return incumbent_writer.read_shortlist(args, out)
    if args.phase == "writer-read-post":
        return incumbent_writer.post_teacher(args.work / "writer-pack", args.work / "writer-read", out)
    if args.phase == "writer-decode":
        return incumbent_writer.decode(args, out)
    if args.phase == "writer-written-read":
        return incumbent_writer.read_written(args, out)
    if args.phase == "writer-written-post":
        return incumbent_writer.post_teacher(args.work / "writer-written-pack", args.work / "writer-written-read", out)
    q, spectra = queries(args)
    action = {"writer-pack": incumbent_writer.prepare, "writer-written-pack": incumbent_writer.pack_written,
              "writer": incumbent_writer.issue}[args.phase]
    return action(args, out, q, spectra)


def issue_answers(rows: pl.DataFrame, q: pl.DataFrame, workers: int, out: Path) -> dict:
    from casmi import submit
    from casmi.eval.candidates import metric_keys

    answers = q.select("qid").join(submit.top_answers(rows, "score", workers), on="qid", how="left",
                                   validate="1:1", maintain_order="left")
    answers = answers.with_columns(smiles=pl.when(pl.col("smiles").list.len() > 0).then("smiles").otherwise(
        pl.lit([submit.FALLBACK], dtype=pl.List(pl.String)),
    ))
    answers.write_parquet(out / "issued.parquet")
    slots = answers.with_columns(slot=pl.int_ranges(1, pl.col("smiles").list.len() + 1, dtype=pl.UInt8)).explode(
        "slot", "smiles", empty_as_null=False,
    )
    keys = metric_keys(slots["smiles"].unique().to_list(), workers).rename({"key": "scorer_key"})
    slots.join(keys, on="smiles", validate="m:1", maintain_order="left").write_parquet(out / "issued-slots.parquet")
    return {"issued_bags": len(answers), "issued_slots": len(slots)}


def issue(args, out: Path) -> dict:
    rows = pl.read_parquet(args.work / "writer/issuer-input.parquet")
    q, _ = queries(args)
    return issue_answers(rows, q, args.workers, out)


def main() -> None:
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        os.setpriority(os.PRIO_PROCESS, 0, 10)

    from incumbent_compare import compare
    from incumbent_projection import project

    from casmi import usage

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    for name in ("test", "reference", "hits", "w1", "writer", "work"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--writer-rng", type=Path, help="previous tranche's native stream position")
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 9))
    parser.add_argument("--guide-isomers", type=Path, help="registered packed fingerprints for guided seed selection")
    args = parser.parse_args()
    if args.start < 0 or args.stop <= args.start:
        parser.error("the replay needs an increasing query range")
    writer_phase = args.phase.startswith("writer")
    if writer_phase and bool(args.start) != bool(args.writer_rng):
        parser.error("subsequent writer tranches require the preceding native stream state")
    args.work.mkdir(parents=True, exist_ok=True)
    dest = args.work / args.phase
    if dest.exists():
        raise FileExistsError(dest)
    expected = (args.writer / "src/casmi" if writer_phase else args.w1 / "src/casmi").resolve()
    if args.phase == "catalogue-q":
        expected = Path(__file__).resolve().parents[2] / "src/casmi"
    import casmi
    if Path(casmi.__file__).parent.resolve() != expected:
        raise ValueError(f"wrong frozen runtime for {args.phase}")
    action = {
        "prepare": prepare, "bind-base": bind, "pack-base": pack, "base-cpu": base_cpu, "inverse-base": inverse, "guide": guide,
        "bind-guided": bind, "pack-guided": pack, "inverse-guided": inverse, "shortlist": shortlist,
        "pack-forward": pack_forward, "stage2": stage2, "readout-pack": readout_phase, "readout": readout_phase,
        "rank-stage2": rank_stage2, "writer-pack": writer, "writer-read": writer, "writer-read-post": writer,
        "writer-decode": writer, "writer-written-pack": writer, "writer-written-read": writer, "writer-written-post": writer,
        "writer": writer, "issue": issue, "compare": compare,
        "catalogue-q": project,
    }[args.phase]
    parents = {
        "prepare": [], "bind-base": ["prepare"], "pack-base": ["bind-base", "prepare"], "base-cpu": ["prepare"],
        "inverse-base": ["pack-base", "prepare"], "guide": ["inverse-base", "prepare"], "bind-guided": ["guide"],
        "pack-guided": ["bind-guided", "guide"], "inverse-guided": ["pack-guided", "guide"],
        "shortlist": ["guide", "inverse-guided"], "pack-forward": ["shortlist"], "stage2": ["shortlist", "pack-forward"],
        "readout-pack": ["stage2", "pack-forward"], "readout": ["readout-pack"],
        "rank-stage2": ["shortlist", "stage2", "readout"], "writer-pack": ["rank-stage2"], "writer-read": ["writer-pack"],
        "writer-read-post": ["writer-pack", "writer-read"], "writer-decode": ["writer-pack"],
        "writer-written-pack": ["writer-pack", "writer-decode"], "writer-written-read": ["writer-written-pack"],
        "writer-written-post": ["writer-written-pack", "writer-written-read"],
        "writer": ["rank-stage2", "writer-pack", "writer-read-post", "writer-decode", "writer-written-pack", "writer-written-post"],
        "issue": ["writer"], "compare": ["shortlist", "readout", "rank-stage2", "writer", "issue"], "catalogue-q": ["writer"],
    }[args.phase]
    if args.phase == "guide" and (args.work / "base-cpu/complete.json").is_file():
        parents.append("base-cpu")
    reference = digest(args.reference / "manifest.json")
    query_input = bound_queries(args.test)
    if args.phase == "guide" and args.guide_isomers is not None:
        from casmi import _moved

        home = Path(__file__).resolve().parent
        source = home.parents[1] / "src" / "casmi"
        guide_index = {"adapter": digest(home / "incumbent_guide.py"),
                       "guided": digest(_moved.package_file("generate/guided.py", source)),
                       "fingerprint_bits": digest(_moved.package_file("fingerprint_bits.py", source)),
                       "store": digest(args.guide_isomers / "meta.json")}
    else:
        guide_index = None
    if args.phase in ("compare", "catalogue-q"):
        binding = json.loads((args.test.parent / "manifest.json").read_text())
        require_file(args.test.parent / "answers.parquet", binding["outputs"]["answers.parquet"])
    runtime = {"w1": digest(args.w1 / "mount.json"), "writer": digest(args.writer / "casmi-writer.json")}
    driver = digest(Path(__file__).resolve())
    block_driver = (digest(Path(__file__).with_name("incumbent_blocks.py"))
                    if args.phase.startswith(("pack-", "inverse-")) else None)
    if args.phase in ("pack-forward", "stage2", "readout-pack", "readout"):
        block_driver = digest(Path(__file__).with_name("incumbent_forward.py"))
    if writer_phase:
        block_driver = digest(Path(__file__).with_name("incumbent_writer.py"))
    if args.phase == "catalogue-q":
        block_driver = digest(Path(__file__).with_name("incumbent_projection.py"))
    saved = {}
    for name in parents:
        previous = args.work / name / "complete.json"
        record = json.loads(previous.read_text())
        if (record["query_range"] != [args.start, args.stop]
                or record["query_input"] not in (query_input, digest(args.test / "queries.parquet"))
                or record["reference"] != reference):
            raise ValueError(f"{name} belongs to different bags or a different reference guard")
        if name == "base-cpu" and record["hits"] != digest(args.hits / "manifest.json"):
            raise ValueError("base CPU evidence belongs to a different analogue score table")
        for output, expected in record["outputs"].items():
            require_file(previous.parent / output, expected)
        saved[name] = digest(previous)
    if args.writer_rng:
        previous = json.loads((args.writer_rng.parent / "complete.json").read_text())
        if (previous["phase"] != "writer" or previous["query_range"][1] != args.start
                or previous["query_input"] != query_input or previous["reference"] != reference
                or previous["runtime"] != runtime):
            raise ValueError("the writer continuation is from a different profile or non-adjacent tranche")
        require_file(args.writer_rng, previous["outputs"]["writer-rng.npy"])
        for name, expected in previous["outputs"].items():
            if name in ("cands-drawings.parquet", "written-drawings.parquet"):
                require_file(args.writer_rng.parent / name, expected)
    with tempfile.TemporaryDirectory(dir=args.work, prefix=f".{args.phase}.") as temp:
        stage = Path(temp)
        with usage.Scope(whole=True, interval=0.05) as scope:
            result = action(args, stage)
        if args.phase in GPU_PHASES:
            from torch import cuda

            result["gpu_peak_bytes"] = {"allocated": cuda.max_memory_allocated(), "reserved": cuda.max_memory_reserved()}
        binding = {
            "phase": args.phase, "query_range": [args.start, args.stop], "parents": saved,
            "reference": reference, "query_input": query_input,
            "hits": digest(args.hits / "manifest.json") if args.phase in ("base-cpu", "guide") else None,
            "writer_rng": digest(args.writer_rng) if args.writer_rng else None,
            "driver": driver, "runtime": runtime, "metrics": result, "scope": scope.report(),
            "outputs": {path.relative_to(stage).as_posix(): digest(path)
                        for glob in ("*.parquet", "*.npy", "*.npz", "*.json", "features/*")
                        for path in stage.glob(glob) if path.is_file()},
        }
        if guide_index is not None:
            binding["guide_index"] = guide_index
        if block_driver is not None:
            binding["block_driver"] = block_driver
        (stage / "complete.json").write_text(json.dumps(binding, indent=2) + "\n")
        stage.rename(dest)
    print(json.dumps(binding, indent=2))


if __name__ == "__main__":
    main()
