"""Evaluate the npneg continuations on the frozen np500 DB and W1 dev pools.

CPU: map OUT, pack OUT, fit OUT NAME, report OUT. GPU: score OUT NAME CHECKPOINT.
The pack copies the mapped molecules once in cache-row order for all checkpoints to reuse.
The fit uses the archived lab e-m1-noprov recipe at its 300-round rung.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
S1 = DATA / "tmp/inverse2_20261121"
S1P = ROOT / "runs/inverse/inverse2-s1-p/best.pt"
NP500 = DATA / "tmp/verifier_20261122/np500"
NP_STORE = DATA / "bench/np-series/input-v1/input/spectra_store"
W1_ROWS = S1 / "shortlist/roster.parquet"
W1_QUERIES = DATA / "splits/queries.parquet"
W1_STORE = DATA / "corpus/spectra_store"
NEIGHBOUR = DATA / "tmp/omnifull_20261120/anb_mk.parquet"
BASE_FIT = "e-m1-noprov:mk-s1p"
RUNS = ("s1-p", "control", "control-seed1", "npneg")
FEATURES = tuple(f"{kind}_{agg}" for kind in ("inv", "xe", "joint") for agg in ("mean", "max"))
KEY = ("qid", "ik14")
PANELS = (
    ("np500", NP500 / "rows.parquet", NP500 / "queries.parquet", NP_STORE),
    ("w1", W1_ROWS, W1_QUERIES, W1_STORE),
)
CONTRASTS = (
    ("npneg", "s1-p"),
    ("npneg", "control"),
    ("control", "s1-p"),
    ("control-seed1", "control"),
)


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def np500_rows(columns: tuple[str, ...]) -> pl.DataFrame:
    return (
        pl.scan_parquet(NP500 / "rows.parquet")
        .filter((pl.col("pool") == "db") | pl.col("is_true"))
        .select(columns)
        .collect()
        .sort("qid", maintain_order=True)
    )


def check_scores(scores: pl.DataFrame, rows: pl.DataFrame, columns: tuple[str, ...]) -> None:
    if not scores.select(KEY).equals(rows.select(KEY)):
        raise ValueError("scored rows differ from the frozen row roster")
    if not np.isfinite(scores.select(columns).to_numpy()).all():
        raise ValueError("inverse scorer returned non-finite scores")


def panel_rows(panel: str, roster: Path, columns: tuple[str, ...]) -> pl.DataFrame:
    return np500_rows(columns) if panel == "np500" else pl.read_parquet(roster, columns=list(columns))


def map_rows(out: Path) -> None:
    """Locate the fixed panels' molecule records once, before GPU admission."""
    from casmi.compile_cache import grant
    from casmi.inverse import score as inverse

    maps = out / "maps"
    maps.mkdir(parents=True, exist_ok=True)
    caches = {"fp": inverse.fp_cache(), "molgraph": inverse.graph_cache()}
    for panel, roster, _, _ in PANELS:
        rows = panel_rows(panel, roster, ("qid", "smiles"))
        mapped = inverse.featurise.ensure(rows["smiles"], caches, workers=grant())
        path = maps / f"{panel}.npz"
        with path.with_suffix(".tmp").open("wb") as file:
            np.savez(file, **mapped)
        path.with_suffix(".tmp").replace(path)
        write_json(maps / f"{panel}.json", {
            "roster_sha256": digest(roster), "map_sha256": digest(path), "rows": len(rows),
            "generation": {name: cache.generation() for name, cache in caches.items()},
        })


def stamp(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"bytes": stat.st_size, "device": stat.st_dev, "inode": stat.st_ino,
            "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}


def mapped_rows(locator: Path, roster: Path, rows: int, fps, graphs, generation: dict) -> tuple[dict, list[np.ndarray]]:
    binding = json.loads(locator.with_suffix(".json").read_text())
    if binding != {"roster_sha256": digest(roster), "map_sha256": digest(locator),
                   "rows": rows, "generation": generation}:
        raise ValueError(f"{locator} is stale or does not address the frozen roster")
    with np.load(locator, allow_pickle=False) as values:
        mapped = [values["fp"], values["molgraph"]]
    if any(row.shape != (rows,) or row.dtype.kind not in "iu" or (row < 0).any() or (row >= n).any()
           for row, n in zip(mapped, (len(fps), len(graphs)), strict=True)):
        raise ValueError(f"{locator} contains invalid cache rows")
    return binding, mapped


def pack_molecules(out: Path, mapped: list[np.ndarray], fps, graphs, workers: int) -> None:
    """The compact CSR records, in order of their original row IDs, with candidate-order row maps."""
    from casmi.e2s.graphtable import csr_window
    from casmi.inverse.score import TABLE_PIECE, MoleculeTable

    def allocate(name, shape, dtype):
        return np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)

    for row, columns, group, first in zip(mapped, MoleculeTable.columns(fps, graphs),
                                          ("fp", "graph"), ("idx", "data"), strict=True):
        unique, at = np.unique(row, return_inverse=True)
        values, offsets = csr_window(columns, unique, threads=workers, piece=TABLE_PIECE, allocate=allocate)
        for array in values.values():
            array.flush()
        np.save(out / f"{group}_off.npy", offsets[first], allow_pickle=False)
        np.save(out / f"{group}_row.npy", at, allow_pickle=False)


def pack_manifest(root: Path, sources: dict[str, Path]) -> dict:
    if not root.is_dir():
        raise ValueError(f"{root} is missing. Run the pack command under cpujob before submitting the score.")
    packed = json.loads((root / "pack.json").read_text())
    if (packed["format"] != 1 or packed["sources"] != {name: stamp(path) for name, path in sources.items()}
            or any(stamp(root / name) != saved for name, saved in packed["files"].items())):
        raise ValueError(f"{root} changed or addresses different inputs")
    return packed


def pack_rows(out: Path) -> None:
    """Gather sparse cache pages into a checkpoint-independent, read-only scoring pack."""
    from casmi.cache import locked, release_random
    from casmi.compile_cache import grant
    from casmi.inverse import score as inverse
    from casmi.queries import read_queries

    root = out / "packed"
    root.mkdir(parents=True, exist_ok=True)
    with locked(root / "lock"):
        fp_cache, graph_cache = inverse.fp_cache(), inverse.graph_cache()
        fps = inverse.FingerprintStore.cached(fp_cache)
        graphs = inverse.GraphStore.cached(graph_cache)
        generation = {"fp": fp_cache.generation(), "molgraph": graph_cache.generation()}
        for panel, roster, queries, _ in PANELS:
            locator = out / "maps" / f"{panel}.npz"
            sources = {"roster": roster, "queries": queries, "map": locator,
                       "map_binding": locator.with_suffix(".json")}
            dest = root / panel
            if dest.exists():
                pack_manifest(dest, sources)
                continue
            before = {name: stamp(path) for name, path in sources.items()}
            rows = panel_rows(panel, roster, (*KEY, "formula"))
            binding, mapped = mapped_rows(locator, roster, len(rows), fps, graphs, generation)
            query = (read_queries(queries).select("qid", "spectra")
                     .filter(pl.col("qid").is_in(rows["qid"].unique().implode())))
            query_hash = digest(queries)
            tmp = dest.with_suffix(".tmp")
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir()
            pack_molecules(tmp, mapped, fps, graphs, grant())
            release_random()
            rows.write_parquet(tmp / "rows.parquet")
            query.write_parquet(tmp / "queries.parquet")
            if (before != {name: stamp(path) for name, path in sources.items()}
                    or generation != {"fp": fp_cache.generation(), "molgraph": graph_cache.generation()}):
                raise ValueError(f"{panel}'s inputs changed while it was packed")
            write_json(tmp / "pack.json", {"format": 1, "binding": binding, "queries_sha256": query_hash,
                                           "sources": before, "files": {f.name: stamp(f) for f in tmp.iterdir()}})
            tmp.rename(dest)
            print(f"{panel}: packed {len(rows):,} candidates and {len(query):,} queries", flush=True)


def read_molecules(root: Path):
    from casmi.inverse.score import FingerprintStore, GraphStore

    def array(name):
        return np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)

    fps = FingerprintStore(array("idx"), array("val") if (root / "val.npy").is_file() else None, array("fp_off"))
    graphs = GraphStore(array("data"), array("graph_off"))
    return array("fp_row"), array("graph_row"), fps, graphs


def score(out: Path, name: str, checkpoint: Path) -> None:
    import torch

    from casmi.compile_cache import grant
    from casmi.inverse import score as inverse
    from casmi.spectra import SpectrumStore

    target = out / name
    target.mkdir(parents=True, exist_ok=True)
    packs = []
    for panel, roster, queries, store in PANELS:
        locator = out / "maps" / f"{panel}.npz"
        root = out / "packed" / panel
        manifest = pack_manifest(root, {"roster": roster, "queries": queries, "map": locator,
                                        "map_binding": locator.with_suffix(".json")})
        packs.append((panel, root, store, manifest))
    inverse.use_expandable_segments()
    inverse.use_blocking_sync()
    inverse.BLOCK_CANDS = 8192  # bounded molecule-token slab beside the desktop
    device = torch.device("cuda")
    model, cfg = inverse.load_inverse(checkpoint, device)
    if model.spec.redirectable:
        raise ValueError("npneg comparison requires physics-conditioned inverse checkpoints")
    record = {"checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint)}
    for panel, root, store, manifest in packs:
        started = time.monotonic()
        binding = manifest["binding"]
        rows = pl.read_parquet(root / "rows.parquet")
        query = pl.read_parquet(root / "queries.parquet")
        torch.cuda.reset_peak_memory_stats()
        scores = inverse.score_joint(model, cfg, rows, query, SpectrumStore(store), device, workers=grant(),
                                     mapped=read_molecules(root))
        check_scores(scores, rows, FEATURES)
        path = target / f"{panel}.parquet"
        tmp = path.with_suffix(".tmp")
        scores.write_parquet(tmp)
        tmp.replace(path)
        record[panel] = {
            "rows": len(scores),
            "roster_sha256": binding["roster_sha256"],
            "map_sha256": binding["map_sha256"],
            "queries_sha256": manifest["queries_sha256"],
            "pack_sha256": digest(root / "pack.json"),
            "scans": int(query.select(pl.col("spectra").list.len().sum()).item()),
            "allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "wall_s": round(time.monotonic() - started, 3),
        }
        print(json.dumps({panel: record[panel]}), flush=True)
        del rows, scores
        torch.cuda.empty_cache()
    write_json(target / "scores.json", record)


def ranker_lab():
    sys.path.insert(0, str(ROOT / "scripts/ranker"))
    import lab

    return lab


def arm(name: str) -> str:
    return f"e-m1-noprov:mk-npneg-{name}"


def private_lab(lab, out: Path) -> None:
    archived = lab.LAB
    lab.LAB = out / "lab"
    lab.LAB.mkdir(parents=True, exist_ok=True)
    for name in ("queries.parquet", "rows_full.parquet", "rows_train.parquet"):
        path = lab.LAB / name
        with contextlib.suppress(FileExistsError):
            path.symlink_to(archived / name)
        if path.resolve() != (archived / name).resolve():
            raise ValueError(f"{path} has a different lab input")
    lab.VARIANTS = lab.LAB / "variants"


def fit(out: Path, name: str) -> None:
    lab = ranker_lab()
    target = out / name
    base = json.loads((lab.LAB / "arms" / BASE_FIT / "fit.json").read_text())
    if lab.lightgbm_build() != base["lightgbm"]["build"]:
        raise ValueError(f"use the archived LightGBM wheel: {base['lightgbm']['build']}")
    if digest(NEIGHBOUR) != base["variant_inputs"]["neighbour"]["sha256"]:
        raise ValueError("anb_mk neighbour component differs from the S1-P fit")
    scores = target / "w1.parquet"
    receipt = json.loads((target / "scores.json").read_text())
    if receipt["w1"]["roster_sha256"] != digest(W1_ROWS):
        raise ValueError("scoring used a different shortlist roster")
    spec, variant = arm(name).split(":")
    private_lab(lab, out)
    lab.BINNED = target / "binned"
    prep = lab.VARIANTS / variant / "prep.json"
    if not prep.exists():
        lab.prep(variant, neighbour=NEIGHBOUR, extra=scores, replace_native=True)
    manifest = json.loads(prep.read_text())
    if manifest["inputs"]["extra"]["sha256"] != digest(scores):
        raise ValueError(f"{prep} used different W1 scores")
    lab.ARMS[spec] = replace(lab.ARMS[spec], rounds=300)
    lab.fit(arm(name))
    actual = json.loads((lab.LAB / "arms" / arm(name) / "fit.json").read_text())
    expected = base["spec"] | {"rounds": 300, "variant": variant}
    if actual["spec"] != expected or actual["folds_sha256"] != base["folds_sha256"]:
        raise ValueError("noprov recipe or fold map differs from the S1-P reference")


def attach_rr(queries: pl.DataFrame, rows: pl.DataFrame, scores: dict[str, np.ndarray]) -> pl.DataFrame:
    from casmi.metric import grouped_rr

    qid = rows["qid"].to_numpy()
    if not len(qid) or not rows["qid"].is_sorted():
        raise ValueError("RR needs nonempty rows grouped in query order")
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    truth = rows["is_true"].to_numpy()
    keys = rows["mkey"].to_list()
    per = {}
    ok = {}
    for name, values in scores.items():
        finite = np.isfinite(values)
        rr = grouped_rr(starts, truth, np.where(finite, values, np.nan), keys=keys)
        per[name] = np.nan_to_num(rr, nan=0.0)
        ok[name + "_truth_scored"] = np.logical_or.reduceat(truth & finite, starts)
    return queries.join(pl.DataFrame({"qid": qid[starts], **per, **ok}), on="qid", how="left", validate="1:1",
                        maintain_order="left").with_columns(
        pl.col(*per).fill_null(0.0), pl.col(*ok).fill_null(False),
    )


def score_columns(name: str, table: pl.DataFrame) -> dict[str, np.ndarray]:
    return {f"{name}/{column}": table[column].to_numpy() for column in ("inv_mean", "xe_mean", "joint_mean")}


def np500_report(out: Path) -> tuple[pl.DataFrame, dict]:
    from casmi.bench.__main__ import paired_intervals
    from casmi.compile_cache import grant
    from casmi.eval.candidates import metric_keys

    rows = np500_rows((*KEY, "smiles", "isomer_row", "is_true"))
    queries = pl.read_parquet(NP500 / "query_list.parquet", columns=["qid", "key", "stratum"])
    index = rows["isomer_row"].to_numpy()
    store = DATA / "e2s/isomers"
    ik14 = np.load(store / "ik14.npy", mmap_mode="r")
    if (index < 0).any() or (index >= len(ik14)).any() or not np.array_equal(
            ik14[index], rows["ik14"].to_numpy().astype("S14")):
        raise ValueError("np500 rows no longer address the catalogue identity store")
    # The frozen pool is one truth formula per query. The store's representatives collapse
    # metric-equivalent rows within that formula, including the truth's catalogue drawing.
    identities = np.load(store / "ident.npy", mmap_mode="r")[index]
    rows = rows.with_columns(mkey=pl.Series(identities).cast(pl.String))
    if rows.select(pl.struct("qid", "mkey").is_duplicated().any()).item():
        raise ValueError("np500 DB pool repeats catalogue identities within a query")
    truth = rows.filter("is_true").select("qid", "smiles")
    checked = (truth.join(metric_keys(truth["smiles"].to_list(), grant()), on="smiles", validate="m:1")
               .join(queries.select("qid", pl.col("key").alias("panel_key")), on="qid", validate="1:1"))
    if checked.height != queries.height or not (checked["key"] == checked["panel_key"]).fill_null(False).all():
        raise ValueError("the np500 DB pool lost a labelled metric key")
    ref = (
        pl.scan_parquet(S1 / "s1b/np500/s1-p/inverse.parquet")
        .join(rows.select(KEY).lazy(), on=list(KEY), how="semi", maintain_order="left")
        .collect()
    )
    scores = {}
    for name in RUNS:
        s = ref if name == "s1-p" else pl.read_parquet(out / name / "np500.parquet")
        check_scores(s, rows, FEATURES)
        scores.update(score_columns(name, s))
    per = attach_rr(queries, rows, scores)
    blocks = ["inv_mean", "xe_mean", "joint_mean"]
    report = {}
    for column in blocks:
        delta = np.column_stack([per[f"{a}/{column}"] - per[f"{b}/{column}"] for a, b in CONTRASTS])
        means = delta.mean(axis=0)
        ci = paired_intervals(delta, per["stratum"].to_numpy(), 2000)
        report[column] = {
            "n": per.height,
            "mrr": {name: float(per[f"{name}/{column}"].mean()) for name in RUNS},
            "truth_scored": {name: int(per[f"{name}/{column}_truth_scored"].sum()) for name in RUNS},
            "paired": {f"{a}-{b}": [float(m), *bounds] for (a, b), m, bounds in zip(CONTRASTS, means, ci, strict=True)},
        }
    return per, report


def w1_report(out: Path) -> tuple[pl.DataFrame, dict]:
    from casmi.fusion import fused

    lab = ranker_lab()
    archive = json.loads((S1 / "s1stage2/scores/s1-p.json").read_text())
    if archive["sha256"] != digest(S1P):
        raise ValueError("the S1-P W1 score archive comes from a different checkpoint")
    b, listed, index, _, _, queries = lab.read_base("all")
    queries = queries.with_row_index("qid")
    rows = pl.read_parquet(lab.LAB / "rows_full.parquet", columns=[*KEY, "mkey"])
    truth = b.queries.select("qid", pl.col("truth_key").alias("truth_mkey")).with_columns(
        pl.col("qid").cast(pl.UInt32))
    rows = (
        rows.with_columns(pl.col("qid").cast(pl.UInt32), pl.col("mkey").cast(pl.String).replace("", None))
        .join(truth, on="qid", how="left", validate="m:1", maintain_order="left")
        .with_columns(is_true=(pl.col("mkey") == pl.col("truth_mkey")).fill_null(False))
    )
    if not np.array_equal(np.sort(index), np.arange(rows.height)):
        raise ValueError("bench-to-shortlist map is not a permutation of the frozen shortlist")
    # Fusion uses the same per-formula ranking and score arithmetic as lab.R.fuse_q.
    fusion_rows = pl.DataFrame({"qid": rows["qid"].gather(index), "formula": b.rows["formula_code"][listed],
                                "q": b.rows["q"][listed]}).with_columns(pl.col("q").fill_nan(None))
    archived_lab = lab.LAB
    scores = {}
    variants = {"s1-p": BASE_FIT} | {name: arm(name) for name in RUNS[1:]}
    for name, variant in variants.items():
        if name == "s1-p":
            archived = pl.read_parquet(S1 / "s1stage2/scores/s1-p.parquet")
            native = archived.select(*KEY, *(pl.col(f"{c}_own").alias(c) for c in FEATURES))
        else:
            native = pl.read_parquet(out / name / "w1.parquet")
        check_scores(native, rows, FEATURES)
        scores.update(score_columns(name, native))
        lab.LAB = archived_lab if name == "s1-p" else out / "lab"
        try:
            rank = lab.scores_of(f"{variant}@300")
        finally:
            lab.LAB = archived_lab
        if not np.isfinite(rank).all():
            raise ValueError(f"{variant}: unscored shortlist rows")
        scores[f"{name}/noprov"] = rank
        rank_fused = np.empty_like(rank)
        rank_fused[index] = fused(
            fusion_rows.with_columns(pl.Series("s", rank[index])), "q", 2.0, ["s"],
        )["s"].to_numpy()
        scores[f"{name}/noprov+2q"] = rank_fused
    per = attach_rr(queries, rows, scores)
    report = {}
    for column in ("inv_mean", "xe_mean", "joint_mean", "noprov", "noprov+2q"):
        values = [f"{name}/{column}" for name in RUNS]
        levels = per.select(values).to_numpy()
        delta = np.column_stack([per[f"{a}/{column}"] - per[f"{b}/{column}"] for a, b in CONTRASTS])
        cells = {}
        for cell, mask in lab.units(per, e180=True).items():
            sampled = lab.cluster_boot(delta[mask], np.zeros(mask.sum(), np.int8),
                                       per["family"].to_numpy()[mask], {0: 1.0})
            cells[cell] = {
                "n": int(mask.sum()),
                "mrr": dict(zip(RUNS, levels[mask].mean(axis=0).tolist(), strict=True)),
                "truth_scored": {name: int(per[f"{name}/{column}_truth_scored"].to_numpy()[mask].sum())
                                 for name in RUNS},
                "paired": {f"{a}-{b}": [float(d), *bounds] for (a, b), d, bounds in zip(
                    CONTRASTS, delta[mask].mean(axis=0), np.quantile(sampled, [0.025, 0.975], axis=0).T, strict=True)},
            }
        for mix_name, mix in lab.mixes(e180=True).items():
            cell = per["cell"].to_numpy()
            include = np.isin(cell, list(mix))
            boot = lab.cluster_boot(delta[include], cell[include], per["family"].to_numpy()[include], mix,
                                    qw=per["w_obs"].to_numpy()[include])
            cells[mix_name] = {
                "mrr": {name: lab.mix_mean(levels[:, i], per, mix) for i, name in enumerate(RUNS)},
                "paired": {f"{a}-{b}": [lab.mix_mean(delta[:, j], per, mix), *bounds]
                           for j, ((a, b), bounds) in enumerate(zip(
                               CONTRASTS, np.quantile(boot, [0.025, 0.975], axis=0).T, strict=True))},
            }
        report[column] = cells
    return per, report


def report(out: Path) -> None:
    np_per, np_summary = np500_report(out)
    w1_per, w1_summary = w1_report(out)
    np_per.write_parquet(out / "np500-per-query.parquet")
    w1_per.write_parquet(out / "w1-per-query.parquet")
    metrics = {"metric": "expected RR@25 by metric_key", "paired_intervals": "95%",
               "np500": np_summary, "w1": w1_summary}
    write_json(out / "read.json", metrics)
    print(json.dumps({"np500": np_summary["joint_mean"], "w1_noprov+2q": {
        cell: w1_summary["noprov+2q"][cell] for cell in ("np·non", "pub·non", "boardw")
    }}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("map", "pack", "score", "fit", "report"):
        command = sub.add_parser(action)
        command.add_argument("out", type=Path)
        if action in ("score", "fit"):
            command.add_argument("name", choices=RUNS[1:])
        if action == "score":
            command.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    match args.action:
        case "map":
            map_rows(args.out.resolve())
        case "pack":
            pack_rows(args.out.resolve())
        case "score":
            score(args.out.resolve(), args.name, args.checkpoint.resolve())
        case "fit":
            fit(args.out.resolve(), args.name)
        case "report":
            report(args.out.resolve())


if __name__ == "__main__":
    main()
