"""Read true-width W1 K16 proposals with the fixed verifier checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.c3_rerank import native, w1
from scripts.c3_rerank.report import blend, check
from scripts.c3_rerank.score import bind_scores, checked_packs, read
from scripts.editsearch.c3_feedback_verify import snapshot
from scripts.iso_unified.evaluate import paired

WIDTH = 16
READERS = ("omni", "e2e")
WEIGHTS = {
    "omni": Path("runs/omni/omni-np/v4-joint/ema_15528.pt"),
    "e2e": Path("runs/isoformer/e2e-v7-omni-v4-rdrop50-scalar-qstrip/ema_fixed.pt"),
}


def prepare(root: Path, out: Path) -> None:
    from casmi.omni.evaluate import count_basis

    pool_meta = root / "pool/pool.json"
    original = checked_packs(root / "native", ("w1",), read(pool_meta), "e2e")["w1"]
    native_meta = original / "native.json"
    config = read(native_meta)["config"]
    count_path = original / "count.json"
    count = read(count_path)
    base_edges = check(original / "edges.npz", count["output"])
    if (count["geometry"] != receipt.file_digest(native_meta) or
            config["packed"] != snapshot(original / "packed") or
            config["packed_spectra"] != snapshot(original / "spectra")):
        raise ValueError("W1 source geometry changed after counting")
    table = pl.read_parquet(original / "table.parquet").filter(pl.col("writer_rank") <= WIDTH)
    lists = pl.read_parquet(original / "lists_s3.parquet").filter(pl.col("rank") <= WIDTH)
    columns = ["qid", "ik14", "row", "key", "ok"]
    if not table.select(columns).sort("qid", "ik14").equals(lists.select(columns).sort("qid", "ik14")):
        raise ValueError("K16 readers have different physical candidates")
    if table.group_by("qid").len()["len"].max() != WIDTH:
        raise ValueError("unexpected W1 projection width")
    keys = native.physical_pairs(table, pl.read_parquet(original / "queries.parquet"))
    with np.load(base_edges, allow_pickle=False) as arrays:
        source_keys = arrays["keys"]
        pos = np.searchsorted(source_keys, keys)
        if (pos >= len(source_keys)).any() or not np.array_equal(source_keys[pos], keys):
            raise ValueError("W1 K16 has an uncounted physical acquisition")
        edges, hits, widest = arrays["edges"][pos], int(arrays["hits"]), int(arrays["widest"])
    out.mkdir(parents=True, exist_ok=False)
    for name in ("packed", "spectra", "fp", "raw_peaks.npy", "queries.parquet", "bags.parquet"):
        (out / name).symlink_to((original / name).resolve(), target_is_directory=(original / name).is_dir())
    table.write_parquet(out / "table.parquet")
    lists.write_parquet(out / "lists_s3.parquet")
    build = read(original / "build.json") | {
        "instances": len(keys), "rows": len(table), "projection_width": WIDTH,
        "source_native": receipt.file_digest(native_meta),
    }
    receipt.write(out / "build.json", build)
    np.savez(out / "edges.npz", keys=keys, edges=edges, hits=hits, widest=widest)
    receipt.write(out / "count.json", {
        "basis": count_basis(out, tuple(config["adducts"])), "widest": widest, "instances": len(keys),
        "source_count": receipt.file_digest(count_path), "output": receipt.file_digest(out / "edges.npz"),
    })
    proof = receipt.receipt({"pool": pool_meta, "native": native_meta, "count": count_path}, {
        "width": WIDTH, "drawings": len(table), "pairs": len(keys), "active_queries": table["qid"].n_unique(),
    })
    proof["outputs"] = {p.name: receipt.file_digest(p) for p in out.iterdir() if p.is_file()}
    receipt.write(out / "projection.json", proof)
    print(proof["config"], flush=True)


def score(root: Path, pack: Path, out: Path) -> None:
    import torch

    from casmi.cuda_graph import use_expandable_segments
    from casmi.isoformer.eval import score_bags
    from casmi.omni.evaluate import Read
    from casmi.omni.evaluate import score as omni_score

    use_expandable_segments()
    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("K16 requires the scheduled GPU lease")
    admission_path = root / "exposure.json"
    admitted = read(admission_path)
    projection = pack / "projection.json"
    plan = read(projection)
    if plan["inputs"]["pool"] != admitted["inputs"]["pool"]:
        raise ValueError("K16 projection changed the exposure-audited candidate pool")
    for name, digest in plan["outputs"].items():
        check(pack / name, digest)
    for name, weight in WEIGHTS.items():
        if ("w1" not in admitted["config"]["qualified"][name]
                or admitted["config"].get("excluded", {}).get(name, {}).get("w1")
                or receipt.file_digest(weight) != admitted["inputs"][name]):
            raise ValueError(f"{name} has no full W1 admission")
    out.mkdir(parents=True, exist_ok=False)
    times = {}
    with usage.Scope() as scope:
        start = time.monotonic()
        omni_score([pack], [Read.parse(f"k16_omni={WEIGHTS['omni']}@fp16")])
        torch.cuda.synchronize()
        times["omni"] = time.monotonic() - start
        start = time.monotonic()
        score_bags(WEIGHTS["e2e"], pack, {"default": pack}, out / "e2e-raw.parquet",
                   cands=WIDTH, ctx_k=WIDTH, max_units=1, fp_map={"default": pack / "fp"})
        torch.cuda.synchronize()
        times["e2e"] = time.monotonic() - start
        pool_meta = read(root / "pool/pool.json")
        source = check(root / "pool/pool.parquet", pool_meta["outputs"]["pool.parquet"])
        identities = ["qid", "ik14", "key"]
        spellings = pl.read_parquet(source).filter(panel="w1").select(*identities, "smiles")
        table = pl.read_parquet(pack / "table.parquet", columns=identities).join(
            spellings, on=identities, how="left", validate="1:1", maintain_order="left",
        )
        if table["smiles"].null_count():
            raise ValueError("K16 scorer lost exact source drawings")
        for reader, path in (("omni", pack / "scores/k16_omni.parquet"), ("e2e", out / "e2e-raw.parquet")):
            frame = bind_scores(pl.read_parquet(path), table, ("score",))
            if not frame["score"].is_finite().fill_null(False).all():
                raise ValueError(f"{reader} did not score the complete K16 prefix")
            frame.select(*w1.ID, pl.col("score").alias(reader)).write_parquet(out / f"{reader}.parquet")
    proof = receipt.receipt({"projection": projection, "admission": admission_path} | WEIGHTS, {
        "width": WIDTH, "times_s": times, "usage": scope.report(),
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    })
    proof["outputs"] = {p.name: receipt.file_digest(p) for p in out.glob("*.parquet")}
    receipt.write(out / "scores.json", proof)
    print(proof["config"], flush=True)



def three_way(pool: pl.DataFrame) -> pl.DataFrame:
    ranks = [pl.col("writer_rank"), *(
        pl.col(reader).rank(method="average", descending=True).over("qid") for reader in READERS
    )]
    return pool.with_columns(sum(1 / (10. + rank) for rank in ranks).alias("three_way_rrf"))


def nested_three_way(data: Path, root: Path, pool: pl.DataFrame, evidence: dict) -> pl.DataFrame:
    for reader in READERS:
        folder = root / f"score-{reader}"
        source = folder / "scores.json"
        tab = check(folder / "w1.parquet", read(source)["outputs"]["w1.parquet"])
        pool = pool.join(pl.read_parquet(tab, columns=["qid", "key", reader]),
                         on=["qid", "key"], how="left", validate="1:1")
        evidence[f"{reader}_k48_receipt"] = source
        evidence[f"{reader}_k48_scores"] = tab
    _, arrays = w1.replay(data, three_way(pool), ("three_way_rrf",), depths=(WIDTH,))
    return arrays.select("qid", "family", "three_way_rrf_at16_guarded")

def report(data: Path, root: Path, scores: Path, out: Path) -> None:
    info_path = scores / "scores.json"
    info = read(info_path)
    left = pl.read_parquet(check(scores / "omni.parquet", info["outputs"]["omni.parquet"]))
    right = pl.read_parquet(check(scores / "e2e.parquet", info["outputs"]["e2e.parquet"]))
    joined = left.join(right, on=w1.ID, validate="1:1")
    pool = w1.candidate_pool(data).filter(pl.col("writer_rank") <= WIDTH).select(*w1.ID, "writer_rank")
    arms, channels = blend(pool.join(joined, on=w1.ID, validate="1:1"), READERS)
    if len(arms) != len(pool) or len(joined) != len(left) or len(joined) != len(right):
        raise ValueError("different reader rosters in physical K16 replay")
    replay, ranks = w1.replay(data, three_way(arms), (*channels, "three_way_rrf"), depths=(WIDTH,))
    old_path = root / "report/report.json"
    prior = check(old_path.parent / "w1-query.parquet", read(old_path)["outputs"]["w1-query.parquet"])
    inputs = {"scores": info_path, "nested": prior}
    old = pl.read_parquet(prior).join(nested_three_way(data, root, pool, inputs),
                                    on=["qid", "family"], validate="1:1")
    result = {}
    for reader in (*READERS, "three_way"):
        name = f"{reader}_rrf_at16"
        col = f"{name}_guarded"
        paired_rows = ranks.select("qid", "family", col).join(
            old.select("qid", "family", pl.col(col).alias("nested")), on=["qid", "family"], validate="1:1",
        )
        if paired_rows.height != 2736:
            raise ValueError("K16 comparisons use different W1 denominators")
        stats = replay["arms"][name]["guarded"]
        result[reader] = {
            "strict": stats["strict"], "disjoint": stats["disjoint"], "C3": stats["C3"],
            "vs_nested": paired((paired_rows[col] - paired_rows["nested"]).to_numpy(), paired_rows["family"].to_numpy()),
            "changed_rr": int((paired_rows[col] != paired_rows["nested"]).sum()),
        }
    out.mkdir(parents=True, exist_ok=False)
    ranks.write_parquet(out / "query.parquet")
    proof = receipt.receipt(inputs, {"width": WIDTH})
    proof["results"] = result
    proof["outputs"] = {"query.parquet": receipt.file_digest(out / "query.parquet")}
    receipt.write(out / "report.json", proof)
    print(json.dumps(result), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode, extra in (("prepare", ()), ("score", ("pack",)), ("report", ("scores",))):
        phase = sub.add_parser(mode)
        for name in ("root", "out", *extra):
            phase.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.root, args.out)
    elif args.mode == "score":
        score(args.root, args.pack, args.out)
    else:
        report(Path("data"), args.root, args.scores, args.out)


if __name__ == "__main__":
    main()
