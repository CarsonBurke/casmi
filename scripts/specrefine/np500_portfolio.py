"""Compare production C3 candidate caps on the frozen, same-formula NP500 shelf."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt, usage  # noqa: E402
from casmi.aligned.specrefine.eval import paired_difference  # noqa: E402
from casmi.compile_cache import pool_size  # noqa: E402
from kaggle.writer.c3_v7_infer import POOL_BUDGETS, WAVE_WIDTH, infer_v7  # noqa: E402
from scripts.aligned.eval_core_decorator import _worker_canon_queries  # noqa: E402
from scripts.aligned.export_kaggle_bf16 import export_bf16_checkpoint  # noqa: E402
from scripts.aligned.stage1_guided_decode import NP500_SPECTRA  # noqa: E402
from scripts.aligned.w1_c3_rescue import TOP3_SLICES, _init_prep  # noqa: E402
from scripts.specrefine.eval_blind import GUARD, signed_panel  # noqa: E402
from scripts.specrefine.w1_portfolio import novel_writer_keys  # noqa: E402

NATIVE = Path("data/tmp/iso_rag_20261125/wide-donors/np500-k128-input")
SCORE = Path("data/tmp/e2e_v10_2_20261127/eval/np500-k128.parquet")
BUNDLE = Path("data/tmp/kaggle_c3_live_20261126/package-v7")
POOL = "k16_3eng"
CAP4, CAP5, CAPCD, _ = POOL_BUDGETS[POOL]
CAPS = {"v4": CAP4, "v5": CAP5, "alt_v5": CAP5, "cd2": CAPCD}
SCOPE = "fixed same-formula NP500 E2E-v10.2 shelf, truth masked; production C3 candidate caps before verifier"


def stage(out: Path) -> None:
    manifest_path = NATIVE / "input.json"
    archive = json.loads(manifest_path.read_text())["tables"]
    paths = {k: NATIVE / archive[k]["path"] for k in ("bags", "candidates", "drawings")}
    for role, path in paths.items():
        if receipt.file_digest(path) != archive[role]["digest"]:
            raise ValueError(f"NP500 native {role} changed")

    unsigned = pl.read_parquet(paths["candidates"])
    scores = pl.read_parquet(SCORE, columns=["bag_id", "qid", "ik14", "score"])
    on = ["bag_id", "qid", "ik14"]
    if scores.height != unsigned.height:
        raise ValueError("native NP500 and E2E score row counts differ")
    scored = unsigned.join(scores, on=on, how="inner", validate="1:1")
    if scored.height != unsigned.height or not scored.select(pl.col("score").is_finite().all()).item():
        raise ValueError("native NP500 and E2E scores lack complete finite key-matched coverage")

    # A query's later bag is the frozen absent sibling where it exists.
    selected = (scored.select("qid", "bag_id").unique().group_by("qid")
                .agg(pl.col("bag_id").max(), pl.len().alias("views")).sort("qid"))
    labels = signed_panel("np500", labels=True).select(pl.col("qid").cast(pl.UInt32), "mkey")
    retained = scored.join(selected, on=["qid", "bag_id"], how="inner", validate="m:1")
    residual = retained.join(labels, on="qid", validate="m:1").filter(pl.col("key") == pl.col("mkey"))
    masked = sorted(residual["qid"].unique().to_list())
    if selected.height != 500 or (selected["views"] == 2).sum() != 475 or masked != [579, 1058, 1317, 1573, 1794]:
        raise ValueError("the frozen NP500 masking roster changed")
    retained = retained.join(residual.select(on), on=on, how="anti")
    parent = (retained.join(pl.read_parquet(paths["drawings"]), on="row", how="left", validate="m:1")
              .select("qid", "ik14", "smiles", "formula", "score").sort("qid", "ik14"))
    empty = sorted(set(selected["qid"]) - set(parent["qid"]))
    if parent["smiles"].null_count() or empty != masked:
        raise ValueError("the masked NP500 shelf has missing drawings or unexpected empty queries")

    route = (selected.join(pl.read_parquet(paths["bags"]), on="bag_id", validate="1:1")
             .with_columns(p_absent=pl.lit(1.0))
             .select("qid", "spectra", "p_absent").sort("qid"))
    signed = signed_panel("np500").with_columns(pl.col("qid").cast(pl.UInt32))
    if not route.select("qid", "spectra").equals(signed):
        raise ValueError("the NP500 route does not preserve signed acquisitions")
    out.mkdir(parents=True, exist_ok=True)
    route.write_parquet(out / "route.parquet")
    parent.write_parquet(out / "ranked.parquet")
    retained.select("qid", "key").unique().sort("qid", "key").write_parquet(out / "incumbent-keys.parquet")
    proof = receipt.receipt({"native": manifest_path, "score": SCORE, "signed_panel": GUARD / "panels.json"} | paths, {
        "scope": SCOPE, "frozen_absent_siblings": 475, "native_absent_singletons": 20,
        "supplemental_mask_qids": masked, "rows": parent.height, "queries": len(route),
    })
    proof["outputs"] = {p: receipt.file_digest(out / p) for p in ("route.parquet", "ranked.parquet", "incumbent-keys.parquet")}
    receipt.write(out / "shelf.json", proof)


def _core_keys(task):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    qid, draws, known, vocab = task
    rows, _, _, _ = _worker_canon_queries(([draws], vocab))
    ranked = sorted(rows, key=lambda row: (-row[3], row[1]))
    selected = []
    for _, key, smiles, _, _ in ranked:
        if key in known:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None and CalcMolFormula(mol):
            selected.append(key)
            if len(selected) == CAPCD:
                break
    return qid, selected


def cap_pools(out: Path, workers: int) -> None:
    path = out / "paired-draws.npz"
    draw_proof = out / "paired-draws.json"
    shelf_proof = out / "shelf.json"
    draw = json.loads(draw_proof.read_text())
    shelf = json.loads(shelf_proof.read_text())
    known_path = out / "incumbent-keys.parquet"
    route_path = out / "route.parquet"
    if (receipt.file_digest(path) != draw["outputs"][path.name]
            or receipt.file_digest(known_path) != shelf["outputs"][known_path.name]
            or draw["inputs"]["route"] != shelf["outputs"][route_path.name]
            or draw["inputs"]["ranked"] != shelf["outputs"]["ranked.parquet"]):
        raise ValueError("the decoded tapes and novelty keys do not bind the same NP500 replay")
    known = {q: set(keys) for q, keys in pl.read_parquet(known_path).group_by("qid").agg("key").iter_rows()}
    result = []
    with (usage.Scope() as scope, np.load(path, allow_pickle=False) as tape,
          ProcessPoolExecutor(workers, mp.get_context("forkserver"), _init_prep, (tuple(tape["vocab"]),)) as pool):
        qids = tape["qids"]
        expected = pl.read_parquet(route_path, columns=["qid"])["qid"].to_numpy()
        if not np.array_equal(qids, expected):
            raise ValueError("the NP500 decode tape differs from the frozen route")
        for arm in ("v4", "v5", "alt_v5"):
            ids, scores = tape[f"{arm}_ids"], tape[f"{arm}_scores"]
            if scores.shape != (len(qids), len(TOP3_SLICES) * WAVE_WIDTH) or ids.shape[:2] != scores.shape:
                raise ValueError(f"{arm} differs from the production draw budget")
            jobs = ((q, seq, score, known.get(q, set()), CAPS[arm])
                    for q, seq, score in zip(qids, ids, scores, strict=True))
            result.extend((q, arm, key, rank) for q, keys in pool.map(novel_writer_keys, jobs, chunksize=4)
                          for rank, key in enumerate(keys, 1))
        cd_ids, cd_done, cd_pos = tape["cd2_ids"], tape["cd2_done"], tape["cd2_pair_qi"]
        cd_smis, cd_formula, vocab = tape["cd2_cores"], tape["cd2_formulas"], tuple(tape["vocab"])
        boundaries = np.searchsorted(cd_pos, np.arange(len(qids) + 1))
        if (cd_ids.shape[:2] != cd_done.shape or cd_done.shape != (len(cd_pos), WAVE_WIDTH)
                or len(cd_smis) != len(cd_pos) or len(cd_formula) != len(qids)
                or boundaries[0] != 0 or boundaries[-1] != len(cd_pos) or (np.diff(boundaries) > 8).any()):
            raise ValueError("CoreDecorator differs from the production draw budget")
        jobs = ((q, (q, formula, [(cd_smis[p], cd_ids[p], cd_done[p]) for p in range(a, b)]), known.get(q, set()), vocab)
                for q, formula, a, b in zip(qids, cd_formula, boundaries[:-1], boundaries[1:], strict=True))
        result.extend((q, "cd2", key, rank) for q, keys in pool.map(_core_keys, jobs)
                      for rank, key in enumerate(keys, 1))
    output = out / "capped-pools.parquet"
    pl.DataFrame(result, schema={"qid": pl.Int64, "arm": pl.String, "key": pl.String, "rank": pl.UInt32},
                 orient="row").write_parquet(output)
    proof = receipt.receipt({"draw": draw_proof, "shelf": shelf_proof}, {"scope": SCOPE, "caps": CAPS, "usage": scope.report()})
    proof["outputs"] = {output.name: receipt.file_digest(output)}
    receipt.write(out / "paired-pools.json", proof)


def read(out: Path) -> dict:
    path = out / "capped-pools.parquet"
    proof = json.loads((out / "paired-pools.json").read_text())
    if receipt.file_digest(path) != proof["outputs"][path.name]:
        raise ValueError("the capped pools differ from their generation receipt")
    pools = pl.read_parquet(path)
    truth = signed_panel("np500", labels=True).select("qid", pl.col("mkey").alias("key")).sort("qid")
    if pools.select("qid", "arm", "key").is_duplicated().any() or set(pools["arm"]) - CAPS.keys():
        raise ValueError("the production replay emitted duplicate or unsupported engine rows")
    for arm, cap in CAPS.items():
        if (pools.filter(arm=arm)["rank"] > cap).any():
            raise ValueError(f"{arm} exceeded its production cap")

    known = pools.select("qid", "arm", "key").cast({"qid": pl.Int64})

    def arm_metrics(arm_names: tuple[str, ...]) -> tuple[dict, np.ndarray]:
        candidates = known.filter(pl.col("arm").is_in(arm_names)).select("qid", "key").unique()
        hit = truth.join(candidates.with_columns(pl.lit(True).alias("hit")), on=["qid", "key"], how="left",
                         validate="1:1", maintain_order="left")["hit"].fill_null(False).to_numpy()
        return {"rows": candidates.height, "hits": int(hit.sum()), "n": len(hit)}, hit

    common = ("v4", "cd2")
    control, sft = arm_metrics((*common, "v5"))
    treatment, rl = arm_metrics((*common, "alt_v5"))
    result = {"scope": SCOPE, "fixed": arm_metrics(common)[0], "control": control, "treatment": treatment,
              "control_only": int((sft & ~rl).sum()), "treatment_only": int((rl & ~sft).sum()),
              "heads": {arm: arm_metrics((arm,))[0] for arm in CAPS},
              "delta": paired_difference(sft, rl, np.random.default_rng(0))}
    receipt.write(out / "report.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "generate", "read"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--treatment", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = args.out
    if args.stage == "prepare":
        stage(out)
        return
    if args.stage == "read":
        cap_pools(out, pool_size(args.workers))
        print(json.dumps(read(out), indent=2), flush=True)
        return
    if args.treatment is None:
        parser.error("--treatment is required for generation")
    shelf = json.loads((out / "shelf.json").read_text())
    for name, digest in shelf["outputs"].items():
        if receipt.file_digest(out / name) != digest:
            raise ValueError(f"prepared NP500 {name} changed")
    engines = json.loads((BUNDLE / "engines.json").read_text())["engines"]
    checkpoints = {}
    for role in ("writer_v4", "writer_v5", "core_decorator"):
        engine = engines[role]
        checkpoint = BUNDLE / engine["bundle_relpath"]
        if receipt.file_digest(checkpoint) != {k: engine[k] for k in ("bytes", "sha256")}:
            raise ValueError(f"bundled {role} differs from its serving manifest")
        checkpoints[role] = checkpoint
    alt = out / "v2-bf16.pt"
    receipt.write(out / "v2-export.json", export_bf16_checkpoint(args.treatment, alt))
    result = infer_v7(
        test=NP500_SPECTRA.parent, route=out / "route.parquet", ranked=out / "ranked.parquet",
        v5_ckpt=checkpoints["writer_v5"], v4_ckpt=checkpoints["writer_v4"],
        cd2_ckpt=checkpoints["core_decorator"], bank=BUNDLE / "writer/bank",
        teacher=BUNDLE / "writer/teacher", formula_index_dir=BUNDLE / "formula/index", out=out,
        pool_name=POOL, workers=pool_size(args.workers), allocator_gib=7, alternate_v5_ckpt=alt,
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
