"""Freeze verifier and writer scaffolds from the sealed lossless C3 archive before auditing proximity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback import BAG, IDENTITY, parents
from casmi.chem import morgan_cache, pack_morgan
from casmi.compile_cache import grant
from scripts.editsearch.c3_beam import _write
from scripts.editsearch.c3_evolve import CUT_SHA, SWITCH_SHA, _signed_score
from scripts.editsearch.c3_evolve_inputs import _verified_output, load_seed_pools
from scripts.editsearch.c3_inputs import ROOT

OMNI_SHA = "a8080551edb8dbe8f2802fd99456336f1a5f770794d8fd44c3cbda50ebff8b52"


def _read_scores(path: Path, inputs: Path, digest: str, drawings: Path, column: str,
                 preparation: Path | None = None) -> pl.DataFrame:
    signed = _signed_score(path, inputs, digest)
    if preparation is None:
        bound = signed["candidates"]
    else:
        if signed["preparation"] != receipt.file_digest(preparation):
            raise ValueError(f"Score uses another candidate preparation: {path}")
        bound = json.loads(preparation.read_text())["config"]["candidates"]
    if bound != receipt.file_digest(drawings):
        raise ValueError(f"Score uses another candidate table: {path}")
    values = (pl.read_parquet(path, columns=[*BAG, "ik14", column])
              .with_columns(pl.col(column).cast(pl.Float64)))
    roster = pl.read_parquet(drawings, columns=[*BAG, "ik14", "smiles"])
    joined = values.join(roster, on=[*BAG, "ik14"], how="left", validate="1:1")
    if joined["smiles"].null_count():
        raise ValueError(f"Score has a row outside its bound drawings: {path}")
    return joined.rename({"ik14": "mkey"})


def _input_paths(source: Path) -> dict[str, Path]:
    return {"c3": source / "manifest.json", "seeds": source / "seeds.parquet",
            "queries": source / "queries.parquet", "veto": source / "guard_keys.parquet",
            "physical_veto": source / "guard_rows.npy"}


def stage(a) -> None:
    source = a.inputs.resolve()
    pools = load_seed_pools(source)
    queries = pools.queries
    inputs = _input_paths(source)
    with usage.Scope() as scope:
        # Read the spectral score that is eligible on each signed acquisition roster.
        sw, omni, cuts = (a.archive / f"{head}.parquet" for head in ("base_inv", "omni_np500", "forward"))
        baseline = a.archive / "base.parquet"
        final = a.archive / "final/candidates.parquet"
        prep = final.with_name("prepare.json")
        ledger = a.archive / "read/read.json"
        omni_ledger = a.archive / "read_omni/read.json"
        released = json.loads(ledger.read_text())["inputs"]
        released_omni = json.loads(omni_ledger.read_text())["inputs"]
        for score, expected in ((sw, released["switch"][0]), (cuts, released["forward"]),
                                (omni, released_omni["omni_np500"])):
            if receipt.file_digest(score) != expected:
                raise ValueError(f"Released score payload changed: {score}")
        spectral = pl.concat([
            _read_scores(sw, source, SWITCH_SHA, baseline, "joint_mean").filter(panel="clean_z")
            .rename({"joint_mean": "spectral"}),
            _read_scores(omni, source, OMNI_SHA, final, "omni", prep).filter(panel="np500")
            .rename({"omni": "spectral"}),
        ])
        explained = _read_scores(cuts, source, CUT_SHA, final, "fwd_explained", prep).rename({"fwd_explained": "explained"})
        proposals = pools.seeds.filter(source="writer").select(
            *IDENTITY, "smiles", "formula", writer="score"
        )
        scored = (proposals.join(spectral, on=[*IDENTITY, "smiles"], how="left", validate="1:1")
                  .join(explained, on=[*IDENTITY, "smiles"], how="left", validate="1:1"))
        chosen = parents(queries, scored, pools.guard_keys["mkey"])
        a.out.mkdir(parents=True, exist_ok=True)
        path = a.out / "parents.parquet"
        _write(path, chosen)
    inputs.update(baseline=baseline, final=final, final_preparation=prep, ledger=ledger, omni_ledger=omni_ledger)
    for head, path_in in (("switch", sw), ("omni", omni), ("cuts", cuts)):
        inputs[head] = path_in
        inputs[f"{head}_receipt"] = path_in.with_suffix(".json")
    receipt.write(a.out / "parents.json", receipt.receipt(inputs, {
        "outputs": {path.name: receipt.file_digest(path)}, "rows": chosen.height,
        "proposals": proposals.height, "scope": scope.report(),
    }))


def proximity(a) -> None:
    path = a.out / "parents.parquet"
    stamp = a.out / "parents.json"
    chosen_meta = json.loads(stamp.read_text())
    if chosen_meta["config"]["outputs"][path.name] != receipt.file_digest(path):
        raise ValueError("Feedback parents changed since selection")
    pools = load_seed_pools(a.inputs)
    truth_path = _verified_output(a.inputs, json.loads((a.inputs / "panels.json").read_text()), "truths.parquet")
    for role, artifact in _input_paths(a.inputs).items():
        if chosen_meta["inputs"][role] != receipt.file_digest(artifact):
            raise ValueError(f"Feedback parents used another {role} binding")
    with usage.Scope() as scope:
        truth = pl.read_parquet(truth_path).select(*BAG, "pool", truth="smiles", truth_key="mkey")
        chosen = pl.read_parquet(path).join(truth, on=BAG, validate="m:1")
        cache = morgan_cache()
        structures = pl.concat([chosen["smiles"], chosen["truth"]]).unique().sort()
        ids = cache.rows(structures, workers=grant())
        bits, _, offsets = cache.arrays()
        fp = pack_morgan(bits, offsets, ids)
        keys = {s: i for i, s in enumerate(structures)}
        pairs = [fp[[keys[s] for s in chosen[name]]] for name in ("smiles", "truth")]
        inter = np.bitwise_count(pairs[0] & pairs[1]).sum(axis=1)
        union = np.bitwise_count(pairs[0] | pairs[1]).sum(axis=1)
        observed = chosen.with_columns(tanimoto=pl.Series(inter / np.maximum(union, 1)))
        sides = [observed.filter(lane=lane).select(*BAG, "mkey", "tanimoto")
                 .rename({"mkey": f"key_{lane}", "tanimoto": lane}) for lane in ("writer", "verifier")]
        hits = (pools.seeds.filter(source="writer").join(
            truth.select(*BAG, "truth_key").rename({"truth_key": "mkey"}), on=IDENTITY, how="semi"
        ).select(*BAG).with_columns(hit=pl.lit(True)))
        paired = (truth.select(*BAG, "pool").join(sides[0], on=BAG, how="left", validate="1:1")
                  .join(sides[1], on=BAG, how="left", validate="1:1")
                  .join(hits, on=BAG, how="left", validate="1:1")
                  .with_columns(pl.col("hit").fill_null(False)))
        changes = pl.col("key_writer").ne(pl.col("key_verifier"))
        metrics = [
            pl.len(), pl.col("writer").is_not_null().sum().alias("paired"),
            changes.sum().alias("different"),
            pl.col("writer").mean().alias("writer_mean"),
            pl.col("verifier").mean().alias("verifier_mean"),
            ((pl.col("writer") < .6) & (pl.col("verifier") >= .6)).sum().alias("gained_06"),
            ((pl.col("writer") >= .6) & (pl.col("verifier") < .6)).sum().alias("lost_06"),
        ]
        summaries = {
            "all": paired.group_by("pool").agg(*metrics).sort("pool").to_dicts(),
            "first_round_misses": paired.filter(~pl.col("hit")).group_by("pool").agg(*metrics).sort("pool").to_dicts(),
            "changed_miss_parents": paired.filter(~pl.col("hit") & changes).group_by("pool")
            .agg(*metrics).sort("pool").to_dicts(),
        }
    receipt.write(a.out / "proximity.json", receipt.receipt(
        {"selection": path, "selection_receipt": stamp, "truths": truth_path},
        {"summaries": summaries, "scope": scope.report()},
    ))
    print(json.dumps(summaries), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("select", "proximity"))
    p.add_argument("--inputs", type=Path, default=ROOT / "data/tmp/c3_search_20261124/inputs")
    p.add_argument("--archive", type=Path, default=ROOT / "data/tmp/c3_search_20261124/benchmark")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    (stage if a.stage == "select" else proximity)(a)


if __name__ == "__main__":
    main()
