"""Nominate a live S2o roster and read it through a shared counted Omni pack."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.cuda_graph import use_expandable_segments
from casmi.isoformer.checkpoints import checkpoint_digest
from casmi.receipt import file_digest
from casmi.setrank_nomination import nominate

KEYS = ("qid", "ik14")
READERS = ("omni_total", "joint_mean", "anb_wmean", "lib_sim_max", "fwd_ll")


def configure_fp16() -> None:
    """Keep the separate IsoFormer process's reductions reproducible before CUDA initializes."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    use_expandable_segments()
    torch.use_deterministic_algorithms(True)


def slate(proposals: pl.DataFrame, packed: pl.DataFrame, workers: int, *, limit: int = 128) -> pl.DataFrame:
    """Select distinct metric keys with the SetRank best-reader/RRF rule on live evidence."""
    from casmi.chem import metric_keys, skeletons

    if proposals.select(KEYS).is_duplicated().any() or packed.select(KEYS).is_duplicated().any():
        raise ValueError("the proposal roster and Omni pack must have unique row keys")
    rows = proposals
    # Library and analog zero means the reader did not match a spectrum.
    if missing := set(READERS).difference(rows.columns):
        raise ValueError(f"the live nomination lacks readers {sorted(missing)}")
    rows = rows.with_columns(*(pl.when(pl.col(c) > 0).then(pl.col(c)).alias(c) for c in READERS[2:4]))
    if "mkey" in rows.columns:
        rows = rows.with_columns(identity=pl.col("mkey"))
    else:
        rows = rows.with_columns(_skeleton=pl.Series(skeletons(rows["smiles"], workers)))
        # Only drawings with a possible partner need tautomer enumeration. Namespaces keep their labels disjoint.
        possible = (rows.select((pl.col("_skeleton") == 0) | pl.struct("qid", "_skeleton").is_duplicated())
                    .to_series().to_numpy())
        ids = np.flatnonzero(possible)
        keys = np.asarray(metric_keys(rows["smiles"].gather(ids), workers)).astype(str) if len(ids) else []
        identity = np.array([f"draw:{value}" for value in rows["ik14"]], dtype=object)
        identity[ids] = [f"key:{value}" if value else None for value in keys]
        rows = rows.with_columns(identity=pl.Series(identity.tolist(), dtype=pl.String))
    rows = rows.filter(pl.col("identity").is_not_null())
    rows = rows.with_columns(ambiguous_draw=pl.struct("qid", "identity").is_duplicated())
    readable = packed.filter("ok").select(KEYS).cast(proposals.select(KEYS).schema)
    return nominate(rows.join(readable, on=KEYS, how="semi"), READERS, limit=limit, identity="identity").select(
        *KEYS, "nomination_rank", "ambiguous_draw")


def run(pack: Path, proposals: Path, output: Path, release: Path, workers: int) -> dict:
    from casmi.isoformer.serve import score_packed

    metadata = json.loads((release / "omni.json").read_text())
    iso = metadata["isoformer"]
    if (iso["format"] != "casmi.isoformer.shared.v1" or iso["precision"] != "fp16"
            or metadata["precision"] != "fp16"):
        raise ValueError("the IsoFormer release needs the pinned shared FP16 format")
    checkpoint, backbone = release / iso["checkpoint"], release / metadata["ckpt"]
    if checkpoint_digest(checkpoint)["sha256"] != iso["checkpoint_sha256"]:
        raise ValueError("staged IsoFormer checkpoint digest mismatch")
    if file_digest(backbone)["sha256"] != iso["backbone_sha256"]:
        raise ValueError("staged shared Omni backbone digest mismatch")
    proposed = slate(pl.read_parquet(proposals), pl.read_parquet(pack / "table.parquet", columns=[*KEYS, "ok"]), workers)
    if proposed.is_empty():
        raise ValueError("no readable IsoFormer candidates")
    nominees = output.with_name("iso-slate.parquet")
    proposed.write_parquet(nominees)
    configure_fp16()
    return score_packed(checkpoint, pack, output, slate=nominees, backbone=backbone,
                        backbone_sha=iso["backbone_sha256"], max_units=1, workers=workers,
                        compile_iso=torch.cuda.get_device_capability()[0] >= 8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "proposals", "output", "release"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    report = run(**vars(ap.parse_args()))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
