"""Score intact clean Writer comparative contexts with the stock no-RAG E2E reader."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.read_union_incumbent import DRAW, _read

ENGINE = {
    "e2e": "ec1d899a2f73d7b87c76b337c007c48dfac2b7e447c9ab0a5010732db42f6b73",
    "e2e_backbone": "12f3d221af959ad0e904056f213ea2ddd0523d6e5497c43f47c70ae78e310337",
}
FIT_PINS = {
    "../runs/isoformer/e2e-v10-2-cascade-s3perm/config.json":
        "f64bbde04175d4323f21efe3880ff49ab9e74d6145154a9678a0fcec4fce4862",
    "tmp/e2e_v10_cascade_20261127/plan/layout.json":
        "3f270ddde1f890d5f16f5604c1deacc0e0e8b5307308718c45c72dd4537072a8",
    "tmp/omni_np_v4_20261125/corpus/manifest.json":
        "88ffe07beee568b216eac47de9f5f6808dfeaa95ed6bc9736d4c266e38e95a27",
    "tmp/iso_unified_20261124/lists-s3-strict/manifest.json":
        "68ba373a4c60f6c3f67cc4e81f1ed8c681ae01d49ebebf2ad4f615018efb3710",
    "tmp/iso_rag_20261125/v4-flash-sidecars/blocked-fit-bags.parquet":
        "e4e04a37062aea831945a2122510a97d50adec885e52c8263def79b2600adae2",
}


def run(pack: Path, bundle: Path, out: Path, data: Path) -> dict:
    if not os.environ.get("MLQ_JOB_ID"):
        raise ValueError("comparative E2E must run on an admitted GPU")
    from casmi.isoformer.serve import score_packed

    pack, bundle, out, data = map(check_unsealed, (pack, bundle, out, data))
    inputs = Inputs()
    for name, digest in FIT_PINS.items():
        inputs.bind(check_unsealed(data / name), digest)
    engines = _read(inputs, bundle / "engines.json")["engines"]
    paths = {name: inputs.bind(bundle / engines[name]["bundle_relpath"], digest) for name, digest in ENGINE.items()}
    native = _read(inputs, pack / "native.json")
    if not native["config"]["fp"]:
        raise ValueError("E2E requires the signed CountFP view for the exact drawing rows")
    for name, digest in native["outputs"].items():
        inputs.bind(pack / name, digest)
    count = _read(inputs, pack / "count.json")
    if count["geometry"] != inputs.digests[str((pack / "native.json").resolve())]:
        raise ValueError("count does not bind the native candidate and acquisition geometry")
    inputs.bind(pack / "edges.npz", count["output"])
    table = pl.read_parquet(pack / "table.parquet")
    queries = pl.read_parquet(pack / "queries.parquet")
    if table.select(DRAW).is_duplicated().any() or queries["qid"].is_duplicated().any():
        raise ValueError("the comparative context repeats a drawing or an acquisition owner")
    # Keep the original archived candidate order and append new drawings in the sealed rank order.
    ordered = table.sort("qid", "writer_rank")
    readable = ordered.join(queries.filter(pl.col("spectra").list.len() > 0).select("qid"), on="qid", how="semi")
    readable = readable.filter("ok")
    if readable.is_empty():
        raise ValueError("the comparative context has no readable drawings")
    width = int(readable.group_by("qid").len()["len"].max())
    if width > 144:
        raise ValueError("unexpected clean Writer comparative context width")
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        slate_path = stage / "slate.parquet"
        readable.select(*DRAW).write_parquet(slate_path)
        raw = stage / "native-scores.parquet"
        stats = score_packed(
            paths["e2e"], pack, raw, slate=slate_path, backbone=paths["e2e_backbone"],
            backbone_sha=ENGINE["e2e_backbone"], allow_tuned_backbone=True,
            max_candidates=144, max_units=1, workers=min(2, grant()), compile_iso=False,
            p_max_eval=256, fp_sidecar=pack / "fp", fp_sidecar_sha=native["outputs"]["fp/manifest.json"]["sha256"],
        )
        scores = pl.read_parquet(raw).select(*DRAW, e2e_norag="score", e2e_p_absent="p_absent")
        scores = scores.cast(table.select(DRAW).schema)
        if scores.select(DRAW).is_duplicated().any() or scores.join(readable, on=DRAW, how="anti").height:
            raise ValueError("E2E output included a new or duplicate drawing")
        final = ordered.select(*DRAW, "key", "formula", "writer_rank", "row").join(
            scores, on=DRAW, how="left", validate="1:1", maintain_order="left",
        )
        final.write_parquet(stage / "scores.parquet")
        result = {"format": "casmi-clean-writer-e2e-norag-v1", "rows": len(final), "readable": len(readable),
                  "unreadable_owners": ordered["qid"].n_unique() - readable["qid"].n_unique(),
                  "finite": int(final["e2e_norag"].is_finite().sum()), "width": width, "inputs": inputs.digests,
                  "stats": stats, "usage": scope.report(), "source": receipt.file_digest(Path(__file__)),
                  "outputs": {p.name: receipt.file_digest(p) for p in sorted(stage.iterdir())}}
        receipt.write(stage / "manifest.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    for name in ("pack", "bundle", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    print(json.dumps(run(**vars(cli.parse_args()))), flush=True)
