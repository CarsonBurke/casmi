"""Reuse the guarded native Omni and Forward readers on the sealed core union."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.c3_core_search.pool import BASE, PANELS, SCRATCH
from scripts.c3_rerank import score
from scripts.c3_rerank.exposure import OMNI
from scripts.c3_rerank.report import check
from scripts.editsearch.c3_evolve import _sealed_directory


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def evidence(root: Path) -> tuple[dict, dict, pl.DataFrame]:
    manifest = root / "pool/pool.json"
    union = read(manifest)
    original = check(BASE / "exposure.json", union["inputs"]["exposure"])
    proof = read(original)
    roster = pl.read_parquet(check(root / "pool/queries.parquet", union["outputs"]["queries.parquet"]))
    archived = pl.read_parquet(check(BASE / "pool/queries.parquet", proof["inputs"]["queries"]))
    columns = ["panel", "qid", "spectra"]
    admitted = archived.join(roster.select("panel", "qid"), on=["panel", "qid"], how="semi")
    if (not set(PANELS) <= set(proof["config"]["qualified"]["omni"])
            or not roster.select(columns).sort("panel", "qid").equals(admitted.select(columns).sort("panel", "qid"))
            or not receipt.file_digest(OMNI) == proof["inputs"]["omni"]):
        raise ValueError("union is outside the positive and acquisition exposure receipt")
    for panel, (_, n) in PANELS.items():
        record = proof["config"]["panel"][panel]["omni_overlap"]
        if (roster.filter(panel=panel).height != n or record["v4_positive_truth_keys"]
                or (panel == "clean_z" and record["missing_v4_copy_veto"])):
            raise ValueError(f"{panel} lacks full query admission")
    return union, proof, roster


def omni(root: Path) -> None:
    union, _, _ = evidence(root)
    path = root / "omni-admission.json"
    proof = receipt.receipt({"pool": root / "pool/pool.json", "omni": OMNI, "exposure": BASE / "exposure.json"}, {
        "qualified": {"omni": list(PANELS)}, "conditional_formula": union["config"]["formula"],
    })
    receipt.write(path, proof)
    score.run(root / "pool", root / "native", path, OMNI, "omni", root / "omni")


def stage_forward(root: Path) -> None:
    from scripts.forward_v3 import c3, peak_features

    union, proof, roster = evidence(root)
    bindings = {}
    _, active, _, copies = c3.admission(BASE, c3.AUDIT, bindings)
    names = {name: c3.checked(root / "pool" / name, value, bindings) for name, value in union["outputs"].items()}
    pool = pl.read_parquet(names["pool.parquet"]).with_columns(
        fit_seen=pl.col("key").is_in(active.implode()) | pl.col("ik14").is_in(active.implode()))
    inputs = proof["inputs"] | {"pool": receipt.file_digest(root / "pool/pool.json"),
                               "candidates": union["outputs"]["pool.parquet"], "queries": union["outputs"]["queries.parquet"]}
    with _sealed_directory(root / "forward-prep") as out, usage.Scope() as scope:
        plans = {}
        for panel in PANELS:
            selected = pool.filter(panel=panel)
            bags = roster.filter(panel=panel)
            if panel == "clean_z" and not np.isin(bags["spectra"].explode().to_numpy(), copies).all():
                raise ValueError("z_np has an acquisition outside the Forward positive copy veto")
            source, raw = c3.native_panel(root, panel, inputs, bags, selected, bindings,
                                          max_rank=union["config"]["native_width"])
            stage = out / panel
            c3._stage_panel(stage, source, c3.TILING)
            manifest = stage / "manifest.json"
            features = peak_features.build(raw, c3.packed_eval_path(manifest), np.unique(source.read.i_spec), {
                "stage": receipt.file_digest(manifest), "panel": panel, "roster": inputs["queries"],
            }, out / f"{panel}-peaks")
            plans[panel] = {"stage": receipt.file_digest(manifest),
                            "peaks": receipt.file_digest(out / f"{panel}-peaks/manifest.json"),
                            "fit_seen": int(selected["fit_seen"].sum()), "rows": len(source.rows),
                            "scans": features["selected_scans"], "pairs": len(source.read.i_spec), "tiles": len(source)}
        pool.select("panel", "qid", "ik14", "fit_seen").write_parquet(out / "fit-seen.parquet")
        receipt.write(out / "preparation.json", {"format": "core-union-forward-v1", "inputs": bindings,
                                               "panels": plans, "usage": scope.report(),
                                               "fit_seen": receipt.file_digest(out / "fit-seen.parquet")})
    print(json.dumps(plans), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("omni", "prepare-forward"))
    p.add_argument("--root", type=Path, default=SCRATCH)
    a = p.parse_args()
    (omni if a.operation == "omni" else stage_forward)(a.root)


if __name__ == "__main__":
    main()
