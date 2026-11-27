"""Score only admitted frozen generated proposals, keeping the physical slate fixed."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from scripts.c3_rerank import native
from scripts.c3_rerank.pool import PANELS


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def checked_packs(base: Path, paths: tuple[str, ...], source: dict, reader: str):
    result = {}
    for panel in paths:
        directory = base / panel
        stamp = read(directory / "native.json")
        if stamp["config"]["panel"] != panel or stamp["inputs"]["pool"] != source["outputs"]["pool.parquet"]:
            raise ValueError(f"{panel} is not the admitted physical candidate pool")
        if stamp["inputs"]["queries"] != source["outputs"]["queries.parquet"]:
            raise ValueError(f"{panel} changed its acquisition roster")
        if reader == "e2e" and not stamp["config"]["fp"]:
            raise ValueError(f"{panel} requires the drawing-bound E2E CountFP")
        for name, digest in stamp["outputs"].items():
            if digest != receipt.file_digest(directory / name):
                raise ValueError(f"{panel} native input changed: {name}")
        result[panel] = directory
    return result


def t4_head_dispatch():
    import torch

    from casmi.isoformer import eval as ev
    from casmi.isoformer import model

    ev.device_amp_dtype = lambda _: torch.float16
    model._can_flex = lambda _: False
    model.IsoFormer.compile_hot_blocks = lambda _: None
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)


def bind_scores(raw, table, columns):
    identifiers = ["qid", "ik14"]
    if "bag_id" in raw.columns and not raw.select((pl.col("bag_id") == pl.col("qid")).all()).item():
        raise ValueError("score output changed the physical bag identity")
    raw = raw.select(*identifiers, *columns).cast(table.select(identifiers).schema)
    if raw.select(identifiers).is_duplicated().any() or raw.join(table, on=identifiers, how="anti").height:
        raise ValueError("score output contains a new or repeated physical candidate")
    scores = table.join(raw, on=identifiers, how="left", validate="1:1", maintain_order="left")
    return scores.with_columns(
        *(pl.when(pl.col(name).is_finite()).then(pl.col(name)).otherwise(None).alias(name) for name in columns),
    )



def score_views(packs, exclusions, out):
    views = {}
    for panel, path in packs.items():
        veto = exclusions.get(panel, [])
        if not veto:
            views[panel] = path
            continue
        view = out / f"{panel}-qualified"
        view.mkdir()
        bags = pl.read_parquet(path / "bags.parquet")
        if bags.filter(pl.col("qid").is_in(veto)).height != len(veto):
            raise ValueError(f"{panel} exposure exclusions do not address the native acquisition roster")
        for name in ("bags.parquet", "lists_s3.parquet"):
            pl.read_parquet(path / name).filter(~pl.col("qid").is_in(veto)).write_parquet(view / name)
        views[panel] = view
    return views

def run(
    pool: Path, packed: Path, admission: Path, checkpoint: Path, reader: str, out: Path, *, sm75: bool = False,
):
    import torch

    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("the C3 reader requires a scheduled CUDA lease")
    if sm75 and reader != "e2e":
        raise ValueError("SM75 head dispatch applies only to the IsoFormer E2E reader")
    out.mkdir(parents=True, exist_ok=False)
    admitted = read(admission)
    scope = tuple(admitted["config"]["qualified"][reader])
    if not scope or len(set(scope)) != len(scope) or set(scope).difference(PANELS):
        raise ValueError("reader's admission has invalid panel coverage")
    inputs = {
        "checkpoint": checkpoint, "admission": admission, "pool": pool / "pool.json",
    }
    if receipt.file_digest(checkpoint) != admitted["inputs"][reader]:
        raise ValueError("reader checkpoint differs from the exposure audit")
    if receipt.file_digest(inputs["pool"]) != admitted["inputs"]["pool"]:
        raise ValueError("pool generation differs from the exposure audit")
    source = read(inputs["pool"])
    packs = checked_packs(packed, scope, source, reader)
    exclusions = admitted["config"].get("excluded", {}).get(reader, {})
    if reader == "omni" and any(exclusions.values()):
        raise ValueError("Omni full-panel read requires full exposure admission")
    inputs.update({f"{panel}_native": path / "native.json" for panel, path in packs.items()})
    start = time.monotonic()
    with usage.Scope() as device_scope:
        if reader == "omni":
            from casmi.omni.evaluate import Read, score

            for path in packs.values():
                native.count(path, checkpoint)
            prelude_s = time.monotonic() - start
            score(list(packs.values()), [Read.parse(f"c3_omni={checkpoint}@fp16")])
            channels = {"score": "omni", "ll": "omni_ll"}
        else:
            from casmi.isoformer.eval import score_suite

            if sm75:
                t4_head_dispatch()
            views = score_views(packs, exclusions, out)
            jobs = [{
                "kind": "bags", "table": path, "bags_dir": views[panel],
                "fp_map": {"default": path / "fp"}, "cands": 48, "ctx_k": 32,
                "max_units": 1, "out": out / f"{panel}-raw.parquet",
            } for panel, path in packs.items()]
            prelude_s = time.monotonic() - start
            score_suite(checkpoint, jobs)
            channels = {"score": "e2e", "r_iso": "e2e_residual", "ll_weighted": "e2e_ll"}
        torch.cuda.synchronize()
        scored_s = time.monotonic() - start
        outputs, measurements = {}, {}
        for panel, path in packs.items():
            table = pl.read_parquet(path / "table.parquet", columns=["qid", "ik14", "key", "row", "ok"])
            raw_path = path / "scores/c3_omni_channels.parquet" if reader == "omni" else out / f"{panel}-raw.parquet"
            scores = bind_scores(pl.read_parquet(raw_path), table, channels).rename(channels)
            result = out / f"{panel}.parquet"
            scores.with_columns(panel=pl.lit(panel)).write_parquet(result)
            outputs[result.name] = receipt.file_digest(result)
            measurements[panel] = {
                "rows": len(scores), "packed": int(scores["ok"].sum()),
                "finite": {name: int(scores[name].is_finite().fill_null(False).sum()) for name in channels.values()},
                "raw_scores": receipt.file_digest(raw_path),
            }
    props = torch.cuda.get_device_properties(0)
    note = receipt.receipt(inputs, {
        "format": "frozen-c3-scores-v1", "reader": reader, "panels": measurements, "scope": device_scope.report(),
        "device": props.name, "device_capability": [props.major, props.minor], "sm75_head_dispatch": sm75,
        "cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "prelude_s": prelude_s, "scored_s": scored_s, "width": source["config"].get("native_width", 48), "excluded_qids": exclusions,
    })
    note["outputs"] = outputs
    receipt.write(out / "scores.json", note)
    print(json.dumps(note["config"], indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--packed", type=Path, required=True)
    p.add_argument("--admission", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reader", choices=("omni", "e2e"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sm75-head", action="store_true")
    a = p.parse_args()
    run(a.pool, a.packed, a.admission, a.checkpoint, a.reader, a.out, sm75=a.sm75_head)


if __name__ == "__main__":
    main()
