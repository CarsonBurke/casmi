"""Intervene on v13 stage-2 inputs for keys surviving both proposal policies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.fusion import fused

MODEL = Path("data/models/ranker_s2o_nbl_mk_em1_r300")
CONTRACT = "895957e3ba14865cc80b68523e5ce4b2825ef2f0392084027893ecff305f8c9a"
PARITY = Path("data/tmp/omnifull_20261120/ship/parity_nbl_mk_em1_dev.parquet")
FOLDS = "d28ea13c9268eddb24ed2b2514812b5bec4565efa73f114b5425886da6cde512"
WRITER_READS = "ed74fe1a59b120a421552644ad4562c32977ea31eee47aee539ab8ce78134257"
BOOSTERS = (
    "45327b54992e46393b9145c543c486bd40940b3f3e101cded65be4162d94e6be",
    "1e5a6d0d1c936b50b2154eae4066f3922a80fd3fb4d901fc3905978c03238715",
    "c44ffe27fff35dd326fee5dc6c1e21b4aac368fd3c3d051cdd6d092c1990eef4",
    "53b923c9be7c5f64438775e1085541f333e2fbdcb7508693e10134447135f60f",
    "3d15d604551625598bd2d53762f4708dd1d38d0fffc50045a36469f1ac70f9c1",
)
EDIT = {
    "generated",
    "guided",
    "guided_routes",
    "guided_sim",
    "n_routes",
    "edit_kind",
    "guided_kind",
    "seed_np_likeness",
    "log_seed_literature",
    "log_seed_organisms",
    "log_guided_seed_literature",
}


def writer_fusion(comp, stage):
    """Reproduce v8_writer_cpu_frozen.py on the shelf before twin removal."""
    ids = stage.select("qid").unique().lazy()
    sources = []
    digest = hashlib.sha256()
    for lane, count in enumerate((3, 1, 3, 3, 2, 2, 1)):
        pooled = comp.parent / "w1-refit-v2/pooled5"
        paths = [
            comp / f"lane-{lane}/rows.parquet",
            pooled / f"stage-lane{lane}-v7fix_oof/work/rows.parquet",
            pooled / f"stage-lane{lane}-native_resid/work/rows.parquet",
        ]
        for p in paths[:count]:
            with p.open("rb") as fh:
                digest.update(hashlib.file_digest(fh, "sha256").digest())
            source = pl.scan_parquet(p).select(pl.col("qid").cast(pl.Int64), "ik14", "writer")
            sources.append(source.join(ids, on="qid", how="semi").collect())
    require(digest.hexdigest() == WRITER_READS, "historical c2 sources changed")
    keys = ["qid", "ik14"]
    reads = pl.concat(sources, how="vertical_relaxed").unique(keys, keep="first")
    inputs = stage.select(*keys, "formula", "held").join(reads, on=keys, how="left", validate="1:1")
    require(inputs.group_by("qid").len()["len"].max() <= 500, "writer requires a shortlist")
    rescored = fused(inputs, "writer", 2.0, ("held",))
    return rescored.select(*keys, recomputed="held")


def blocks(names):
    channels = {
        "edit": lambda c: c in EDIT or c.startswith("pathway_"),
        "prior": lambda c: (
            c not in EDIT
            and c.startswith(("prior_", "np_likeness", "log_", "in_", "formula_literature", "formula_np"))
        ),
        "forward": lambda c: c.startswith("fwd_"),
        "inverse": lambda c: c.startswith(("xe_", "inv_", "joint_")),
        "omni": lambda c: c.startswith("omni_"),
        "analog": lambda c: c.startswith(("anb_", "lib_")),
        "relative": lambda c: c.endswith(("_pct", "_gap", "_fgap", "_fmean")),
    }
    physical = ("forward", "inverse", "omni", "analog")
    channels["physical"] = lambda c: any(channels[k](c) for k in physical)
    return {name: [i for i, col in enumerate(names) if match(col)] for name, match in channels.items()}


def rotate(qids):
    """Next canonical key for each row. Input is sorted by (qid, mk)."""
    start = np.r_[0, np.flatnonzero(qids[:-1] != qids[1:]) + 1]
    end = np.r_[start[1:], len(qids)] - 1
    dst = np.arange(len(qids)) + 1
    dst[end] = start
    return dst


def features(comp, stages, common):
    shared = common.select("qid", "ik14").lazy()
    frames = []
    for lane, expected in enumerate(stages):
        path = comp / f"lane-{lane}"
        outputs = json.loads((path / "manifest.json").read_text())["outputs"]
        require(outputs["stage2.parquet"]["sha256"] == expected, "unbound stage2-features")
        p = checked(path / "stage2-features.parquet", outputs["stage2-features.parquet"]["sha256"])
        frames.append(
            pl.scan_parquet(p)
            .with_columns(pl.col("qid").cast(pl.Int64))
            .join(shared, on=["qid", "ik14"], how="semi")
            .collect()
        )
    out = common.join(pl.concat(frames), on=["qid", "ik14"], how="inner", validate="1:1")
    require(len(out) == len(common), "partial historical feature tape")
    return out


def interventions(comp, stages, old, new):
    import lightgbm as lgb

    common = (
        old.filter("gen")
        .select("qid", "ik14", "mk", "held")
        .join(new.filter("gen").select("qid", "mk"), on=["qid", "mk"], how="semi")
    )
    folds = pl.read_parquet(checked(PARITY, FOLDS), columns=["qid", "held_fold"]).unique()
    observed = features(comp, stages, common).join(folds, on="qid", how="left", validate="m:1")
    require(not observed["held_fold"].null_count(), "missing ranker fold")
    names = json.loads(checked(MODEL / "contract.json", CONTRACT).read_text())["features"]
    groups = blocks(names)
    results = []
    error = 0.0
    for fold, digest in enumerate(BOOSTERS):
        rows = observed.filter(pl.col("held_fold") == fold).sort("qid", "mk")
        if rows.is_empty():
            continue
        model = lgb.Booster(model_file=str(checked(MODEL / f"fold{fold}.txt", digest)))
        require(model.feature_name() == names, "different model features")
        x = rows.select(names).to_numpy(order="c").astype(np.float32)
        original = model.predict(x, num_threads=grant())
        require(np.isfinite(original).all(), "unscored held replay")
        error = max(error, float(np.max(np.abs(original - rows["held"].to_numpy()))))
        require(error < 1e-8, f"wrong held score on fold {fold}, max error {error}")
        x[:, [names.index(c) for c in ("in_library", "formula_library")]] = 0
        scores = {"abl_library_zero": model.predict(x, num_threads=grant())}
        take = rotate(rows["qid"].to_numpy())
        for arm, cols in groups.items():
            require(bool(cols), f"no {arm} columns")
            y = x.copy()
            y[:, cols] = x[np.ix_(take, cols)]
            scores[f"abl_{arm}"] = model.predict(y, num_threads=grant())
        require(all(np.isfinite(s).all() for s in scores.values()), "nonfinite ranker intervention")
        results.append(rows.select("qid", "mk").hstack(pl.DataFrame(scores)))
    result = pl.concat(results)
    require(len(result) == len(common), "unscored shared candidate")
    print(
        "held replay",
        len(result),
        "keys, max error",
        error,
        "blocks",
        {n: len(c) for n, c in groups.items()},
        flush=True,
    )
    return result
