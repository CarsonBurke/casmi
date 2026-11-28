"""Read and independently reproduce the W1 donor-disjoint Stage2-v5.3 shelf."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import (
    _chemistry_weights,
    _class_weights,
    _family_grid,
    fixed_score_blend,
    query_outcomes,
)
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs

ROOT = Path("tmp/ranker_union_20261128")
REPORT = Path("tmp/gemini_20261125/stage2_v5/run_v53_w1d_e2e_v10_2/stage2_v5_report.json")
RR = Path("tmp/stage2_v6_20261127/control/rr-w1-disjoint-shelf.parquet")
RR_SHA = "f5c8b557c975084a53f620a8680bbc77debfed740e084fc2bfafbb917f732be0"
PARENT = Path("tmp/ranker_20261121/rows_full.parquet")
BASE = Path("tmp/omnifull_20261120/readout/cands_base.parquet")
MASK = "482d5dfb2d60d11efdc6d62c006ecbbffc8791a3dc0d7aa98bf96204187b5b6b"
WEIGHTS = Path("tmp/kaggle_v8_20261128/board_query_weights.parquet")
KEY = ("qid", "metric_key")
DRAW = ("qid", "ik14")
FLAGS = ("in_pubchem", "in_coconut", "in_lotus", "in_library")
FEATURES = Path("matched-formula-stack/held/w1/legacy-append-features")


def _read(inputs: Inputs, path: Path, sha=None):
    return json.loads(inputs.bind(check_unsealed(path), sha).read_text())


def _artifact(inputs: Inputs, root: Path, manifest: dict, name: str) -> Path:
    return inputs.bind(check_unsealed(root / name), manifest["outputs"][name])


def common(data: Path, inputs: Inputs):
    root = data / ROOT
    truth = root / "formula-picker-panels/truth"
    manifest = _read(inputs, truth / "manifest.json")
    q = (pl.read_parquet(_artifact(inputs, truth, manifest, "queries.parquet"))
         .filter(panel="w1").select("qid", "bag_id", "truth_key", "family", "pool", "cls")
         .cast({"qid": pl.UInt32, "bag_id": pl.UInt32}).sort("qid"))
    archived = (pl.read_parquet(inputs.bind(data / RR, RR_SHA))
                .select("qid", "pool", legacy_family="family", incumbent_rr="capped_prior").sort("qid"))
    q = q.join(archived, on=["qid", "pool"], validate="1:1", maintain_order="left")
    if (len(q) != 1713 or not q.select("qid", "pool").equals(archived.select("qid", "pool"))
            or q.select(pl.col("family").n_unique().over("legacy_family").max(),
                        pl.col("legacy_family").n_unique().over("family").max()).row(0) != (1, 1)
            or not np.isclose(q["incumbent_rr"].mean(), .637918678123766, rtol=0, atol=1e-12)):
        raise ValueError("the exact W1 incumbent denominator or family partition changed")
    weights = pl.read_parquet(inputs.bind(data / WEIGHTS))
    lane = root / FEATURES
    spec = _read(inputs, lane / "manifest.json")
    owners = pl.read_parquet(_artifact(inputs, lane, spec, "queries.parquet")).cast({"qid": pl.UInt32})
    append = (pl.read_parquet(_artifact(inputs, lane, spec, "features.parquet"),
                              columns=[*KEY, "isomer_row", "from_legacy_formula"])
              .cast({"qid": pl.UInt32}))
    if (spec["panel"] != "w1" or spec["format"] != "casmi-union-stock-held-legacy-formula-append-v1"
            or not owners.select("qid").equals(q.select("qid"))
            or len(append) != spec["rows"] or append.select(KEY).is_duplicated().any()):
        raise ValueError("the signed append changed the exact W1 owners or slate")
    return q, weights, append


def weighted(q: pl.DataFrame, weights: pl.DataFrame, columns: tuple[str, ...]) -> dict:
    chemistry, support = _chemistry_weights(q, weights, "w1-disj")
    groups = {
        "plain": [(np.arange(len(q)), np.ones(len(q)), 1.0)],
        "board_class_mix": _class_weights(q),
        "board_chemistry": chemistry,
    }
    family = q["family"].rank("dense").to_numpy().astype(np.int64) - 1
    values = q.select(columns).to_numpy()
    result = {}
    for name, strata in groups.items():
        point, samples = _family_grid(values, family, strata, int(family.max()) + 1, 5000)
        ci = np.quantile(samples, [.025, .975], axis=0).T.tolist()
        result[name] = {key: {"value": float(x), "ci95": interval}
                        for key, x, interval in zip(columns, point, ci, strict=True)}
    return {"queries": len(q), "families": int(family.max()) + 1, "chemistry_cells": support, "metrics": result}


def _overlap(rows: pl.DataFrame, shared: pl.DataFrame, q: pl.DataFrame) -> dict:
    old = shared.select(KEY).unique()
    retained = rows.join(old, on=KEY, how="semi")
    true = retained.join(q.select("qid", "truth_key"), on="qid", validate="m:1").filter(
        pl.col("metric_key") == pl.col("truth_key"),
    )
    return {"rows": len(rows), "shared_rows": len(retained), "shared_queries": retained["qid"].n_unique(),
            "shared_truth_queries": true["qid"].n_unique()}


def archive(data: Path, q: pl.DataFrame, weights: pl.DataFrame, append: pl.DataFrame, inputs: Inputs, stage: Path):
    mask = pl.read_parquet(inputs.bind(data / ROOT / "w1-archive-union/c3-mask.parquet", MASK)).cast({
        "qid": pl.UInt32, "bag_id": pl.UInt32,
    })
    if (not mask.select("qid", "bag_id", "metric_key").equals(
            q.filter(cls="C3").select("qid", "bag_id", metric_key="truth_key"))
            or append.join(mask, on=KEY, how="semi").height):
        raise ValueError("the two lanes no longer bind the same C3 absence policy")
    seal = _read(inputs, data / "tmp/iso_unified_20261124/eval/w1/eval.json")
    parent_path = inputs.bind(data / PARENT, seal["inputs"]["oof_rows"])
    meta_path = inputs.bind(data / BASE, seal["inputs"]["writer_q"])
    parent = pl.scan_parquet(parent_path).select(*DRAW, metric_key=pl.col("mkey").cast(pl.String),
                                                is_true=pl.col("is_true"))
    rows = parent.join(mask.select(KEY).lazy(), on=KEY, how="semi").collect(engine="streaming")
    fields = [*DRAW, "generated", "guided", "n_routes", "guided_routes", *FLAGS]
    c3 = rows.join(pl.scan_parquet(meta_path).select(fields).join(
        rows.select(DRAW).lazy(), on=DRAW, how="semi",
    ).collect(engine="streaming"), on=DRAW, validate="1:1")
    if (len(c3) != len(rows) or not c3["is_true"].all()
            or c3.filter(pl.any_horizontal(*FLAGS) | ~(pl.col("generated") | pl.col("guided"))).height):
        raise ValueError("a C3 truth drawing on the incumbent has no legal generated witness")
    c3_scored = q.filter((pl.col("cls") == "C3") & (pl.col("incumbent_rr") > 0))
    if c3_scored.join(c3.select("qid"), on="qid", how="anti").height:
        raise ValueError("historical C3 credit requires a verified generated truth offer")
    c3.write_parquet(stage / "c3-truth-drawings.parquet")
    shared = parent.select(KEY).join(append.select(KEY).lazy(), on=KEY, how="semi").collect(engine="streaming")
    result = weighted(q, weights, ("incumbent_rr",))
    result["classes"] = q.group_by("cls").agg(n=pl.len(), rr=pl.col("incumbent_rr").mean()).sort("cls").to_dicts()
    result["c3"] = {
        "mask_queries": len(mask), "legal_truth_drawings": len(c3), "legal_truth_queries": c3["qid"].n_unique(),
        "rr_positive_queries": len(c3_scored), "illegal_truth_drawings": 0,
        "routes": c3.group_by("generated", "guided").agg(drawings=pl.len(), queries=pl.col("qid").n_unique())
        .sort("generated", "guided").to_dicts(),
    }
    result["append_parent_overlap"] = {
        name: _overlap(rows, shared, q) for name, rows in (
            ("all", append), ("top3", append.filter(~pl.col("from_legacy_formula"))),
            ("append_delta", append.filter("from_legacy_formula")),
        )
    }
    q.write_parquet(stage / "queries.parquet")
    return result


def replay(data: Path, q: pl.DataFrame, weights: pl.DataFrame, append: pl.DataFrame, inputs: Inputs, stage: Path):
    from casmi.e2s.isomers import IsomerStore
    from scripts.frontier_autopsy.ranking import Layout
    from scripts.stage2_v5.panels import DEFAULT_FWD_DIR, DEFAULT_TC_DIR, DEFAULT_WRITER_V5_DIR, load_panels
    from scripts.stage2_v5.train_eval import fit_oof_panel

    report = _read(inputs, data / REPORT)
    e2e = data / "tmp/e2e_v10_2_20261127/eval"
    config = report["config"]
    source = report["provenance"]["w1-disjoint"]
    panel = load_panels(data, e2e_dir=e2e, fwd_dir=data / DEFAULT_FWD_DIR, tc_dir=data / DEFAULT_TC_DIR,
                        writer_v5_dir=data / DEFAULT_WRITER_V5_DIR, include_w1_strict=False)["w1-disjoint"]
    if (panel.provenance != source or not panel.queries.select("qid", "pool", "truth_key").equals(
            q.select("qid", "pool", "truth_key")) or len(panel.shelf) != 853685):
        raise ValueError("the exact W1 incumbent producer inputs changed")
    for path in (
        e2e / "w1.parquet", e2e / "w1-norag.parquet", Path(source["fwd"]), Path(source["tc"]),
        Path(source["writer_v5"]), data / BASE, data / PARENT,
    ):
        inputs.bind(path)
    shelf = panel.shelf.sort(*DRAW)
    fit = fit_oof_panel(
        shelf, panel.queries, arm="capped_prior", include_s1=True, include_shelf_flag=True,
        rounds=config["rounds"], num_leaves=31, min_child_samples=80, lr=config["lr"], threads=min(4, grant()),
        non_np_share=config["non_np_share"], writer_drop_share=config["writer_drop_share"],
    )
    archive_rr = q["incumbent_rr"].to_numpy()
    gap = np.abs(fit["rr"] - archive_rr)
    if not np.array_equal(fit["rr"], archive_rr):
        raise ValueError(f"capped-prior RR differs from its signed archive at {(gap > 0).sum()} qids, max {gap.max()}")
    if not np.array_equal(Layout.from_rows(shelf, panel.queries).rr(fit["scores"]), archive_rr):
        raise ValueError("serialized candidate order would change the archived reciprocal ranks")
    tape = shelf.select(*DRAW, "key", "formula", "is_true", "generated", "in_k128", *FLAGS).with_columns(
        score=pl.Series(fit["scores"]),
    ).rename({"key": "metric_key"})
    tape.write_parquet(stage / "incumbent-scores.parquet")
    keyed = tape.filter(pl.col("metric_key").is_not_null()).group_by(KEY).agg(pl.col("score").max())
    shared = append.join(keyed, on=KEY, how="inner", validate="1:1")

    # The signed native K128 carries literal SMILES. The archived tail supplies
    # identifiers for the metric-key projection.
    store_path = data / "e2s/isomers"
    source_path = data / ROOT / FEATURES / "manifest.json"
    source_seal = _read(inputs, source_path)
    native = panel.rows.select(*DRAW, metric_key="key", old_smiles="smiles")
    verify = append.join(native, on=KEY, how="inner", validate="1:m")
    store = IsomerStore.open(store_path, unmasked=True)
    inputs.bind(store_path / "meta.json")
    new_drawings = verify.select("isomer_row").unique().sort("isomer_row").with_columns(
        new_smiles=pl.Series(store.smiles(verify["isomer_row"].unique().sort().to_numpy())),
    )
    exact = (verify.join(new_drawings, on="isomer_row", validate="m:1")
             .filter(pl.col("old_smiles") == pl.col("new_smiles"))
             .join(tape.select(*DRAW, "score"), on=DRAW, validate="m:1")
             .group_by(KEY).agg(pl.col("score").max()))
    result = {"archive_parity": {"queries": len(q), "max_absolute_rr_delta": float(gap.max()),
                                 "shelf_rows": len(shelf), "feature_count": fit["n_features"],
                                 "folds_source": fit["folds_source"]},
              "append_manifest": receipt.file_digest(source_path), "source_format": source_seal["format"]}
    for name, rows in (("metric_key", shared), ("literal_drawing_witness", exact)):
        outcomes = query_outcomes(q, rows)
        values = q.join(outcomes, on="qid", validate="1:1", maintain_order="left").with_columns(
            support=pl.col("found").cast(pl.Float64), delta=pl.col("rr") - pl.col("incumbent_rr"),
        )
        result[name] = _overlap(append, rows, q) | weighted(values, weights, ("rr", "support", "delta"))
        rows.select(*KEY, "score").sort(KEY).write_parquet(stage / f"append-{name}.parquet")
    return result


def _blend(rows: pl.DataFrame) -> pl.DataFrame:
    return fixed_score_blend(rows.select(*KEY, score="physics_v5"), rows.select(*KEY, score="forward_v4_0"))


def _c2_summary(q: pl.DataFrame, columns: tuple[str, ...]) -> dict:
    eligible = q.filter((pl.col("cls") == "C2") & pl.col("found"))
    if not len(eligible):
        return {"queries": 0}
    family = eligible["family"].rank("dense").to_numpy().astype(np.int64) - 1
    part = [(np.arange(len(eligible)), np.ones(len(eligible)), 1.0)]
    point, samples = _family_grid(eligible.select(columns).to_numpy(), family, part, int(family.max()) + 1, 5000)
    ci = np.quantile(samples, [.025, .975], axis=0).T
    return {"queries": len(eligible), "metrics": dict(zip(
        columns, ({"value": float(x), "ci95": y.tolist()} for x, y in zip(point, ci, strict=True)), strict=True,
    ))}


def _right_limits(q: pl.DataFrame, arms: dict[str, pl.DataFrame]) -> pl.DataFrame:
    read = q
    for name, rows in arms.items():
        result = query_outcomes(q, rows)
        if "found" in read.columns and not read["found"].equals(result["found"]):
            raise ValueError("the two scores do not share exact truth support")
        read = read.with_columns(result["rr"].alias(name), result["found"])
    return read


def _literal_rows(data: Path, append: pl.DataFrame, inputs: Inputs) -> pl.DataFrame:
    from casmi.e2s.isomers import IsomerStore

    root = data / "tmp/iso_rag_20261125/wide-donors/w1-input"
    manifest = _read(inputs, root / "input.json")
    paths = {
        role: inputs.bind(root / ref["path"], ref["digest"])
        for role in ("candidates", "drawings") if (ref := manifest["tables"][role])
    }
    candidates = pl.read_parquet(paths["candidates"], columns=["bag_id", "qid", "ik14", "key", "row"])
    saved = pl.read_parquet(paths["drawings"], columns=["row", "smiles"])
    old = (candidates.rename({"key": "metric_key"}).join(append.select(KEY), on=KEY, how="semi")
           .join(saved, on="row", validate="m:1").rename({"smiles": "old_smiles"}))
    verify = append.join(old, on=KEY)
    root = data / "e2s/isomers"
    inputs.bind(root / "meta.json")
    store = IsomerStore.open(root, unmasked=True)
    rows = verify.select("isomer_row").unique().sort("isomer_row")
    drawn = rows.with_columns(new_smiles=pl.Series(store.smiles(rows["isomer_row"].to_numpy())))
    return verify.join(drawn, on="isomer_row", validate="m:1").filter(pl.col("old_smiles") == pl.col("new_smiles"))


def _archived_channels(data, literal, model_sources, inputs):
    from casmi.stage2_v5.features import POPULARITY_LOG1P_CAPS

    channels = literal.select("bag_id", *DRAW, "metric_key")
    def attach(path, keys, columns, expected=None):
        nonlocal channels
        if expected is None:
            expected = model_sources.get(str(path.resolve()))
            if expected is None:
                raise ValueError(f"incumbent score replay did not bind {path}")
        source = pl.read_parquet(inputs.bind(path, expected), columns=[*keys, *columns])
        channels = channels.join(
            source.select(*keys, *(pl.col(col).cast(pl.Float64).alias(name) for col, name in columns.items())),
            on=keys, how="left", validate="m:1",
        )

    e2e = data / "tmp/e2e_v10_2_20261127/eval"
    for name, stem in (("e2e_rag", "w1"), ("e2e_norag", "w1-norag")):
        seal = _read(inputs, e2e / f"{stem}.receipt.json")
        attach(e2e / f"{stem}.parquet", ("bag_id", *DRAW), {"score": name}, seal["output"])
    fw = data / "tmp/codex_fwd_cascade_20261127/held-scores"
    attach(fw / "w1.parquet", ("bag_id", *DRAW), {"forward_v3_ll": "archived_forward_ll"},
           _read(inputs, fw / "w1.json")["output"])
    tc = data / "tmp/gemini_20261125/frontier_v7b/tc_v7b_view/gate_w1/w1.parquet"
    attach(tc, ("bag_id", *DRAW), {"tc_rag_score": "treecross_rag"})
    base = data / BASE
    attach(base, DRAW, {name: name for name in (
        "inv_max", "ana_max", "ana_wmean", "fwd_ll", "pc_synonyms",
        "pc_literature", "pc_patents", "pc_n_cids",
    )})
    odds = []
    pop = {"pc_synonyms": 1., "pc_literature": 1., "pc_patents": .5, "pc_n_cids": .5}
    for name, weight in pop.items():
        odds.append(pl.col(name).fill_null(0).log1p().clip(upper_bound=POPULARITY_LOG1P_CAPS[name]) * weight)
    channels = channels.with_columns(capped_popularity=pl.sum_horizontal(*odds))
    features = ("e2e_rag", "e2e_norag", "archived_forward_ll", "treecross_rag",
                "inv_max", "ana_max", "ana_wmean", "fwd_ll", "capped_popularity")
    return channels.group_by(KEY).agg(pl.col(features).max()), features


def compare(data: Path, q: pl.DataFrame, weights: pl.DataFrame, append: pl.DataFrame, inputs: Inputs, stage: Path):
    root = data / ROOT / "incumbent-shelf-replay/replay"
    spec = _read(inputs, root / "manifest.json")
    native = data / ROOT / FEATURES
    stamp = _read(inputs, native / "manifest.json", spec["append_manifest"])
    values = (pl.read_parquet(_artifact(inputs, native, stamp, "features.parquet"),
                              columns=[*KEY, "physics_v5", "forward_v4_0"])
              .cast({"qid": pl.UInt32}))
    fixed = _blend(values)
    result = {}
    for name in ("metric_key", "literal_drawing_witness"):
        old = pl.read_parquet(_artifact(inputs, root, spec, f"append-{name}.parquet"))
        common = values.join(old, on=KEY, validate="1:1")
        if len(common) != len(old):
            raise ValueError("the capped-prior projection exceeds the signed append slate")
        normalized = _blend(common)
        original = fixed.join(old.select(KEY), on=KEY, how="semi")
        reads = _right_limits(q, {"incumbent": old, "fixed_matched": normalized, "fixed_original": original})
        reads = reads.with_columns(
            delta=pl.col("fixed_matched") - pl.col("incumbent"),
            delta_original=pl.col("fixed_original") - pl.col("incumbent"),
        )
        summary = ("incumbent", "fixed_matched", "fixed_original", "delta", "delta_original")
        result[name] = weighted(reads, weights, summary)
        result[name]["c2_truth_present"] = _c2_summary(reads, summary)
        reads.select("qid", "found", *summary).write_parquet(stage / f"{name}-queries.parquet")

    literal = _literal_rows(data, append.join(common.select(KEY), on=KEY, how="semi"), inputs)
    if len(literal.select(KEY).unique()) != len(common):
        raise ValueError("archived literal W1 drawing proof differs from the incumbent replay")
    joined, features = _archived_channels(data, literal, spec["inputs"], inputs)
    merged = common.join(joined, on=KEY, validate="1:1").join(q.select("qid", "cls"), on="qid", validate="m:1")
    c2 = merged.filter(cls="C2")
    q2 = q.filter(cls="C2")
    components = {}
    for feature in features:
        supported = c2.filter(pl.col(feature).is_finite())
        if supported.is_empty():
            components[feature] = {"rows": 0, "queries": 0}
            continue
        baseline = _blend(supported)
        enhanced = (
            supported.select(*KEY, evidence=pl.col(feature).cast(pl.Float64))
            .join(baseline, on=KEY, validate="1:1").with_columns(spread=pl.col("evidence").std(ddof=0).over("qid"))
            .select(*KEY, score=pl.col("score") + pl.when(pl.col("spread") > 0).then(
                (pl.col("evidence") - pl.col("evidence").mean().over("qid")) / pl.col("spread"),
            ).otherwise(0.0))
        )
        truth = _right_limits(q2, {
            "incumbent": supported.select(*KEY, "score"),
            "native": baseline, "channel": supported.select(*KEY, score=feature), "with_channel": enhanced,
        }).with_columns(lift=pl.col("with_channel") - pl.col("native"),
                        incumbent_gap=pl.col("incumbent") - pl.col("with_channel"))
        components[feature] = {"rows": len(supported), **_c2_summary(
            truth, ("incumbent", "native", "channel", "with_channel", "lift", "incumbent_gap"),
        )}
    result["c2_channels"] = components
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("archive", "replay", "compare"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device-rebind", type=Path)
    args = parser.parse_args()
    data, out = map(check_unsealed, (args.data, args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    if args.device_rebind is not None:
        proof = inputs.bind(check_unsealed(args.device_rebind))
        os.environ[receipt.IDENTITY_REBIND] = str(proof)
    build = {"archive": archive, "replay": replay, "compare": compare}[args.phase]
    with _sealed_directory(out) as stage:
        with usage.Scope() as scope:
            q, weights, append = common(data, inputs)
            result = build(data, q, weights, append, inputs, stage)
            result["inputs"] = inputs.digests
            result["outputs"] = {path.name: receipt.file_digest(path) for path in sorted(stage.iterdir())}
        result["usage"] = scope.report()
        receipt.write(stage / "manifest.json", result)
    print(json.dumps(result.get("archive_parity", result.get("metrics", result.get("c2_channels")))), flush=True)


if __name__ == "__main__":
    main()
