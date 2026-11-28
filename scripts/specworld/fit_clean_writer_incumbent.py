"""Measure a blind clean Writer append using the historical W1 family-OOF recipe."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import paired_report, query_outcomes
from casmi.stage2_v5.features import ACQ_CONTEXT_COLS, FeatureSpec
from casmi.stage2_v5.union_features import _query_z_and_pct
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.fit_union_incumbent_plus import (
    DRAW_KEY,
    FOLD_COUNTS,
    RECIPE,
    _bound_archive,
    _key_scores,
    _outputs,
)
from scripts.specworld.read_union_incumbent import DRAW, FLAGS, KEY, MASK, ROOT, _artifact, _read
from scripts.stage2_v5.train_eval import fit_oof_panel

ISSUE = Path("tmp/writer_v5_v4_20261128/outer-issue")
ISSUE_SHA = "dca095f63af61418210e2f49c63ad867376c172dd541397fe47a67d2b7243255"
OLD_SHELF_SHA = "542a9466d83895f2264238f3532d0b553b81203822ae9197a9e86186630bd812"
LAW = "casmi-clean-writer-incumbent-oof-v1"
CAP = 16
WRITER_KEYS = (*KEY, "smiles", "formula")
ISSUED = (*WRITER_KEYS, "source_rank", "gen_score")
EVIDENCE = ("writer_canon", "writer_prior", "writer_pmi")
SUFFIX = tuple(f"writer_clean_{name}" for name in ("canon_z", "pmi_z", "issued_z", "log_rank"))
CATALOGUE_FLAGS = (*FLAGS, "in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas")


def append_clean(parent: pl.DataFrame, candidates: pl.DataFrame, owners: pl.DataFrame, mask: pl.DataFrame):
    """Preserve literal incumbent rows and append independent Writer-only metric keys."""
    if (parent.select(DRAW).is_duplicated().any() or candidates.select(KEY).is_duplicated().any()
            or candidates.select(WRITER_KEYS).null_count().sum_horizontal().item()
            or candidates.filter((~pl.col("metric_key").str.contains(r"^[A-Z]{14}$")
                                  | ~pl.col("source_rank").is_between(1, CAP)
                                  | ~pl.col("gen_score").is_finite()).fill_null(True)).height
            or candidates.join(owners.select("qid"), on="qid", how="anti").height):
        raise ValueError("invalid exact Writer candidate identity, cap, or owner")
    rows = candidates.join(parent.select(KEY).unique(), on=KEY, how="anti")
    added = rows.select(
        *KEY, "formula",
        writer_clean_canon=pl.col("writer_canon"),
        writer_clean_pmi=pl.col("writer_pmi"),
        writer_clean_issued=pl.col("gen_score"),
        writer_clean_source_rank=pl.col("source_rank"),
    ).with_columns(
        ik14=pl.concat_str(pl.lit("~clean-writer:"), "metric_key"),
        generated=pl.lit(True).cast(parent.schema["generated"]),
        guided=pl.lit(False).cast(parent.schema["guided"]),
        in_k128=pl.lit(0).cast(parent.schema["in_k128"]),
        **{name: pl.lit(False).cast(parent.schema[name]) for name in CATALOGUE_FLAGS},
    ).join(owners.select("qid", "bag_id"), on="qid", validate="m:1")
    old = parent.with_columns(from_clean_writer=pl.lit(False))
    proposed = added.with_columns(from_clean_writer=pl.lit(True))
    joined = pl.concat((old, proposed), how="diagonal_relaxed").with_columns(key=pl.col("metric_key")).sort(DRAW)
    catalogue = pl.any_horizontal(pl.col(list(FLAGS)).fill_null(False))
    generated = pl.col("generated").fill_null(False) | pl.col("guided").fill_null(False)
    if joined.join(mask.select(KEY), on=KEY, how="semi").filter(catalogue | ~generated).height:
        raise ValueError("C3 exact truth support requires an independent generated route")
    return joined, len(added)


def clean_features(rows: pl.DataFrame, matrix: np.ndarray, spec: FeatureSpec):
    scores = rows.select(
        "qid", pl.col("writer_clean_source_rank").cast(pl.Float32),
        *(pl.when(pl.col(name).is_finite()).then(pl.col(name)).alias(name)
          for name in ("writer_clean_canon", "writer_clean_pmi", "writer_clean_issued")),
    )
    features = scores.select(
        *(_query_z_and_pct(name)[0].cast(pl.Float32).alias(label)
          for name, label in zip(("writer_clean_canon", "writer_clean_pmi", "writer_clean_issued"),
                                 SUFFIX[:-1], strict=True)),
        pl.col("writer_clean_source_rank").log1p().alias(SUFFIX[-1]),
    )
    return np.concatenate((matrix, features.to_numpy()), axis=1, dtype=np.float32), replace(
        spec, names=(*spec.names, *SUFFIX), monotone=(*spec.monotone, 1, 1, 1, -1),
    )


def build(data: Path, canonical: Path, out: Path) -> dict:
    data, canonical, out = map(check_unsealed, (data, canonical, out))
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        old_root = data / ROOT / "incumbent-plus/w1-shelf"
        old = _read(inputs, old_root / "manifest.json", OLD_SHELF_SHA)
        raw = _artifact(inputs, old_root, old, "features.parquet")
        parent = pl.scan_parquet(raw).filter("from_incumbent").select(old["incumbent_raw_columns"]).collect()
        q, _, baseline, _ = _bound_archive(data, inputs)
        base = pl.read_parquet(baseline, columns=DRAW_KEY).sort(DRAW)
        if not parent.select(DRAW_KEY).sort(DRAW).equals(base):
            raise ValueError("raw incumbent row identities changed")
        issuer = _read(inputs, data / ISSUE / "issue.json", ISSUE_SHA)
        offers = pl.read_parquet(inputs.bind(data / ISSUE / "w1/offers.parquet",
                                           issuer["outputs"]["w1/offers.parquet"]))
        owners = pl.read_parquet(inputs.bind(data / ISSUE / "w1/queries.parquet",
                                           issuer["outputs"]["w1/queries.parquet"]), columns=["qid", "bag_id"])
        owners = owners.cast(q.select("qid", "bag_id").schema).sort("qid")
        if not owners.equals(q.select("qid", "bag_id")):
            raise ValueError("Writer candidate and archive physical owner rosters differ")
        offers = offers.filter(pl.col("source_rank") <= CAP).select(ISSUED).cast({"qid": parent.schema["qid"]})
        scores = _read(inputs, canonical / "manifest.json")
        proof = inputs.digests[str((data / ISSUE / "issue.json").resolve())]
        if (scores["format"] != "casmi-clean-writer-incumbent-canonical-v1" or scores["budget"] != CAP
                or scores["checkpoint"] != issuer["checkpoint"] or scores["candidates"] != len(offers)
                or scores["inputs"].get(str((data / ISSUE / "issue.json").resolve())) != proof):
            raise ValueError("canonical score receipt does not bind this exact Writer issue")
        evidence = pl.read_parquet(_artifact(inputs, canonical, scores, "scores.parquet"))
        evidence = evidence.select(*ISSUED, *EVIDENCE).cast(offers.schema)
        if not evidence.select(ISSUED).sort(KEY).equals(offers.sort(KEY)):
            raise ValueError("canonical score receipt omitted or changed an issued drawing")
        mask = pl.read_parquet(inputs.bind(data / ROOT / "w1-archive-union/c3-mask.parquet", MASK))
        rows, added = append_clean(parent, evidence, owners, mask)
        rows.write_parquet(stage / "features.parquet")
        pl.read_parquet(_artifact(inputs, old_root, old, "queries.parquet")).write_parquet(stage / "queries.parquet")
        report = {"format": LAW, "queries": len(owners), "cap": CAP, "added": added, "rows": len(rows),
                  "inputs": inputs.digests, "outputs": _outputs(stage), "usage": scope.report()}
        receipt.write(stage / "manifest.json", report)
    return report


def fit(data: Path, shelf: Path, out: Path) -> dict:
    data, shelf, out = map(check_unsealed, (data, shelf, out))
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        stamp = _read(inputs, shelf / "manifest.json")
        q, weights, baseline, replay = _bound_archive(data, inputs)
        acq = pl.read_parquet(_artifact(inputs, shelf, stamp, "queries.parquet")).sort("qid")
        if stamp["format"] != LAW or not acq.select("qid").equals(q.select("qid")):
            raise ValueError("the fitted shelf must bind the same complete archive roster")
        q = q.hstack(acq.select(ACQ_CONTEXT_COLS))
        rows = pl.read_parquet(_artifact(inputs, shelf, stamp, "features.parquet")).sort(DRAW)
        rows = rows.join(q.select("qid", "truth_key"), on="qid", validate="m:1", maintain_order="left").with_columns(
            is_true=pl.col("metric_key") == pl.col("truth_key"),
        ).drop("truth_key")
        model = fit_oof_panel(rows, q, **RECIPE, threads=min(4, grant()), extra_features=clean_features)
        if (model["folds_source"] != "archived" or not np.isfinite(model["scores"]).all()
                or len(model["spec"].names) != replay["archive_parity"]["feature_count"] + len(SUFFIX)):
            raise ValueError("the paired replay must use the signed archived family folds and feature recipe")
        scored = rows.select(DRAW_KEY).with_columns(score=model["scores"])
        ranked = _key_scores(scored)
        base = _key_scores(pl.read_parquet(baseline, columns=[*KEY, "score"]))
        if not np.array_equal(query_outcomes(q, base)["rr"].to_numpy(), q["incumbent_rr"].to_numpy()):
            raise ValueError("incumbent scores changed on the held roster")
        paired = paired_report(q, ranked, {"archive": base}, chemistry_weights=pl.read_parquet(weights),
                               board_class_mix=True, cohort="w1-disj", draws=5000)
        for name in ("C1", "C2", "C3"):
            scope_q = q.filter(cls=name)
            ids = scope_q.select("qid")
            paired[name] = paired_report(scope_q, ranked.join(ids, on="qid", how="semi"),
                                         {"archive": base.join(ids, on="qid", how="semi")}, draws=5000)["plain"]
        scored.write_parquet(stage / "oof-drawings.parquet")
        ranked.sort(KEY).write_parquet(stage / "oof-keys.parquet")
        report = {"format": LAW, "fit_folds": FOLD_COUNTS, "paired": paired, "recipe": RECIPE,
                  "features": list(model["spec"].names), "inputs": inputs.digests, "outputs": _outputs(stage),
                  "usage": scope.report()}
        receipt.write(stage / "manifest.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, name in (("build", "canonical"), ("fit", "shelf")):
        action = modes.add_parser(mode)
        action.add_argument(f"--{name}", type=Path, required=True)
        action.add_argument("--data", type=Path, default=Path("data"))
        action.add_argument("--out", type=Path, required=True)
    args = vars(parser.parse_args())
    result = {"build": build, "fit": fit}[args.pop("mode")](**args)
    print({k: result[k] for k in ("format", "outputs", "usage")}, flush=True)


if __name__ == "__main__":
    main()
