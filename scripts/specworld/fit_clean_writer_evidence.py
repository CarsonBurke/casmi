"""Fit a score-only Stage 2 diagnostic on the comparable clean Writer evidence."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import paired_report, query_outcomes
from casmi.stage2_v5.features import ACQ_CONTEXT_COLS, PanelFeatureCache, _query_mean_std, build_features
from casmi.stage2_v5.serve import export_stage2_bundle
from casmi.stage2_v5.union_features import _query_z_and_pct
from scripts.compset_align.read import _rhos
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld import clean_writer_guard_preflight as guard_control
from scripts.specworld.fit_clean_writer_formula import SHELF_SHA
from scripts.specworld.fit_union_incumbent_plus import _bound_archive, _key_scores
from scripts.specworld.prepare_clean_writer_evidence import PANELS, ROW
from scripts.specworld.read_clean_writer_formula_held import SHELVES, TRANSFERS
from scripts.specworld.read_union_incumbent import DRAW, KEY, REPORT, ROOT, _artifact, _read
from scripts.specworld.score_clean_writer_reference import FIELDS as REFERENCE
from scripts.specworld.score_union_physics_v5 import _signed
from scripts.stage2_v5.train_eval import fit_oof_panel

RECIPE = dict(arm="noprov", include_s1=False, include_shelf_flag=False, swap_clean=True,
              rounds=300, num_leaves=31, min_child_samples=50, lr=.04)
FORMAT = "casmi-clean-writer-score-only-refit-v1"
NOPROV = Path("tmp/kaggle_v8_20261128/runtime/v5-issuance/clean-v8/noprov-parent")
NOPROV_SHA = "9d092b2453218fa875ad02255faaa97796d1b326da22fc4c7edced928de10448"
DIRECT = ("physics_v5", *REFERENCE)
OMIT = {"fwd_explained", "fwd_explained_qgap", "max_forward_explained", "max_two_cut_hit", "rag_agree_delta"}


def spectral_features(rows, matrix, spec):
    """Keep spectral inputs and common measured reference channels only."""
    if spec.arm != "noprov" or spec.include_s1 or spec.include_shelf_flag or not spec.swap_clean:
        raise ValueError("score-only fit requires the swap-clean no-provenance recipe")
    keep = [i for i, name in enumerate(spec.names)
            if not name.startswith(("writer_", "tc_", "two_cut", "e2e_norag_", "e2e_tc_", "e2e_rag_delta"))
            and name not in OMIT]
    columns, labels = [], []
    for field in DIRECT:
        names = (f"{field}_z", f"{field}_pct")
        columns.extend(expr.cast(pl.Float32).alias(name) for expr, name in
                       zip(_query_z_and_pct(field), names, strict=True))
        labels.extend(names)
    additions = rows.select(columns).to_numpy()
    transformed = np.concatenate((matrix[:, keep], additions), axis=1, dtype=np.float32)
    return transformed, replace(spec, names=(*(spec.names[i] for i in keep), *labels),
                                monotone=(*(spec.monotone[i] for i in keep), *([1] * len(labels))))


def _native(root: Path, panel: str, channels: pl.DataFrame, inputs: Inputs) -> pl.DataFrame:
    name = "w1-readable" if (root / "w1-readable").is_dir() and panel == "w1" else panel
    base = root / name
    native = _read(inputs, base / "manifest.json")
    key = (*KEY, "isomer_row")
    bridge = pl.read_parquet(_artifact(inputs, base, native, "drawing_map.parquet")).select(
        "metric_key", "isomer_row", "smiles",
    )
    unsupported = pl.read_parquet(_artifact(inputs, base, native, "unsupported.parquet")).select(ROW)
    result = channels
    for producer, feature in (("physics-v5", "physics_v5"), ("forward-v4.0", "fwd_ll")):
        score_root = base / f"score-{producer}"
        session = _read(inputs, score_root / "manifest.json")
        expected = _signed(base, native["sessions"][producer])
        if (_signed(score_root, session["plan"]) != expected
                or session["checkpoint_scope"] != native["checkpoint_scope"]):
            raise ValueError(f"{panel}: {producer} changed its physical scope")
        pieces = []
        for part in session["parts"]:
            request = _signed(score_root, part["request"])
            signed = _signed(score_root, part["score"])
            stamp = _read(inputs, signed)
            if stamp["producer"] != producer or stamp["inputs"]["request"] != receipt.file_digest(request):
                raise ValueError("native scores belong to another request")
            scores = pl.read_parquet(inputs.bind(signed.parent / "scores.parquet", stamp["outputs"]["scores"]))
            value = "right_" + ("physics_v5" if producer == "physics-v5" else "forward_v4_0")
            if scores.select(key).is_duplicated().any() or not scores[value].is_finite().all():
                raise ValueError("native score is duplicated or nonfinite")
            pieces.append(scores.select(*key, pl.col(value).alias(feature)))
        evidence = pl.concat(pieces).join(bridge, on=["metric_key", "isomer_row"], validate="m:1")
        if (evidence.select(KEY).is_duplicated().any() or evidence.join(channels, on=[*KEY, "smiles"], how="anti").height
                or not channels.join(evidence.select(KEY), on=KEY, how="anti").select(ROW).sort(KEY).equals(
                    unsupported.sort(KEY))):
            raise ValueError("native literal coverage differs from the issued supported plus unsupported partition")
        result = result.join(evidence.select(*KEY, feature), on=KEY, how="left", validate="1:1")
    return result


def _materialize(root: Path, panel: str, inputs: Inputs):
    pool = root / "e2e-pool" / panel
    stamp = _read(inputs, pool / "pool.json")
    rows = pl.read_parquet(_artifact(inputs, pool, stamp, "pool.parquet")).select(
        *ROW, "ik14", "from_clean_writer",
    ).cast({"qid": pl.Int64})
    evidence = []
    for suffix, is_append in (("", True), ("-parent", False)):
        reference = root / f"reference{suffix}"
        report = _read(inputs, reference / "report.json")
        ref = pl.read_parquet(_artifact(inputs, reference, report, f"{panel}.parquet"))
        part = rows.filter(from_clean_writer=is_append)
        if not ref.select(ROW).sort(KEY).equals(part.select(ROW).sort(KEY)):
            raise ValueError(f"{panel}/{suffix}: reference scores changed the exact issued literal rows")
        part = part.join(ref.select(*KEY, *REFERENCE), on=KEY, how="left", validate="1:1")
        evidence.append(_native(root / f"native{suffix}", panel, part, inputs))
    mixed = pl.concat(evidence).sort(DRAW)
    scorer = root / "e2e" / panel
    e2e = _read(inputs, scorer / "manifest.json")
    pack = root / "e2e-pack-verified" / panel / "native.json"
    packed = _read(inputs, pack)
    pool_digest = inputs.digests[str((pool / "pool.json").resolve())]
    if (packed["config"]["pool_binding"] != pool_digest
            or e2e["inputs"].get(str(pack.resolve())) != inputs.digests[str(pack.resolve())]):
        raise ValueError(f"{panel}: E2E read does not bind the ordered physical candidate pool")
    fresh = pl.read_parquet(_artifact(inputs, scorer, e2e, "scores.parquet")).select(
        *DRAW, metric_key="key", formula="formula", e2e_norag="e2e_norag", e2e_p_absent="e2e_p_absent",
    ).cast({"qid": pl.Int64})
    join = (*DRAW, "metric_key", "formula")
    if not fresh.select(join).sort(DRAW).equals(mixed.select(join)):
        raise ValueError(f"{panel}: fresh comparative E2E geometry differs from the literal evidence pool")
    return (mixed.join(fresh, on=join, validate="1:1", maintain_order="left")
            .with_columns(key=pl.col("metric_key"), e2e_rag=pl.col("e2e_norag")))


def _readable(rows: pl.DataFrame) -> np.ndarray:
    return rows.select(
        pl.any_horizontal(pl.col("e2e_norag", "fwd_ll", "physics_v5", *REFERENCE).is_finite().fill_null(False)),
    ).to_series().to_numpy()


def _scores(rows, q, boosters, floors, spec):
    rows = rows.sort(DRAW)
    q = q.sort("qid")
    cache = PanelFeatureCache.from_panel(rows, q)
    total = np.zeros(len(rows))
    for model, floor in zip(boosters, floors, strict=True):
        X, generated = build_features(rows, q, floor, arm=RECIPE["arm"], include_s1=False, include_shelf_flag=False,
                                      swap_clean=True, cache=cache)
        X, generated = spectral_features(rows, X, generated)
        if generated != spec:
            raise ValueError("held score must use the W1 evidence feature contract")
        predicted = model.predict(X)
        if not np.isfinite(predicted).all():
            raise ValueError("held booster prediction is nonfinite")
        means, stds = _query_mean_std(predicted, cache.q_idx, cache.n_q)
        total += (predicted - means[cache.q_idx]) / np.where(stds[cache.q_idx] > 1e-12, stds[cache.q_idx], 1.0)
    score = total / len(boosters)
    return rows.select(*DRAW, "key").with_columns(
        pl.Series("score", np.where(_readable(rows), score, -np.inf)),
    )


def _keyed(tape):
    return _key_scores(tape.filter(pl.col("score").is_finite()).rename({"key": "metric_key"}))


def run(data: Path, root: Path, out: Path) -> dict:
    data, root, out = map(check_unsealed, (data, root, out))
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        rows = {panel: _materialize(root, panel, inputs) for panel in PANELS}
        q, weights, baseline, _ = _bound_archive(data, inputs)
        shelf = data / ROOT / "clean-writer-reach-and-order/shelf"
        manifest = _read(inputs, shelf / "manifest.json", SHELF_SHA)
        acq = pl.read_parquet(_artifact(inputs, shelf, manifest, "queries.parquet")).sort("qid")
        if not q.select("qid").equals(acq.select("qid")):
            raise ValueError("the family fit requires the exact original W1 owner order")
        q = q.hstack(acq.select(ACQ_CONTEXT_COLS)).with_columns(pl.col("qid").cast(pl.Int64))
        training = rows["w1"].join(q.select("qid", "bag_id", "truth_key"), on="qid",
                                   validate="m:1", maintain_order="left")
        training = training.with_columns(is_true=pl.col("key") == pl.col("truth_key"))
        fit = fit_oof_panel(training, q, **RECIPE, threads=min(4, grant()), extra_features=spectral_features)
        if fit["folds_source"] != "archived":
            raise ValueError("original W1 family folds required")
        for i, (model, floor) in enumerate(zip(fit["boosters"], fit["floors"], strict=True)):
            dest = stage / f"fold-{i}"
            export_stage2_bundle(dest, model, fit["spec"], floor, tag="writer-evidence-only-held-diagnostic")

        archive = _read(inputs, data / REPORT, guard_control.ARCHIVE_SHA)
        right_and_perm = list(guard_control._fixed_views(data, inputs, archive["provenance"]))
        evaluated, summaries = {}, {}
        for panel, (_, held) in zip(("np500", "np500-perm"), right_and_perm, strict=True):
            held = held.with_columns(pl.col("qid").cast(pl.Int64)).sort("qid")
            score = _scores(rows[panel], held, fit["boosters"], fit["floors"], fit["spec"])
            evaluated[panel] = score
            score.write_parquet(stage / f"{panel}.parquet")
            summaries[panel] = {"queries": len(held), "mrr25": query_outcomes(held, _keyed(score))["rr"].mean()}
        rho = _rhos(evaluated["np500"], evaluated["np500-perm"], ("score",), held)[0]["score"]
        perm = summaries["np500-perm"]["mrr25"]
        med = rho["median_rho"]
        guard = {"permuted_mrr25": perm, "rho": rho, "passed": med is not None and perm <= .1 and med <= .25,
                 "strict_passed": med is not None and perm <= .09 and med <= .12}

        noprov = data / NOPROV
        noprov_stamp = _read(inputs, noprov / "manifest.json", NOPROV_SHA)
        for panel in ("h1", "np500"):
            scope_root = data / ROOT / "incumbent-plus"
            source = scope_root / f"{panel}-shelf"
            stamp = _read(inputs, source / "manifest.json", SHELVES[panel])
            held_queries = pl.read_parquet(_artifact(inputs, source, stamp, "queries.parquet")).sort("qid")
            held_queries = held_queries.with_columns(pl.col("qid").cast(pl.Int64))
            control = scope_root / f"{panel}-read"
            hold = _read(inputs, control / "manifest.json", TRANSFERS[panel])
            previous = pl.read_parquet(_artifact(inputs, control, hold, "control-keys.parquet"))
            previous = previous.with_columns(pl.col("qid").cast(pl.Int64))
            tape = (evaluated[panel] if panel in evaluated else
                    _scores(rows[panel], held_queries, fit["boosters"], fit["floors"], fit["spec"]))
            controls = {"archive": previous}
            if panel == "np500":
                native = pl.read_parquet(_artifact(inputs, noprov, noprov_stamp, "np500-right.parquet"))
                controls["noprov_parent"] = _keyed(native.with_columns(pl.col("qid").cast(pl.Int64)))
            summaries.setdefault(panel, {})["paired"] = paired_report(
                held_queries, _keyed(tape), controls, draws=5000,
            )
            unseen = held_queries.filter(~pl.col("family").is_in(q["family"].implode()))
            if 0 < len(unseen) < len(held_queries):
                ids = unseen.select("qid")
                summaries[panel]["w1_family_disjoint"] = paired_report(
                    unseen, _keyed(tape).join(ids, on="qid", how="semi"),
                    {k: v.join(ids, on="qid", how="semi") for k, v in controls.items()}, draws=5000,
                )
            if panel == "h1":
                tape.write_parquet(stage / "h1.parquet")
        oof = training.select(*DRAW, "key").with_columns(score=np.where(_readable(training), fit["scores"], -np.inf))
        oof.write_parquet(stage / "w1-oof.parquet")
        base = _key_scores(pl.read_parquet(baseline, columns=[*KEY, "score"])).with_columns(pl.col("qid").cast(pl.Int64))
        candidate = _keyed(oof)
        native = pl.read_parquet(_artifact(inputs, noprov, noprov_stamp, "w1-oof.parquet"))
        controls = {"archive": base, "noprov_parent": _keyed(native.with_columns(pl.col("qid").cast(pl.Int64)))}
        paired = paired_report(q, candidate, controls, chemistry_weights=pl.read_parquet(weights),
                               board_class_mix=True, cohort="w1-disj", draws=5000)
        for cls in ("C1", "C2", "C3"):
            subset = q.filter(cls=cls)
            ids = subset.select("qid")
            paired[cls] = paired_report(
                subset, candidate.join(ids, on="qid", how="semi"),
                {k: v.join(ids, on="qid", how="semi") for k, v in controls.items()}, draws=5000,
            )["plain"]
        report = {"format": FORMAT, "fit": RECIPE, "features": list(fit["spec"].names), "guard": guard,
                  "diagnostic_only": True, "requires_feature_transform": "spectral_features",
                  "held": summaries, "w1": paired, "inputs": inputs.digests, "usage": scope.report(),
                  "coverage": {panel: frame.group_by("from_clean_writer").agg(
                      pl.len().alias("rows"),
                      *(pl.col(name).is_finite().sum().alias(name) for name in ("e2e_norag", "fwd_ll", *DIRECT)),
                  ).sort("from_clean_writer").to_dicts() for panel, frame in rows.items()},
                  "source": receipt.file_digest(Path(__file__)),
                  "outputs": {str(p.relative_to(stage)): receipt.file_digest(p)
                              for p in sorted(stage.rglob("*")) if p.is_file()}}
        receipt.write(stage / "report.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    for name in ("root", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    print(json.dumps(run(**vars(cli.parse_args()))["guard"]), flush=True)
