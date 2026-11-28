"""Fit and read the exact-formula selector on signed V4 and held acquisition menus."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from time import monotonic

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from casmi.specworld.formula_selector import FEATURE_NAMES
from casmi.specworld.union_metrics import _chemistry_weights, _class_weights, _family_grid
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_formula_fit_read import (
    MODEL_PARAMS,
    PATIENCE,
    _group_lengths,
    _matrix,
    _order,
    _score,
    _starts,
    _temperature,
)
from scripts.frag_physics.roster import Inputs
from scripts.specworld.formula_selector_features import INDEX_FILES, STOCK_FEATURE_ARCHIVE, STOCK_FEATURE_SHA
from scripts.specworld.read_union_incumbent import ROOT, WEIGHTS, _artifact, _read
from scripts.specworld.substructure_nominate_w1 import CHEMISTRY_SHA
from scripts.specworld.union_selection_roles import SELECTION, SELECTION_SHA256

FEATURE_FORMAT = "casmi-formula-selector-features-v1"
FIT_FORMAT = "casmi-formula-selector-fit-v1"
SCORE_FORMAT = "casmi-formula-selector-score-v1"
OOF_FORMAT = "casmi-formula-selector-oof-read-v1"
MAX_ROUNDS = 2400
FOLDS = tuple(f"fold{i}" for i in range(4))
HELD_PANELS = {"w1-raw": "w1", "w1-legacy-mass": "w1", "h1-k128": "h1-k128"}
ROLES = ("qid", "metric_key", "group", "family", "fold")
ANCESTRY = (*ROLES, "role")
KEY = ("qid", "formula")
GEOMETRY = ("qid", "spectra")
SOURCE_MODULES = (
    "scripts.specworld.formula_selector_features", "casmi.specworld.formula_selector", "casmi.specworld.lattice_geometry",
)
V4_SHA = "166df7f11aea7267e1d4d0eb927dbddfc3524ae36c2f94b8212c30a55d12828e"
PLATEAU_SHA = "76ce72fced1fbc54cb354f5b00829e66c1119f15bcf216f3ecd23d07b0f2999f"
RECIPIENTS_SHA = "4da759de861514938e123c421aca790f0ab146787bd37c7c115197206a4e33e7"
EXTERNAL_SHA = "db0ca1451566ebff55b4de50a588442232125cb5dae781102bd206ea0b4b393e"
HELD_MASS_SHA = "91373c3ffc61945dec7134a316143b87c218c1a18b2bd0643967cfbe53114088"
TRUTH_SHA = "046cb8f1a9b1ffef5648c392834c52a365bbe627b1dd85241b69eabec80c99cc"
CORPUS_SHA = "88ffe07beee568b216eac47de9f5f6808dfeaa95ed6bc9736d4c266e38e95a27"
V4_CORPUS = Path("tmp/omni_np_v4_20261125/corpus")
FIT_OWNERS = 240_400
PLATEAU_OWNERS = 134
LEGACY_PREP = {
    "w1": ("w1-archive-union", "03e451764f756e043a85c433b7479f75ab24712a43a0652a1933767a9b991a60", 1609),
    "h1-k128": ("h1-nomination", "159fc700684622f70e300e6d3fb6d7f1ad55d154e3c3a7af451abd8f7bd78b0c", 150),
}


def _unique_rows(rows: pl.DataFrame, key: tuple[str, ...], role: str) -> None:
    projected = rows.select(key)
    if any(projected.null_count().row(0)) or projected.is_duplicated().any():
        raise ValueError(f"{role} requires unique non-null {key}")


def split_roles(folds: pl.DataFrame, selection: pl.DataFrame, held: str | None):
    """Return exact complement, independent selection and held owners."""
    if held is not None and held not in FOLDS:
        raise ValueError("held lane must be one of the four signed V4 folds")
    scope = pl.concat((folds.select(ROLES), selection.select(ROLES)))
    if (set(folds["fold"].unique()) != set(range(4)) or set(selection["fold"].unique()) != {4}
            or any(scope.null_count().row(0))):
        raise ValueError("expected all four V4 roles and one independent selection role")
    for name in ("qid", "metric_key", "group", "family"):
        crossing = scope.group_by(name).agg(pl.col("fold").n_unique())["fold"].max()
        if crossing != 1:
            raise ValueError(f"formula selector folds or selection share {name}")
    _unique_rows(scope, ("qid",), "V4 owner roster")
    _unique_rows(scope, ("metric_key",), "V4 owner roster")
    held_number = -1 if held is None else FOLDS.index(held)
    return folds.filter(pl.col("fold") != held_number), selection, folds.filter(fold=held_number)


def _internal_roles(data: Path, inputs: Inputs) -> tuple[pl.DataFrame, pl.DataFrame]:
    v4_root, sel_root = (data / ROOT / name for name in ("family-routes", "selection-roles"))
    route_path = v4_root / "manifest.json"
    v4 = _read(inputs, route_path, V4_SHA)
    sel = _read(inputs, sel_root / "manifest.json", PLATEAU_SHA)
    if (any(v4["overlap"].values()) or any(v4["inherited_v4_overlap"].values())
            or sel["inputs"]["family_routes"] != inputs.digests[str(route_path)]):
        raise ValueError("V4 family/copy routes and plateau are not the same signed scope")
    folds, selection = (pl.read_parquet(_artifact(inputs, root, stamp, "keys.parquet"), columns=ROLES)
                        for root, stamp in ((v4_root, v4), (sel_root, sel)))
    if (len(folds), len(selection)) != (FIT_OWNERS, PLATEAU_OWNERS):
        raise ValueError("V4 and independent selection must include all signed owners")
    return folds, selection


def _internal_labels(data: Path, folds: pl.DataFrame, selection: pl.DataFrame, inputs: Inputs):
    corpus_root, selection_root = data / V4_CORPUS, data / SELECTION
    corpus = _read(inputs, corpus_root / "manifest.json", CORPUS_SHA)
    original = _read(inputs, selection_root / "manifest.json", SELECTION_SHA256)
    v4 = (pl.read_parquet(_artifact(inputs, corpus_root, corpus, "members.parquet"), columns=["mol_id", "formula"])
          .select(qid=pl.col("mol_id").cast(pl.Int64), truth_formula="formula")
          .join(folds.select("qid"), on="qid", how="semi"))
    plateau = (pl.read_parquet(_artifact(inputs, selection_root, original, "roster.parquet"),
                              columns=["mol_id", "formula", "metric_key", "lane"])
               .filter(lane="selection")
               .select(pl.col("mol_id").cast(pl.Int64).alias("qid"), "metric_key", truth_formula="formula"))
    admitted = selection.select("qid", "metric_key").join(plateau, on=["qid", "metric_key"], validate="1:1")
    if (not v4.select("qid").sort("qid").equals(folds.select("qid").sort("qid")) or len(admitted) != len(selection)):
        raise ValueError("exact measured formula labels changed the V4 or plateau owner roster")
    labels = pl.concat((v4, admitted.select("qid", "truth_formula")))
    if labels["truth_formula"].is_null().any() or labels["truth_formula"].eq("").any():
        raise ValueError("admitted measured owners must have an exact formula label")
    return labels


def _authority(data: Path, lane: str, inputs: Inputs) -> tuple[Path, Path, dict, tuple[str, ...]]:
    if lane in (*FOLDS, "select"):
        root = data / ROOT / "formula-recipients"
        role = root / "manifest.json"
        stamp = _read(inputs, role, RECIPIENTS_SHA)
        name = "fold4.parquet" if lane == "select" else f"{lane}.parquet"
        path, proof = root / name, stamp["outputs"][name]["digest"]
        columns = GEOMETRY
    else:
        root = data / ROOT / "isotope-lattice-selector/held-mass"
        role = root / "manifest.json"
        stamp = _read(inputs, role, HELD_MASS_SHA)
        path, proof = root / lane / "queries.parquet", stamp["panels"][lane]["outputs"]["queries.parquet"]
        columns = (*GEOMETRY, "bag_id", "query_mass")
    return role, path, proof, columns


def _physical(data: Path, lane: str, inputs: Inputs) -> tuple[pl.DataFrame, dict]:
    _, path, proof, columns = _authority(data, lane, inputs)
    return pl.read_parquet(inputs.bind(path, proof), columns=columns).sort("qid"), proof


@lru_cache(maxsize=1)
def _source_fingerprints() -> dict:
    return {name: receipt.file_digest(Path(find_spec(name).origin))["sha256"] for name in SOURCE_MODULES}


def _feature_provenance(data: Path, lane: str, stamp: dict, inputs: Inputs) -> dict:
    role, query_path, query_proof, _ = _authority(data, lane, inputs)
    archive = (data / STOCK_FEATURE_ARCHIVE.relative_to("data")).resolve()
    stock = _read(inputs, archive, STOCK_FEATURE_SHA)
    expected_index = {name: stock["inputs"][name] for name in INDEX_FILES}
    expected_sources = _source_fingerprints()
    seen = stamp["inputs"]
    source_lane = "fold4" if lane == "select" else lane
    if ((stamp["format"], stamp["lane"], stamp["feature_scope"])
            != (FEATURE_FORMAT, source_lane, "label-free-deterministic")
            or tuple(stamp["feature_names"]) != FEATURE_NAMES
            or stamp["role_receipt"] != str(role) or seen.get(str(role)) != inputs.digests[str(role)]
            or stamp["query_roster"] != str(query_path) or seen.get(str(query_path)) != query_proof
            or seen.get(str(archive)) != inputs.digests[str(archive)]
            or any(seen.get(str(data / "e2s/isomers" / file)) != expected_index[key] for key, file in INDEX_FILES.items())
            or any(stamp["source"].get(name) != digest for name, digest in expected_sources.items())
            or stamp["ppm"] != 20.0
            or stamp["neutral_window"] != ("signed_query_mass" if lane == "w1-legacy-mass" else "measured_acquisitions")):
        raise ValueError("selector feature lane lacks exact source, role, index or acquisition provenance")
    return {"role": inputs.digests[str(role)], "query_roster": query_proof,
            "native_index": expected_index, "source": expected_sources}


def _check_features(rows: pl.DataFrame, owners: pl.DataFrame, columns: tuple[str, ...]) -> None:
    _unique_rows(rows, KEY, "exact formula menu")
    if (rows.schema["qid"] != pl.Int64 or rows.schema["formula"] != pl.String or rows["formula"].eq("").any()
            or rows.join(owners.select("qid"), on="qid", how="anti").height
            or not rows["abs_ppm"].is_finite().fill_null(False).all() or (rows["abs_ppm"] < 0).any()
            or rows.select(pl.any_horizontal(pl.col(columns).cast(pl.Float64).is_infinite()).any()).item()):
        raise ValueError("invalid signed formula geometry or invalid physical evidence")


def _feature_lane(data: Path, root: Path, lane: str, allowed: pl.DataFrame | None, inputs: Inputs,
                  feature_names: tuple[str, ...] | None = None):
    source_lane = "fold4" if lane == "select" else lane
    folder = root / source_lane
    path = folder / "manifest.json"
    stamp = _read(inputs, path)
    binding = _feature_provenance(data, lane, stamp, inputs)
    physical, _ = _physical(data, lane, inputs)
    names = tuple(stamp["feature_names"])
    if feature_names is not None and names != feature_names:
        raise ValueError("formula feature schema differs from the stock model")
    q = pl.read_parquet(_artifact(inputs, folder, stamp, "queries.parquet")).sort("qid")
    if not q.select(physical.columns).equals(physical):
        raise ValueError("formula feature lane changed its signed ordered physical acquisitions")
    if (not q.select("qid").equals(physical.select("qid"))
            or (allowed is not None and not q.select("qid").equals(allowed.select("qid").sort("qid")))):
        raise ValueError("formula feature lane must retain every signed owner, including empty menus")
    values = _artifact(inputs, folder, stamp, "features.parquet")
    schema = pl.read_parquet_schema(values)
    if any(name not in schema or not schema[name].is_numeric() for name in names):
        raise ValueError("declared formula evidence must be numeric")
    rows = pl.read_parquet(values, columns=[*KEY, *names])
    _check_features(rows, q, names)
    if lane == "w1-legacy-mass" and rows["qid"].eq(910).any():
        raise ValueError("the W1 owner without an archived neutral mass must retain an empty menu")
    return rows, q.select("qid"), names, {"path": str(path), "manifest": inputs.digests[str(path)], **binding}


def label_menus(rows: pl.DataFrame, labels: pl.DataFrame, pool: str) -> pl.DataFrame:
    bound = (rows.join(labels.select("qid", "truth_formula"), on="qid", how="inner", validate="m:1")
             .with_columns(label=(pl.col("formula") == pl.col("truth_formula")).cast(pl.UInt8), pool=pl.lit(pool))
             .drop("truth_formula"))
    covered = pl.col("label").sum().over("qid") == 1
    return bound.filter(covered & ((pl.len().over("qid") > 1) if pool == "fit" else pl.lit(True))).sort(
        "qid", "abs_ppm", "formula",
    )


def formula_outcomes(q: pl.DataFrame, ranks: pl.DataFrame) -> pl.DataFrame:
    _unique_rows(q, ("qid",), "formula truth roster")
    _unique_rows(ranks, KEY, "issued formulas")
    _unique_rows(ranks, ("qid", "rank"), "issued formula ranks")
    if (q.is_empty() or q["truth_formula"].null_count() or q["family"].null_count()
            or not ranks.schema["rank"].is_integer() or (ranks["rank"] < 1).any()
            or ranks.join(q.select("qid"), on="qid", how="anti").height):
        raise ValueError("formula read requires exact, positive ranks on the complete signed owner roster")
    hits = ranks.join(q.select("qid", formula="truth_formula"), on=KEY, how="semi").select("qid", "rank")
    return q.join(hits, on="qid", how="left", validate="1:1", maintain_order="left").with_columns(
        covered=pl.col("rank").is_not_null(), top1=(pl.col("rank") == 1).fill_null(False),
        top3=(pl.col("rank") <= 3).fill_null(False),
    )


def _precursor(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.sort("qid", "abs_ppm", "formula").select(
        *KEY, rank=pl.col("formula").cum_count().over("qid"),
    )


def _tic_only(rows: pl.DataFrame) -> pl.DataFrame:
    frame = rows.sort("qid", "abs_ppm", "formula").with_columns(pool=pl.lit("right"))
    score = frame["fragment_tic"].fill_nan(None).fill_null(-1.0).to_numpy()
    return _order(frame, score, np.zeros(len(score)), "tic_only").select(*KEY, "rank")


def _predict(rows: pl.DataFrame, model, features: tuple[str, ...], temperature: float, threads: int) -> pl.DataFrame:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("formula selector temperature must be finite and positive")
    ordered = rows.sort("qid", "abs_ppm", "formula").with_columns(pool=pl.lit("right"))
    ranks = _score(ordered, model, "selector", features, temperature, threads).drop("pool", "arm")
    if not ranks["score"].is_finite().all() or not ranks["posterior"].is_finite().all():
        raise ValueError("formula selector scores and menu posteriors must be finite")
    return ranks.with_columns(pl.col("posterior").clip(lower_bound=np.finfo(np.float64).tiny))


def read_metrics(queries: pl.DataFrame, arms: dict[str, pl.DataFrame], *, draws: int = 0,
                 chemistry: pl.DataFrame | None = None) -> tuple[dict, pl.DataFrame]:
    queries = queries.sort("qid")
    outcomes = {name: formula_outcomes(queries, ranks) for name, ranks in arms.items()}
    fields = ("covered", "top1", "top3")
    counts = {name: {field: tape[field].sum() for field in fields} for name, tape in outcomes.items()}
    report = {"queries": len(queries), "families": queries["family"].n_unique(), "counts": counts,
              "rates": {name: {field: count / len(queries) for field, count in arm.items()}
                        for name, arm in counts.items()}}
    output = queries.select("qid", "family", "truth_formula").with_columns(
        *(tape["rank"].alias(f"{name}_rank") for name, tape in outcomes.items()),
    )
    if draws:
        groups = {"plain": [(np.arange(len(queries)), np.ones(len(queries)), 1.0)]}
        if chemistry is not None:
            groups["board_chemistry"], report["chemistry_cells"] = _chemistry_weights(queries, chemistry, "w1-disj")
            groups["board_class_mix"] = _class_weights(queries)
        family = queries["family"].rank("dense").to_numpy().astype(np.int64) - 1
        right = outcomes["selector"]
        differences = {f"{name}_delta_{field}": right[field].to_numpy().astype(np.int8) - tape[field].to_numpy()
                       for name, tape in outcomes.items() if name != "selector" for field in fields}
        values = {f"{name}_{field}": tape[field].to_numpy() for name, tape in outcomes.items() for field in fields}
        values.update(differences)
        report["paired"] = {}
        for name, strata in groups.items():
            point, samples = _family_grid(np.column_stack(tuple(values.values())), family, strata,
                                          report["families"], draws)
            ci = np.quantile(samples, [.025, .975], axis=0).T.tolist()
            report["paired"][name] = {label: {"estimate": float(result), "ci95": interval}
                                      for label, result, interval in zip(values, point, ci, strict=True)}
    return report, output


def selection_metrics(groups: np.ndarray, target: np.ndarray, n_owners: int):
    """Use stable menu NLL for early stopping, monitoring exact top-one and top-three."""
    starts = _starts(groups)
    truth = np.flatnonzero(target)
    if (not len(groups) or len(groups) > n_owners or len(truth) != len(groups)
            or not np.all(np.add.reduceat(target, starts) == 1)):
        raise ValueError("selection ranking must contain one exact target in each covered menu")
    per_row_truth = np.repeat(truth, groups)
    earlier = np.arange(len(target)) < per_row_truth

    def measure(scores, dataset):
        del dataset
        center = np.maximum.reduceat(scores, starts)
        centered = scores - np.repeat(center, groups)
        loss = np.log(np.add.reduceat(np.exp(centered), starts)) - centered[truth]
        exact = scores[per_row_truth]
        rank = 1 + np.add.reduceat((scores > exact) | ((scores == exact) & earlier), starts)
        return [
            ("formula_listwise_nll", float(loss.mean()), False),
            ("formula_recall_at_1", float(np.count_nonzero(rank == 1) / n_owners), True),
            ("formula_recall_at_3", float(np.count_nonzero(rank <= 3) / n_owners), True),
        ]

    return measure


def _fit_model(train: pl.DataFrame, select: pl.DataFrame, names: tuple[str, ...], n_select: int, threads: int):
    if train.is_empty() or select.is_empty():
        raise ValueError("fit and independent selection require competitive or covered formula menus")
    train_groups, select_groups = _group_lengths(train), _group_lengths(select)
    truth = select["label"].to_numpy()
    dev_matrix = _matrix(select, names)
    measure = selection_metrics(select_groups, truth, n_select)
    training = lgb.Dataset(_matrix(train, names), label=train["label"].to_numpy(), group=train_groups,
                           feature_name=list(names), free_raw_data=True)
    dev = lgb.Dataset(dev_matrix, label=truth, group=select_groups, reference=training, feature_name=list(names))
    evaluation = {}
    start = monotonic()
    model = lgb.train(
        {**MODEL_PARAMS, "num_threads": threads}, training, num_boost_round=MAX_ROUNDS,
        valid_sets=[dev], valid_names=["independent_selection"], feval=measure,
        callbacks=[lgb.log_evaluation(25), lgb.record_evaluation(evaluation),
                   lgb.early_stopping(PATIENCE, first_metric_only=True, verbose=True)],
    )
    wall = monotonic() - start
    trace = evaluation["independent_selection"]["formula_listwise_nll"]
    if not 0 < model.best_iteration <= MAX_ROUNDS - PATIENCE:
        raise ValueError(f"formula ranker did not plateau: {model.best_iteration=} {len(trace)=} "
                         f"best_nll={min(trace):.8f} last_nll={trace[-1]:.8f} wall_s={wall:.2f}")
    logits = model.predict(dev_matrix, num_threads=threads)
    temperature, nll = _temperature(logits, select_groups, truth)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("invalid independent-selection calibration")
    return model, {name: value for name, value, _ in measure(logits, None)} | {
        "rounds": model.best_iteration, "rounds_run": len(trace), "temperature": temperature, "selection_calibrated_nll": nll,
        "fit_covered_competitive": len(train_groups), "selection_covered": len(select_groups),
        "tree_fit_wall_s": wall,
    }


def _fit_config(lane: str):
    if lane != "stock" and lane not in FOLDS:
        raise ValueError("select one signed excluded fold or the all-V4 stock model")
    held = None if lane == "stock" else lane
    active = tuple(fold for fold in FOLDS if fold != held)
    return held, active


def _outputs(path: Path) -> dict:
    return {file.name: receipt.file_digest(file) for file in sorted(path.iterdir())}


def _ancestry(train: pl.DataFrame, select: pl.DataFrame) -> pl.DataFrame:
    return pl.concat((train.with_columns(role=pl.lit("fit")), select.with_columns(role=pl.lit("select")))).select(
        ANCESTRY,
    ).sort("qid")


def fit(data: Path, features: Path, out: Path, lane: str) -> dict:
    data, features, out = map(check_unsealed, (data, features, out))
    held, active = _fit_config(lane)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with _sealed_directory(out) as stage, usage.Scope() as scope:
        all_folds, reserve = _internal_roles(data, inputs)
        fit_owners, selection, held_owners = split_roles(all_folds, reserve, held)
        labels = _internal_labels(data, all_folds, selection, inputs)
        fit_blocks = []
        feature_references = {}
        for name in active:
            allowed = fit_owners.filter(fold=FOLDS.index(name))
            rows, _, _, reference = _feature_lane(data, features, name, allowed, inputs)
            fit_blocks.append(label_menus(rows, labels, "fit").select("qid", "label", *FEATURE_NAMES))
            feature_references[name] = reference
        training = pl.concat(fit_blocks)
        del fit_blocks, rows
        reserve_rows, _, _, feature_references["select"] = _feature_lane(data, features, "select", selection, inputs)
        selected = label_menus(reserve_rows, labels, "select")
        threads = min(4, grant())
        model, selected_metrics = _fit_model(training, selected, FEATURE_NAMES, len(selection), threads)
        del training, selected
        model.save_model(str(stage / "full.txt"))
        _ancestry(fit_owners, selection).write_parquet(stage / "ancestry.parquet")
        selected_ranks = _predict(reserve_rows, model, FEATURE_NAMES, selected_metrics["temperature"], threads)
        selected_ranks.write_parquet(stage / "selection-ranks.parquet")
        report = {
            "format": FIT_FORMAT, "lane": lane, "held_lane": held, "fit_lanes": list(active),
            "fit_owners": len(fit_owners), "selection_owners": len(selection), "feature_names": list(FEATURE_NAMES),
            "implementation": receipt.file_digest(Path(__file__)),
            "initializer": None, "params": MODEL_PARAMS, "max_rounds": MAX_ROUNDS, "patience": PATIENCE,
            "selection_objective": "exact formula listwise NLL on fixed independent selection; report all-owner recall",
            "posterior_policy": "full menu temperature softmax; floor subnormal outputs at float64 tiny",
            "selection": selected_metrics,
        }
        if held is not None:
            rows, _, _, feature_references[held] = _feature_lane(data, features, held, held_owners, inputs)
            ranks = _predict(rows, model, FEATURE_NAMES, selected_metrics["temperature"], threads)
            q = held_owners.join(labels, on="qid", validate="1:1").select("qid", "family", "truth_formula")
            report["held"], target_ranks = read_metrics(q, {
                "selector": ranks, "precursor": _precursor(rows), "tic_only": _tic_only(rows),
            })
            ranks.write_parquet(stage / "held-ranks.parquet")
            target_ranks.write_parquet(stage / "held-query-ranks.parquet")
        report.update(feature_lanes=feature_references, inputs=inputs.digests, outputs=_outputs(stage), usage=scope.report())
        receipt.write(stage / "manifest.json", report)
    return report


def _external_labels(data: Path, lane: str, owners: pl.DataFrame, inputs: Inputs) -> pl.DataFrame:
    root = data / ROOT / "formula-picker-panels/truth"
    stamp = _read(inputs, root / "manifest.json", TRUTH_SHA)
    panel = HELD_PANELS[lane]
    q = (pl.read_parquet(_artifact(inputs, root, stamp, "queries.parquet")).filter(panel=panel)
         .select("qid", "truth_formula", "truth_key", "family", "pool", "cls").sort("qid"))
    if not q.select("qid").equals(owners.sort("qid")):
        raise ValueError("the held feature and truth owner ledgers differ")
    fit_owners, selection = _internal_roles(data, inputs)
    train_keys = pl.concat((fit_owners["metric_key"], selection["metric_key"]))
    if q["truth_key"].is_in(train_keys.implode()).any():
        raise ValueError("a held exact truth structure appeared in formula selector fitting or calibration")
    return q


def _legacy(data: Path, lane: str, q: pl.DataFrame, inputs: Inputs) -> pl.DataFrame:
    folder, digest, expected = LEGACY_PREP[HELD_PANELS[lane]]
    root = data / ROOT / folder
    manifest = _read(inputs, root / "score/nomination.json", digest)
    path = root / "prep/queries.parquet"
    prior = pl.read_parquet(inputs.bind(path, manifest["inputs"][str(path)]), columns=["qid", "formula"]).sort("qid")
    if not prior.select("qid").equals(q.select("qid")):
        raise ValueError("the archived first legacy formula has a different held owner roster")
    prior = prior.filter(pl.col("formula").is_not_null()).with_columns(rank=pl.lit(1, pl.UInt32))
    if formula_outcomes(q, prior)["top1"].sum() != expected:
        raise ValueError("the recorded exact first-formula control changed")
    return prior


def _stock_archive(data: Path, lane: str, q: pl.DataFrame, inputs: Inputs) -> pl.DataFrame:
    root = data / ROOT / "formula-picker" / ("h1-stock" if lane == "h1-k128" else "w1-stock")
    stamp = _read(inputs, root / "prediction.json")
    physical_path = data / ROOT / "formula-picker-panels/score/manifest.json"
    physical = _read(inputs, physical_path, EXTERNAL_SHA)["panels"][HELD_PANELS[lane]]
    fitted_path = data / "tmp/c3_formula_fit_20261125/fit/manifest.json"
    checkpoint = _read(inputs, fitted_path)
    if (stamp["inputs"]["query_roster"] != physical["outputs"]["queries.parquet"]
            or stamp["inputs"]["fit"] != inputs.digests[str(fitted_path)]
            or stamp["inputs"]["coef"] != checkpoint["outputs"][f"{checkpoint['config']['winner']}.txt"]):
        raise ValueError("archived stock selector does not bind the same measured query cohort")
    owners = pl.read_parquet(_artifact(inputs, root, stamp, "queries.parquet"), columns=["qid"])
    if not q.select("qid").equals(owners.sort("qid")):
        raise ValueError("the archived stock selector owner ledger changed")
    return pl.read_parquet(_artifact(inputs, root, stamp, "ranks.parquet"), columns=[*KEY, "rank"])


def _fit_receipt(data: Path, root: Path, lane: str, routes: pl.DataFrame, reserve: pl.DataFrame, inputs: Inputs):
    stamp = _read(inputs, root / "manifest.json")
    held_lane, active = _fit_config(lane)
    train, select, held = split_roles(routes, reserve, held_lane)
    if ((stamp["format"], stamp["lane"], stamp["held_lane"], stamp["fit_lanes"], stamp["feature_names"])
            != (FIT_FORMAT, lane, held_lane, list(active), list(FEATURE_NAMES))
            or (stamp["fit_owners"], stamp["selection_owners"]) != (len(train), len(select))
            or stamp["initializer"] is not None
            or (stamp["params"], stamp["max_rounds"], stamp["patience"]) != (MODEL_PARAMS, MAX_ROUNDS, PATIENCE)
            or set(stamp["feature_lanes"]) != {*FOLDS, "select"}):
        raise ValueError("sealed selector fit changed its recipe, exact complement or independent selection")
    actual = pl.read_parquet(_artifact(inputs, root, stamp, "ancestry.parquet"))
    expected = _ancestry(train, select)
    if actual.schema != expected.schema or not actual.equals(expected):
        raise ValueError("selector fit ancestry differs from the canonical independent owner and selection roles")
    for name, ref in stamp["feature_lanes"].items():
        path = check_unsealed(Path(ref["path"]))
        if path.name != "manifest.json" or path.parent.name != ("fold4" if name == "select" else name):
            raise ValueError("selector model points at an unrelated feature lane")
        feature = _read(inputs, path, ref["manifest"])
        bound = _feature_provenance(data, name, feature, inputs)
        if ref != {"path": str(path), "manifest": inputs.digests[str(path)], **bound}:
            raise ValueError("selector fit feature provenance differs from the sealed physical lane")
    return stamp, held


def score(data: Path, features: Path, model: Path, out: Path, lane: str, *, draws: int = 5000) -> dict:
    data, features, model, out = map(check_unsealed, (data, features, model, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with _sealed_directory(out) as stage, usage.Scope() as scope:
        routes, reserve = _internal_roles(data, inputs)
        stamp, _ = _fit_receipt(data, model, "stock", routes, reserve, inputs)
        rows, owners, names, bound = _feature_lane(data, features, lane, None, inputs, tuple(stamp["feature_names"]))
        booster = lgb.Booster(model_file=str(_artifact(inputs, model, stamp, "full.txt")))
        ranks = _predict(rows, booster, names, stamp["selection"]["temperature"], min(4, grant()))
        ranks.write_parquet(stage / "ranks.parquet")
        owners.write_parquet(stage / "queries.parquet")
        q = _external_labels(data, lane, owners, inputs)
        arms = {"selector": ranks, "precursor": _precursor(rows), "tic_only": _tic_only(rows),
                "legacy_first": _legacy(data, lane, q, inputs)}
        if lane != "w1-legacy-mass":
            arms["archived_stock_raw"] = _stock_archive(data, lane, q, inputs)
        weights = pl.read_parquet(inputs.bind(data / WEIGHTS, CHEMISTRY_SHA)) if HELD_PANELS[lane] == "w1" else None
        metrics, target_ranks = read_metrics(q, arms, draws=draws, chemistry=weights)
        target_ranks.write_parquet(stage / "query-ranks.parquet")
        result = {"format": SCORE_FORMAT, "lane": lane, "feature_lane": bound, "report": metrics,
                  "bootstrap_draws": draws, "controls": list(arms), "outputs": _outputs(stage),
                  "inputs": inputs.digests, "implementation": receipt.file_digest(Path(__file__)),
                  "usage": scope.report()}
        receipt.write(stage / "manifest.json", result)
    return result


def read_oof(data: Path, fits: Path, out: Path) -> dict:
    """Reproduce the complete 240,400-owner denominator from four sealed fold fits."""
    data, fits, out = map(check_unsealed, (data, fits, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with _sealed_directory(out) as stage, usage.Scope() as scope:
        routes, reserve = _internal_roles(data, inputs)
        labels = _internal_labels(data, routes, reserve, inputs)
        references = {}
        blocks = []
        for lane in FOLDS:
            root = fits / lane
            stamp, held = _fit_receipt(data, root, lane, routes, reserve, inputs)
            for name, reference in stamp["feature_lanes"].items():
                if references.setdefault(name, reference) != reference:
                    raise ValueError("OOF fits used different feature bytes for the same physical lane")
            ranks = pl.read_parquet(_artifact(inputs, root, stamp, "held-query-ranks.parquet"))
            expected_q = held.join(labels, on="qid", validate="1:1").select("qid", "family", "truth_formula").sort("qid")
            if not ranks.select(expected_q.columns).equals(expected_q):
                raise ValueError("OOF predictions differ from the exact held owner and truth roster")
            blocks.append(ranks.with_columns(fold=pl.lit(FOLDS.index(lane))))
        q = pl.concat(blocks).sort("qid")
        if len(q) != len(routes) or q["qid"].is_duplicated().any():
            raise ValueError("each complete V4 query needs exactly one held prediction row")
        arms = ("selector", "precursor", "tic_only")

        def counts(frame):
            result = {}
            for arm in arms:
                ranks = frame[f"{arm}_rank"]
                result[arm] = {"covered": len(ranks) - ranks.null_count(), "top1": (ranks == 1).sum(),
                               "top3": (ranks <= 3).sum()}
            return {"queries": len(frame), "counts": result,
                    "rates": {arm: {key: val / len(frame) for key, val in values.items()} for arm, values in result.items()}}

        q.write_parquet(stage / "query-ranks.parquet")
        result = {"format": OOF_FORMAT, "overall": counts(q), "folds": {name: counts(q.filter(fold=i))
                  for i, name in enumerate(FOLDS)}, "feature_lanes": references, "outputs": _outputs(stage),
                  "inputs": inputs.digests, "usage": scope.report()}
        receipt.write(stage / "manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    fit_args = phases.add_parser("fit")
    fit_args.add_argument("--lane", choices=(*FOLDS, "stock"), required=True)
    held_args = phases.add_parser("score")
    held_args.add_argument("--lane", choices=tuple(HELD_PANELS), required=True)
    held_args.add_argument("--model", type=Path, required=True)
    for command in (fit_args, held_args):
        command.add_argument("--data", type=Path, default=Path("data"))
        command.add_argument("--features", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    oof_args = phases.add_parser("read-oof")
    oof_args.add_argument("--data", type=Path, default=Path("data"))
    oof_args.add_argument("--fits", type=Path, required=True)
    oof_args.add_argument("--out", type=Path, required=True)
    args = vars(parser.parse_args())
    action = {"fit": fit, "score": score, "read-oof": read_oof}[args.pop("phase")]
    result = action(**args)
    print(json.dumps(result.get("report", result.get("held", result.get("selection", result.get("overall")))), indent=2),
          flush=True)


if __name__ == "__main__":
    main()
