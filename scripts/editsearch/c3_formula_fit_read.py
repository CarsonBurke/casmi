"""Fit and evaluate formula ranking on signed, disjoint C3 feature tapes."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.chem import ELEMENTS
from casmi.compile_cache import grant
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_read import _truth_path
from scripts.editsearch.c3_formula_rank import SIZES, _diagnosis, _families, _intervals
from scripts.editsearch.c3_neighbor_inputs import C3

FEATURE_FORMAT = "c3-formula-fit-features-v1"
FIT_FORMAT = "c3-formula-fit-v1"
READ_FORMAT = "c3-formula-fit-read-v1"
GROUP = ["pool", "qid"]
KEY = [*GROUP, "formula"]
VIEWS = ("right", "right_matched", "perm")
FIT_POOLS = ("fit", "select")
CUTOFFS = (1, 3, 5, 10)
PRECURSOR = ("abs_ppm", "signed_ppm", "abs_da", "scan_ppm_min", "scan_ppm_median", "scan_ppm_max")
CHEMISTRY = tuple(f"chem_{name}" for name in ELEMENTS)
CHEMISTRY_RATIOS = ("chem_h_per_c", "chem_o_per_c", "chem_hetero_per_c", "chem_dbe")
FEATURES = ("precursor_mass", *PRECURSOR, *CHEMISTRY)
MODEL_PARAMS = {
    "objective": "lambdarank",
    "metric": "None",
    "lambdarank_truncation_level": 8,
    "learning_rate": 0.06,
    "num_leaves": 15,
    "max_depth": 4,
    "min_data_in_leaf": 80,
    "max_bin": 127,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}
MAX_ROUNDS = 300
PATIENCE = 30
ERROR_BANDS = (.25, 2., 5.)


def _file(root: Path, stamp: dict, name: str) -> Path:
    return require_digest(root / name, stamp["outputs"][name])


def _feature_sets(schema: pl.Schema) -> dict[str, tuple[str, ...]]:
    physical = tuple(sorted(name for name in schema if name.startswith("ms2_")))
    menu = ("menu_size",) if "menu_size" in schema else ()
    ratios = CHEMISTRY_RATIOS if any(name in schema for name in CHEMISTRY_RATIOS) else ()
    no_residual = tuple(name for name in physical if name != "ms2_error_common" and not name.startswith("ms2_drift_"))
    prior = (*FEATURES, *ratios, *menu)
    if (not physical or any(name not in schema or not schema[name].is_numeric() for name in (*prior, *physical))):
        raise ValueError("The signed tape must supply numeric mass, composition and spectral features")
    return {
        "prior": prior,
        "full": (*prior, *physical),
        "no_residual": ("precursor_mass", *CHEMISTRY, *ratios, *menu, *no_residual),
    }


def _assert_geometry(frame: pl.DataFrame, columns: list[str], role: str) -> None:
    if frame.select(columns).null_count().row(0) != (0,) * len(columns) or frame.select(columns).is_duplicated().any():
        raise ValueError(f"{role} must have unique non-null {columns}")


def _views(root: Path, stamp: dict, q: pl.DataFrame) -> tuple[dict, pl.DataFrame, dict]:
    paths = {name: _file(root, stamp, f"features-{name}.parquet") for name in VIEWS}
    features = _feature_sets(pl.read_parquet_schema(paths["right"]))
    columns = [*KEY, *features["full"]]
    frames = {name: pl.read_parquet(path, columns=columns).sort(*GROUP, "abs_ppm", "formula")
              for name, path in paths.items()}
    for name, frame in frames.items():
        _assert_geometry(frame, KEY, name)
        if frame.join(q.select(GROUP), on=GROUP, how="anti").height:
            raise ValueError(f"{name} contains queries outside the signed roster")
    matched = q.filter(pl.col("pool").is_in(list(SIZES)) & (pl.col("matched") > 0)).select(GROUP)
    expected = frames["right"].join(matched, on=GROUP, how="semi").select(KEY)
    static = [*KEY, *features["prior"]]
    if (not frames["right_matched"].select(KEY).equals(expected)
            or not frames["perm"].select(static).equals(frames["right_matched"].select(static))):
        raise ValueError("Matched and foreign evidence must share the signed candidate menu and static input")
    return features, frames.pop("right"), frames


def _roi(root: Path, stamp: dict) -> pl.DataFrame:
    q = pl.read_parquet(_file(root, stamp, "queries.parquet"), columns=[*GROUP, "issued_formula", "matched"])
    _assert_geometry(q, ["qid"], "Query roster")
    if q["pool"].null_count() or q["matched"].null_count() or (q["matched"] < 0).any():
        raise ValueError("Query pools and paired coverage must be complete")
    counts = dict(q.group_by("pool").len().iter_rows())
    if set(counts) != {*FIT_POOLS, *SIZES} or any(counts[pool] != n for pool, n in SIZES.items()):
        raise ValueError("The tape must include both fitting roles and the complete clean-z denominators")
    return q.sort(GROUP)


def _label(right: pl.DataFrame, truths: pl.DataFrame, role: str) -> pl.DataFrame:
    labels = truths.filter(pool=role).rename({"formula": "truth_formula"})
    joined = right.filter(pool=role).join(labels, on=GROUP, validate="m:1", maintain_order="left")
    return (joined.with_columns(label=(pl.col("formula") == pl.col("truth_formula")).cast(pl.UInt8))
            .filter(pl.col("label").sum().over(GROUP) == 1).drop("truth_formula"))


def _group_lengths(frame: pl.DataFrame) -> np.ndarray:
    ids = frame["qid"].to_numpy()
    if not len(ids):
        return np.empty(0, dtype=np.int64)
    return np.diff(np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)])


def _starts(groups: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(groups[:-1])]


def _selection_metric(groups: np.ndarray, labels: np.ndarray, all_queries: int, weights: np.ndarray | None = None):
    starts = _starts(groups)
    truth = np.flatnonzero(labels)
    per_row_truth = np.repeat(truth, groups)
    earlier = np.arange(len(labels)) < per_row_truth

    def measure(scores, dataset):
        del dataset
        targets = scores[per_row_truth]
        ahead = (scores > targets) | ((scores == targets) & earlier)
        ranks = 1 + np.add.reduceat(ahead, starts)
        hit = ranks <= 5
        found = np.count_nonzero(hit) if weights is None else weights[hit].sum()
        return "formula_recall_at_5", float(found / all_queries), True

    return measure


def _temperature(scores: np.ndarray, groups: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    starts = _starts(groups)
    center = np.repeat(np.maximum.reduceat(scores, starts), groups)
    residuals = scores - center
    truth = residuals[labels > 0]

    def nll(log_temp):
        scaled = residuals * np.exp(-log_temp)
        return float(np.mean(np.log(np.add.reduceat(np.exp(scaled), starts)) - truth * np.exp(-log_temp)))

    result = minimize_scalar(nll, method="bounded", bounds=(-5., 5.))
    return float(np.exp(result.x)), float(result.fun)


def _matrix(frame: pl.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    data = frame.select(pl.col(*columns).cast(pl.Float32)).to_numpy(order="c")
    if np.isinf(data).any():
        raise ValueError("Candidate inputs may be missing but may not be infinite")
    return data


def _error_weights(frame: pl.DataFrame) -> tuple[np.ndarray, list[int]]:
    """Mix the empirical owner distribution equally with a uniform error-band distribution."""
    residual = frame.filter(pl.col("label") == 1)["abs_ppm"].to_numpy()
    bands = np.searchsorted(ERROR_BANDS, residual, side="left")
    counts = np.bincount(bands, minlength=len(ERROR_BANDS) + 1)
    present = np.count_nonzero(counts)
    return .5 + .5 * len(bands) / (present * counts[bands]), counts.tolist()


def _learn(fit: pl.DataFrame, selected: pl.DataFrame, features: tuple[str, ...],
           selection_total: int, threads: int, balance: bool = False) -> tuple[lgb.Booster, dict]:
    fit_groups, selected_groups = _group_lengths(fit), _group_lengths(selected)
    if not len(fit) or not len(selected):
        raise ValueError("The signed fit and selection sets each need covered queries")
    labels = selected["label"].to_numpy()
    x = _matrix(selected, features)
    fit_weight, select_weight, bands = None, None, {}
    if balance:
        fit_weight, train_bands = _error_weights(fit)
        select_weight, select_bands = _error_weights(selected)
        bands = {"fit_error_bands": train_bands, "selection_error_bands": select_bands}
        fit_weight = np.repeat(fit_weight, fit_groups)
    training = lgb.Dataset(_matrix(fit, features), label=fit["label"].to_numpy(), group=fit_groups,
                           feature_name=list(features), weight=fit_weight)
    dev = lgb.Dataset(x, label=labels, group=selected_groups, reference=training, feature_name=list(features))
    params = {**MODEL_PARAMS, "num_threads": threads}
    measure = _selection_metric(selected_groups, labels, selection_total, select_weight)
    model = lgb.train(params, training, num_boost_round=MAX_ROUNDS, valid_sets=[dev], valid_names=["selection"],
                      feval=measure, callbacks=[lgb.early_stopping(PATIENCE, first_metric_only=True, verbose=False)])
    scores = model.predict(x, num_threads=threads)
    temp, nll = _temperature(scores, selected_groups, labels)
    return model, {"rounds": model.best_iteration, "selection_queries": selection_total,
                   "selection_covered": len(selected_groups), "fit_covered": len(fit_groups),
                   "selection_recall_at_5": measure(scores, None)[1],
                   "selection_raw_recall_at_5": _selection_metric(selected_groups, labels, selection_total)(scores, None)[1],
                   "temperature": temp, "selection_conditional_nll": nll, **bands}


def _posterior(scores: np.ndarray, groups: np.ndarray, temperature: float) -> np.ndarray:
    if not len(scores):
        return np.empty(0)
    starts = _starts(groups)
    center = np.repeat(np.maximum.reduceat(scores, starts), groups)
    unnormalized = np.exp((scores - center) / temperature)
    return unnormalized / np.repeat(np.add.reduceat(unnormalized, starts), groups)


def _score(frame: pl.DataFrame, model: lgb.Booster, arm: str, features: tuple[str, ...],
           temperature: float, threads: int) -> pl.DataFrame:
    scores = model.predict(_matrix(frame, features), num_threads=threads) if frame.height else np.empty(0)
    return _order(frame, scores, _posterior(scores, _group_lengths(frame), temperature), arm)


def _order(frame, scores, posterior, arm):
    return (frame.select(*KEY, "abs_ppm")
            .with_columns(score=pl.Series(scores), posterior=pl.Series(posterior), arm=pl.lit(arm))
            .sort(*GROUP, "score", "abs_ppm", "formula", descending=[False, False, True, False, False])
            .with_columns(rank=pl.col("formula").cum_count().over(GROUP)).drop("abs_ppm"))


def _reserve(ranks: pl.DataFrame, q: pl.DataFrame) -> pl.DataFrame:
    # This is a separate issuance order. The probabilities remain those of the fitted spectral model.
    arms = {"fitted": "reserved", "fitted_matched": "reserved_matched", "fitted_perm": "reserved_perm"}
    return (ranks.filter(pl.col("arm").is_in(list(arms)))
            .join(q.select(*GROUP, "issued_formula"), on=GROUP, validate="m:1")
            .with_columns(incumbent=pl.col("formula").eq(pl.col("issued_formula")).fill_null(False),
                          arm=pl.col("arm").replace_strict(arms))
            .sort(*GROUP, "arm", "incumbent", "rank", descending=[False, False, False, True, False])
            .with_columns(rank=pl.col("formula").cum_count().over(*GROUP, "arm").cast(ranks.schema["rank"]))
            .select(ranks.columns))


def fit(data: Path, features_root: Path, out: Path, balance: bool = False, reuse_controls: Path | None = None) -> None:
    feature_path = features_root / "manifest.json"
    stamp = read_json(feature_path)
    if stamp["config"]["format"] != FEATURE_FORMAT:
        raise ValueError("Unexpected formula feature tape")
    c3 = require_digest(data / C3 / "manifest.json", stamp["inputs"]["c3"])
    inputs = {"features": feature_path, "c3": c3}
    if reuse_controls is not None:
        old_path = reuse_controls / "manifest.json"
        old = read_json(old_path)
        augmentation_bases = [stamp["inputs"][name] for name in ("drift_base", "competition_base", "isotope_base")
                              if name in stamp["inputs"]]
        basis = augmentation_bases[0] if len(augmentation_bases) == 1 else None
        if (old["config"]["format"] != FIT_FORMAT or old["inputs"]["features"] != basis
                or old["config"].get("mass_error_balance", False) != balance
                or old["config"]["params"] != MODEL_PARAMS or old["config"]["max_rounds"] != MAX_ROUNDS
                or old["config"]["patience"] != PATIENCE):
            raise ValueError("Reused controls must bind the unmodified base tape and fit objective")
        inputs["reused_controls"] = old_path
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest, usage.Scope() as scope:
        q = _roi(features_root, stamp)
        features, right, views = _views(features_root, stamp, q)
        labels = pl.read_parquet(_file(features_root, stamp, "fit_truths.parquet"), columns=KEY)
        train_roster = q.filter(pl.col("pool").is_in(FIT_POOLS)).select(GROUP)
        _assert_geometry(labels, GROUP, "Fit truths")
        if (labels["formula"].null_count() or not labels.select(GROUP).sort(GROUP).equals(train_roster)):
            raise ValueError("Truth labels must cover only the signed fit and selection roles")
        train = _label(right, labels, "fit")
        select = _label(right, labels, "select")
        train = train.filter(pl.len().over(GROUP) > 1)
        held = right.filter(pl.col("pool").is_in(list(SIZES)))
        del right, labels
        threads = min(4, grant())
        selection_total = train_roster.filter(pool="select").height
        report = {}
        for name, columns in features.items():
            model_path = dest / f"{name}.txt"
            if reuse_controls is not None and (name == "prior" or (name == "no_residual" and "drift_base" in stamp["inputs"])):
                stats = {k: v for k, v in old["config"]["fit"][name].items() if k != "columns"}
                if old["config"]["fit"][name]["columns"] != list(columns):
                    raise ValueError("The reused control feature set has changed")
                model_path.hardlink_to(_file(reuse_controls, old, model_path.name))
            else:
                model, stats = _learn(train, select, columns, selection_total, threads, balance)
                model.save_model(str(model_path))
            report[name] = {"columns": list(columns), **stats}
            print(name, {key: val for key, val in stats.items() if key != "columns"}, flush=True)
        del train, select
        winner = max(("full", "no_residual"), key=lambda name: report[name]["selection_recall_at_5"])
        arms = []
        for family, view_frames in (("prior", {"prior": held}),
                                    (winner, {"fitted": held, "fitted_matched": views["right_matched"],
                                              "fitted_perm": views["perm"]})):
            chosen = lgb.Booster(model_file=str(dest / f"{family}.txt"))
            arms.extend(_score(frame, chosen, name, features[family], report[family]["temperature"], threads)
                        for name, frame in view_frames.items())
        ranks = pl.concat(arms)
        ranks = pl.concat([ranks, _reserve(ranks, q)]).sort(*GROUP, "arm", "rank")
        ranks.write_parquet(dest / "ranks.parquet")
        config = {"format": FIT_FORMAT, "fit": report, "winner": winner, "params": MODEL_PARAMS,
                  "posterior_scope": "Conditional on the proposed menu. Reserve arms change issuance order.",
                  "mass_error_balance": balance, "mass_error_cuts_ppm": ERROR_BANDS if balance else (),
                  "max_rounds": MAX_ROUNDS, "patience": PATIENCE, "threads": threads, "scope": scope.report()}
        result = receipt.receipt(inputs, config)
        result["outputs"] = {path.name: receipt.file_digest(path) for path in sorted(dest.iterdir())}
        receipt.write(dest / "manifest.json", result)


def _mixture(components: np.ndarray, drift: float, spectral: float) -> np.ndarray:
    return (1 - spectral) * ((1 - drift) * components[0] + drift * components[1]) + spectral * components[2]


def mix(data: Path, features_root: Path, baseline: Path, drift: Path, out: Path) -> None:
    """Mix calibrated posteriors on independent selection, then seal held ranks."""
    feature_path = features_root / "manifest.json"
    stamp = read_json(feature_path)
    c3 = require_digest(data / C3 / "manifest.json", stamp["inputs"]["c3"])
    original = read_json(baseline / "manifest.json")
    shifted = read_json(drift / "manifest.json")
    if (stamp["config"]["format"] != FEATURE_FORMAT or original["config"]["format"] != FIT_FORMAT
            or shifted["config"]["format"] != FIT_FORMAT
            or original["inputs"]["features"] != stamp["inputs"].get("drift_base")
            or shifted["inputs"]["features"] != receipt.file_digest(feature_path)
            or any(m["inputs"]["c3"] != stamp["inputs"]["c3"] for m in (original, shifted))):
        raise ValueError("Posterior mixture needs both fits from the same widened physical tape")

    threads = min(4, grant())
    sources = [(baseline, original, "full"), (drift, shifted, "full"), (baseline, original, "no_residual")]
    names, models = [], []
    for root, manifest, arm in sources:
        settings = manifest["config"]["fit"][arm]
        names.append(settings["columns"])
        models.append((lgb.Booster(model_file=str(_file(root, manifest, arm + ".txt"))), settings["temperature"]))

    def components(frame):
        groups = _group_lengths(frame)
        return np.stack([_posterior(model.predict(_matrix(frame, cols), num_threads=threads), groups, temp)
                         for cols, (model, temp) in zip(names, models, strict=True)])

    with usage.Scope() as scope:
        q = _roi(features_root, stamp)
        features, right, views = _views(features_root, stamp, q)
        labels = pl.read_parquet(_file(features_root, stamp, "fit_truths.parquet"), columns=KEY)
        if labels.filter(~pl.col("pool").is_in(FIT_POOLS)).height:
            raise ValueError("Mixture selection labels must belong to fitting roles")
        selection = _label(right, labels, "select")
        proposal = components(selection)
        labels = selection["label"].to_numpy()
        weights, _ = _error_weights(selection)
        metric = _selection_metric(_group_lengths(selection), labels, q.filter(pool="select").height, weights)
        outcomes = []
        for shift in (0., .5, 1.):
            for spectral in (0., .125, .25, .5):
                p = _mixture(proposal, shift, spectral)
                outcomes.append({"drift_weight": shift, "spectral_weight": spectral,
                                 "selection_recall5": metric(p, None)[1],
                                 "selection_weighted_nll": float(-(weights * np.log(p[labels > 0])).mean())})
        chosen = max(outcomes, key=lambda r: (r["selection_recall5"], -r["selection_weighted_nll"]))
        held = right.filter(pl.col("pool").is_in(list(SIZES)))
        baseline_model = lgb.Booster(model_file=str(_file(baseline, original, "prior.txt")))
        arms = [_score(held, baseline_model, "prior", features["prior"],
                       original["config"]["fit"]["prior"]["temperature"], threads)]
        for arm, view in (("fitted", held), ("fitted_matched", views["right_matched"]), ("fitted_perm", views["perm"])):
            p = _mixture(components(view), chosen["drift_weight"], chosen["spectral_weight"])
            arms.append(_order(view, np.log(p), p, arm))
        ranks = pl.concat(arms)
        ranks = pl.concat([ranks, _reserve(ranks, q)]).sort(*GROUP, "arm", "rank")
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        ranks.write_parquet(dest / "ranks.parquet")
        receipt.write(dest / "manifest.json", receipt.receipt(
            {"features": feature_path, "c3": c3, "base_fit": baseline / "manifest.json",
             "drift_fit": drift / "manifest.json"},
            {"format": FIT_FORMAT, "winner": "mixture", "chosen": chosen, "grid": outcomes, "scope": scope.report()})
            | {"outputs": {"ranks.parquet": receipt.file_digest(dest / "ranks.parquet")}})
    print(chosen, flush=True)


def _previous(root: Path, digest: dict) -> pl.DataFrame:
    stage = require_digest(root / "stage.json", digest)
    old = read_json(stage)
    if old["config"]["format"] != "c3-formula-rank-v1":
        raise ValueError("Unexpected analytic rank stage")
    return (pl.read_parquet(_file(root, old, "ranks.parquet"), columns=["qid", "arm", "formula", "rank"])
            .filter(pl.col("arm").is_in(["precursor", "loss", "reserved"]))
            .with_columns(arm=pl.lit("previous_") + pl.col("arm")))


def _recalls(per_query: pl.DataFrame, arms: tuple[str, ...]) -> dict:
    output = {}
    for pool in SIZES:
        cell = per_query.filter(pool=pool)
        output[pool] = {}
        for scope, rows in (("all", cell), ("matched", cell.filter(pl.col("matched") > 0))):
            n = len(rows)
            measures = {"n": n, "families": rows["family"].n_unique(),
                        "paired_scans": rows["matched"].sum()}
            for arm in arms:
                ranks = rows[arm]
                if scope == "all" and arm.endswith(("_matched", "_perm")):
                    continue
                measures[arm] = {"menu": int(ranks.is_not_null().sum()),
                                 **{str(k): int((ranks <= k).sum()) for k in CUTOFFS}}
            if n:
                measures["paired_intervals"] = {
                    "fitted_vs_prior": _intervals(rows, "fitted", "prior"),
                    "fitted_vs_previous_loss": _intervals(rows, "fitted", "previous_loss"),
                    "reserved_vs_previous_reserved": _intervals(rows, "reserved", "previous_reserved"),
                }
                if scope == "matched":
                    measures["paired_intervals"].update(
                        fitted_right_vs_perm=_intervals(rows, "fitted_matched", "fitted_perm"),
                        reserved_right_vs_perm=_intervals(rows, "reserved_matched", "reserved_perm"))
            output[pool][scope] = measures
    return output


def read(data: Path, diagnosis: Path, features_root: Path, fitted: Path, previous_rank: Path, out: Path) -> None:
    result_path = fitted / "manifest.json"
    result = read_json(result_path)
    if result["config"]["format"] != FIT_FORMAT:
        raise ValueError("Expected signed fitted ranks")
    feature_path = require_digest(features_root / "manifest.json", result["inputs"]["features"])
    stamp = read_json(feature_path)
    c3 = require_digest(data / C3 / "manifest.json", result["inputs"]["c3"])
    require_digest(c3, stamp["inputs"]["c3"])
    require_digest(diagnosis / "stage.json", stamp["inputs"]["diagnosis"])
    with usage.Scope() as scope:
        _, q, panels = _diagnosis(diagnosis, data)
        signed = _roi(features_root, stamp).filter(pl.col("pool").is_in(list(SIZES)))
        if not q.select(GROUP).sort(GROUP).equals(signed.select(GROUP)) or not q.select("qid", "formula").sort(
                "qid").equals(signed.select("qid", pl.col("issued_formula").alias("formula")).sort("qid")):
            raise ValueError("The signed feature roster must match the diagnosed clean-z geometry")
        path, identities = _families(panels, q)
        legacy = _previous(previous_rank, stamp["inputs"]["previous_rank"])
        ranks = pl.read_parquet(_file(fitted, result, "ranks.parquet"))
        if ranks.join(signed.select(GROUP), on=GROUP, how="anti").height:
            raise ValueError("Issued predictions include bags outside the signed holdout")
        columns = ["qid", "arm", "formula", "rank"]
        combined = pl.concat([ranks.select(columns), legacy.select(columns)])
        truth_path = _truth_path(data / C3)
        truth = (pl.read_parquet(truth_path, columns=["panel", *KEY])
                 .filter((pl.col("panel") == "clean_z") & pl.col("pool").is_in(list(SIZES))).drop("panel")
                 .cast({"qid": pl.Int64}).sort(GROUP))
        if not truth.select(GROUP).equals(signed.select(GROUP)):
            raise ValueError("Late labels must cover the exact holdout roster")
        arms = ("guarded", *sorted(combined["arm"].unique()))
        hits = (combined.join(truth.select("qid", "formula"), on=["qid", "formula"], validate="m:1")
                .select("qid", "arm", "rank").pivot(on="arm", index="qid", values="rank"))
        missing = [arm for arm in arms if arm != "guarded" and arm not in hits.columns]
        families = identities.with_columns(
            family=pl.when(pl.col("scaffold").str.len_chars() > 0).then("scaffold").otherwise("key")).select("qid", "family")
        per_query = (truth.join(signed, on=GROUP, validate="1:1")
                     .join(families, on="qid", validate="1:1").join(hits, on="qid", how="left", validate="1:1")
                     .with_columns(guarded=pl.when(pl.col("formula") == pl.col("issued_formula")).then(1),
                                   **{arm: pl.lit(None, dtype=pl.UInt32) for arm in missing}).sort(GROUP))
        metrics = _recalls(per_query, arms)
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        table = dest / "per-query.parquet"
        per_query.write_parquet(table)
        final = receipt.receipt({"fit": result_path, "truth": truth_path, "families": path,
                                 "previous_rank": previous_rank / "stage.json"},
                                {"format": READ_FORMAT, "winner": result["config"]["winner"],
                                 "report": metrics, "scope": scope.report()})
        final["outputs"] = {table.name: receipt.file_digest(table)}
        receipt.write(dest / "read.json", final)
    print(metrics, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    sub = parser.add_subparsers(dest="phase", required=True)
    for phase in ("fit", "read"):
        action = sub.add_parser(phase)
        action.add_argument("--features", required=True, type=Path)
        action.add_argument("--out", required=True, type=Path)
        if phase == "read":
            action.add_argument("--diagnosis", required=True, type=Path)
            action.add_argument("--fitted", required=True, type=Path)
            action.add_argument("--previous-rank", required=True, type=Path)
        else:
            action.add_argument("--balance-mass-error", action="store_true")
            action.add_argument("--reuse-controls", type=Path)
    mixture = sub.add_parser("mix")
    for option in ("features", "baseline", "drift", "out"):
        mixture.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    if args.phase == "fit":
        fit(args.data.resolve(), args.features.resolve(), args.out.resolve(), args.balance_mass_error,
            None if args.reuse_controls is None else args.reuse_controls.resolve())
    elif args.phase == "read":
        read(args.data.resolve(), args.diagnosis.resolve(), args.features.resolve(),
             args.fitted.resolve(), args.previous_rank.resolve(), args.out.resolve())
    else:
        mix(*(getattr(args, option).resolve() for option in ("data", "features", "baseline", "drift", "out")))


if __name__ == "__main__":
    main()
