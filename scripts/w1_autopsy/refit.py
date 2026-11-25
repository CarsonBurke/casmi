"""Refit one W1 feature subset on the release family folds and score only K128."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
import polars as pl

from casmi import rank, receipt, usage
from casmi.compile_cache import grant
from casmi.omni.startup import file_identity
from scripts.ranker import lab

REFERENCE_ARMS = ("e-m1:mk", "e-m1-nopop-r300:mk", "e-m1-noprov:mk")
IDENTITY = ("qid", "ik14", "key", "formula")
ROUNDS = 300
K128_ROWS = 351_632
GATHER_TEMP_BYTES = 16 << 20


@dataclass(frozen=True)
class Reference:
    name: str
    root: Path
    fit: dict
    features: tuple[str, ...]


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _signed(path: Path, digest: dict) -> Path:
    if receipt.file_digest(path) != digest:
        raise ValueError(f"signed input changed: {path}")
    return path


def _model_features(path: Path) -> tuple[str, ...]:
    with path.open() as model:
        for line in model:
            if line.startswith("feature_names="):
                return tuple(line.removeprefix("feature_names=").split())
            if line.startswith("Tree="):
                break
    raise ValueError(f"missing LightGBM feature header: {path}")


def _ordered_selector(names: list[str], features: tuple[str, ...]) -> np.ndarray:
    present = set(features)
    if not features or tuple(n for n in names if n in present) != features:
        raise ValueError("the feature selector must be a nonempty ordered subset of the archive")
    return np.flatnonzero(np.isin(names, features))


def _references() -> list[Reference]:
    references = []
    for name in REFERENCE_ARMS:
        root = lab.LAB / "arms" / name
        fit = _json(root / "fit.json")
        if (fit["arm"] != name or fit.get("release") or ROUNDS not in fit["ladder"]
                or fit["lightgbm"]["version"] != lgb.__version__ or fit["lightgbm"]["device"] != "cpu"):
            raise ValueError(f"expected archived development CPU LightGBM recipe: {name}")
        first, *rest = [_model_features(root / f"fold{fold}.txt") for fold in range(lab.FOLDS)]
        if any(first != features for features in rest):
            raise ValueError(f"fold models disagree on feature order: {name}")
        references.append(Reference(name, root, fit, first))
    return references


def _training(references: list[Reference]) -> lab.Training:
    reference = references[0].fit
    arm = lab.Arm(**reference["spec"])
    if (arm.variant, arm.features, arm.learner, arm.objective, arm.folds, arm.constrain) != (
            "mk", "all", "gbdt", "lambdarank", "family", None):
        raise ValueError("expected the unmodified family-OOF e-m1 recipe")
    training = lab.training(replace(arm, rounds=ROUNDS))
    if tuple(training.names) != references[0].features:
        raise ValueError("prepared feature order differs from the released model")
    width = len(training.names)
    if width - len(references[1].features) != 28 or width - len(references[2].features) != 45:
        raise ValueError("the historical nopop and noprov masks have changed")
    for model in references:
        _ordered_selector(training.names, model.features)
    q = training.q
    folds = training.fold_q
    if not np.array_equal(q["qid"].to_numpy(), np.arange(len(q))):
        raise ValueError("archived training queries must retain dense qid order")
    families = q.with_columns(pl.Series("held_fold", folds))
    for field in ("family", "truth_key"):
        assigned = families.select(field, "held_fold").drop_nulls(field).unique()
        if assigned[field].is_duplicated().any():
            raise ValueError(f"the archive splits a held {field} across folds")
    digest = hashlib.sha256(folds.astype(np.int8).tobytes()).hexdigest()
    trained = training.trained_q
    per_pool = {pool: np.bincount(folds[trained & (q["pool"] == pool).to_numpy()], minlength=lab.FOLDS).tolist()
                for pool in arm.pools}
    prep = _json(training.src / "prep.json")
    for model in references:
        old = model.fit
        controls = {k: v for k, v in reference["spec"].items() if k not in ("features", "rounds")}
        recipe = {k: v for k, v in old["spec"].items() if k not in ("features", "rounds")}
        if (controls != recipe or old["folds_sha256"] != digest
                or old["variant_inputs"] != prep["inputs"] or old["trained_per_fold"] != per_pool
                or old["trained_queries"] != int(trained.sum()) or old["copies"] != int(training.copied_q.sum())
                or not np.isclose(old["kish_ess"], training.weight_q.sum()**2 / np.square(training.weight_q).sum(),
                                  rtol=1e-12, atol=1e-9)):
            raise ValueError(f"published fit roles or fold binding differ from {model.name}")
    return training


def _validate_candidates(candidates: pl.DataFrame, parent: pl.DataFrame, slate: pl.DataFrame) -> np.ndarray:
    if candidates["full_row"].null_count() or not candidates["full_row"].dtype.is_integer():
        raise ValueError("physical candidate ordinals must be integers")
    idx = candidates["full_row"].to_numpy().astype(np.int64)
    if (idx < 0).any() or (idx >= len(parent)).any() or len(np.unique(idx)) != len(idx):
        raise ValueError("candidate plan has repeated or invalid physical ordinals")
    expected = parent[idx].select("qid", "ik14", pl.col("mkey").cast(pl.String).alias("key"), "formula")
    got = candidates.select(IDENTITY).cast(expected.schema)
    if not got.equals(expected):
        raise ValueError("candidate plan does not address the exact archived physical drawings")
    matched = (*IDENTITY, *(name for name in ("bag_id", "rank", "ok") if name in candidates.columns))
    authority = slate.select(matched)
    if not candidates.select(matched).cast(authority.schema).sort(IDENTITY).equals(authority.sort(IDENTITY)):
        raise ValueError("candidate plan is not the signed frozen W1 K128 slate")
    return idx


def _gather(target: np.ndarray, source: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> None:
    """Fill a projected row-major matrix with one bounded gather temporary."""
    step = max(1, GATHER_TEMP_BYTES // (len(columns) * target.dtype.itemsize))
    for start in range(0, len(rows), step):
        stop = min(len(rows), start + step)
        target[start:stop] = source[np.ix_(rows[start:stop], columns)]


def _fold_dataset(
    training: lab.Training, x_train: np.ndarray, x_aug: np.ndarray, fold: int,
    names: list[str], columns: np.ndarray, params: dict,
) -> tuple[lgb.Dataset, int, int]:
    tr, ag = training.fold_rows(fold)
    atomic = training.aug_index[ag]
    qo, qa = training.qid_t[tr], training.qid_t[atomic]
    if (training.fold_q[qo] == fold).any() or (training.fold_q[qa] == fold).any():
        raise ValueError("a training sample or cleared copy occupies the held family fold")
    qids = np.concatenate([qo, qa + rank.NON_NP_QID])
    if (np.diff(qids) < 0).any():
        raise ValueError("LightGBM group ids must retain the archive's query order")
    label = np.concatenate([training.label_t[tr], training.label_t[atomic]])
    weight = np.concatenate([training.weight_orig_q[qo], training.weight_copy_q[qa]])
    raw = np.empty((len(qids), len(columns)), dtype=np.float32)
    _gather(raw[:len(tr)], x_train, tr, columns)
    _gather(raw[len(tr):], x_aug, ag, columns)
    # Construction frees the raw array from the Dataset. The booster gets only this fold's bins.
    return rank._dataset(raw, names, label, qids, weight, params), len(tr), len(ag)


def _params(training: lab.Training, threads: int) -> dict:
    return {**rank.PARAMS, "seed": 0, **training.arm.params, "num_threads": threads}


def _refit(
    training: lab.Training, matrix: dict[str, np.ndarray], rows: np.ndarray, columns: np.ndarray,
    features: tuple[str, ...], threads: int, reference_scores: np.ndarray | None,
) -> tuple[np.ndarray, list[dict]]:
    params = _params(training, 1)
    query = training.rows_full["qid"].to_numpy()[rows]
    assignments = training.fold_q[query]
    scores = np.full(len(rows), np.nan, dtype=np.float32)
    boosters, stats = [], []
    # Model creation stays serial. The native learners only run concurrently after creation.
    for fold in range(lab.FOLDS):
        started = time.perf_counter()
        dataset, original, copied = _fold_dataset(
            training, matrix["X_train"], matrix["X_aug"], fold, list(features), columns, params,
        )
        boosters.append(lgb.Booster(params=params, train_set=dataset))
        stats.append({"fold": fold, "train_rows": original, "copy_rows": copied,
                      "bin_s": time.perf_counter() - started})

    def train(fold: int) -> dict:
        booster = boosters[fold]
        started = time.perf_counter()
        for _ in range(ROUNDS):
            booster.update()
        trained = time.perf_counter()
        pick = np.flatnonzero(assignments == fold)
        x_eval = matrix["X_full"][np.ix_(rows[pick], columns)]
        scores[pick] = booster.predict(x_eval, raw_score=True, num_iteration=ROUNDS, num_threads=1)
        if reference_scores is not None:
            max_delta = float(np.abs(scores[pick].astype(np.float64) - reference_scores[pick]).max())
            if max_delta > 2e-6:
                raise ValueError(f"round-{ROUNDS} numerical parity failed in held fold {fold}: max |delta|={max_delta:g}")
        current = stats[fold] | {"held_rows": len(pick), "trees": booster.current_iteration(),
                                 "train_s": trained - started, "predict_s": time.perf_counter() - trained}
        booster.free_dataset()
        print(json.dumps(current), flush=True)
        return current

    with ThreadPoolExecutor(min(lab.FOLDS, threads)) as pool:
        results = list(pool.map(train, range(lab.FOLDS)))
    return scores, results


def _stored(reference: Reference, rows: np.ndarray, parent_size: int) -> np.ndarray:
    ladder = reference.fit["ladder"]
    tape = np.load(reference.root / "oof.npy", mmap_mode="r", allow_pickle=False)
    if tape.shape != (len(ladder), parent_size) or tape.dtype != np.float32:
        raise ValueError(f"invalid archived OOF tape: {reference.name}")
    return tape[ladder.index(ROUNDS), rows]


def run(plan: Path, arm: str, output: Path, *, parity: bool = False) -> None:
    if output.exists():
        raise FileExistsError(output)
    with usage.Scope() as scope:
        plan_digest = receipt.file_digest(plan)
        spec = _json(plan)
        features = tuple(spec["config"]["subsets"][arm])
        candidate_path = _signed(plan.with_name("candidates.parquet"), spec["inputs"]["candidates"])
        archived_slate = lab.DATA / "tmp/iso_unified_20261124/eval/w1"
        slate_receipt = archived_slate / "eval.json"
        slate_path = _signed(archived_slate / "lists_s3.parquet", _json(slate_receipt)["outputs"]["lists_s3.parquet"])
        fit_inputs = {"queries": lab.LAB / "queries.parquet", "full_rows": lab.LAB / "rows_full.parquet",
                      "train_rows": lab.LAB / "rows_train.parquet", "prep": lab.VARIANTS / "mk/prep.json"}
        input_ids = {name: file_identity(path) for name, path in fit_inputs.items()}
        references = _references()
        training = _training(references)
        columns = _ordered_selector(training.names, features)
        candidates = pl.read_parquet(candidate_path)
        if len(candidates) != K128_ROWS:
            raise ValueError(f"the complete K128 slate needs {K128_ROWS:,} rows")
        slate_fields = (*IDENTITY, *(name for name in ("bag_id", "rank", "ok") if name in candidates.columns))
        rows = _validate_candidates(candidates, training.rows_full, pl.read_parquet(slate_path, columns=slate_fields))
        archive = next((m for m in references if m.features == features), None)
        if parity and archive is None:
            raise ValueError("--parity requires a selector with an archived OOF reference")
        if "score" in candidates.columns or "fold" in candidates.columns:
            raise ValueError("candidate plan must not contain fitted scores or fold assignments")

        matrices = {name: training.src / f"{name}.npy" for name in lab.MATRICES}
        stamps = {name: file_identity(path) for name, path in matrices.items()}
        expected = spec["config"].get("matrix_identities")
        if expected is not None and stamps != expected:
            raise ValueError("prepared feature matrices differ from their planned generation")
        saved = _stored(archive, rows, len(training.rows_full)) if archive else None
        threads = grant()
        fit_stats, agreement = [], None
        if archive and not parity:
            scores = saved
        else:
            matrix = {name: lab.matrix(training.src, name) for name in lab.MATRICES}
            if not all(isinstance(x, np.memmap) and x.dtype == np.float32 for x in matrix.values()):
                raise ValueError("the sealed mk source must be three dense memory-mapped float32 arrays")
            scores, fit_stats = _refit(training, matrix, rows, columns, features, threads, saved if parity else None)
            if parity:
                delta = np.abs(scores.astype(np.float64) - saved)
                agreement = {"exact_rows": int((scores == saved).sum()), "max_abs": float(delta.max()),
                             "mean_abs": float(delta.mean())}
        if not np.isfinite(scores).all():
            raise ValueError("OOF scoring produced a missing or nonfinite physical score")
        if stamps != {name: file_identity(path) for name, path in matrices.items()}:
            raise ValueError("archived feature matrices changed during the read")
        out = candidates.with_columns(pl.Series("score", scores))
        files = {"plan": plan, "candidates": candidate_path, "slate": slate_path, "slate_receipt": slate_receipt,
                 **fit_inputs, "reference_recipes": [m.root / "fit.json" for m in references],
                 "reference_fold_models": [m.root / f"fold{f}.txt" for m in references for f in range(lab.FOLDS)],
                 "training_code": Path(lab.__file__)}
        if archive:
            files["archive_oof"] = archive.root / "oof.npy"
    config = {"arm": arm, "features": features, "rows": len(rows), "rounds": ROUNDS,
              "folds_sha256": references[0].fit["folds_sha256"], "fold_fits": fit_stats,
              "matrix_identities": stamps, "reference": archive.name if archive else None,
              "source": "archived_oof" if archive and not parity else "refit_oof",
              "parity": agreement, "threads": threads, "fit_threads_per_fold": 1,
              "params": _params(training, 1), "usage": scope.report()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        work = Path(staging) / "fit"
        work.mkdir()
        score_path = work / "scores.parquet"
        out.write_parquet(score_path)
        evidence = receipt.receipt(files, config)
        if (evidence["inputs"]["plan"] != plan_digest or evidence["inputs"]["candidates"] != spec["inputs"]["candidates"]
                or input_ids != {name: file_identity(path) for name, path in fit_inputs.items()}):
            raise ValueError("fit inputs changed before publishing the score receipt")
        evidence["outputs"] = {score_path.name: receipt.file_digest(score_path)}
        receipt.write(work / "fit.json", evidence)
        work.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    run(args.plan, args.arm, args.out, parity=args.parity)


if __name__ == "__main__":
    main()
