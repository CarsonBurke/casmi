"""Rescore fixed issued Top3 formula lanes with signed foreign peaks."""

from __future__ import annotations

import argparse
import hashlib
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numba
import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.compile_cache import grant
from casmi.generate.formula_score import ion_channels
from casmi.specworld.data import check_unsealed
from scripts.editsearch import c3_formula_predict
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_feedback_verify import snapshot
from scripts.editsearch.c3_formula_diagnose import _physical_scans
from scripts.editsearch.c3_formula_fit_features import FORMAT as FEATURE_FORMAT
from scripts.editsearch.c3_formula_fit_features import PPM, _batch, _vector_formula
from scripts.editsearch.c3_formula_fit_read import FIT_FORMAT, _score
from scripts.editsearch.c3_formula_predict import CHUNK, PAIR_SCHEMA
from scripts.specworld.formula_picker_fit import DOSE_FORMAT
from scripts.specworld.nominate_union_v7_fold import FORMULA_LIMIT, FORMULA_LIMITS
from scripts.specworld.union_spectrum_views import open_v4_slots

FORMAT = "casmi-union-formula-picker-wrong-v1"
KEY = ("qid", "formula")
RANK_FIELDS = ("rank", "score", "posterior")
LANES = {
    "qid": pl.Int64, "formula": pl.String, "right_rank": pl.UInt32, "right_posterior": pl.Float64,
    "wrong_rank": pl.UInt32, "wrong_posterior": pl.Float64,
}


def foreign_pairs(slots: pl.DataFrame, scans: pl.DataFrame, metadata: Path) -> pl.DataFrame:
    """Attach raw donor m/z to eligible recipient scan slots."""
    paired = (
        slots.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("condition_scan").cast(pl.Int64).alias("spectrum_row"),
            pl.col("peak_scan").cast(pl.Int64).alias("foreign_row"),
        ).join(scans.select("qid", "spectrum_row"), on=["qid", "spectrum_row"], how="semi")
    )
    donors = paired.select("foreign_row").unique()
    masses = (
        pl.scan_parquet(metadata).with_row_index("foreign_row")
        .select(pl.col("foreign_row").cast(pl.Int64), pl.col("precursor_mz").alias("foreign_precursor"))
        .join(donors.lazy(), on="foreign_row", how="semi").collect()
    )
    if len(masses) != len(donors):
        raise ValueError("foreign scan ordinals do not resolve in the signed raw store")
    return (
        paired.join(masses, on="foreign_row", validate="m:1")
        .filter(pl.col("foreign_precursor").is_finite() & (pl.col("foreign_precursor") > 0))
        .sort("qid", "spectrum_row")
    )


def _verify_right(archived: pl.DataFrame, scored: pl.DataFrame, prefix: int) -> None:
    right = scored.filter(pl.col("rank") <= prefix).select(*KEY, *RANK_FIELDS).sort("qid", "rank")
    if (not right.select(*KEY, "rank").equals(archived.select(*KEY, "rank"))
            or not np.allclose(
                right.select("score", "posterior").to_numpy(),
                archived.select("score", "posterior").to_numpy(),
                rtol=1e-12, atol=1e-12,
            )):
        raise ValueError("the frozen right formula scores, ranks or full-menu probabilities changed")


def _ordered(block: pl.DataFrame, model, columns, temperature, workers, view: str) -> pl.DataFrame:
    return _score(block.sort("pool", "qid", "abs_ppm", "formula"), model, view, columns, temperature, workers)


def score_views(frames, archived, model, columns, temperature, workers, prefix, *, formula_limit=FORMULA_LIMIT):
    """Score both full menus, then project onto the exact right-issued lanes."""
    right = frames["right"]
    _verify_right(archived, _ordered(right, model, columns, temperature, workers, "right"), prefix)
    order = archived.filter(pl.col("rank") <= formula_limit).select(
        *KEY, right_rank="rank", right_posterior="posterior",
    )
    perm = frames.get("perm")
    if perm is None:
        return order.with_columns(pl.lit(None, dtype).alias(name) for name, dtype in LANES.items()
                                  if name.startswith("wrong_"))

    menu = right.select(*KEY).join(perm.select("qid").unique(), on="qid", how="semi")
    if len(menu) != len(perm) or menu.join(perm.select(*KEY), on=KEY, how="anti").height:
        raise ValueError("the wrong arm changed the candidate formula menu")
    wrong = _ordered(perm, model, columns, temperature, workers, "wrong")
    return order.join(
        wrong.select(*KEY, wrong_rank="rank", wrong_posterior="posterior"),
        on=KEY, how="left", validate="1:1", maintain_order="left",
    )


def _bound(path: Path, proof: dict) -> Path:
    return require_digest(check_unsealed(path), proof)


def open_owner_shard(path: Path, binding: dict, coverage: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Resolve the native Forward request and keep its exact contiguous owner slice."""
    path = check_unsealed(path)
    request_file = path.with_name("forward-v4.0.json")
    manifest_file = path.with_name("manifest.json")
    if not manifest_file.is_file():
        manifest_file = path.parent.parent / "manifest.json"
    manifest_file = check_unsealed(manifest_file)
    manifest = read_json(manifest_file)
    if (manifest["format"] != "casmi-union-native-prefix-v1" or manifest["spectra"] != binding
            or manifest["fold"] != binding["fold"]):
        raise ValueError("native owner shard does not bind the same fold and physical view")
    request_name = str(request_file.relative_to(manifest_file.parent))
    matches = [
        (part["owners"], part["requests"]["forward-v4.0"])
        for part in manifest.get("parts", ()) if part["requests"]["forward-v4.0"]["path"] == request_name
    ]
    if "parts" not in manifest and request_file.parent == manifest_file.parent:
        matches = [(manifest["owners"], manifest["requests"]["forward-v4.0"])]
    if len(matches) != 1:
        raise ValueError("owner shard has no unique request in the native manifest")
    n_owners, reference = matches[0]
    request_digest = {key: reference[key] for key in ("bytes", "sha256")}
    request = read_json(_bound(request_file, request_digest))
    source = request["query_owners"]
    if (request["format"] != "casmi-union-native-paired-request-v1" or request["producer"] != "forward-v4.0"
            or request["fold"] != binding["fold"] or check_unsealed(Path(source["path"])) != path):
        raise ValueError("native Forward request does not point to this owner shard")
    owner_digest = {key: source[key] for key in ("bytes", "sha256")}
    owners = pl.read_parquet(_bound(path, owner_digest), columns=["qid"])
    if (not owners.height or owners.height != n_owners or not owners.schema["qid"].is_integer()
            or owners["qid"].null_count()):
        raise ValueError("native owner shard needs its complete ordered qid list")
    owners = owners.cast({"qid": coverage.schema["qid"]})
    first = int(np.searchsorted(coverage["qid"].to_numpy(), owners["qid"][0]))
    selected = coverage.slice(first, len(owners))
    if not selected.select("qid").equals(owners):
        raise ValueError("native owner shard is not a contiguous slice of the signed fold")
    proof = {"path": str(path), **owner_digest, "forward_request": request_digest,
             "native_manifest": receipt.file_digest(manifest_file), "start": first, "stop": first + len(owners)}
    return selected, proof


def run(
    recipients: Path,
    roles: Path,
    prediction: Path,
    teacher: Path,
    features: Path,
    index: Path,
    fold: int,
    out: Path,
    *,
    profile_owners: int | None = None,
    owner_shard: Path | None = None,
    formula_limit: int = FORMULA_LIMIT,
) -> dict:
    if fold not in range(4) or (profile_owners is not None and profile_owners < 1):
        raise ValueError("expected a V4 fit fold (0–3) and a positive optional profile size")
    if profile_owners is not None and owner_shard is not None:
        raise ValueError("choose either a signed owner shard or a spread profile size")
    if formula_limit not in FORMULA_LIMITS:
        raise ValueError("wrong formula replay requires a Top3 or Top5 right prefix")
    recipients, roles, prediction, teacher, features, index, out = map(
        check_unsealed, (recipients, roles, prediction, teacher, features, index, out),
    )
    if out.exists():
        raise FileExistsError(out)
    workers = min(grant(), numba.config.NUMBA_NUM_THREADS, 4)
    numba.set_num_threads(workers)
    with usage.Scope() as scope:
        slots, binding = open_v4_slots(recipients, roles, fold)
        raw = check_unsealed(Path(binding["raw"]))
        before = snapshot(raw)
        for name in ("meta.parquet", "peak_off.npy", "mz.npy", "intensity.npy"):
            check_unsealed(raw / name)
        prediction_file = check_unsealed(prediction / "prediction.json")
        predicted = read_json(prediction_file)
        config, inputs = predicted["config"], predicted["inputs"]
        prefix = config.get("prefix", 0)
        if (config["format"] != c3_formula_predict.FORMAT or prefix < formula_limit or config["ppm"] != PPM
                or inputs["query_roster"] != binding["queries"]
                or config["physical"] != binding["physical"] or before != binding["physical"]):
            raise ValueError("right formula prediction differs from the exact signed first physical view")
        _bound(Path(c3_formula_predict.__file__), inputs["code"])
        fit = read_json(_bound(teacher / "manifest.json", inputs["fit"]))
        spec = fit["config"]
        if (spec["format"] != FIT_FORMAT or spec["recipe"] != DOSE_FORMAT or spec["held_fold"] != fold
                or spec["initializer"] is not None
                or fit["inputs"]["family_routes"] != receipt.file_digest(roles / "manifest.json")):
            raise ValueError("right formula prediction needs its signed fold-complement teacher")
        feature_file = _bound(features / "manifest.json", inputs["features"])
        tape = read_json(feature_file)
        if (tape["config"]["format"] != FEATURE_FORMAT or tape["config"]["ppm"] != PPM
                or fit["inputs"]["features"] != inputs["features"]):
            raise ValueError("formula feature and coefficient receipts disagree")
        winner = spec["winner"]
        model_name = f"{winner}.txt"
        if fit["outputs"][model_name] != inputs["coef"]:
            raise ValueError("formula coefficient receipts disagree")
        model_path = _bound(teacher / model_name, inputs["coef"])
        cfg = spec["fit"][winner]
        columns, temperature = tuple(cfg["columns"]), float(cfg["temperature"])
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("invalid fitted formula temperature")
        native = {}
        for name, file in (("index", "meta.json"), ("mass", "group_mass.npy"), ("formula", "group_formula.npy")):
            role = f"native_{name}"
            if tape["inputs"][role] != inputs[role]:
                raise ValueError("right formula prediction used a different native menu index")
            native[name] = _bound(index / file, inputs[role])
        mass, formula = (np.load(native[name], mmap_mode="r", allow_pickle=False) for name in ("mass", "formula"))
        names = lru_cache(32768)(lambda i: _vector_formula(formula[i]))
        model = lgb.Booster(model_file=str(model_path))

        query_file = _bound(recipients / f"fold{fold}.parquet", binding["queries"])
        queries = (
            pl.read_parquet(query_file, columns=["qid", "spectra"])
            .cast({"qid": pl.Int64, "spectra": pl.List(pl.Int64)}).sort("qid")
        )
        measured = pl.read_parquet(_bound(prediction / "queries.parquet", predicted["outputs"]["queries.parquet"]))
        if not measured["qid"].equals(queries["qid"]) or len(queries) != config["queries"]:
            raise ValueError("right formula predictions changed the signed recipient denominator")
        archived = (
            pl.read_parquet(_bound(prediction / "ranks.parquet", predicted["outputs"]["ranks.parquet"]),
                            columns=[*KEY, *RANK_FIELDS]).sort("qid", "rank")
        )
        if len(archived) != config["rows"] or archived.select(KEY).is_duplicated().any():
            raise ValueError("right formula predictions do not contain distinct frozen lanes")
        coverage = queries.select("qid").join(
            slots.group_by("qid").agg(pl.col("swap_qid").first(), signed_scans=pl.len()),
            on="qid", how="left", validate="1:1", maintain_order="left",
        ).with_columns(pl.col("signed_scans").fill_null(0))
        owner_proof = None
        if owner_shard is not None:
            coverage, owner_proof = open_owner_shard(owner_shard, binding, coverage)
        elif profile_owners is not None:
            profile = coverage.filter(pl.col("swap_qid").is_not_null()).join(
                archived.select("qid").unique(), on="qid", how="semi", maintain_order="left",
            )
            take = np.linspace(0, len(profile) - 1, min(profile_owners, len(profile)), dtype=np.int64)
            coverage = profile[take]
        if owner_shard is not None or profile_owners is not None:
            archived = archived.join(coverage.select("qid"), on="qid", how="semi", maintain_order="left")
        count = archived.filter(pl.col("rank") <= formula_limit).group_by("qid").len(name="issued_formulas")
        coverage = coverage.join(count, on="qid", how="left", validate="1:1", maintain_order="left").with_columns(
            pl.col("issued_formulas").fill_null(0),
        )
        selected = coverage.filter(pl.col("swap_qid").is_not_null() & (pl.col("issued_formulas") > 0)).select("qid")
        q = (queries.join(selected, on="qid", how="semi", maintain_order="left")
             .join(measured, on="qid", validate="1:1", maintain_order="left")
             .with_columns(pool=pl.lit("query")))
        qc = _physical_scans(q, raw / "meta.parquet").filter(scan_status="usable")
        ions = [ion for ion in qc["adduct"].unique() if ion_channels(ion)]
        scans = (qc.filter(pl.col("adduct").is_in(ions))
                 .with_columns(pool=pl.lit("query"), lib=pl.lit(None, pl.String))
                 .sort("qid", "adduct", "spectrum_row"))
        pairs = foreign_pairs(slots, scans, raw / "meta.parquet")
        parity = archived.join(selected, on="qid", how="semi", maintain_order="left")
        indexed = [(table, table["qid"].to_numpy()) for table in (scans, pairs, parity)]
        compared, matched = [], []
        digest = hashlib.sha256()
        combos = 0
        for part in q.iter_slices(CHUNK):
            bounds = np.array([part["qid"][0], part["qid"][-1] + 1])
            local = []
            for table, ids in indexed:
                lo, hi = np.searchsorted(ids, bounds)
                local.append(table.slice(int(lo), int(hi - lo)))
            scan_rows, peer_rows, right_rows = local
            if peer_rows.is_empty():
                continue
            frames, count, peaks, work = _batch(
                part, scan_rows, peer_rows.select(*PAIR_SCHEMA), raw, mass, formula, names, workers,
            )
            if "right" not in frames:
                raise ValueError("the native full menu omitted a recipient with a right-issued formula")
            compared.append(score_views(frames, right_rows, model, columns, temperature, workers, prefix,
                                        formula_limit=formula_limit))
            matched.append(count.select("qid", pl.col("matched").cast(pl.UInt32).alias("used_peers")))
            digest.update(peaks.encode())
            combos += work
        scores = pl.concat(compared) if compared else pl.DataFrame(schema=LANES)
        used = pl.concat(matched) if matched else pl.DataFrame(schema={"qid": pl.Int64, "used_peers": pl.UInt32})
        coverage = (coverage.join(
            pairs.group_by("qid").len(name="usable_precursor_pairs"), on="qid", how="left", validate="1:1",
        ).join(used, on="qid", how="left", validate="1:1")
            .with_columns(pl.col("usable_precursor_pairs", "used_peers").fill_null(0)).sort("qid"))
        lanes = archived.filter(pl.col("rank") <= formula_limit).select(
            *KEY, right_rank="rank", right_posterior="posterior",
        ).join(scores.select(*KEY, "wrong_rank", "wrong_posterior"), on=KEY, how="left", validate="1:1",
               maintain_order="left")
        if lanes.join(coverage.select("qid", "used_peers"), on="qid", validate="m:1").filter(
            pl.col("wrong_rank").is_not_null() != (pl.col("used_peers") > 0),
        ).height:
            raise ValueError("wrong formula output and usable physical slots differ")
        if before != snapshot(raw):
            raise ValueError("signed raw acquisitions changed during wrong-spectrum inference")

    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        paths = {"ranks.parquet": lanes, "queries.parquet": coverage}
        for filename, table in paths.items():
            table.write_parquet(dest / filename)
        report = {
            "format": FORMAT, "fold": fold, "profile_owners": profile_owners, "owner_shard": owner_proof,
            "formula_limit": formula_limit,
            "right_prediction": receipt.file_digest(prediction_file), "physical": binding,
            "inputs": inputs, "peaks": digest.hexdigest(), "heavy_partitions": combos, "workers": workers,
            "counts": {
                "queries": len(coverage), "signed_pairs": coverage["swap_qid"].is_not_null().sum(),
                "used_pairs": (coverage["used_peers"] > 0).sum(),
                "used_scans": coverage["used_peers"].sum(), "right_parity_queries": scores["qid"].n_unique(),
                "issued_lanes": len(lanes), "wrong_scored_lanes": lanes["wrong_rank"].is_not_null().sum(),
            },
            "scope": scope.report(),
            "code": receipt.file_digest(Path(__file__)),
            "semantics": (
                f"fixed recipient native 20 ppm menu; right-issued Top{formula_limit}; both paired peak sets clipped at "
                "the lower raw precursor; recipient adduct and residuals; full-menu wrong ranks and probabilities"
            ),
            "outputs": {file: receipt.file_digest(dest / file) for file in paths},
        }
        receipt.write(dest / "prediction.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("recipients", "roles", "prediction", "teacher", "features", "index", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--formula-limit", type=int, choices=FORMULA_LIMITS, default=FORMULA_LIMIT)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--profile-owners", type=int)
    subset.add_argument("--owner-shard", type=Path)
    report = run(**vars(parser.parse_args()))
    print(report["counts"], flush=True)


if __name__ == "__main__":
    main()
