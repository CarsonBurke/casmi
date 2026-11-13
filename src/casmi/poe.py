"""Portable spline PoE Stage-2 inference and explicit, parity-gated export.

Serving scores complete query candidate sets as-is. The five exported folds
have a fixed arithmetic-mean score readout; only individual held-out folds
have OOF validation. No study data or truth labels are read during serving.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

FORMAT = "casmi-poe"
VERSION = 1
ARTIFACT_NAME = "poe_artifact.json"
KNOTS = 17
CLIP = 5.0
LOG_COUNTS = ["pc_n_cids", "pc_literature", "pc_patents", "pc_synonyms", "coconut_organisms", "coconut_collections",
              "lotus_organisms", "seed_organisms", "seed_literature", "n_routes", "guided_seed_literature",
              "guided_routes", "lib_n", "env_seen"]
PLAIN = ["np_likeness", "seed_np_likeness", "guided_sim"]
FLAGS = ["in_pubchem", "in_coconut", "in_lotus", "in_library", "generated", "guided",
         "in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas"]
KINDS = ["edit_kind", "guided_kind"]
DB_FLAGS = ["in_pubchem", "in_coconut", "in_lotus"]
# Evidence reads: query-relative (z, fgap, pct), missingness, gap to the best database row, and own-scale (raw, top).
SUFFIXES = ("z", "fgap", "pct", "missing", "dbgap", "raw", "top")
PPM_CLIP = 20.0


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifact_path(path: str | Path) -> Path:
    path = Path(path)
    return path / ARTIFACT_NAME if path.is_dir() or path.suffix != ".json" else path


def requirements(continuous: list[str], flags: list[str], evidence: list[str], kinds: dict) -> dict[str, str]:
    """Retained feature dependencies only; evaluator-owned columns are absent."""
    required = {"qid": "query_id", "ik14": "string"}
    for name in continuous + flags:
        if "." in name and name.rsplit(".", 1)[0] in evidence:
            raw, suffix = name.rsplit(".", 1)
            if suffix not in SUFFIXES:
                raise ValueError(f"unknown evidence transform: {name}")
            required[raw] = "numeric"
            if suffix == "fgap":
                required["formula"] = "string"
            if suffix == "dbgap":
                required.update({flag: "boolean" for flag in DB_FLAGS})
        elif name.endswith(".log") and name[:-4] in LOG_COUNTS:
            required[name[:-4]] = "numeric"
        elif name in PLAIN:
            required[name] = "numeric"
        elif name in ("ppm", "abs_ppm", "dppm", "abs_dppm"):
            required.update(mono="numeric", query_mass="numeric")
        elif name == "formula_share":
            required["formula"] = "string"
        elif name == "formula_literature.log":
            required.update(formula="string", pc_literature="numeric")
        elif name in FLAGS:
            required[name] = "boolean"
        elif "=" in name and name.split("=", 1)[0] in KINDS:
            kind, value = name.split("=", 1)
            if value not in kinds[kind]:
                raise ValueError(f"feature category absent from vocabulary: {name}")
            required[kind] = "string"
        else:
            raise ValueError(f"unknown feature: {name}")
    return required


def feature_frame(t: pl.DataFrame, continuous: list[str], flags: list[str], evidence: list[str], kinds: dict) -> pl.DataFrame:
    """Literal frozen feature arithmetic, selecting retained expressions only.

    Sample query SD; null and NaN remain distinct for the evidence missing flag.
    Unknown kind categories explicitly activate no trained one-hot column.
    """
    required = set(continuous + flags)
    expressions = {}
    db = pl.any_horizontal([pl.col(c).fill_null(False) for c in DB_FLAGS])
    for name in evidence:
        wanted = required & {f"{name}.{suffix}" for suffix in SUFFIXES}
        if not wanted:
            continue
        x = pl.col(name).cast(pl.Float64)
        sd = x.std().over(["qid"])
        z = (x - x.mean().over(["qid"])) / sd
        gap = (x - x.max().over(["qid", "formula"])) / sd
        dbgap = (x - pl.when(db).then(x).max().over(["qid"])) / sd
        values = {f"{name}.z": pl.when(z.is_finite()).then(z),
                  f"{name}.dbgap": pl.when(~db & dbgap.is_finite()).then(dbgap),
                  f"{name}.fgap": pl.when(gap.is_finite()).then(gap),
                  f"{name}.raw": pl.when(x.is_finite()).then(x),
                  f"{name}.top": pl.when((x - x.max().over(["qid"])).is_finite()).then(x - x.max().over(["qid"])),
                  f"{name}.pct": x.rank("average", descending=True).over(["qid"]) / x.count().over(["qid"]),
                  f"{name}.missing": x.is_null()}
        expressions.update({key: value for key, value in values.items() if key in wanted})
    for name in LOG_COUNTS:
        if f"{name}.log" in required:
            expressions[f"{name}.log"] = pl.col(name).cast(pl.Float64).log1p()
    for name in PLAIN:
        if name in required:
            expressions[name] = pl.col(name).cast(pl.Float64)
    if required & {"ppm", "abs_ppm", "dppm", "abs_dppm"}:
        # The trained mass columns are Float64. Normalize other accepted numeric
        # inputs before subtraction, so unsigned inputs cannot wrap around.
        mono, mass = pl.col("mono").cast(pl.Float64), pl.col("query_mass").cast(pl.Float64)
        ppm = (mono - mass) / mass * 1e6
        dppm = ppm.clip(-PPM_CLIP, PPM_CLIP)
        values = {"ppm": ppm, "abs_ppm": ppm.abs(), "dppm": dppm, "abs_dppm": dppm.abs()}
        expressions.update({name: value for name, value in values.items() if name in required})
    if "formula_share" in required:
        expressions["formula_share"] = pl.len().over(["qid", "formula"]) / pl.len().over(["qid"])
    if "formula_literature.log" in required:
        expressions["formula_literature.log"] = pl.col("pc_literature").cast(pl.Float64).log1p().sum().over(["qid", "formula"])
    for name in FLAGS:
        if name in required:
            expressions[name] = pl.col(name).fill_null(False).cast(pl.Boolean)
    for kind in KINDS:
        for value in kinds[kind]:
            name = f"{kind}={value}"
            if name in required:
                expressions[name] = (pl.col(kind) == value).fill_null(False)
    if set(expressions) != required:
        raise ValueError(f"feature recipe is incomplete: {required - set(expressions)}")
    return t.select([expressions[name].alias(name) for name in continuous + flags])


def encode_design(feats: pl.DataFrame, continuous: list[str], flags: list[str], stats: dict):
    """Match frozen Float64 normalization, Int32 knots and Float32 fractions."""
    idx = np.empty((feats.height, len(continuous)), np.int32)
    frac = np.empty((feats.height, len(continuous)), np.float32)
    for j, name in enumerate(continuous):
        mean, sd = stats[name]
        x = feats[name].cast(pl.Float64).fill_nan(None).fill_null(mean).to_numpy()
        u = (np.clip((x - mean) / sd, -CLIP, CLIP) + CLIP) / (2 * CLIP) * (KNOTS - 1)
        lo = np.minimum(np.floor(u), KNOTS - 2)
        idx[:, j] = j * KNOTS + lo.astype(np.int32)
        frac[:, j] = u - lo
    binary = feats.select(flags).to_numpy().astype(np.uint8) if flags else np.empty((feats.height, 0), np.uint8)
    return idx, frac, binary


@njit(parallel=True, cache=True)
def score_rows(theta, idx, frac, flags, rows, flag_off):
    n, F = len(rows), idx.shape[1]
    B = flags.shape[1]
    s = np.empty(n)
    for i in prange(n):
        r = rows[i]
        acc = 0.0
        for j in range(F):
            k, f = idx[r, j], frac[r, j]
            acc += theta[k] * (1.0 - f) + theta[k + 1] * f
        for b in range(B):
            if flags[r, b]:
                acc += theta[flag_off + b]
        s[i] = acc
    return s


class PoERanker:
    """A validated portable recipe; no provenance paths are opened by prediction."""

    def __init__(self, manifest: dict):
        required_fields = {"format", "version", "model_count", "aggregation", "runtime_source_sha256", "recipe",
                           "continuous", "flags", "kind_vocab", "raw_schema", "folds", "validation", "provenance"}
        if not isinstance(manifest, dict) or not required_fields <= set(manifest):
            raise ValueError("incomplete PoE artifact")
        if (manifest.get("format"), manifest.get("version"), manifest.get("model_count"), manifest.get("aggregation")) != (
                FORMAT, VERSION, 5, "arithmetic_mean_scores"):
            raise ValueError("unsupported PoE artifact format or aggregation")
        if manifest.get("runtime_source_sha256") != file_hash(Path(__file__)):
            raise ValueError("PoE artifact/runtime source mismatch")
        if manifest.get("validation", {}).get("exact_fold_scores") is not True or manifest["validation"].get("exact_oof_rr") is not True:
            raise ValueError("artifact has no exact held-out parity validation")
        recipe = manifest["recipe"]
        if recipe["knots"] != KNOTS or recipe["clip"] != CLIP or recipe["unknown_category"] != "all_zero_one_hot":
            raise ValueError("unsupported feature arithmetic")
        if recipe["normalization"] != "query_sample_sd; training_rows_population_sd; null_or_nan_training_mean; float32_fraction":
            raise ValueError("unsupported normalization/null policy")
        self.continuous, self.flags = manifest["continuous"], manifest["flags"]
        if not all(isinstance(group, list) and all(isinstance(name, str) for name in group)
                   for group in (self.continuous, self.flags)):
            raise ValueError("invalid feature order")
        names = self.continuous + self.flags
        if not names or len(set(names)) != len(names) or not all(isinstance(name, str) for name in names):
            raise ValueError("invalid or duplicate feature order")
        self.evidence, self.kinds = recipe["evidence"], manifest["kind_vocab"]
        if (not isinstance(self.evidence, list) or not all(isinstance(name, str) for name in self.evidence)
                or len(set(self.evidence)) != len(self.evidence)
                or not isinstance(self.kinds, dict) or set(self.kinds) != set(KINDS)
                or any(not isinstance(values, list) or not all(isinstance(value, str) for value in values)
                       or len(set(values)) != len(values) for values in self.kinds.values())):
            raise ValueError("invalid evidence/category vocabulary")
        for name in names:
            binary = name in FLAGS or name.endswith(".missing") or ("=" in name and name.split("=", 1)[0] in KINDS)
            if binary != (name in self.flags):
                raise ValueError("continuous/binary feature type mismatch")
        expected = requirements(self.continuous, self.flags, self.evidence, self.kinds)
        if manifest["raw_schema"] != expected:
            raise ValueError("artifact raw dependency schema differs from feature recipe")
        self.schema = expected
        if ([fold["fold"] for fold in manifest["folds"]] != list(range(5))
                or any(type(fold["fold"]) is not int for fold in manifest["folds"])):
            raise ValueError("artifact must contain ordered folds 0..4")
        self.models = []
        for fold in manifest["folds"]:
            stats = fold["stats"]
            if set(stats) != set(self.continuous):
                raise ValueError("fold statistics do not match continuous feature order")
            if any(len(value) != 2 or not np.isfinite(value).all() or value[1] <= 0 for value in stats.values()):
                raise ValueError("fold statistics must be finite with positive scales")
            theta = np.asarray(fold["theta"], dtype=np.float64)
            if theta.shape != (len(self.continuous) * KNOTS + len(self.flags),) or not np.isfinite(theta).all():
                raise ValueError("invalid fold coefficient vector")
            self.models.append((stats, theta))
        self.manifest = manifest
        self.path: Path | None = None

    @property
    def required_columns(self) -> list[str]:
        return list(self.schema)

    @property
    def recipe(self) -> dict:
        return self.manifest["recipe"]

    @classmethod
    def load(cls, path: str | Path) -> PoERanker:
        resolved = artifact_path(path).resolve()
        ranker = cls(json.loads(resolved.read_text()))
        ranker.path = resolved
        return ranker

    def validate_candidates(self, table: pl.DataFrame, *, pending_columns: Iterable[str] = ()) -> None:
        """Check inputs before expensive producers, without sorting/materializing.

        Only absent retained producer columns may be deferred. Present columns
        always obey the artifact schema; candidate keys cannot be deferred.
        """
        if isinstance(pending_columns, str):
            raise ValueError("pending columns must be a collection of column names")
        pending_names = tuple(pending_columns)
        if not all(isinstance(name, str) for name in pending_names):
            raise ValueError("pending columns must be a collection of column names")
        pending = set(pending_names)
        if pending - set(self.schema):
            raise ValueError(f"unknown pending PoE columns: {sorted(pending - set(self.schema))}")
        if pending & {"qid", "ik14"}:
            raise ValueError("PoE candidate keys cannot be deferred")
        for name, logical in self.schema.items():
            if name not in table.columns:
                if name in pending:
                    continue
                raise ValueError(f"required PoE input column missing: {name}")
            dtype = table.schema[name]
            if ((logical == "numeric" and not dtype.is_numeric() and dtype != pl.Null)
                    or (logical == "boolean" and dtype not in (pl.Boolean, pl.Null))
                    or (logical == "string" and dtype not in (pl.String, pl.Null))
                    or (logical == "query_id" and not (dtype.is_integer() or dtype == pl.String))):
                raise ValueError(f"PoE input column has incompatible dtype: {name} {dtype}")
        if table["qid"].null_count() or table["ik14"].null_count() or table.select("qid", "ik14").is_duplicated().any():
            raise ValueError("PoE candidate keys must be non-null and unique")
        if "__poe_row" in table.columns:
            raise ValueError("reserved PoE input column: __poe_row")

    def _table(self, table: pl.DataFrame) -> pl.DataFrame:
        self.validate_candidates(table)
        return table.with_row_index("__poe_row").sort("qid", "ik14")

    def score_candidates(self, table: pl.DataFrame, fold: int | None = None) -> pl.DataFrame:
        """Score complete candidate sets; `fold=k` is the held-out validation API.

        Never split one query over row batches: features depend on the complete
        query/formula candidate context. Serving uses as-is features only.
        """
        if fold is not None and (type(fold) is not int or not 0 <= fold < 5):
            raise ValueError("fold must be an integer in 0..4")
        t = self._table(table)
        feats = feature_frame(t, self.continuous, self.flags, self.evidence, self.kinds)
        rows = np.arange(t.height)
        scores = np.zeros(t.height)
        selected = range(5) if fold is None else [fold]
        for k in selected:
            stats, theta = self.models[k]
            idx, frac, flags = encode_design(feats, self.continuous, self.flags, stats)
            scores += score_rows(theta, idx, frac, flags, rows, len(self.continuous) * KNOTS)
        if fold is None:
            scores /= 5
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite PoE score")
        return t.select("__poe_row", "qid", "ik14").with_columns(pl.Series("poe_score", scores)).sort("__poe_row").drop("__poe_row")


def load_ranker(path: str | Path) -> PoERanker:
    return PoERanker.load(path)


def export_artifact(fit_dir: Path, tag: str, training_candidates: Path, query_folds: Path, out: Path) -> dict:
    """Export one externally selected recipe; only this queued path imports studies."""
    from casmi.data import curated
    from casmi.rank import as_non_np
    from casmi.studies import poe as oracle
    from casmi.studies.poe_score_replay import train_stats

    metadata = fit_dir / f"{tag}.json"
    meta = json.loads(metadata.read_text())
    if meta.get("shortlist") and Path(meta["shortlist"]).resolve() != training_candidates.resolve():
        raise ValueError("export training candidates differ from fitted recipe")
    t = pl.read_parquet(training_candidates).sort("qid", "ik14")
    evidence_extra = []
    extras = [Path(path) for path in meta.get("extra", [])]
    for path in extras:
        extra = pl.read_parquet(path)
        cols = [name for name in extra.columns if name not in ("qid", "ik14")]
        if set(cols) & set(t.columns):
            raise ValueError("extra input column collision")
        t = t.join(extra.with_columns(pl.col("qid").cast(t.schema["qid"])), on=["qid", "ik14"], how="left", validate="m:1")
        evidence_extra.extend(c for c in cols if c not in oracle.EXT_FLAGS)
    t = t.sort("qid", "ik14")
    q = pl.read_parquet(query_folds).sort("qid")
    if not {"qid", "fold", "wh"} <= set(q.columns) or not q["qid"].equals(t["qid"].unique().sort()):
        raise ValueError("export query-fold table differs from candidate population")
    canonical = (pl.read_parquet(oracle.QUERIES).with_columns(pl.col("wh").fill_null(0.))
                 .join(pl.read_parquet(oracle.FOLDS), on="qid", how="inner", validate="1:1").sort("qid"))
    q = q.with_columns(pl.col("wh").fill_null(0.))
    if not q.select("qid", "fold", "wh").equals(canonical.select("qid", "fold", "wh")):
        raise ValueError("export query IDs/folds/weights differ from original fitted protocol")
    evidence = [name for name in oracle.EVIDENCE + evidence_extra if not meta["only"] or name in meta["only"]]
    kinds = {name: sorted(t[name].drop_nulls().unique().to_list()) for name in KINDS}
    cont, flags = meta["continuous"], meta["flags"]
    dbgap = meta.get("dbgap", [])
    curated_sha256 = None
    if consumed := sorted(set(flags) & curated.COLUMNS):
        # Training flags must be the serving join, except simulated-C3 truths (absent from every database).
        served = curated.flags(t).select(consumed)
        c3_truth = t.join(canonical.select("qid", "cls"), on="qid", how="left", maintain_order="left").select(
            pl.col("is_true") & (pl.col("cls") == "C3")).to_series()
        if any(not (t[c] == (served[c] & ~c3_truth)).all() for c in consumed):
            raise ValueError("training curated flags differ from the serving membership table")
        curated_sha256 = file_hash(curated.TABLE)
    oracle_features, oracle_cleared = oracle.designs(t, evidence, dbgap, meta.get("absolute", []))
    # Class and pool come from the canonical query table, equal to `q` on qid/fold/wh (checked above).
    weights = oracle.training_weights(canonical, meta.get("train_mix", "headline"), meta.get("e180", 0.0))
    shares = oracle.cleared_shares(canonical, meta.get("clear", "all"), readout=True)
    manifest = {"format": FORMAT, "version": VERSION, "runtime_source_sha256": file_hash(Path(__file__)),
                "model_count": 5, "aggregation": "arithmetic_mean_scores", "continuous": cont, "flags": flags,
                "raw_schema": requirements(cont, flags, evidence, kinds), "kind_vocab": kinds,
                "recipe": {"evidence": evidence, "drop": meta["drop"], "only": meta["only"], "dbgap": dbgap,
                           "absolute": meta.get("absolute", []),
                           "train_mix": meta.get("train_mix", "headline"), "e180": meta.get("e180", 0.0),
                           "clear": meta.get("clear", "all"), "curated_table_sha256": curated_sha256,
                           "knots": KNOTS, "clip": CLIP, "smooth": .03, "ridge": meta["ridge"],
                           "unknown_category": "all_zero_one_hot",
                           "normalization": "query_sample_sd; training_rows_population_sd; null_or_nan_training_mean; float32_fraction",
                           "serving": "as-is arithmetic mean of five fold scores; mean is not OOF validated"},
                "folds": [], "validation": {"exact_fold_scores": True, "exact_oof_rr": True}, "provenance": {}}
    qid, truth = t["qid"].to_numpy(), t["is_true"].to_numpy()
    qids, folds = q["qid"].to_numpy(), q["fold"].to_numpy()
    theta_paths = []
    oof = np.zeros(q.height)
    for k in range(5):
        stats = train_stats(oracle_features, cont, np.isin(qid, qids[(folds != k) & (weights > 0)]))
        theta_path = fit_dir / f"{tag}_theta_0.03_f{k}.npy"
        theta_paths.append(theta_path)
        theta = np.load(theta_path)
        manifest["folds"].append({"fold": k, "stats": stats, "theta": theta.tolist()})
    ranker = PoERanker(manifest)
    for k in range(5):
        held = oracle.Lists(qid, truth, qids[folds == k])
        rows = np.isin(qid, held.qids)
        stats, theta = ranker.models[k]
        a = oracle.Design(oracle_features.filter(rows), cont, flags, stats)
        c = oracle.Design(oracle_cleared.filter(rows), cont, flags, stats)
        local_rows = np.arange(len(held.rows))
        expected = oracle.score_rows(theta, a.idx, a.frac, a.flags, local_rows, a.flag_off)
        expected_clear = expected.copy()
        expected_clear[held.true_flat] = oracle.score_rows(theta, c.idx, c.frac, c.flags, held.true_flat, c.flag_off)
        got = ranker.score_candidates(t.filter(rows), fold=k)["poe_score"].to_numpy()
        got_clear = ranker.score_candidates(as_non_np(t.filter(rows)), fold=k)["poe_score"].to_numpy()
        # Clearing changes truth rows only. Its query-relative inputs obey the original guard.
        if not np.array_equal(got, expected) or not np.array_equal(got_clear, expected_clear):
            raise ValueError(f"fold {k}: exact candidate-score parity failed")
        share = shares[np.searchsorted(qids, held.qids)]
        oof[np.searchsorted(qids, held.qids)] = ((1 - share) * oracle.expected_tie_rr(held.pad(got), held)
                                               + share * oracle.expected_tie_rr(held.pad(got_clear), held))
        print(f"export fold {k}: exact as-is and cleared score parity", flush=True)
    original_oof = fit_dir / f"{tag}_oof_0.03.npy"
    if not np.array_equal(oof, np.load(original_oof)):
        raise ValueError("export exact original OOF RR parity failed")
    sources = [Path(__file__), Path(oracle.__file__), metadata, training_candidates, query_folds, oracle.QUERIES, oracle.FOLDS,
               original_oof, *theta_paths, *extras]
    manifest["provenance"] = {"selected_tag": tag, "training_input_schema": {name: str(dtype) for name, dtype in t.schema.items()},
                              "bindings": {str(path.resolve()): file_hash(path) for path in sources},
                              "ranker_checkpoints": {str(path.resolve()): file_hash(path) for path in theta_paths},
                              "selection": "external; exporter does not select or promote a recipe"}
    manifest["validation"].update(query_count=q.height, candidate_rows=t.height, cleared_share=meta.get("clear", "all"),
                                  serving_mean_oof_validated=False)
    path = artifact_path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["export"])
    ap.add_argument("--fit-dir", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--training-candidates", type=Path, required=True)
    ap.add_argument("--query-folds", type=Path, required=True, help="complete keyed qid/fold/wh table used by the fitted recipe")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    manifest = export_artifact(args.fit_dir, args.tag, args.training_candidates, args.query_folds, args.out)
    print(json.dumps({"out": str(artifact_path(args.out)), "validation": manifest["validation"]}))


if __name__ == "__main__":
    main()
