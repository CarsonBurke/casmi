"""Pack an admitted V4 outer fold from one signed, keyed right/wrong score tape.

The input manifest binds roster, scores, v4_fold_receipt, slate_proof,
catalogue_exclusions, and each producer's issued, ancestry and scores files
with {path, sha256, bytes}. Paths are relative to the manifest. All score
and slate proof rows are strictly sorted on (qid, metric_key). The scores
carry right_<feature> and wrong_<feature> on each row. The slate proof
records the actual source ranks and generated issuance booleans. The
catalogue-exclusion table binds an explicit exclusion flag to each query
and its exact truth key. Optional membership_ranks append observed
<feature>_present channels to the log1p-transformed rank inputs.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from casmi import receipt
from casmi.cache import locked
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_admission import BASE_PRODUCERS, admit_union_fold
from casmi.specworld.union_slate import METRIC_KEY
from scripts.specworld.union_family_routes import COPY_RECEIPT_SHA256, SCAFFOLD_SHA256
from scripts.specworld.union_family_routes import FORMAT as V4_FOLD_FORMAT

INPUT_FORMAT = "casmi-union-ranker-fold-input-v1"
FORMAT = "casmi-union-ranker-fold-v2"
V4_OWNERS = 240_400
SELECTION_FORMAT = "casmi.specworld.union-v4-selection-roles.v1"
SELECTION_OWNERS = 134
SELECTION_FOLD = 4
SELECTION_SHA = "3b16a288f8700935fb45e8343400a01364c56f3c209f3d769586eebb4b687c05"
FIT_FOLDS = (0, 1, 2, 3)
TRAINING_SAMPLING = {"policy": "top32-uniform8-v1", "prefix": 32, "tail_samples": 8,
                     "tail_first_rank": 33, "tail_last_rank": 512, "max_emitted": 40}
TOP5_K128 = {"policy": "top5-exact-k128-v1", "formula_limit": 5, "cap": 128}
FORMULA_PICKER_PRODUCERS = frozenset({"formula-picker", "substructure-v7", "physics-v5"})
MATCHED_FORMULA_PRODUCERS = FORMULA_PICKER_PRODUCERS | {"forward-v4.0"}
FORMULA_FEATURES = frozenset({"formula_rank", "formula_logp"})
ROSTER_COLUMNS = ("qid", "truth_key", "group", "family", "fold")
KEY_PATTERN = r"^[A-Z]{14}$"
FILES = ("features.npy", "offsets.npy", "target.npy", "fold.npy", "has_swap.npy",
         "candidates.parquet", "queries.parquet")
FEATURE_ROLES = {
    "legacy-stage1": ("legacy_rank", "legacy_generated_rank"),
    "formula-picker": ("formula_rank", "formula_logp"),
    "substructure-v7": ("substructure_rank", "substructure_ll"),
    "c3-engines": ("c3_v5_rank", "c3_v4_rank", "c3_core_rank"),
    "writer-v5-clean": ("writer_v5_rank",),
    "e2e-v10.2": ("e2e_v10_2",),
    "physics-v5": ("physics_v5",),
    "physics-v6": ("physics_v6",),
    "forward-v4.0": ("forward_v4_0",),
    "judge-v2": ("judge_v2",),
    "absent-peaks": ("absent_peaks",),
    "legacy-stage2": ("legacy_stage2",),
    "gen-v3": ("gen_v3_rank",),
}
CATALOGUE_RANKS = frozenset({"legacy_rank", "substructure_rank"})
GENERATED_RANKS = frozenset({
    "legacy_generated_rank", "c3_v5_rank", "c3_v4_rank", "c3_core_rank", "gen_v3_rank", "writer_v5_rank",
})


@dataclass(frozen=True)
class _Proofs:
    producers: dict[str, tuple[Path, tuple[str, ...]]]
    slate: Path
    exclude: np.ndarray
    fixed_drawings: bool = False
    wrong_formula_available: np.ndarray | None = None
    training_width: int | None = None


def _read_signed(root: Path, spec: dict, bound: dict[Path, list[int]]) -> Path:
    path = check_unsealed(root / spec["path"])
    before = receipt.raw_file_identity(path)
    expected = {name: spec[name] for name in ("sha256", "bytes")}
    if (bound.setdefault(path, before) != before or receipt.file_digest(path) != expected
            or receipt.raw_file_identity(path) != before):
        raise ValueError(f"input receipt mismatch: {path}")
    return path


def _validate_v4(roster: pl.DataFrame, path: Path, bound: dict[Path, list[int]],
                 fit_folds: tuple[int, ...] = FIT_FOLDS) -> None:
    route = json.loads(path.read_text())
    if (route["format"] != V4_FOLD_FORMAT or route["counts"]["metric_keys"] != V4_OWNERS
            or route["counts"]["owners"] != V4_OWNERS or any(route["overlap"].values())
            or any(route["inherited_v4_overlap"].values())
            or route["inputs"]["copy_manifest"]["sha256"] != COPY_RECEIPT_SHA256
            or route["inputs"]["scaffolds"]["sha256"] != SCAFFOLD_SHA256):
        raise ValueError("the roster must span the signed, copy- and family-closed V4 owner population")
    paths = {
        name: _read_signed(path.parent, {"path": name, **route["outputs"][name]}, bound)
        for name in ("routes.parquet", "keys.parquet")
    }
    expected = (
        pl.read_parquet(paths["keys.parquet"], columns=["qid", METRIC_KEY, "group", "family", "fold"])
        .rename({METRIC_KEY: "truth_key"})
        .select(ROSTER_COLUMNS)
        .cast({"qid": pl.Int64, "fold": pl.Int32})
        .filter(pl.col("fold").is_in(fit_folds))
        .sort("qid")
    )
    if not roster.equals(expected):
        raise ValueError("roster qid, truth, group, family or fold differs from signed V4 owner routes")


def _validate_selection(roster: pl.DataFrame, path: Path, v4: Path, bound: dict[Path, list[int]]) -> None:
    manifest = json.loads(path.read_text())
    v4_digest = receipt.file_digest(v4)
    if (manifest["format"] != SELECTION_FORMAT or manifest["fold"] != SELECTION_FOLD
            or manifest["counts"]["owners"] != SELECTION_OWNERS
            or manifest["inputs"]["selection_manifest"]["sha256"] != SELECTION_SHA
            or any(manifest["inputs"]["family_routes"][key] != v4_digest[key] for key in ("sha256", "bytes"))):
        raise ValueError("the crossfit pack requires the signed independent plateau roster")
    source = _read_signed(path.parent, {"path": "keys.parquet", **manifest["outputs"]["keys.parquet"]}, bound)
    expected = (pl.read_parquet(source).rename({METRIC_KEY: "truth_key"}).select(ROSTER_COLUMNS)
                .cast({"qid": pl.Int64, "fold": pl.Int32}).sort("qid"))
    if len(expected) != SELECTION_OWNERS or not roster.equals(expected):
        raise ValueError("the score roster does not reproduce the plateau recipient roles")


def _feature_names(spec: dict) -> tuple[tuple[str, ...], frozenset[str], tuple[str, ...]]:
    def validate(names):
        if (not isinstance(names, list) or any(not isinstance(name, str) or
                not re.fullmatch(r"[a-z][a-z0-9_]*", name) or "sid" in name for name in names)
                or len(names) != len(set(names))):
            raise ValueError("feature names must be distinct lowercase identifiers without SID features")
        return tuple(names)

    names = validate(spec["feature_names"])
    ranks = frozenset(validate(spec.get("rank_features", [])))
    members = frozenset(validate(spec.get("membership_ranks", [])))
    derived = {f"{name}_present" for name in members}
    if (not names or not members.issubset(ranks) or not ranks.issubset(names)
            or derived.intersection(names) or set(ROSTER_COLUMNS).intersection(names)):
        raise ValueError("rank and membership transforms must reference declared, distinct evidence features")
    return names, ranks, tuple(name for name in names if name in members)


def _admit_producers(
    roster: pl.DataFrame, producers: dict, root: Path, bound: dict[Path, list[int]],
    held_fold: int | None, required: frozenset[str],
) -> np.ndarray:
    if required - producers.keys() or not producers:
        raise ValueError(f"missing union producer roles: {sorted(required - producers.keys())}")
    partners = None
    for name, producer in producers.items():
        issued = pl.read_parquet(
            _read_signed(root, producer["issued"], bound), columns=["qid", "checkpoint", "swap_qid"],
        ).cast({"qid": pl.Int64, "swap_qid": pl.Int64})
        ancestry = pl.read_parquet(
            _read_signed(root, producer["ancestry"], bound), columns=["checkpoint", "group", "family"],
        )
        admit_union_fold(roster, {name: issued}, {name: ancestry}, held_fold=held_fold,
                         selection_fold=SELECTION_FOLD if held_fold is None else None,
                         required=frozenset({name}))
        partner = issued.select("qid", "swap_qid").sort("qid")
        if partners is not None and not partners.equals(partner):
            raise ValueError(f"{name}: wrong-spectrum partners differ across producers")
        partners = partner
    return partners["swap_qid"].is_not_null().to_numpy()


def _production_proofs(
    spec: dict, roster: pl.DataFrame, root: Path, bound: dict[Path, list[int]], names: tuple[str, ...],
    ranks: frozenset[str],
) -> _Proofs:
    # Each producer binds the keyed, paired values that enter the fitter, in
    # addition to its separately checked query issuance and fit ancestry.
    producers = spec["producers"]
    if not set(producers).issubset(FEATURE_ROLES):
        raise ValueError("union pack has an unrecognized producer")
    roles = {name for source in producers for name in FEATURE_ROLES[source]}
    if set(names) != roles or ranks != {name for name in roles if name.endswith("_rank")}:
        raise ValueError("union feature schema differs from the canonical producer roles")
    producer_paths = {}
    for source, producer in producers.items():
        roles = FEATURE_ROLES[source]
        if tuple(producer.get("feature_names", ())) != roles or "scores" not in producer:
            raise ValueError(f"{source}: missing canonical signed score output")
        producer_paths[source] = _read_signed(root, producer["scores"], bound), roles
    slate = _read_signed(root, spec["slate_proof"], bound)
    exclusions = pl.read_parquet(
        _read_signed(root, spec["catalogue_exclusions"], bound),
        columns=["qid", METRIC_KEY, "exclude_catalogue"],
    ).sort("qid").cast({"qid": pl.Int64})
    if (exclusions.schema["exclude_catalogue"] != pl.Boolean or exclusions["exclude_catalogue"].null_count()
            or not exclusions.select("qid", METRIC_KEY).equals(roster.select("qid", pl.col("truth_key").alias(METRIC_KEY)))):
        raise ValueError("catalogue exclusion tape must explicitly bind every signed query and truth key")
    matched = spec.get("recipe") == "matched-formula"
    wrong_formula = None
    if matched:
        formula = _read_signed(root, producers["formula-picker"]["issued"], bound)
        coverage = pl.read_parquet(formula, columns=["qid", "swap_qid", "used_peers"]).sort("qid")
        if (not coverage["qid"].cast(pl.Int64).equals(roster["qid"])
                or not coverage.schema["used_peers"].is_integer() or coverage["used_peers"].null_count()
                or coverage.filter((pl.col("used_peers") < 0) |
                                   ((pl.col("used_peers") > 0) & pl.col("swap_qid").is_null())).height):
            raise ValueError("formula control coverage must bind usable scans to the same signed query partners")
        wrong_formula = (coverage["used_peers"] > 0).to_numpy()
    width = None
    if matched:
        width = TOP5_K128["cap"] if spec.get("candidate_law") == TOP5_K128 else TRAINING_SAMPLING["max_emitted"]
    return _Proofs(producer_paths, slate, exclusions["exclude_catalogue"].to_numpy(),
                   fixed_drawings=matched, wrong_formula_available=wrong_formula, training_width=width)


def _numeric(column: pa.Array, name: str) -> np.ndarray:
    if not (pa.types.is_floating(column.type) or pa.types.is_integer(column.type) or pa.types.is_boolean(column.type)):
        raise ValueError(f"{name}: feature must be numeric or boolean")
    return column.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)


def _score_values(values: np.ndarray, name: str, is_rank: bool) -> np.ndarray:
    if np.isinf(values).any():
        raise ValueError(f"{name}: use null or NaN for missing feature outputs")
    if is_rank:
        present = values[np.isfinite(values)]
        if ((present < 1) | (present != np.floor(present))).any():
            raise ValueError(f"{name}: ranks must be positive integers")
        values = np.log1p(values)
    if (np.abs(values) > np.finfo(np.float16).max).any():
        raise ValueError(f"{name}: feature does not fit in FP16")
    return values


def _proof_batches(path: Path, cols: list[str], count: int, batch_size: int):
    table = pq.ParquetFile(path)
    columns = ["qid", METRIC_KEY, *cols]
    if table.metadata.num_rows != count or set(columns).difference(table.schema_arrow.names):
        raise ValueError(f"producer proof does not cover the fixed candidate slate and features: {path}")
    return table.iter_batches(batch_size=batch_size, columns=columns, use_threads=False)


def _verify_rows(batch: pa.RecordBatch, qids: pa.Array, keys: pa.Array) -> None:
    if (not pc.cast(batch.column("qid"), qids.type).equals(qids)
            or not pc.cast(batch.column(METRIC_KEY), keys.type).equals(keys)):
        raise ValueError("a producer or slate proof uses different candidate keys")


def _verify_drawings(expected: pa.Array, evidence: pa.Array) -> None:
    if (not pa.types.is_integer(expected.type) or not pa.types.is_integer(evidence.type)
            or not pc.cast(expected, pa.int64()).equals(pc.cast(evidence, pa.int64()))):
        raise ValueError("a producer score uses a different physical catalogue drawing")


def pack_rows(
    roster: pl.DataFrame, scores: Path | None, stage: Path, names: tuple[str, ...],
    ranks: frozenset[str], membership: tuple[str, ...], *, batch_size: int = 65_536,
    has_swap: np.ndarray | None = None,
    proofs: _Proofs | None = None,
) -> int:
    """Write row-aligned tensors in bounded batches from a previously admitted tape."""
    if scores is None and proofs is None:
        raise ValueError("direct packing requires the signed slate and producer scores")
    catalogue = ranks.intersection(CATALOGUE_RANKS)
    generated = ranks.intersection(GENERATED_RANKS)
    proposals = catalogue | generated
    provenance = [*sorted(proposals), *(f"issued_{name}" for name in sorted(generated))]
    source = pq.ParquetFile(scores if scores is not None else proofs.slate)
    n_rows = source.metadata.num_rows
    schema = source.schema_arrow
    feature_columns = [[f"{view}_{name}" for name in names] for view in ("right", "wrong")]
    drawings = ["isomer_row"] if proofs is not None and proofs.fixed_drawings else []
    columns = ["qid", METRIC_KEY, *([*provenance, *drawings] if scores is None else
                                  [name for view in feature_columns for name in view])]
    if not n_rows or set(columns).difference(schema.names):
        raise ValueError("score or slate tape lacks the complete signed candidate columns")
    qid_type, key_type = schema.field("qid").type, schema.field(METRIC_KEY).type
    if not pa.types.is_integer(qid_type) or not (pa.types.is_string(key_type) or pa.types.is_large_string(key_type)):
        raise ValueError("score rows require integer qids and string metric keys")
    key_schema = pa.schema([("qid", pa.int64()), (METRIC_KEY, key_type)])
    features = np.lib.format.open_memmap(
        stage / "features.npy", "w+", np.float16, (n_rows, 2, len(names) + len(membership)),
    )
    member_slots = {name: len(names) + i for i, name in enumerate(membership)}
    proof_batches, slate_batches = {}, None
    if proofs is not None:
        proof_batches = {
            source: (_proof_batches(path, [f"{view}_{name}" for view in ("right", "wrong") for name in roles] + drawings,
                                    n_rows, batch_size), roles)
            for source, (path, roles) in proofs.producers.items()
        }
        if scores is not None:
            slate_batches = _proof_batches(proofs.slate, [*provenance, *drawings], n_rows, batch_size)
    query = roster["qid"].to_numpy()
    counts = np.zeros(len(query), dtype=np.int64)
    truth = pa.array(roster["truth_key"].to_list(), type=key_type)
    truth_row = np.full(len(query), -1, dtype=np.int64)
    start = 0
    previous = None
    with pq.ParquetWriter(stage / "candidates.parquet", key_schema, compression="zstd") as writer:
        for batch in source.iter_batches(batch_size=batch_size, columns=columns, use_threads=False):
            qids = pc.cast(batch.column("qid"), pa.int64())
            keys = batch.column(METRIC_KEY)
            if qids.null_count or keys.null_count or not pc.all(pc.match_substring_regex(keys, KEY_PATTERN)).as_py():
                raise ValueError("score rows require non-null qids and exact CASMI metric keys")
            qid = qids.to_numpy()
            owner = np.searchsorted(query, qid)
            if (owner >= len(query)).any() or (query[owner] != qid).any():
                raise ValueError("score qid falls outside the signed roster")
            first = int(qid[0]), keys[0].as_py()
            same_query = qid[1:] == qid[:-1]
            key_asc = pc.less(keys.slice(0, len(keys) - 1), keys.slice(1)).to_numpy(zero_copy_only=False)
            if (previous is not None and first <= previous or (qid[1:] < qid[:-1]).any()
                    or (same_query & ~key_asc).any()):
                raise ValueError("score rows must be sorted and unique by (qid, metric_key)")
            previous = int(qid[-1]), keys[-1].as_py()
            stop = start + len(batch)
            match = pc.equal(keys, pc.take(truth, owner)).to_numpy(zero_copy_only=False)
            bound = {}
            exclusion, offers = None, None
            native = None
            if proofs is not None:
                offers = batch if scores is None else next(slate_batches)
                _verify_rows(offers, qids, keys)
                if drawings:
                    drawing_ids = offers.column("isomer_row")
                    native = pc.fill_null(pc.greater_equal(drawing_ids, 0), False).to_numpy(zero_copy_only=False)
                for tape, roles in proof_batches.values():
                    producer = next(tape)
                    _verify_rows(producer, qids, keys)
                    if drawings:
                        _verify_drawings(offers.column("isomer_row"), producer.column("isomer_row"))
                    bound.update({name: producer for name in roles})
                exclusion = proofs.exclude[owner] & match
            proposed = np.zeros(len(batch), dtype=bool)
            paired = has_swap[owner] if has_swap is not None else np.zeros(len(batch), dtype=bool)
            for view, view_columns in enumerate(feature_columns):
                for feature, (name, col) in enumerate(zip(names, view_columns, strict=True)):
                    values = _numeric((bound[name] if scores is None else batch).column(col), col)
                    if (view == 0 and native is not None and name not in GENERATED_RANKS
                            and not np.isfinite(values[native]).all()):
                        raise ValueError(f"{col}: issued catalogue row is missing a required score")
                    if view == 1 and has_swap is not None:
                        observed = np.isfinite(values)
                        if observed[~paired].any():
                            raise ValueError(f"{col}: wrong-spectrum score without an admitted partner")
                        if drawings and name not in GENERATED_RANKS:
                            right = np.isfinite(features[start:stop, 0, feature])
                            if name in FORMULA_FEATURES and proofs.wrong_formula_available is not None:
                                right &= proofs.wrong_formula_available[owner]
                            if not np.array_equal(observed[paired], right[paired]):
                                raise ValueError(f"{col}: wrong-spectrum score coverage differs on the fixed paired slate")
                    if offers is not None:
                        if scores is not None and not np.array_equal(values, _numeric(bound[name].column(col), col),
                                                                    equal_nan=True):
                            raise ValueError(f"{col}: combined score differs from signed producer output")
                        if name in catalogue and np.isfinite(values[exclusion]).any():
                            raise ValueError(f"{col}: excluded metric key retains catalogue provenance")
                        if view == 0 and name in proposals:
                            source_rank = _numeric(offers.column(name), name)
                            if not np.array_equal(values, source_rank, equal_nan=True):
                                raise ValueError(f"{col}: source rank differs from signed issued slate")
                            finite = np.isfinite(source_rank)
                            if name in generated:
                                issued = offers.column(f"issued_{name}")
                                if (issued.type != pa.bool_() or issued.null_count
                                        or not np.array_equal(finite, issued.to_numpy(zero_copy_only=False))):
                                    raise ValueError(f"{col}: generated offer lacks an exact issuance witness")
                            proposed |= finite
                    values = _score_values(values, col, name in ranks)
                    features[start:stop, view, feature] = values
                    if name in member_slots:
                        features[start:stop, view, member_slots[name]] = np.isfinite(values)
            if offers is not None and not proposed.all():
                raise ValueError("a fixed-slate candidate lacks an admitted offer")
            runs = np.flatnonzero(np.r_[True, ~same_query])
            counts[owner[runs]] += np.diff(np.r_[runs, len(batch)])
            matches = np.flatnonzero(match)
            truth_row[owner[matches]] = start + matches
            writer.write_batch(pa.RecordBatch.from_arrays([qids, keys], schema=key_schema))
            start = stop
    if start != n_rows or counts.max() > np.iinfo(np.int32).max:
        raise ValueError("score tape changed or a slate exceeds the target index range")
    if proofs and proofs.training_width is not None:
        fit = roster["fold"].to_numpy() != SELECTION_FOLD
        if (counts[fit] > proofs.training_width).any():
            raise ValueError("a fit slate exceeds its registered candidate cap")
    features.flush()
    offsets = np.r_[0, np.cumsum(counts)]
    target = np.where(truth_row >= 0, truth_row - offsets[:-1], -1).astype(np.int32)
    np.save(stage / "offsets.npy", offsets, allow_pickle=False)
    np.save(stage / "target.npy", target, allow_pickle=False)
    np.save(stage / "fold.npy", roster["fold"].to_numpy(), allow_pickle=False)
    roster.write_parquet(stage / "queries.parquet")
    return n_rows


def pack(
    manifest: Path, out: Path, *,
    require_v4: bool = True, required: frozenset[str] = BASE_PRODUCERS, batch_size: int = 65_536,
) -> dict:
    """Validate signed inputs and publish a nested fold or final crossfit pack."""
    manifest, out = check_unsealed(manifest), check_unsealed(out)
    bound = {manifest: receipt.raw_file_identity(manifest)}
    spec = json.loads(manifest.read_text())
    if spec["format"] != INPUT_FORMAT or ("held_fold" not in spec):
        raise ValueError("expected a union-ranker input manifest and held_fold")
    held_fold = spec["held_fold"]
    crossfit = held_fold is None
    if not crossfit and type(held_fold) is not int:
        raise ValueError("a nested fold must be an integer")
    recipe = spec.get("recipe", "full")
    fit_folds = FIT_FOLDS
    if recipe == "formula-picker":
        if not crossfit or set(spec["producers"]) != FORMULA_PICKER_PRODUCERS:
            raise ValueError("formula-picker crossfit needs the three registered producer roles")
        required = FORMULA_PICKER_PRODUCERS
    elif recipe == "matched-formula":
        issued = set(spec["producers"])
        law = spec.get("candidate_law")
        exact = law == TOP5_K128
        required = FORMULA_PICKER_PRODUCERS if exact else MATCHED_FORMULA_PRODUCERS
        optional = set() if exact else {"writer-v5-clean"}
        if not crossfit or not required.issubset(issued) or issued - (required | optional):
            message = "three registered Top5 producers" if exact else "four registered producers and only an optional clean writer"
            raise ValueError(f"matched-formula crossfit needs the {message}")
        if (exact and "training_sampling" in spec
                or not exact and (law is not None or spec.get("training_sampling") != TRAINING_SAMPLING)):
            raise ValueError("matched-formula fitting needs the exact Top5 K128 or registered K40 sampling law")
        folds = spec.get("fit_folds")
        if (not isinstance(folds, list) or not folds or any(type(fold) is not int for fold in folds)
                or folds != sorted(set(folds)) or not set(folds).issubset(FIT_FOLDS)):
            raise ValueError("matched-formula fitting needs complete selected folds")
        fit_folds = tuple(folds)
        lineage = spec.get("fit_fold_bindings")
        if (not isinstance(lineage, dict) or set(lineage) != {str(fold) for fold in fit_folds}
                or any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                       for digest in lineage.values())):
            raise ValueError("matched-formula fit reuse needs the signed feature binding of each selected fold")
    elif recipe != "full":
        raise ValueError(f"unknown union ranker recipe: {recipe}")
    names, ranks, membership = _feature_names(spec)
    root = manifest.parent
    roster = pl.read_parquet(_read_signed(root, spec["roster"], bound), columns=ROSTER_COLUMNS)
    if (not roster.schema["qid"].is_integer() or not roster.schema["fold"].is_integer()
            or not roster["truth_key"].str.contains(KEY_PATTERN).fill_null(False).all()):
        raise ValueError("roster requires integer qids and folds, and exact truth keys")
    roster = roster.cast({"qid": pl.Int64, "fold": pl.Int32}).sort("qid")
    proofs = None
    selection_binding = None
    if require_v4:
        path = _read_signed(root, spec["v4_fold_receipt"], bound)
        if crossfit:
            selection = _read_signed(root, spec["selection_receipt"], bound)
            _validate_selection(roster.filter(pl.col("fold") == SELECTION_FOLD), selection, path, bound)
            _validate_v4(roster.filter(pl.col("fold") != SELECTION_FOLD), path, bound, fit_folds)
            if recipe == "matched-formula":
                plateau = _read_signed(root, spec["plateau_shard"], bound)
                source = json.loads(plateau.read_text())
                if source.get("checkpoint_scope") != "stock_plateau" or source.get("fold") != SELECTION_FOLD:
                    raise ValueError("matched-formula fit needs exact stock scores on the independent plateau roster")
                if exact and source.get("candidate_law") != TOP5_K128:
                    raise ValueError("exact Top5 fit needs the matching Top5 K128 plateau slate")
                selection_binding = {"roles": receipt.file_digest(selection), "features": receipt.file_digest(plateau)}
        else:
            _validate_v4(roster, path, bound)
        proofs = _production_proofs(spec, roster, root, bound, names, ranks)
    has_swap = _admit_producers(roster, spec["producers"], root, bound, held_fold, required)
    scores = _read_signed(root, spec["scores"], bound) if "scores" in spec else None

    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.parent / f".{out.name}.lock"):
        if out.exists():
            raise FileExistsError(out)
        with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
            stage = Path(scratch) / "fold"
            stage.mkdir()
            n_rows = pack_rows(roster, scores, stage, names, ranks, membership, batch_size=batch_size,
                               has_swap=has_swap, proofs=proofs)
            np.save(stage / "has_swap.npy", has_swap, allow_pickle=False)
            report = {
                "format": FORMAT, "held_fold": held_fold, "count_queries": roster.height,
                "recipe": recipe,
                "count_candidates": n_rows, "feature_names": [*names, *(f"{name}_present" for name in membership)],
                "raw_features": list(names), "rank_features": sorted(ranks), "membership_ranks": list(membership),
                "input_manifest": receipt.file_digest(manifest),
                "files": {name: receipt.file_digest(stage / name) for name in FILES},
            }
            if crossfit:
                report["selection_fold"] = SELECTION_FOLD
            if recipe == "matched-formula":
                report["fit_folds"] = list(fit_folds)
                report["fit_fold_bindings"] = lineage
                report["selection_binding"] = selection_binding
                if exact:
                    report["candidate_law"] = TOP5_K128
            if any(receipt.raw_file_identity(path) != identity for path, identity in bound.items()):
                raise ValueError("a signed input changed during packing")
            receipt.write(stage / "manifest.json", report)
            stage.rename(out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = pack(args.manifest, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
