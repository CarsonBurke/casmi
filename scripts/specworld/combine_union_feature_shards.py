"""Combine complete signed feature folds and one independent plateau for ranker packing.

The input plan binds catalogue_roles, v4_fold_receipt, selection_receipt,
training_shards, plateau_shard and each producer's explicit ancestry with
{path, sha256, bytes} references. Paths are relative to the plan directory.
fit_folds declares the complete V4 folds included in training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.cache import locked
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_admission import admit_union_fold
from casmi.specworld.union_slate import METRIC_KEY
from scripts.specworld import pack_union_ranker as packer

PLAN_FORMAT = "casmi-union-feature-combine-plan-v1"
SHARD_FORMAT = "casmi-specworld-union-native-feature-shard-v1"
CATALOGUE_FORMAT = "casmi.specworld.union-catalogue-roles.v1"
TRAINING_SAMPLING = packer.TRAINING_SAMPLING
TOP5_PRODUCERS = ("formula-picker", "substructure-v7", "physics-v5")
PRODUCERS = (*TOP5_PRODUCERS, "forward-v4.0")
FEATURES = tuple(column for name in PRODUCERS for column in packer.FEATURE_ROLES[name])
RANKS = tuple(name for name in FEATURES if name.endswith("_rank"))
KEY = ("qid", METRIC_KEY)
DRAWING = (*KEY, "isomer_row")
ISSUED = ("qid", "checkpoint", "swap_qid")
BATCH = 32_768
IDENTITY_SCHEMA = pa.schema([("qid", pa.int64()), (METRIC_KEY, pa.string()), ("isomer_row", pa.int64())])
SCHEMAS = {
    "slate": IDENTITY_SCHEMA.append(pa.field("substructure_rank", pa.int64())),
    **{
        name: pa.schema([
            *IDENTITY_SCHEMA,
            *((f"{view}_{feature}", pa.int64() if feature in RANKS else pa.float64())
              for view in ("right", "wrong") for feature in packer.FEATURE_ROLES[name]),
        ])
        for name in PRODUCERS
    },
}


@dataclass(frozen=True)
class Shard:
    fold: int
    part: int
    rows: int
    files: dict[str, Path]
    manifest: Path


def _output(path: Path, manifest: dict, name: str, bound: dict) -> Path:
    return packer._read_signed(path.parent, {"path": name, **manifest["outputs"][name]}, bound)


def _read_shard(path: Path, bound: dict, fit_folds: tuple[int, ...], *, plateau: bool,
                producers: tuple[str, ...] = PRODUCERS, exact: bool = False) -> Shard:
    manifest = json.loads(path.read_text())
    fold, part, rows = (manifest[name] for name in ("fold", "part", "rows"))
    if (manifest["format"] != SHARD_FORMAT or type(part) is not int or part < 0
            or type(rows) is not int or rows < 0 or type(fold) is not int):
        raise ValueError("invalid assembled union feature shard")
    if plateau:
        if fold != packer.SELECTION_FOLD or manifest.get("checkpoint_scope") != "stock_plateau":
            raise ValueError("plateau feature shard must have independent stock scope")
    elif fold not in fit_folds or "checkpoint_scope" in manifest:
        raise ValueError("training shard is outside the signed V4 fit folds")
    if exact:
        if (manifest.get("candidate_law") != packer.TOP5_K128 or manifest.get("cap") != packer.TOP5_K128["cap"]
                or "training_sampling" in manifest):
            raise ValueError("feature shard does not use the signed exact Top5 K128 law")
    elif "candidate_law" in manifest or not plateau and manifest.get("training_sampling") != TRAINING_SAMPLING:
        raise ValueError("feature shard does not use the registered K40 sampling law")
    files = {name: _output(path, manifest, f"{name}.parquet", bound)
             for name in ("slate", *producers, *(f"{producer}-issued" for producer in producers))}
    return Shard(fold, part, rows, files, path)


def _issuance(
    shards: list[Shard], roster: pl.DataFrame, ancestry: dict[str, Path], stage: Path,
    producers: tuple[str, ...] = PRODUCERS,
) -> list[np.ndarray]:
    """Prove each shard covers its contiguous fold part and bind its producer routes."""
    fold_qids = {
        int(fold[0]): table["qid"].to_numpy() for fold, table in roster.group_by("fold", maintain_order=True)
    }
    first_owners = []
    first_partners = []
    for producer in producers:
        is_formula = producer == "formula-picker"
        columns = (*ISSUED, "used_peers") if is_formula else ISSUED
        offset = dict.fromkeys(fold_qids, 0)
        pieces = []
        for i, shard in enumerate(shards):
            served = pl.read_parquet(shard.files[f"{producer}-issued"], columns=columns)
            if (not served.schema["qid"].is_integer()
                    or not (served.schema["swap_qid"].is_integer() or served.schema["swap_qid"] == pl.Null)):
                raise ValueError(f"{producer}: issued identities must be integer scan owners")
            served = served.cast({"qid": pl.Int64, "swap_qid": pl.Int64})
            start = offset[shard.fold]
            stop = start + len(served)
            expected = fold_qids[shard.fold][start:stop]
            if not len(served) or not np.array_equal(expected, served["qid"].to_numpy()):
                raise ValueError(f"{producer}: incomplete or reordered signed fold {shard.fold} shard {shard.part}")
            offset[shard.fold] = stop
            swap = served["swap_qid"]
            if (shard.fold == packer.SELECTION_FOLD and swap.is_not_null().any()
                    or is_formula and (not served.schema["used_peers"].is_integer()
                                       or served["used_peers"].null_count()
                                       or served.filter((pl.col("used_peers") < 0)
                                                        | ((pl.col("used_peers") > 0) & pl.col("swap_qid").is_null())).height)):
                raise ValueError(f"{producer}: feature shard has invalid null-spectrum coverage")
            if is_formula:
                first_owners.append(expected)
                first_partners.append(swap)
            elif not first_partners[i].equals(swap):
                raise ValueError(f"{producer}: wrong-spectrum partners differ across score tapes")
            pieces.append(served)
        if any(stop != len(fold_qids[fold]) for fold, stop in offset.items()):
            raise ValueError(f"{producer}: feature shards do not cover the complete selected folds and plateau")
        issued = pl.concat(pieces).sort("qid")
        fit = pl.read_parquet(ancestry[producer], columns=["checkpoint", "group", "family"])
        admit_union_fold(roster, {producer: issued}, {producer: fit}, held_fold=None,
                         selection_fold=packer.SELECTION_FOLD, required=frozenset({producer}))
        issued.write_parquet(stage / f"{producer}-issued.parquet")
    return first_owners


def _check_sorted(batch: pa.RecordBatch, previous: tuple[int, str] | None, owners: np.ndarray):
    qids, keys, drawings = (batch.column(name) for name in DRAWING)
    q = qids.to_numpy(zero_copy_only=False)
    positions = np.searchsorted(owners, q)
    if (qids.null_count or keys.null_count or drawings.null_count or (positions >= len(owners)).any()
            or not np.array_equal(owners[positions], q) or pc.min(drawings).as_py() < 0
            or not pc.all(pc.match_substring_regex(keys, packer.KEY_PATTERN)).as_py()):
        raise ValueError("candidate rows fall outside their signed owners or exact drawing keys")
    start = int(q[0]), keys[0].as_py()
    same_query = q[1:] == q[:-1]
    key_increases = pc.less(keys.slice(0, len(keys) - 1), keys.slice(1)).to_numpy(zero_copy_only=False)
    if ((previous is not None and start <= previous) or (q[1:] < q[:-1]).any()
            or (same_query & ~key_increases).any()):
        raise ValueError("candidate shard rows are not strictly ordered by qid and metric key")
    return int(q[-1]), keys[-1].as_py()


def _fold_batches(parts: list[tuple[Shard, np.ndarray]], batch_size: int,
                  producers: tuple[str, ...] = PRODUCERS) -> Iterator[pa.RecordBatch]:
    schemas = {name: SCHEMAS[name] for name in ("slate", *producers)}
    merge_schema = pa.schema([
        *schemas["slate"], *(field for name in producers for field in list(schemas[name])[len(DRAWING):]),
    ])
    previous = None
    for shard, owners in parts:
        with ExitStack() as stack:
            files = {name: stack.enter_context(pq.ParquetFile(shard.files[name])) for name in schemas}
            if any(file.metadata.num_rows != shard.rows for file in files.values()):
                raise ValueError("assembled shard has inconsistent candidate row denominators")
            iterators = [
                files[name].iter_batches(batch_size=batch_size, columns=schema.names, use_threads=False)
                for name, schema in schemas.items()
            ]
            for blocks in zip(*iterators, strict=True):
                slate, *evidence = (
                    block.cast(schema) for block, schema in zip(blocks, schemas.values(), strict=True)
                )
                if not len(slate):
                    continue
                previous = _check_sorted(slate, previous, owners)
                for block in evidence:
                    if any(not slate.column(key).equals(block.column(key)) for key in DRAWING):
                        raise ValueError("a feature tape changed a fixed candidate key or physical drawing")
                substructure = evidence[producers.index("substructure-v7")]
                if not slate.column("substructure_rank").equals(substructure.column("right_substructure_rank")):
                    raise ValueError("slate changed the substructure provenance rank")
                column_arrays = [*slate.columns, *(x for b in evidence for x in b.columns[len(DRAWING):])]
                yield pa.RecordBatch.from_arrays(column_arrays, schema=merge_schema)


def _merge(
    shards: list[Shard], owners: list[np.ndarray], stage: Path, batch_size: int,
    producers: tuple[str, ...] = PRODUCERS,
) -> int:
    """Merge the disjoint, monotone fold streams using at most one block per fold."""
    folds = {}
    for shard, part_owners in zip(shards, owners, strict=True):
        folds.setdefault(shard.fold, []).append((shard, part_owners))
    n_rows = 0
    with ExitStack() as stack:
        streams = {
            fold: stack.enter_context(closing(_fold_batches(parts, batch_size, producers)))
            for fold, parts in folds.items()
        }
        active = {fold: batch for fold, stream in streams.items() if (batch := next(stream, None)) is not None}
        writers = {
            name: stack.enter_context(pq.ParquetWriter(stage / f"{name}.parquet", SCHEMAS[name], compression="zstd"))
            for name in ("slate", *producers)
        }
        while active:
            cutoff = min(batch.column("qid")[-1].as_py() for batch in active.values())
            selected = []
            for fold, batch in list(active.items()):
                stop = int(np.searchsorted(batch.column("qid").to_numpy(), cutoff, side="right"))
                if stop:
                    selected.append(batch.slice(0, stop))
                    tail = batch.slice(stop) if stop < len(batch) else next(streams[fold], None)
                    if tail is None:
                        del active[fold]
                    else:
                        active[fold] = tail
            table = pa.Table.from_batches(selected)
            if len(selected) > 1:
                table = table.sort_by([(name, "ascending") for name in KEY])
            for name, writer in writers.items():
                writer.write_table(table.select(SCHEMAS[name].names))
            n_rows += len(table)
    if n_rows == 0 or n_rows != sum(shard.rows for shard in shards):
        raise ValueError("merged candidate count differs from the signed shards")
    return n_rows


def _reference(path: Path, *, relative: str | None = None) -> dict:
    return {"path": relative or str(path), **receipt.file_digest(path)}


def _fold_bindings(shards: list[Shard], fit_folds: tuple[int, ...]) -> dict[str, str]:
    manifests = {fold: [] for fold in fit_folds}
    for shard in shards:
        if shard.fold in manifests:
            manifests[shard.fold].append(receipt.file_digest(shard.manifest))
    return {
        str(fold): hashlib.sha256(json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        for fold, digests in manifests.items()
    }


def combine(plan: Path, out: Path, *, batch_size: int = BATCH) -> dict:
    plan, out = map(check_unsealed, (plan, out))
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    bound = {plan: receipt.raw_file_identity(plan)}
    spec = json.loads(plan.read_text())
    fit_folds = tuple(spec["fit_folds"])
    law = spec.get("candidate_law")
    exact = law == packer.TOP5_K128
    producers = TOP5_PRODUCERS if exact else PRODUCERS
    if (spec["format"] != PLAN_FORMAT or not fit_folds
            or any(type(fold) is not int or fold not in range(4) for fold in fit_folds)
            or fit_folds != tuple(sorted(set(fit_folds))) or set(spec["ancestry"]) != set(producers)
            or (law is not None and not exact)
            or not spec["training_shards"]):
        raise ValueError("expected signed complete training folds and one independent plateau")
    root = plan.parent
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.parent / f".{out.name}.lock"), TemporaryDirectory(
        dir=out.parent, prefix=f".{out.name}-",
    ) as scratch, usage.Scope() as scope:
        if out.exists():
            raise FileExistsError(out)
        stage = Path(scratch) / "input"
        stage.mkdir()
        v4, plateau, catalogue = (
            packer._read_signed(root, spec[role], bound)
            for role in ("v4_fold_receipt", "selection_receipt", "catalogue_roles")
        )
        roles = json.loads(catalogue.read_text())
        if (roles["format"] != CATALOGUE_FORMAT or any(
            roles["inputs"].get(str(path)) != receipt.file_digest(path) for path in (v4, plateau)
        )):
            raise ValueError("catalogue roles differ from the signed V4 and plateau rosters")
        roster = pl.read_parquet(_output(catalogue, roles, "roster.parquet", bound), columns=packer.ROSTER_COLUMNS)
        roster = roster.cast({"qid": pl.Int64, "fold": pl.Int32}).sort("qid")
        if (roster["qid"].null_count() or roster["qid"].n_unique() != len(roster)
                or roster["truth_key"].n_unique() != len(roster)):
            raise ValueError("catalogue roster must have distinct exact query owners")
        packer._validate_v4(roster.filter(pl.col("fold") != packer.SELECTION_FOLD), v4, bound)
        packer._validate_selection(roster.filter(pl.col("fold") == packer.SELECTION_FOLD), plateau, v4, bound)
        roster = roster.filter(pl.col("fold").is_in([*fit_folds, packer.SELECTION_FOLD]))
        exclusions = pl.read_parquet(_output(catalogue, roles, "exclusions.parquet", bound),
                                     columns=[*KEY, "exclude_catalogue"])
        exclusions = exclusions.cast({"qid": pl.Int64}).join(
            roster.select("qid"), on="qid", how="semi",
        ).sort("qid")
        if (exclusions.schema["exclude_catalogue"] != pl.Boolean or exclusions["exclude_catalogue"].null_count()
                or not exclusions.select(*KEY).equals(roster.select("qid", pl.col("truth_key").alias(METRIC_KEY)))):
            raise ValueError("catalogue exclusion tape differs from signed exact keys")
        ancestry = {name: packer._read_signed(root, spec["ancestry"][name], bound) for name in producers}
        training = [packer._read_signed(root, ref, bound) for ref in spec["training_shards"]]
        selection_shard = packer._read_signed(root, spec["plateau_shard"], bound)
        shards = [
            *(_read_shard(path, bound, fit_folds, plateau=False, producers=producers, exact=exact) for path in training),
            _read_shard(selection_shard, bound, fit_folds, plateau=True, producers=producers, exact=exact),
        ]
        shards.sort(key=lambda shard: (shard.fold, shard.part))
        if len({(shard.fold, shard.part) for shard in shards}) != len(shards):
            raise ValueError("duplicate assembled fold parts")
        owners = _issuance(shards, roster, ancestry, stage, producers)
        rows = _merge(shards, owners, stage, batch_size, producers)
        roster.write_parquet(stage / "roster.parquet")
        exclusions.write_parquet(stage / "exclusions.parquet")
        features = [feature for name in producers for feature in packer.FEATURE_ROLES[name]]
        candidate_contract = {"candidate_law": law} if exact else {"training_sampling": TRAINING_SAMPLING}
        result = {
            "format": packer.INPUT_FORMAT, "held_fold": None, "recipe": "matched-formula",
            "fit_folds": list(fit_folds), **candidate_contract,
            "fit_fold_bindings": _fold_bindings(shards, fit_folds),
            "feature_names": features, "rank_features": [name for name in features if name in RANKS],
            "membership_ranks": ["substructure_rank"],
            "roster": _reference(stage / "roster.parquet", relative="roster.parquet"),
            "catalogue_exclusions": _reference(stage / "exclusions.parquet", relative="exclusions.parquet"),
            "slate_proof": _reference(stage / "slate.parquet", relative="slate.parquet"),
            "v4_fold_receipt": _reference(v4), "selection_receipt": _reference(plateau),
            "catalogue_roles": _reference(catalogue), "combination_plan": _reference(plan),
            "training_shards": [_reference(path) for path in training], "plateau_shard": _reference(selection_shard),
            "producers": {
                name: {
                    "feature_names": list(packer.FEATURE_ROLES[name]), "ancestry": _reference(ancestry[name]),
                    "scores": _reference(stage / f"{name}.parquet", relative=f"{name}.parquet"),
                    "issued": _reference(stage / f"{name}-issued.parquet", relative=f"{name}-issued.parquet"),
                }
                for name in producers
            },
            "rows": rows, "queries": len(roster), "usage": scope.report(),
        }
        if any(receipt.raw_file_identity(path) != identity for path, identity in bound.items()):
            raise ValueError("a signed source changed during feature shard combination")
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=BATCH)
    report = combine(**vars(parser.parse_args()))
    print(json.dumps({"queries": report["queries"], "rows": report["rows"], "fit_folds": report["fit_folds"]}))


if __name__ == "__main__":
    main()
