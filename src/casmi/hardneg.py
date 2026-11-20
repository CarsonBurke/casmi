"""Versioned training rosters for the independent spectrum/structure judge.

A bag identifies ordered *corpus* spectrum rows with a certified target formula/key. A producer supplies a
certified competition key for its actual drawing, via the registered chemical identity store. The ledger does
no RDKit work. Each round atomically publishes its bag metadata, negative observations and a content receipt.
No peaks, graph tensors or token-reader features are copied here. Positive labels and the original draws are
retained separately so a writer rediscovering the target never makes it a negative.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from casmi.cache import locked, write_part
from casmi.receipt import file_digest

FORMAT = "casmi.hardneg.v1"
SOURCES = ("own_write", "judge_search", "search_pool", "formula_isomer")
BAG_SCHEMA = {
    "bag_id": pl.String,
    "mol_id": pl.UInt32,
    "truth_key": pl.String,
    "truth_smiles": pl.String,
    "formula": pl.String,
    "lib": pl.String,
    "spectra": pl.List(pl.UInt32),
}
NEGATIVE_SCHEMA = {
    "bag_id": pl.String,
    "metric_key": pl.String,
    "smiles": pl.String,
    "source": pl.String,
    "producer": pl.String,
    "rank": pl.UInt32,
    "score_margin": pl.Float64,
    "candidate_formula": pl.String,
    "native_hypothesis_formula": pl.String,
    "graph_sid": pl.UInt64,
}
OPTIONAL = {"score_margin", "candidate_formula", "native_hypothesis_formula", "graph_sid"}
FILES = ("bags.parquet", "negatives.parquet")


def with_bag_ids(bags: pl.DataFrame) -> pl.DataFrame:
    """Bind to the physical acquisition order the writer saw, independent of producer-local row numbers."""
    keys = []
    for key, formula, spectra in bags.select("truth_key", "formula", "spectra").iter_rows():
        if not key or not formula or not spectra or None in spectra or len(spectra) != len(set(spectra)):
            raise ValueError("a training bag requires a target, formula and distinct non-null corpus scans")
        if not all(isinstance(s, int) and 0 <= s <= 0xFFFFFFFF for s in spectra):
            raise ValueError("spectrum row IDs must be nonnegative UInt32 integers")
        content = b"casmi.hardneg.bag.v1\0" + key.encode() + b"\0" + formula.encode() + b"\0"
        keys.append(hashlib.sha256(content + np.asarray(spectra, dtype="<u4").tobytes()).hexdigest())
    ids = pl.Series("bag_id", keys, dtype=pl.String)
    if "bag_id" in bags.columns and not bags["bag_id"].equals(ids):
        raise ValueError("bag_id disagrees with the target and ordered corpus spectrum rows")
    return bags.with_columns(ids)


def _project(frame: pl.DataFrame, schema: dict, optional: set[str]) -> pl.DataFrame:
    missing = schema.keys() - set(frame.columns) - optional
    if missing:
        raise ValueError(f"missing hard-negative columns: {sorted(missing)}")
    return frame.select(
        (pl.col(k).cast(dtype) if k in frame.columns else pl.lit(None, dtype=dtype).alias(k))
        for k, dtype in schema.items()
    )


def _require_values(frame: pl.DataFrame, columns: Iterable[str]) -> None:
    for name in columns:
        col = frame[name]
        if col.null_count() or (col.dtype == pl.String and (col == "").any()):
            raise ValueError(f"missing {name} in hard-negative data")


def _round_path(root: Path, iteration: int) -> Path:
    if isinstance(iteration, bool) or not isinstance(iteration, int) or not 0 <= iteration < 2**63:
        raise ValueError("iteration must be a non-negative Int64")
    return Path(root) / "rounds" / f"{iteration:08d}"


def _rounds(root: Path, iterations: Sequence[int] | None) -> list[Path]:
    if iterations is not None:
        paths = [_round_path(root, i) for i in sorted(set(iterations))]
    else:
        folder = Path(root) / "rounds"
        paths = sorted((p for p in folder.glob("[0-9]*") if p.name.isdigit()), key=lambda p: int(p.name))
    for path in paths:
        if not (path / "manifest.json").is_file():
            raise ValueError(f"missing published hard-negative round {path}")
    return paths


def _manifest(path: Path) -> dict:
    receipt = json.loads((path / "manifest.json").read_text())
    iteration = int(path.name)
    if receipt.get("format") != FORMAT or receipt.get("iteration") != iteration:
        raise ValueError(f"invalid hard-negative receipt in {path}")
    parent = file_digest(path.parent / f"{iteration - 1:08d}" / "manifest.json") if iteration else None
    if receipt["parent_manifest"] != parent:
        raise ValueError(f"hard-negative parent receipt changed in {path}")
    return receipt


@lru_cache(maxsize=512)
def _checked_table(path: Path, inode: int, size: int, ctime_ns: int, sha256: str) -> None:
    # Committed paths are immutable. Changed/replaced files get a new stat signature and are hashed again.
    if file_digest(path) != {"bytes": size, "sha256": sha256}:
        raise ValueError(f"hard-negative file failed checksum: {path}")


def _check_table(path: Path, expected: dict) -> None:
    stat = path.stat()
    if stat.st_size != expected["bytes"]:
        raise ValueError(f"hard-negative file failed checksum: {path}")
    _checked_table(path, stat.st_ino, stat.st_size, stat.st_ctime_ns, expected["sha256"])


def _exclusions(root: Path, receipt: dict) -> tuple[list[str], list[int]]:
    owner = _round_path(root, receipt["exclusions_round"])
    data = (owner / "exclusions.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != receipt["holdout_sha256"]:
        raise ValueError("hard-negative training exclusions failed checksum")
    keys, spectra = json.loads(data)
    return keys, spectra


def training_exclusions(root: Path) -> tuple[list[str], list[int]]:
    """Canonical forbidden metric keys and physical scan rows, recorded once at first publication."""
    paths = _rounds(root, None)
    if not paths:
        raise ValueError("no published hard-negative training split")
    return _exclusions(root, _manifest(paths[0]))


def verify_round(root: Path, iteration: int) -> dict:
    """Verify the split and both immutable tables against the published content receipt."""
    path = _round_path(root, iteration)
    receipt = _manifest(path)
    _exclusions(root, receipt)
    for name in FILES:
        _check_table(path / name, receipt["files"][name])
    return receipt


def _scan(paths: list[Path], table: str, schema: dict, bag_ids: Sequence[str] | None) -> pl.LazyFrame:
    # Bind paths eagerly so a reader can consume one reproducible snapshot as new rounds arrive.
    scans = []
    for path in paths:
        receipt = _manifest(path)
        _check_table(path / table, receipt["files"][table])
        scans.append(
            pl.scan_parquet(path / table, schema=schema, missing_columns="insert").with_columns(
                pl.lit(int(path.name), dtype=pl.Int64).alias("iteration")
            )
        )
    rows = pl.concat(scans) if scans else pl.LazyFrame(schema=schema | {"iteration": pl.Int64})
    if bag_ids is not None:
        rows = rows.filter(pl.col("bag_id").is_in(pl.Series(bag_ids, dtype=pl.String).implode()))
    return rows


def training_bags(
    root: Path, iterations: Sequence[int] | None = None, bag_ids: Sequence[str] | None = None
) -> pl.LazyFrame:
    """Registered physical bags in the selected published rounds, one row per bag."""
    return (
        _scan(_rounds(root, iterations), FILES[0], BAG_SCHEMA, bag_ids).select(*BAG_SCHEMA).unique("bag_id")
    )


def observations(
    root: Path, iterations: Sequence[int] | None = None, bag_ids: Sequence[str] | None = None
) -> pl.LazyFrame:
    """All retained discovery observations with drawing, source, producer, rank and judge margin."""
    return _scan(_rounds(root, iterations), FILES[1], NEGATIVE_SCHEMA, bag_ids)


def training_pairs(
    root: Path, iterations: Sequence[int] | None = None, bag_ids: Sequence[str] | None = None
) -> pl.LazyFrame:
    """One true row and one row per distinct negative competition identity in each selected bag.

    Prefer a drawing from the latest round, then a scored discovery, lowest within-producer rank, and stable
    source/producer/drawing tie breaks. Score magnitudes from different judges are never compared to pick the
    representative. Its rank and margin refer to that drawing and producer; observations() preserves all others.
    """
    paths = _rounds(root, iterations)
    ids = ["bag_id", "metric_key"]
    neg = _scan(paths, FILES[1], NEGATIVE_SCHEMA, bag_ids)
    neg = (
        neg.with_columns(has_margin=pl.col("score_margin").is_not_null())
        .sort(
            [
                *ids,
                "iteration",
                "has_margin",
                "rank",
                "source",
                "producer",
                "smiles",
                "graph_sid",
                "candidate_formula",
                "native_hypothesis_formula",
                "score_margin",
            ],
            descending=[False, False, True, True, False, False, False, False, False, False, False, True],
            nulls_last=True,
        )
        .group_by(ids)
        .agg(
            pl.col(
                "smiles",
                "graph_sid",
                "candidate_formula",
                "native_hypothesis_formula",
                "source",
                "producer",
                "rank",
                "score_margin",
            ).first(),
            pl.col("source").unique().sort().alias("sources"),
            pl.col("producer").unique().sort().alias("producers"),
            pl.col("iteration").first().alias("last_iteration"),
        )
        .with_columns(is_true=pl.lit(False))
    )
    pos = (
        _scan(paths, FILES[0], BAG_SCHEMA, bag_ids)
        .group_by("bag_id")
        .agg(
            pl.col("truth_key", "truth_smiles", "formula").first(),
            pl.col("iteration").max().alias("last_iteration"),
        )
        .select(
            "bag_id",
            metric_key="truth_key",
            smiles="truth_smiles",
            graph_sid=pl.lit(None, pl.UInt64),
            candidate_formula="formula",
            native_hypothesis_formula="formula",
            source=pl.lit(None, pl.String),
            producer=pl.lit(None, pl.String),
            rank=pl.lit(None, pl.UInt32),
            score_margin=pl.lit(None, pl.Float64),
            sources=pl.lit([], pl.List(pl.String)),
            producers=pl.lit([], pl.List(pl.String)),
            last_iteration="last_iteration",
            is_true=pl.lit(True),
        )
    )
    return pl.concat([pos, neg.select(pos.collect_schema().names())]).sort(ids)


def _guard_bags(
    bags: pl.DataFrame, previous: list[Path], excluded_keys: list[str], excluded_spectra: list[int]
) -> None:
    if bags["bag_id"].n_unique() != len(bags):
        raise ValueError("conflicting metadata for a physical bag")
    # A registry is small relative to candidate rows. Only project old bags, never open past discovery tables.
    registry = pl.concat([bags.lazy(), _scan(previous, FILES[0], BAG_SCHEMA, None).select(*BAG_SCHEMA)])
    if (
        previous
        and not registry.unique()
        .group_by("bag_id")
        .len()
        .filter(pl.col("len") > 1)
        .limit(1)
        .collect()
        .is_empty()
    ):
        raise ValueError("physical bag metadata conflicts with a published round")
    scans = registry.select("truth_key", "spectra").explode("spectra", empty_as_null=False)
    if (
        not scans.group_by("spectra")
        .agg(pl.col("truth_key").n_unique().alias("keys"))
        .filter(pl.col("keys") > 1)
        .limit(1)
        .collect()
        .is_empty()
    ):
        raise ValueError("one physical spectrum is assigned to more than one training truth")
    if bags.filter(pl.col("truth_key").is_in(excluded_keys)).height or (
        bags.select("spectra")
        .explode("spectra", empty_as_null=False)
        .filter(pl.col("spectra").is_in(excluded_spectra))
        .height
    ):
        raise ValueError("held-out truth or acquisition present in training bags")


def publish_round(
    root: Path,
    iteration: int,
    bags: pl.DataFrame,
    negatives: pl.DataFrame,
    *,
    excluded_keys: Iterable[str],
    excluded_spectra: Iterable[int],
    inputs: Mapping[str, Any],
) -> dict:
    """Publish one complete mining iteration. Repeating the same round returns its existing receipt.

    Supply actual excluded competition keys and corpus scan rows (including copies established by the caller’s
    training split) for every round and bind upstream artifacts/checkpoints in inputs. Conflicting retries fail.
    Incoming bag targets/views must all belong to the training set. Incidental held-out discoveries and own-target
    aliases are counted and excluded from the negative roster. ``bags`` registers the rounds' target population,
    including a bag when its generator yields no usable rivals.
    """
    path = _round_path(root, iteration)
    if not inputs:
        raise ValueError("inputs must bind the mining sources and training split")
    inputs = json.loads(json.dumps(dict(inputs), sort_keys=True, allow_nan=False))
    keys, spectra = sorted(set(excluded_keys)), sorted(set(int(s) for s in excluded_spectra))
    guard_bytes = json.dumps([keys, spectra], separators=(",", ":")).encode()
    holdout = hashlib.sha256(guard_bytes).hexdigest()
    bags = _project(with_bag_ids(bags), BAG_SCHEMA, set()).unique().sort("bag_id").rechunk()
    _require_values(bags, BAG_SCHEMA)
    if bags.is_empty():
        raise ValueError("a training round needs a registered bag")
    neg = _project(negatives, NEGATIVE_SCHEMA, OPTIONAL)
    _require_values(neg, NEGATIVE_SCHEMA.keys() - OPTIONAL)
    if neg.filter(
        ~pl.col("source").is_in(SOURCES) | (pl.col("rank") == 0) | ~pl.col("score_margin").is_finite()
    ).height:
        raise ValueError("unknown source, zero rank, or nonfinite judge margin in a discovery")
    bindings = pl.concat(
        [neg.select("smiles", "metric_key"), bags.select(smiles="truth_smiles", metric_key="truth_key")]
    ).unique()
    if (
        bindings.group_by("smiles")
        .agg(pl.col("metric_key").n_unique().alias("keys"))
        .filter(pl.col("keys") > 1)
        .height
    ):
        raise ValueError("an identical physical drawing is assigned contradictory metric keys")
    original = len(neg)
    neg = neg.join(bags.select("bag_id", "truth_key"), on="bag_id", how="left", validate="m:1")
    if neg["truth_key"].null_count():
        raise ValueError("negative references an unregistered training bag")
    aliases = (neg["truth_key"] == neg["metric_key"]).sum()
    held = neg["metric_key"].is_in(keys).sum()
    neg = (
        neg.filter((pl.col("truth_key") != pl.col("metric_key")) & ~pl.col("metric_key").is_in(keys))
        .select(*NEGATIVE_SCHEMA)
        .unique()
        .sort(list(NEGATIVE_SCHEMA), nulls_last=True)
        .rechunk()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with locked(path.parent / ".publish.lock"):
        existing = _rounds(root, None)
        if not path.exists() and iteration != len(existing):
            raise ValueError(f"the next hard-negative round must be {len(existing)}, got {iteration}")
        previous = [p for p in existing if p != path]
        owner = iteration
        if existing:
            first = _manifest(existing[0])
            if first["holdout_sha256"] != holdout:
                raise ValueError("training split exclusions changed across hard-negative rounds")
            _exclusions(root, first)
            owner = first["exclusions_round"]
        if previous:
            old_drawings = pl.concat(
                [
                    _scan(previous, FILES[1], NEGATIVE_SCHEMA, None).select("smiles", "metric_key"),
                    _scan(previous, FILES[0], BAG_SCHEMA, None).select(
                        smiles="truth_smiles", metric_key="truth_key"
                    ),
                ]
            )
            changed = (
                old_drawings.join(bindings.lazy(), on="smiles")
                .filter(pl.col("metric_key") != pl.col("metric_key_right"))
                .limit(1)
            )
            if changed.collect(engine="streaming").height:
                raise ValueError("a physical drawing contradicts its previously published metric key")
        _guard_bags(bags, previous, keys, spectra)
        with tempfile.TemporaryDirectory(prefix=".round-", dir=path.parent) as tmp:
            staged = Path(tmp)
            for name, frame in zip(FILES, (bags, neg), strict=True):
                write_part(frame, staged / name)
            receipt = dict(
                format=FORMAT,
                iteration=iteration,
                parent_manifest=file_digest(_round_path(root, iteration - 1) / "manifest.json")
                if iteration
                else None,
                inputs=inputs,
                holdout_sha256=holdout,
                exclusions_round=owner,
                excluded_keys=len(keys),
                excluded_spectra=len(spectra),
                bags=len(bags),
                submitted=original,
                target_aliases=aliases,
                heldout_candidates=held,
                observations=len(neg),
                files={name: file_digest(staged / name) for name in FILES},
            )
            if path.exists():
                if verify_round(root, iteration) != receipt:
                    raise ValueError(f"conflicting retry of immutable hard-negative round {iteration}")
                return receipt
            if iteration == owner:
                with (staged / "exclusions.json").open("wb") as f:
                    f.write(guard_bytes)
                    f.flush()
                    os.fsync(f.fileno())
            with (staged / "manifest.json").open("w") as f:
                json.dump(receipt, f, sort_keys=True, allow_nan=False, indent=2)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.rename(staged, path)
            for durable in (path, path.parent):
                fd = os.open(durable, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
    return receipt
